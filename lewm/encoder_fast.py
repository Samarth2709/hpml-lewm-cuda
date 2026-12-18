"""Faster strict-FP32 forward for the graphed image encoder (I30b, cuda_planner encoder_fast=True).

The encoder is a ViT (12 layers, 3 heads of 64, 257 tokens). This module runs the same modules and weights with
two switches, chosen once when the runner is built:

  attention  'sdpa' (the vendor call), 'math' (PyTorch's math SDPA) or 'explicit' (q * scale, bmm, softmax, bmm).
             'math' and 'explicit' run inside the custom op lewm::encoder_attention with eager PyTorch kernels,
             so torch.compile does not regenerate the softmax. scale = 0.125 is a power of two, so scaling q
             first is bitwise equal to scaling the product.
  lt_gemm    route every Linear through lt_gemm.linear, which uses a tuned cuBLASLt algorithm per shape
             when it beats F.linear by lt_gemm.MIN_GAIN.

choose_plan times the attention candidates, tunes the GEMM shapes, and checks the result against model.encode.
If the check fails it falls back to DEFAULT_PLAN (the vendor forward, op for op).
"""
import collections
import time

import torch
import torch.nn.functional as F

import lt_gemm as LT
import model as M

ATTENTION_IMPLS = ('sdpa', 'math', 'explicit')
DEFAULT_ATTENTION = 'sdpa'
# Integer codes passed to the custom op (only the non-default implementations use it).
ATTN_MATH = 1
ATTN_EXPLICIT = 2
ATTENTION_CODES = {'math': ATTN_MATH, 'explicit': ATTN_EXPLICIT}

EncoderPlan = collections.namedtuple('EncoderPlan', ['attention', 'lt_gemm'])
DEFAULT_PLAN = EncoderPlan(DEFAULT_ATTENTION, False)

# Attention input shape of the graphed encoder: batch 2, 3 heads, 257 tokens, head size 64.
ATTN_BATCH = 2
ATTN_HEADS = 3
ATTN_TOKENS = 257
ATTN_HEAD_SIZE = 64

# Replays used to time each attention candidate.
REPEATS = 50
WARMUPS = 10

# Correctness check: max |plan - model.encode| <= ENCODER_ATOL * max(1, max |reference|).
ENCODER_ATOL = 1e-5
GATE_SCENE = 12


# --------------------------------------------------------------------------------------------------
# Attention
# --------------------------------------------------------------------------------------------------

def check_plan(plan):
    plan = EncoderPlan(*plan)
    if plan.attention not in ATTENTION_IMPLS:
        raise ValueError(f'encoder_fast: attention must be one of {ATTENTION_IMPLS}, got {plan.attention!r}')
    return plan


def sdpa_context(q, k, v, scale):
    """The vendor shim: F.scaled_dot_product_attention, then [B, S, H, D] contiguous."""
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=scale)
    return out.transpose(1, 2).contiguous()


def math_context(q, k, v, scale):
    """PyTorch's math SDPA (eager kernels), then [B, S, H, D] contiguous."""
    result = torch.ops.aten._scaled_dot_product_attention_math(q, k, v, None, 0.0, False, scale=scale)
    out = result[0]
    return out.transpose(1, 2).contiguous()


def explicit_context(q, k, v, scale):
    """Explicit attention with eager kernels: softmax(q k^T * scale) v, then [B, S, H, D] contiguous.

    q * scale goes into a contiguous buffer, which the batched GEMM needs anyway."""
    b, h, s, d = q.shape
    q_scaled = torch.empty((b, h, s, d), device=q.device, dtype=q.dtype)
    torch.mul(q, scale, out=q_scaled)
    q3 = q_scaled.view(b * h, s, d)
    k3 = k.reshape(b * h, s, d)
    v3 = v.reshape(b * h, s, d)
    scores = torch.bmm(q3, k3.transpose(1, 2))
    weights = torch.softmax(scores, dim=-1)
    out = torch.bmm(weights, v3)
    out = out.view(b, h, s, d)
    return out.transpose(1, 2).contiguous()


def eager_context(q, k, v, impl, scale):
    """The eager implementation of custom-op code `impl` (ATTN_MATH or ATTN_EXPLICIT)."""
    if impl == ATTN_MATH:
        return math_context(q, k, v, scale)
    if impl == ATTN_EXPLICIT:
        return explicit_context(q, k, v, scale)
    raise ValueError(f'lewm::encoder_attention: unknown implementation code {impl}')


@torch.library.custom_op('lewm::encoder_attention', mutates_args=())
def encoder_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, impl: int, scale: float) -> torch.Tensor:
    """[B, S, H, D] contiguous attention output of q, k, v [B, H, S, D] (no mask), with the eager kernels of
    implementation `impl` (ATTN_MATH or ATTN_EXPLICIT). torch.compile treats it as one opaque call."""
    return eager_context(q, k, v, impl, scale)


@encoder_attention.register_fake
def _encoder_attention_fake(q, k, v, impl, scale):
    b, h, s, d = q.shape
    return q.new_empty((b, s, h, d))


def attention_context(q, k, v, scale, attention):
    """The attention output of a plan's implementation, in the vendor shim's layout ([B, S, H, D] contiguous)."""
    if attention == DEFAULT_ATTENTION:
        return sdpa_context(q, k, v, scale)
    if attention not in ATTENTION_CODES:
        raise ValueError(f'encoder_fast: attention must be one of {ATTENTION_IMPLS}, got {attention!r}')
    return encoder_attention(q, k, v, ATTENTION_CODES[attention], float(scale))


# --------------------------------------------------------------------------------------------------
# Encoder forward
# --------------------------------------------------------------------------------------------------

def linear(module, x, plan):
    """module(x) for an nn.Linear: lt_gemm.linear (row-strided op, tuned choice) when plan.lt_gemm, else module(x)."""
    if plan.lt_gemm:
        return LT.linear(x, module.weight, module.bias, row_strided=True)
    return module(x)


def check_eval(module):
    if module.training:
        raise ValueError('encoder_fast is inference-only (the module is in training mode)')


def self_attention(attention_module, hidden, plan):
    """ViTAttention: q / k / v projections, attention, output projection (dropout = identity in eval)."""
    self_attn = attention_module.attention
    batch = hidden.shape[0]
    heads = self_attn.num_attention_heads
    head_size = self_attn.attention_head_size
    # Same order as the vendor forward: key, value, query.
    k = linear(self_attn.key, hidden, plan).view(batch, -1, heads, head_size).transpose(1, 2)
    v = linear(self_attn.value, hidden, plan).view(batch, -1, heads, head_size).transpose(1, 2)
    q = linear(self_attn.query, hidden, plan).view(batch, -1, heads, head_size).transpose(1, 2)
    context = attention_context(q, k, v, self_attn.scaling, plan.attention)
    context = context.reshape(batch, -1, self_attn.all_head_size)
    return linear(attention_module.output.dense, context, plan)


def vit_layer(layer, hidden, plan):
    """ViTLayer: pre-norm attention + residual, pre-norm MLP + residual (the vendor order of operations)."""
    check_eval(layer)
    normed = layer.layernorm_before(hidden)
    attention_output = self_attention(layer.attention, normed, plan)
    hidden = attention_output + hidden
    out = layer.layernorm_after(hidden)
    out = linear(layer.intermediate.dense, out, plan)
    out = layer.intermediate.intermediate_act_fn(out)
    out = linear(layer.output.dense, out, plan)
    out = out + hidden
    return out


def encoder_hidden(encoder, pixels, plan):
    """NativeEncoder.forward(pixels).last_hidden_state with the plan: embeddings, the 12 layers, final LayerNorm."""
    check_eval(encoder)
    hidden = encoder.embeddings(pixels, interpolate_pos_encoding=True)
    for layer in encoder.encoder.layer:
        hidden = vit_layer(layer, hidden, plan)
    return encoder.layernorm(hidden)


def projector(mlp_module, x, plan):
    """The encoder projector (MLP with BatchNorm1d): lt_gemm.projector when plan.lt_gemm, else the module."""
    if plan.lt_gemm:
        return LT.projector(mlp_module, x, row_strided=True)
    return mlp_module(x)


def encode(model, pixels, plan=DEFAULT_PLAN):
    """model.encode({'pixels': pixels})['emb'] with `plan`: pixels [B, T, 3, 224, 224] -> [B, T, 192]."""
    plan = check_plan(plan)
    pixels = pixels.float()
    batch = pixels.size(0)
    flat = pixels.flatten(0, 1)
    hidden = encoder_hidden(model.encoder, flat, plan)
    cls = hidden[:, 0]
    emb = projector(model.projector, cls, plan)
    return emb.reshape(batch, -1, emb.shape[-1])


# --------------------------------------------------------------------------------------------------
# Plan selection (eager, at runner build, outside capture)
# --------------------------------------------------------------------------------------------------

def attention_inputs(device, seed=0, batch=ATTN_BATCH):
    """(q, k, v) [B, 3, 257, 64] views of [B, 257, 192] rows, laid out like the encoder's projections.

    B is 2 for one request and 2R for a batch of R requests."""
    gen = torch.Generator(device=device).manual_seed(seed)
    width = ATTN_HEADS * ATTN_HEAD_SIZE
    shape = (batch, ATTN_TOKENS, width)
    views = []
    for _ in range(3):
        rows = torch.randn(shape, device=device, generator=gen)
        views.append(rows.view(batch, ATTN_TOKENS, ATTN_HEADS, ATTN_HEAD_SIZE).transpose(1, 2))
    return views[0], views[1], views[2]


def attention_errors(device, scale=ATTN_HEAD_SIZE ** -0.5, seed=0, batch=ATTN_BATCH):
    """{name: max |candidate - sdpa|} and the tolerance (lt_gemm.TOLERANCE * max(1, max |sdpa|))."""
    q, k, v = attention_inputs(device, seed, batch)
    reference = sdpa_context(q, k, v, scale)
    tolerance = LT.TOLERANCE * max(1.0, float(reference.abs().max()))
    errors = {}
    for name in ATTENTION_IMPLS:
        out = attention_context(q, k, v, scale, name)
        errors[name] = float((out - reference).abs().max())
    return errors, tolerance


def time_attention(device, repeats=REPEATS, warmups=WARMUPS, scale=ATTN_HEAD_SIZE ** -0.5, batch=ATTN_BATCH):
    """{name: median us per call} of every attention candidate, each timed in a CUDA graph on encoder-shaped
    inputs of batch `batch` (lt_gemm.time_in_graph). A candidate that fails gets None."""
    q, k, v = attention_inputs(device, seed=1, batch=batch)
    timings = {}
    for name in ATTENTION_IMPLS:

        def call(name=name):
            return attention_context(q, k, v, scale, name)

        try:
            timings[name] = LT.time_in_graph(call, repeats, warmups)
        except RuntimeError as error:
            print(f'[encoder_fast] attention {name} failed to time: {str(error).splitlines()[0]}', flush=True)
            timings[name] = None
    torch.cuda.empty_cache()  # the timing graphs' private memory pools
    return timings


def pick_attention(timings, errors, tolerance, min_gain=LT.MIN_GAIN):
    """The fastest candidate that passed the check if it beats 'sdpa' by min_gain, else 'sdpa'."""
    default_us = timings.get(DEFAULT_ATTENTION)
    best = DEFAULT_ATTENTION
    best_us = default_us
    for name in ATTENTION_IMPLS:
        us = timings.get(name)
        if us is None:
            continue
        if errors.get(name) is None or errors[name] > tolerance:
            continue
        if best_us is None or us < best_us:
            best = name
            best_us = us
    if best == DEFAULT_ATTENTION or default_us is None:
        return best
    if best_us < default_us * (1.0 - min_gain):
        return best
    return DEFAULT_ATTENTION


def gate_pixels(device, scene=GATE_SCENE, batch_size=1):
    """Encoder input for `scene`: observation and goal as [2, 1, 3, 224, 224].

    For batch_size R > 1 it is [2R, 1, 3, 224, 224]: R observations, then R goals (the runner's row order),
    so the GEMM shapes match the runner."""
    pixels, goal = M.image_pair(scene)
    if batch_size > 1:
        pixels = pixels.repeat(batch_size, 1, 1, 1, 1)
        goal = goal.repeat(batch_size, 1, 1, 1, 1)
    both = torch.cat((pixels, goal), dim=0)
    return both.to(device)


def record_linear_shapes(model, pixels):
    """The GemmShapes of the encoder's Linear layers (one eager encode with lt_gemm routing, inside
    lt_gemm.recording, so every GEMM runs as F.linear)."""
    plan = EncoderPlan(DEFAULT_ATTENTION, True)
    with torch.inference_mode():
        with LT.recording() as shapes:
            encode(model, pixels, plan)
    return shapes


def tune_linear(model, pixels, device, search):
    """Tune the encoder's GEMM shapes with lt_gemm (search mode `search`). Returns lt_gemm.summarize_report."""
    shapes = record_linear_shapes(model, pixels)
    report = LT.tune_shapes(shapes, device=device, search=search)
    return LT.summarize_report(report)


def encoder_gate(model, pixels, plan):
    """(passed, max abs diff, bound): the plan's eager encode vs model.encode on `pixels`."""
    with torch.inference_mode():
        reference = model.encode({'pixels': pixels})['emb']
        out = encode(model, pixels, plan)
    diff = float((out - reference).abs().max())
    bound = ENCODER_ATOL * max(1.0, float(reference.abs().max()))
    return diff <= bound, diff, bound


def choose_plan(model, device, use_lt=True, search='heuristic', repeats=REPEATS, warmups=WARMUPS,
                min_gain=LT.MIN_GAIN, batch_size=1):
    """(EncoderPlan, report) for the graphed encoder on `device`. Runs eagerly, outside graph capture.

    1. Check every attention candidate against 'sdpa', time it in a CUDA graph, and pick one.
    2. If use_lt, tune the encoder's Linear shapes with lt_gemm and turn lt_gemm routing on.
    3. Compare the plan's output with model.encode on a real image pair. Return DEFAULT_PLAN if it fails.
    With batch_size R the encoder batch is 2R images, so timing, tuning and the check all use that batch.
    """
    LT.check_strict_fp32()
    start = time.perf_counter()
    attn_batch = 2 * batch_size
    errors, tolerance = attention_errors(device, batch=attn_batch)
    timings = time_attention(device, repeats=repeats, warmups=warmups, batch=attn_batch)
    attention = pick_attention(timings, errors, tolerance, min_gain)
    pixels = gate_pixels(device, batch_size=batch_size)
    lt_summary = None
    if use_lt:
        lt_summary = tune_linear(model, pixels, device, search)
    plan = EncoderPlan(attention, bool(use_lt))
    passed, diff, bound = encoder_gate(model, pixels, plan)
    chosen = plan
    if not passed:
        chosen = DEFAULT_PLAN
    report = dict(
        attention_us=timings,
        attention_errors=errors,
        attention_tolerance=tolerance,
        attention=attention,
        min_gain=min_gain,
        lt_gemm=lt_summary,
        candidate_plan=plan._asdict(),
        gate=dict(passed=passed, max_abs=diff, bound=bound, scene=GATE_SCENE),
        batch_size=batch_size,
        plan=chosen._asdict(),
        seconds=time.perf_counter() - start,
    )
    timing_text = []
    for name in ATTENTION_IMPLS:
        us = timings.get(name)
        if us is None:
            timing_text.append(f'{name} -')
        else:
            timing_text.append(f'{name} {us:.2f} us')
    print(f"[encoder_fast] attention per layer: {', '.join(timing_text)} -> {attention}; lt_gemm {bool(use_lt)}; "
          f"gate max abs {diff:.2e} (bound {bound:.2e}) {'pass' if passed else 'FAIL -> default plan'}", flush=True)
    return chosen, report
