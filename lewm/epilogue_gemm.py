"""Fused strict-FP32 SIMT kernels for small leftovers of the CEM round (I40).

bn_gelu (runner option narrow_bn_gelu): pred_proj's Linear + eval BatchNorm1d + exact GELU as one
    kernel. It reuses the cp.async tiles of narrow_gemm's async table, so acc + bias is bitwise the
    async kernel's result; batch norm follows torch's eval order and nothing is folded into weights.
silu and embed (runner option action_fuse): the action encoder's Conv1d(k=1) + Linear + SiLU as one
    kernel, and its second Linear + SiLU as one kernel.

The tuner times each fused kernel against the site's existing path and uses it only when it is at
least lt_gemm.MIN_GAIN faster. torch.topk and the score reductions are not fused: a custom kernel
could not match their tie order and FP32 summation order exactly.

CUDA only. On CPU, and for configs without these options, the rollout takes the existing path.
The runner holds bn_gelu_mode / action_mode while it tunes, traces and captures, because
fast_rollout reads the decisions at trace time.
"""
import collections
import contextlib
import datetime
import json
import os
import time

import torch
import torch.nn.functional as F

import lt_gemm as LT
import narrow_gemm as NG

EPILOGUE_BN_GELU = 3   # csrc EPILOGUE_BN_GELU
EPILOGUE_SILU = 4      # csrc EPILOGUE_SILU
ACTION_MAX_DIM = 16    # csrc ACTION_MAX_DIM
# The ep table of csrc/narrow_gemm.cu: the async table's tiles, STAGES and order (ep index i = async index i).
EP_VARIANTS = NG.ASYNC_VARIANTS
EP_VARIANT_NAMES = NG.ASYNC_VARIANT_NAMES

KIND_BN_GELU = 'bn_gelu'   # pred_proj Linear + BatchNorm1d (eval) + GELU (a)
KIND_SILU = 'silu'         # Linear + SiLU (c: the action encoder's second Linear + hoisted_table's SiLU)
KIND_EMBED = 'embed'       # Conv1d (k = 1) + Linear + SiLU (c: the action encoder's first half)
KINDS = (KIND_BN_GELU, KIND_SILU, KIND_EMBED)
GEMM_KINDS = (KIND_BN_GELU, KIND_SILU)
BG_MAX_ROWS = NG.WIDER_MAX_ROWS       # every pred_proj site of 'late' at R = 1 (M = 30, 30, 60, 60, 300)
SILU_MAX_ROWS = NG.MAX_BLOCKED_ROWS   # the conditioning rows (M = 480 at R = 1)
EMBED_VARIANT = 0                     # the one 'variant' of an embed decision

# A site: kind, M rows, N outputs, K inputs (embed: N = H = 768, K = I = 10).
EpSite = collections.namedtuple('EpSite', ['kind', 'm', 'n', 'k'])

_BN_GELU = False   # True inside bn_gelu_mode(True)
_ACTION = False    # True inside action_mode(True)
_RECORDING = None  # a list of (EpSite, params) while recording() is active, else None
_CHOICES = {}      # choice_key -> dict(variant=index or None, chosen, entry)
_CHECKED = False   # check_ep_extension ran on the loaded extension


# --------------------------------------------------------------------------------------------------
# Modes (runner options) and recording
# --------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def bn_gelu_mode(enabled):
    """(a) pred_proj's fused Linear + BatchNorm + GELU decisions are used inside the block when `enabled`."""
    global _BN_GELU
    if not isinstance(enabled, bool):
        raise ValueError(f'epilogue_gemm.bn_gelu_mode takes True or False, got {enabled!r}')
    previous = _BN_GELU
    _BN_GELU = enabled
    try:
        yield
    finally:
        _BN_GELU = previous


def active_bn_gelu():
    return _BN_GELU


@contextlib.contextmanager
def action_mode(enabled):
    """(c) the fused action-encoder decisions are used inside the block when `enabled`."""
    global _ACTION
    if not isinstance(enabled, bool):
        raise ValueError(f'epilogue_gemm.action_mode takes True or False, got {enabled!r}')
    previous = _ACTION
    _ACTION = enabled
    try:
        yield
    finally:
        _ACTION = previous


def active_action():
    return _ACTION


@contextlib.contextmanager
def recording():
    """Record (EpSite, params) of every I40 site that fast_rollout reaches inside the block (in an active mode)."""
    global _RECORDING
    if _RECORDING is not None:
        raise RuntimeError('epilogue_gemm.recording() is already active')
    sites = []
    _RECORDING = sites
    try:
        yield sites
    finally:
        _RECORDING = None


def is_recording():
    return _RECORDING is not None


def record(site, params):
    if _RECORDING is None:
        raise RuntimeError('epilogue_gemm.record needs an active recording()')
    _RECORDING.append((EpSite(*site), params))


def bn_gelu_params(first, norm):
    """The tensors of a bn_gelu site: the Linear and the BatchNorm1d's running statistics and affine parameters."""
    return dict(weight=first.weight, bias=first.bias, mean=norm.running_mean, var=norm.running_var,
                bn_weight=norm.weight, bn_bias=norm.bias, eps=float(norm.eps))


def silu_params(linear):
    return dict(weight=linear.weight, bias=linear.bias)


def embed_params(conv, first):
    return dict(conv_weight=conv.weight, conv_bias=conv.bias, weight=first.weight, bias=first.bias)


def check_bn_gelu_modules(first, norm, act):
    """True when pred_proj's (Linear, BatchNorm1d, GELU) can run as one ep kernel: a Linear with a bias, an eval
    BatchNorm1d with running statistics and affine parameters, the exact GELU."""
    if not isinstance(first, torch.nn.Linear) or first.bias is None:
        return False
    if not isinstance(norm, torch.nn.BatchNorm1d) or norm.training:
        return False
    if norm.running_mean is None or norm.running_var is None:
        return False
    if norm.weight is None or norm.bias is None:
        return False
    if not isinstance(act, torch.nn.GELU) or act.approximate != 'none':
        return False
    return True


def check_embed_modules(conv, first, act):
    """True when the Embedder's first half (Conv1d, Linear, SiLU) can run as one action_embed kernel."""
    if not isinstance(conv, torch.nn.Conv1d) or conv.bias is None:
        return False
    if tuple(conv.kernel_size) != (1,) or tuple(conv.stride) != (1,) or tuple(conv.padding) != (0,):
        return False
    if tuple(conv.dilation) != (1,) or conv.groups != 1:
        return False
    if conv.in_channels > ACTION_MAX_DIM or conv.out_channels > ACTION_MAX_DIM:
        return False
    if not isinstance(first, torch.nn.Linear) or first.bias is None:
        return False
    if first.in_features != conv.out_channels:
        return False
    return isinstance(act, torch.nn.SiLU)


# --------------------------------------------------------------------------------------------------
# Decisions
# --------------------------------------------------------------------------------------------------

def choice_key(device, site, baseline=None, max_rows=None, search=None, use_async=None):
    """Key of _CHOICES: (device, kind, M, N, K, lt_gemm search mode).

    A bn_gelu site's existing GEMM depends on the narrow dispatch, so its key also has the narrow
    baseline, max_rows and narrow_gemm.active_async().
    """
    site = EpSite(*site)
    if search is None:
        search = LT.active_search()
    key = (LT.device_index(device), site.kind, int(site.m), int(site.n), int(site.k), search)
    if site.kind != KIND_BN_GELU:
        return key
    if use_async is None:
        use_async = NG.active_async()
    return key + (baseline, int(max_rows), bool(use_async))


def choice_for(device, site, baseline=None, max_rows=None):
    """The chosen variant (an ep index; EMBED_VARIANT for an embed site) or None (not tuned, or not chosen)."""
    choice = _CHOICES.get(choice_key(device, site, baseline, max_rows))
    if choice is None:
        return None
    if not choice['chosen']:
        return None
    return int(choice['variant'])


def set_choice(device, site, variant, baseline=None, max_rows=None, chosen=True):
    """Force a decision (tests)."""
    _CHOICES[choice_key(device, site, baseline, max_rows)] = dict(variant=variant, chosen=bool(chosen))


def clear_choices():
    _CHOICES.clear()


# --------------------------------------------------------------------------------------------------
# Extension and custom ops
# --------------------------------------------------------------------------------------------------

def check_ep_extension(extension):
    """The extension's ep table must have the async table's variants (names, order, tiles, STAGES, threads, shared
    memory) and the same epilogue constants."""
    names = getattr(extension, 'ep_variant_names', None)
    if names is None:
        raise RuntimeError('epilogue_gemm: the extension has no ep variant table (rebuild it)')
    names = tuple(names)
    if names != EP_VARIANT_NAMES:
        raise RuntimeError(f'epilogue_gemm: the extension has ep variants {names}, expected {EP_VARIANT_NAMES}')
    for variant, sizes in zip(EP_VARIANTS, extension.ep_variant_shapes):
        want = [variant.bm, variant.bn, variant.bk, variant.tm, variant.tn, variant.stages,
                NG.variant_threads(variant), NG.async_variant_smem_bytes(variant)]
        if list(sizes) != want:
            raise RuntimeError(f'epilogue_gemm: ep variant {variant.name} has sizes {list(sizes)}, expected {want}')
    constants = (int(extension.epilogue_bn_gelu), int(extension.epilogue_silu), int(extension.action_max_dim))
    if constants != (EPILOGUE_BN_GELU, EPILOGUE_SILU, ACTION_MAX_DIM):
        raise RuntimeError(f'epilogue_gemm: the extension has constants {constants}, expected '
                           f'{(EPILOGUE_BN_GELU, EPILOGUE_SILU, ACTION_MAX_DIM)}')


def load_extension():
    """narrow_gemm's extension (it holds the I40 kernels too), checked once."""
    global _CHECKED
    extension = NG.load_extension()
    if not _CHECKED:
        check_ep_extension(extension)
        _CHECKED = True
    return extension


def column(t):
    """A per-column parameter as the kernel reads it (contiguous float32)."""
    return t.detach().float().contiguous()


@torch.library.custom_op('lewm::ep_linear_bn_gelu', mutates_args=())
def ep_linear_bn_gelu(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, mean: torch.Tensor,
                      var: torch.Tensor, bn_weight: torch.Tensor, bn_bias: torch.Tensor, eps: float,
                      variant: int) -> torch.Tensor:
    """GELU(BatchNorm1d_eval(x [M, K] @ weight [N, K]^T + bias)) with the ep variant `variant` (index in EP_VARIANTS)."""
    if x.device.type != 'cuda':
        raise RuntimeError(f'lewm::ep_linear_bn_gelu runs on CUDA only, got {x.device}')
    extension = load_extension()
    x = NG.readable_input(x)
    weight = NG.readable_weight(weight)
    return extension.linear_ep(x, weight, column(bias), column(mean), column(var), column(bn_weight),
                               column(bn_bias), eps, variant, EPILOGUE_BN_GELU)


@ep_linear_bn_gelu.register_fake
def _ep_linear_bn_gelu_fake(x, weight, bias, mean, var, bn_weight, bn_bias, eps, variant):
    return x.new_empty((x.shape[0], weight.shape[0]))


@torch.library.custom_op('lewm::ep_linear_silu', mutates_args=())
def ep_linear_silu(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, variant: int) -> torch.Tensor:
    """silu(x [M, K] @ weight [N, K]^T + bias) with the ep variant `variant` (index in EP_VARIANTS)."""
    if x.device.type != 'cuda':
        raise RuntimeError(f'lewm::ep_linear_silu runs on CUDA only, got {x.device}')
    extension = load_extension()
    x = NG.readable_input(x)
    weight = NG.readable_weight(weight)
    empty = x.new_empty(0)
    return extension.linear_ep(x, weight, column(bias), empty, empty, empty, empty, 0.0, variant, EPILOGUE_SILU)


@ep_linear_silu.register_fake
def _ep_linear_silu_fake(x, weight, bias, variant):
    return x.new_empty((x.shape[0], weight.shape[0]))


@torch.library.custom_op('lewm::bn_gelu', mutates_args=())
def bn_gelu(h: torch.Tensor, mean: torch.Tensor, var: torch.Tensor, bn_weight: torch.Tensor,
            bn_bias: torch.Tensor, eps: float) -> torch.Tensor:
    """GELU(BatchNorm1d_eval(h)) on [M, N] as ONE pointwise kernel (the epilogue's math; tuner timing, tests)."""
    if h.device.type != 'cuda':
        raise RuntimeError(f'lewm::bn_gelu runs on CUDA only, got {h.device}')
    extension = load_extension()
    return extension.bn_gelu(h.contiguous(), column(mean), column(var), column(bn_weight), column(bn_bias), eps)


@bn_gelu.register_fake
def _bn_gelu_fake(h, mean, var, bn_weight, bn_bias, eps):
    return h.new_empty(h.shape)


@torch.library.custom_op('lewm::action_embed', mutates_args=())
def action_embed(x: torch.Tensor, conv_weight: torch.Tensor, conv_bias: torch.Tensor, weight: torch.Tensor,
                 bias: torch.Tensor) -> torch.Tensor:
    """silu(Linear(Conv1d_k1(x))) for x [U, I]: conv_weight [C, I, 1], conv_bias [C], weight [H, C], bias [H]."""
    if x.device.type != 'cuda':
        raise RuntimeError(f'lewm::action_embed runs on CUDA only, got {x.device}')
    extension = load_extension()
    channels = conv_weight.shape[0]
    inputs = conv_weight.shape[1]
    conv_2d = conv_weight.detach().reshape(channels, inputs).float().contiguous()
    return extension.action_embed(x.float().contiguous(), conv_2d, column(conv_bias),
                                  weight.detach().float().contiguous(), column(bias))


@action_embed.register_fake
def _action_embed_fake(x, conv_weight, conv_bias, weight, bias):
    return x.new_empty((x.shape[0], weight.shape[0]))


def run_bn_gelu(x, params, variant):
    """ep_linear_bn_gelu with the tensors of a bn_gelu site (bn_gelu_params)."""
    return ep_linear_bn_gelu(x, params['weight'], params['bias'], params['mean'], params['var'], params['bn_weight'],
                             params['bn_bias'], params['eps'], variant)


def run_silu(x, params, variant):
    return ep_linear_silu(x, params['weight'], params['bias'], variant)


def run_embed(x, params):
    return action_embed(x, params['conv_weight'], params['conv_bias'], params['weight'], params['bias'])


def run_site(site, params, x, variant):
    """The fused kernel of a site on x."""
    site = EpSite(*site)
    if site.kind == KIND_BN_GELU:
        return run_bn_gelu(x, params, variant)
    if site.kind == KIND_SILU:
        return run_silu(x, params, variant)
    return run_embed(x, params)


# --------------------------------------------------------------------------------------------------
# References and the existing paths
# --------------------------------------------------------------------------------------------------

def reference_bn_gelu(h, params):
    """torch's eval BatchNorm1d + exact GELU on h [M, N]."""
    out = F.batch_norm(h, params['mean'], params['var'], params['bn_weight'], params['bn_bias'], training=False,
                       momentum=0.0, eps=params['eps'])
    return F.gelu(out)


def module_embed(x, params):
    """The Embedder's first half with the module's ops on rows x [U, I]: Conv1d (k = 1) + bias, Linear, SiLU."""
    t = F.conv1d(x.float().unsqueeze(-1), params['conv_weight'], params['conv_bias'])   # [U, C, 1]
    t = t[:, :, 0]
    h = F.linear(t, params['weight'], params['bias'])
    return F.silu(h)


def reference(site, params, x):
    """The fused kernel's result with torch ops."""
    site = EpSite(*site)
    if site.kind == KIND_BN_GELU:
        h = F.linear(x, params['weight'], params['bias'])
        return reference_bn_gelu(h, params)
    if site.kind == KIND_SILU:
        return F.silu(F.linear(x, params['weight'], params['bias']))
    return module_embed(x, params)


def existing_gemm_call(site, params, baseline, device, max_rows):
    """(label, call(x)) of a bn_gelu site's GEMM as fast_rollout.row_linear dispatches it.

    Uses the shape's narrow SIMT choice when it has one and M <= max_rows, else lt_gemm's linear.
    """
    site = EpSite(*site)
    weight = params['weight']
    bias = params['bias']
    shape = LT.GemmShape(site.m, site.n, site.k, True, False)
    choice = None
    if site.m <= max_rows:
        choice = NG.choice_for(device, shape, baseline, max_rows)
    if choice is None or choice.splits > 0:
        return 'lt', (lambda x: LT.linear(x, weight, bias, row_strided=True))
    name = NG.variant_name(choice.variant)
    epilogue = NG.epilogue_of(True, False)
    return f'narrow {name}', (lambda x: NG.run_linear(x, weight, bias, choice.variant, epilogue))


def existing_path(site, params, x, baseline, device, max_rows):
    """(label, call) of what a site runs without the fused kernel."""
    site = EpSite(*site)
    if site.kind == KIND_BN_GELU:
        label, gemm = existing_gemm_call(site, params, baseline, device, max_rows)

        def call():
            h = gemm(x)
            return bn_gelu(h, params['mean'], params['var'], params['bn_weight'], params['bn_bias'], params['eps'])
        return label + ' + bn_gelu', call
    if site.kind == KIND_SILU:
        return 'F.linear + silu', (lambda: F.silu(F.linear(x, params['weight'], params['bias'])))
    return 'conv1d + F.linear + silu', (lambda: module_embed(x, params))


def site_ok(site):
    """True for a site the fused kernels can run."""
    site = EpSite(*site)
    if site.kind not in KINDS:
        return False
    if site.m < 1:
        return False
    if site.kind == KIND_EMBED:
        return site.k <= ACTION_MAX_DIM
    if site.k < 16 or site.k % 16 != 0:
        return False
    if site.kind == KIND_BN_GELU:
        return site.m <= BG_MAX_ROWS
    return site.m <= SILU_MAX_ROWS


def candidate_list(site):
    """Candidates of a site: every ep variant whose BK divides K, or the single embed kernel."""
    site = EpSite(*site)
    if site.kind == KIND_EMBED:
        return [EMBED_VARIANT]
    candidates = []
    for index, variant in enumerate(EP_VARIANTS):
        if site.k % variant.bk == 0:
            candidates.append(index)
    return candidates


def variant_label(site, variant):
    if EpSite(*site).kind == KIND_EMBED:
        return 'action_embed'
    return EP_VARIANT_NAMES[variant]


def site_label(site):
    site = EpSite(*site)
    return f'{site.kind} M{site.m} N{site.n} K{site.k}'


def random_input(site, device, seed):
    site = EpSite(*site)
    gen = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(site.m, site.k, device=device, generator=gen)


def candidate_error(site, params, x, variant):
    """(max |fused - reference|, tolerance) on x (inf when the kernel fails or gives NaN)."""
    want = reference(site, params, x)
    tolerance = LT.TOLERANCE * max(1.0, float(want.abs().max()))
    try:
        got = run_site(site, params, x, variant)
        torch.cuda.synchronize()
    except RuntimeError:
        return float('inf'), tolerance
    diff = float((got - want).abs().max())
    if diff != diff:
        return float('inf'), tolerance
    return diff, tolerance


# --------------------------------------------------------------------------------------------------
# Tuner
# --------------------------------------------------------------------------------------------------

def ep_autotune(site, params, device=None, baseline='rows', max_rows=NG.MAX_ROWS, repeats=NG.REPEATS,
                warmups=NG.WARMUPS, final_repeats=NG.FINAL_REPEATS, final_warmups=NG.FINAL_WARMUPS,
                finalists=NG.FINALISTS, min_gain=LT.MIN_GAIN, seed=0):
    """Time the fused kernels against a site's existing path (CUDA-graph timed) and record the decision.

    1. Time existing_path with final_repeats replays.
    2. Check every candidate against `reference` on two random inputs; time the correct ones.
    3. Re-time the `finalists` fastest; narrow_gemm.choose picks one only if it beats min_gain.
    A bn_gelu site's existing GEMM decision must exist first (narrow_gemm.tune_narrow).
    Returns a JSON-ready entry.
    """
    LT.check_strict_fp32()
    site = EpSite(*site)
    if not site_ok(site):
        raise ValueError(f'epilogue_gemm: {site} is not a fusable site')
    start = time.perf_counter()
    index = LT.device_index(device)
    device = torch.device(f'cuda:{index}')
    search = LT.active_search()
    load_extension()
    x = random_input(site, device, seed)
    second = random_input(site, device, seed + 1)

    current_label, current_call = existing_path(site, params, x, baseline, device, max_rows)
    current_us = LT.time_in_graph(current_call, final_repeats, final_warmups)

    rows = []
    for variant in candidate_list(site):
        row = dict(variant=variant_label(site, variant), index=variant)
        first_error, first_tolerance = candidate_error(site, params, x, variant)
        second_error, second_tolerance = candidate_error(site, params, second, variant)
        row['max_diff'] = max(first_error, second_error)
        row['ok'] = first_error <= first_tolerance and second_error <= second_tolerance
        if row['ok']:
            try:
                row['first_us'] = LT.time_in_graph(lambda: run_site(site, params, x, variant), repeats, warmups)
            except RuntimeError as error:
                row['ok'] = False
                row['error'] = str(error).splitlines()[0]
        if row['max_diff'] == float('inf'):
            row['max_diff'] = None  # JSON has no infinity
        rows.append(row)

    for row in NG.finalist_rows(rows, finalists):
        variant = row['index']
        row['final_us'] = LT.time_in_graph(lambda: run_site(site, params, x, variant), final_repeats, final_warmups)
    torch.cuda.empty_cache()  # the timing graphs' private memory pools
    best, chosen = NG.choose(current_us, rows, min_gain)

    best_variant = None
    best_index = None
    best_us = None
    speedup = None
    if best is not None:
        best_variant = best['variant']
        best_index = best['index']
        best_us = best['final_us']
        speedup = current_us / best_us
    ok_count = 0
    for row in rows:
        if row['ok']:
            ok_count += 1
    entry = dict(kind=site.kind, m=site.m, n=site.n, k=site.k, baseline=baseline, max_rows=max_rows, search=search,
                 narrow_async=NG.active_async(), current_label=current_label, current_us=current_us,
                 candidate_count=len(rows), ok_count=ok_count, best_variant=best_variant, best_index=best_index,
                 best_us=best_us, chosen=chosen, speedup=speedup, min_gain=min_gain, repeats=repeats,
                 final_repeats=final_repeats, finalists=finalists, candidates=rows)
    entry['seconds'] = time.perf_counter() - start
    key = choice_key(device, site, baseline, max_rows, search)
    _CHOICES[key] = dict(variant=best_index, chosen=chosen, entry=entry)

    decision = 'FUSED' if chosen else 'keep'
    best_text = 'none'
    if best is not None:
        best_text = f'{best_us:.2f} us ({best_variant})'
    print(f'[epilogue_gemm] {site_label(site)} ({baseline}, {search}, {entry["seconds"]:.1f} s): current '
          f'{current_us:.2f} us [{current_label}], best fused {best_text}, {ok_count}/{len(rows)} correct '
          f'-> {decision}', flush=True)
    return entry


def site_counts(sites):
    """Group recorded (EpSite, params) items into (work, skipped).

    work = {site: (calls, params of the first call)} for fusable sites; skipped = {site: calls}.
    """
    work = {}
    skipped = {}
    for site, params in sites:
        site = EpSite(*site)
        if not site_ok(site):
            skipped[site] = skipped.get(site, 0) + 1
            continue
        if site in work:
            calls, first_params = work[site]
            work[site] = (calls + 1, first_params)
        else:
            work[site] = (1, params)
    return work, skipped


def tune_epilogue(sites, device=None, baseline='rows', max_rows=NG.MAX_ROWS, report_path=None, **options):
    """Run ep_autotune for every recorded fusable site (eager only); reuse earlier decisions with the same key.

    Writes a JSON report (default $LEWM_LT_REPORT_DIR/epilogue_tune_<stamp>_<pid>.json) and returns it.
    """
    LT.check_strict_fp32()
    NG.check_baseline(baseline)
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('epilogue_gemm.tune_epilogue must run outside CUDA graph capture')
    start = time.perf_counter()
    search = LT.active_search()
    index = LT.device_index(device)
    work, skipped = site_counts(sites)
    rows = []
    for site, (calls, params) in work.items():
        known = _CHOICES.get(choice_key(device, site, baseline, max_rows, search))
        if known is not None and known.get('entry') is not None:
            entry = known['entry']
        else:
            entry = ep_autotune(site, params, device=device, baseline=baseline, max_rows=max_rows, **options)
        row = dict(entry)
        row['calls'] = calls
        rows.append(row)
    skipped_rows = []
    for site, calls in skipped.items():
        skipped_rows.append(dict(site._asdict(), calls=calls))
    weighted = {}
    for kind in KINDS:
        kind_rows = []
        for row in rows:
            if row['kind'] == kind:
                kind_rows.append(row)
        if kind_rows:
            weighted[kind] = NG.narrow_weighted(kind_rows)
    report = dict(
        date_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(index),
        allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
        compute='FP32 FMA (CUDA cores)',
        baseline=baseline,
        search=search,
        max_rows=max_rows,
        narrow_async=NG.active_async(),
        bn_gelu_mode=active_bn_gelu(),
        action_mode=active_action(),
        tolerance=LT.TOLERANCE,
        min_gain=options.get('min_gain', LT.MIN_GAIN),
        ep_variants=list(EP_VARIANT_NAMES),
        tune_seconds=time.perf_counter() - start,
        sites=rows,
        skipped=skipped_rows,
        weighted=weighted,
        all_weighted=NG.narrow_weighted(rows),
    )
    if report_path is None:
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        report_path = os.path.join(LT.report_directory(), f'epilogue_tune_{stamp}_{os.getpid()}.json')
    report['path'] = str(report_path)
    directory = os.path.dirname(str(report_path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(report_path, 'w') as handle:
        json.dump(report, handle, indent=2)
        handle.write('\n')
    return report


def kernels_removed(report):
    """Kernels removed per round: one per call for bn_gelu and silu, three per call for embed."""
    removed = 0
    for row in report['sites']:
        if not row.get('chosen'):
            continue
        per_call = 1
        if row['kind'] == KIND_EMBED:
            per_call = 3
        removed += per_call * row['calls']
    return removed


def summarize_epilogue(report):
    """Small JSON-ready summary of a tune_epilogue report."""
    sites = {}
    for row in report['sites']:
        best_us = row.get('best_us')
        if best_us is not None:
            best_us = round(best_us, 3)
        sites[site_label(EpSite(row['kind'], row['m'], row['n'], row['k']))] = dict(
            calls=row['calls'], chosen=row['chosen'], variant=row.get('best_variant'),
            current=row.get('current_label'), current_us=round(row['current_us'], 3), best_us=best_us)
    return dict(path=report.get('path'), baseline=report.get('baseline'), search=report.get('search'),
                max_rows=report.get('max_rows'), weighted=report['weighted'], all_weighted=report['all_weighted'],
                kernels_removed=kernels_removed(report), tune_seconds=report.get('tune_seconds'),
                skipped=len(report.get('skipped', [])), sites=sites)
