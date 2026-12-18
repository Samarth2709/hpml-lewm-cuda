"""Reduced-precision (TF32 / BF16 / FP16) planners and planners that change the search, kept apart from strict FP32.

Each precision can be applied to both the baseline (`baseline_bf16`, ...) and the optimized tree planner
(`optimized_tree_bf16`, ...). Linear, conv and attention GEMMs run in the target precision. LayerNorm, BatchNorm,
softmax and the CEM sampling, cost and elite updates stay in FP32. Variants that change the search (tighter trees,
early-stop CEM, BF16 pre-score with FP32 re-score) can give different plans, so they must pass the eval96 quality gate.
"""
import copy
from contextlib import contextmanager
from functools import partial
import importlib.util
import os
import time
import torch
import model as M
import optimized as O

_CAST_MODEL_CACHE = {}


class _FP32Module(torch.nn.Module):
    """Force a submodule to run in strict FP32 even inside torch.amp.autocast."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.inner, name)

    def forward(self, x):
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            return self.inner(x.float())


def get_cast_model(model, precision, keep_head_fp32=False):
    """Return a cached model copy with Linear/Conv weights pre-cast to BF16/FP16 (norms stay FP32).

    When `keep_head_fp32=True`, also keeps `action_encoder` and `pred_proj` in FP32 (<4% of FLOPs)
    so action conditioning and final latent projection retain full FP32 dynamic range.
    """
    if precision in ('fp32', 'tf32'):
        return model
    key = (id(model), precision, bool(keep_head_fp32))
    if key in _CAST_MODEL_CACHE:
        return _CAST_MODEL_CACHE[key]
    amp_dtype = torch.bfloat16 if precision == 'bf16' else torch.float16
    m_cast = copy.deepcopy(model)
    skip = set()
    if keep_head_fp32:
        for attr in ('action_encoder', 'pred_proj'):
            sub = getattr(m_cast, attr, None)
            if sub is not None:
                skip.update(sub.modules())
    for mod in m_cast.modules():
        if mod in skip:
            continue
        if isinstance(mod, (torch.nn.Linear, torch.nn.Conv1d, torch.nn.Conv2d)):
            mod.to(dtype=amp_dtype)
    if keep_head_fp32:
        for attr in ('action_encoder', 'pred_proj'):
            sub = getattr(m_cast, attr, None)
            if sub is not None and not isinstance(sub, _FP32Module):
                setattr(m_cast, attr, _FP32Module(sub))
    _CAST_MODEL_CACHE[key] = m_cast.eval()
    return _CAST_MODEL_CACHE[key]


@contextmanager
def precision_context(device, precision):
    """Scoped precision context that never leaks TF32 or autocast settings to strict-FP32 configs."""
    dev_type = torch.device(device).type
    if precision == 'fp32':
        if dev_type == 'cuda':
            prev_mm = torch.backends.cuda.matmul.allow_tf32
            prev_cd = torch.backends.cudnn.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            try:
                yield
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_mm
                torch.backends.cudnn.allow_tf32 = prev_cd
        else:
            yield
        return
    if precision == 'tf32':
        if dev_type == 'cuda':
            prev_mm = torch.backends.cuda.matmul.allow_tf32
            prev_cd = torch.backends.cudnn.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            try:
                yield
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_mm
                torch.backends.cudnn.allow_tf32 = prev_cd
        else:
            yield
        return
    if precision in ('bf16', 'fp16'):
        amp_dtype = torch.bfloat16 if precision == 'bf16' else torch.float16
        with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype):
            yield
        return
    raise ValueError(f'Unknown precision mode: {precision!r}')


@contextmanager
def benchmark_reference_precision(device):
    """Establish the standalone benchmark's reference before loading or warming a model."""
    backend = torch.device(device).type
    with precision_context(device, 'fp32'), torch.autocast(backend, enabled=False):
        settings = {'device_type': backend, 'autocast_enabled': torch.is_autocast_enabled(backend)}
        if backend == 'mps':
            settings['PYTORCH_MPS_FAST_MATH'] = os.environ.get('PYTORCH_MPS_FAST_MATH')
        if backend != 'cuda':
            yield settings
            return

        force_tf32 = os.environ.get('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE')
        if force_tf32 == '1':
            raise ValueError('Unset TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 for the strict FP32 reference')
        previous_benchmark = torch.backends.cudnn.benchmark
        try:
            torch.backends.cudnn.benchmark = False
            settings.update(cuda_matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
                            cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32),
                            cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
                            TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=force_tf32,
                            NVIDIA_TF32_OVERRIDE=os.environ.get('NVIDIA_TF32_OVERRIDE'))
            yield settings
        finally:
            torch.backends.cudnn.benchmark = previous_benchmark


def solve_adaptive(cost, seed, device, plan=None, max_rounds=M.ROUNDS, min_rounds=M.ROUNDS,
                   std_tol=0.0, mean_tol=0.0, init_mean=None):
    """CEM solver with optional convergence early-stopping and receding-horizon warm-start.

    When `min_rounds == max_rounds == M.ROUNDS` and `init_mean is None`, this is identical to `model.solve`.
    When `min_rounds < max_rounds`, stops early after `r >= min_rounds` if elite std and mean step
    both fall below `(std_tol, mean_tol)`.
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    mean = torch.zeros(1, M.HORIZON, M.ACTION_DIM, device=device) if init_mean is None else init_mean.to(device).clone()
    std = torch.ones_like(mean)
    batch = torch.arange(1, device=device).unsqueeze(1).expand(-1, M.ELITES)
    rounds_run = 0
    vals = None
    for r in range(max_rounds):
        rounds_run = r + 1
        candidates = torch.randn(1, M.CANDIDATES, M.HORIZON, M.ACTION_DIM, generator=gen, device=device)
        candidates = candidates * std.unsqueeze(1) + mean.unsqueeze(1)
        candidates[:, 0] = mean
        if plan is not None:
            candidates = plan.materialize(candidates[0])
        vals, idx = torch.topk(cost(candidates), k=M.ELITES, dim=1, largest=False)
        elites = candidates[batch, idx]
        new_mean, new_std = elites.mean(dim=1), elites.std(dim=1)
        if rounds_run >= min_rounds and rounds_run < max_rounds:
            delta = float((new_mean - mean).abs().max())
            smax = float(new_std.max())
            if (std_tol > 0.0 and smax <= std_tol) or (mean_tol > 0.0 and delta <= mean_tol):
                mean, std = new_mean, new_std
                break
        mean, std = new_mean, new_std
    return {
        'actions': mean.cpu().clone(),
        'std': std.cpu().clone(),
        'cost': vals.mean(dim=1).cpu().clone(),
        'rounds_run': rounds_run,
    }


def prepare_hoist_merge_rollout(model, layout, plan):
    """Prepare the per-layer conditioning weights and tree indices before compilation."""
    import fast_rollout as FR
    if plan is None:
        raise ValueError('Hoisted conditioning and merged windows require a tree layout')
    return partial(FR.rollout_fast, model, layout=layout, plan=plan,
                   tables=FR.get_conditioning_tables(model, plan),
                   hoist_conditioning=True, merge_shared_window=True)


@torch.inference_mode()
def request_precision(model, pixels, goal, seed, *, precision='bf16', layout='late',
                      use_baseline_rollout=False, max_rounds=M.ROUNDS, min_rounds=M.ROUNDS,
                      std_tol=0.0, mean_tol=0.0, prescore_rescore_k=0, keep_head_fp32=False,
                      hoist_merge=False, encoder=None):
    """Portable (CUDA + MPS + CPU) precision-track & search-changing planning request."""
    device = next(model.parameters()).device
    dev_str = str(device)
    m_exec = get_cast_model(model, precision, keep_head_fp32=keep_head_fp32)
    plan = None if (use_baseline_rollout or layout is None or layout == 'independent') else O.tree_plan(layout, dev_str)
    fast = prepare_hoist_merge_rollout(m_exec, layout, plan) if hoist_merge else None
    if encoder is None:
        with precision_context(device, precision):
            z = m_exec.encode({'pixels': pixels.to(device)})['emb'].float()
            target = m_exec.encode({'pixels': goal.to(device)})['emb'][:, -1].float()
    else:
        z, target = encoder(pixels, goal)

    def cost(candidates):
        if use_baseline_rollout:
            with precision_context(device, precision):
                pred = M.baseline_rollout(m_exec, z, candidates).float()
            return (pred - target[:, None]).square().sum(-1)
        with precision_context(device, precision):
            if fast is None:
                pred = O.rollout(m_exec, z, candidates, layout=layout or 'independent',
                                 raw_ops=(precision != 'fp32'), plan=plan).float()
            else:
                pred = fast(z, candidates).float()
        costs = (pred - target[:, None]).square().sum(-1)
        if prescore_rescore_k > 0 and precision != 'fp32':
            _, top_idx = torch.topk(costs, k=prescore_rescore_k, dim=1, largest=False)
            top_cands = candidates[0, top_idx[0]][None]
            pred_fp32 = M.baseline_rollout(model, z, top_cands).float()
            rescore = (pred_fp32 - target[:, None]).square().sum(-1)
            out_costs = torch.full_like(costs, float('inf'))
            out_costs.scatter_(1, top_idx, rescore)
            return out_costs
        return costs

    return solve_adaptive(cost, seed, device, plan=plan, max_rounds=max_rounds,
                          min_rounds=min_rounds, std_tol=std_tol, mean_tol=mean_tol)


class CompiledPrecisionCUDARunner:
    """Whole-search CUDA-graphed Tensor Core runner for PRECISION_TRACK (bf16 / fp16 / tf32).

    Compiles one CEM round with `torch.compile(mode='max-autotune-no-cudagraphs')` and captures
    all CEM rounds into a single CUDA Graph. The parent encodes the images eagerly.
    The optional BF16 encoder graph calls request_latents on this same search runner.
    """

    def __init__(self, model, precision='bf16', layout='late', use_baseline_rollout=False,
                 max_rounds=M.ROUNDS, keep_head_fp32=False, hoist_merge=False, batch_size=1, require_compile=False):
        if batch_size < 1:
            raise ValueError('batch_size must be positive')
        self.batch_size = batch_size
        self.require_compile = require_compile
        self.model = model
        self.precision = precision
        self.layout = layout
        self.use_baseline_rollout = use_baseline_rollout
        self.max_rounds = max_rounds
        self.keep_head_fp32 = keep_head_fp32
        self.hoist_merge = hoist_merge
        self._m_exec = None
        self._compiled_round = None
        self._graph = None
        self._z = None
        self._target = None
        self._noise = None
        self._out_mean = None
        self._out_std = None
        self._out_cost = None
        self.build_ms = None
        self.used_compile = False

    def _make_round(self, device, *, prepare_rollout=prepare_hoist_merge_rollout):
        """One independent CEM mean, variance, elite selection and cost per root."""
        self._m_exec = get_cast_model(self.model, self.precision, keep_head_fp32=self.keep_head_fp32)
        m_exec = self._m_exec
        roots = self.batch_size
        plan = None if (self.use_baseline_rollout or self.layout in (None, 'independent')) else O.tree_plan(
            self.layout, str(device), batch_size=roots)
        fast = prepare_rollout(m_exec, self.layout, plan) if self.hoist_merge else None
        batch_idx = torch.arange(roots, device=device).unsqueeze(1).expand(-1, M.ELITES)

        def one_round(z_in, target_in, mean_in, std_in, noise_r):
            cands = noise_r * std_in.unsqueeze(1) + mean_in.unsqueeze(1)
            cands = torch.cat((mean_in.unsqueeze(1), cands[:, 1:]), dim=1)
            if plan is not None:
                cands = plan.materialize(cands[0] if roots == 1 else cands)
            with precision_context(device, self.precision):
                if self.use_baseline_rollout:
                    pred = M.baseline_rollout(m_exec, z_in, cands).float()
                elif fast is not None:
                    pred = fast(z_in, cands).float()
                else:
                    pred = O.rollout(m_exec, z_in, cands, layout=self.layout, raw_ops=True, plan=plan).float()
            costs = (pred - target_in[:, None]).square().sum(-1)
            vals, idx = torch.topk(costs, k=M.ELITES, dim=1, largest=False)
            elites = cands[batch_idx, idx]
            return elites.mean(dim=1), elites.std(dim=1), vals.mean(dim=1)

        return one_round

    def _build(self, z, target, *, compiled_round=None, capture_stream=None):
        device = z.device
        t0 = time.perf_counter()
        roots = self.batch_size
        one_round = self._make_round(device) if compiled_round is None else None
        with precision_context(device, self.precision):
            self._z = z.clone()
            self._target = target.clone()
            self._noise = torch.randn(self.max_rounds, roots, M.CANDIDATES, M.HORIZON, M.ACTION_DIM, device=device)
            m0 = torch.zeros(roots, M.HORIZON, M.ACTION_DIM, device=device)
            s0 = torch.ones_like(m0)
            if compiled_round is None:
                has_triton = importlib.util.find_spec('triton') is not None and not torch._dynamo.config.disable
                if self.require_compile and torch._dynamo.config.disable:
                    raise RuntimeError('The serving comparison requires torch.compile to be enabled')
                if has_triton:
                    try:
                        compiled_round = torch.compile(one_round, mode='max-autotune-no-cudagraphs', dynamic=False)
                        for _ in range(3):
                            compiled_round(self._z, self._target, m0, s0, self._noise[0])
                    except Exception:
                        if self.require_compile:
                            raise
                        compiled_round = None
                if compiled_round is None:
                    if self.require_compile:
                        raise RuntimeError('The serving comparison requires a compiled CUDA round with Triton')
                    for _ in range(3):
                        one_round(self._z, self._target, m0, s0, self._noise[0])
                    self._compiled_round = one_round
            if compiled_round is not None:
                self._compiled_round = compiled_round
                self.used_compile = True
            if capture_stream is not None:
                # Warm up on the capture stream so its library workspaces exist before capture.
                # Graph tensors were allocated on the current stream, so wait for it first.
                capture_stream.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(capture_stream):
                    self._compiled_round(self._z, self._target, m0, s0, self._noise[0])
            torch.cuda.synchronize(device)

            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph, stream=capture_stream):
                mean = torch.zeros(roots, M.HORIZON, M.ACTION_DIM, device=device)
                std = torch.ones_like(mean)
                cost_v = None
                for r in range(self.max_rounds):
                    mean, std, cost_v = self._compiled_round(self._z, self._target, mean, std, self._noise[r])
                self._out_mean = mean
                self._out_std = std
                self._out_cost = cost_v
            torch.cuda.synchronize(device)
        self.build_ms = (time.perf_counter() - t0) * 1e3

    @torch.inference_mode()
    def request(self, pixels, goal, seed):
        return self.request_latents(*self._encode(pixels, goal), seed)

    def _encode(self, pixels, goal):
        device = next(self.model.parameters()).device
        if self.batch_size > 1:
            from cuda_planner import check_image_batch
            check_image_batch('pixels', pixels, self.batch_size)
            check_image_batch('goal', goal, self.batch_size)
        m_exec = self._m_exec or get_cast_model(self.model, self.precision, keep_head_fp32=self.keep_head_fp32)
        with precision_context(device, self.precision):
            both = torch.cat((pixels, goal), dim=0).to(device, non_blocking=True)
            embs = m_exec.encode({'pixels': both})['emb'].float()
            roots = self.batch_size
            z, target = embs[:roots], embs[roots:2*roots, -1]
        return z, target

    @torch.inference_mode()
    def request_latents(self, z, target, seed):
        """Plan from device-resident observations [R,1,192] and goals [R,192]."""
        device = next(self.model.parameters()).device
        if z.shape != (self.batch_size, 1, 192) or target.shape != (self.batch_size, 192):
            raise ValueError(f'Expected {self.batch_size} observations and goals of width 192')
        if any(t.device != device or t.dtype != torch.float32 for t in (z, target)):
            raise ValueError("Latents must use float32 on the model device")
        if self._graph is None:
            self._build(z, target)
        self._replay(z, target, seed)
        return self.outputs()

    def _replay(self, z, target, seed):
        self._z.copy_(z)
        self._target.copy_(target)
        from cuda_planner import fill_request_noise
        fill_request_noise(self, seed, z.device)
        with precision_context(z.device, self.precision):
            self._graph.replay()

    def outputs(self):
        return {
            'actions': self._out_mean.cpu().clone(),
            'std': self._out_std.cpu().clone(),
            'cost': self._out_cost.cpu().clone(),
            'rounds_run': self.max_rounds,
        }


class SinglePrecisionStream(CompiledPrecisionCUDARunner):
    """A separate single-request CUDA graph that reuses another runner's compiled round (T06)."""

    def __init__(self, source):
        super().__init__(source.model, precision=source.precision, layout=source.layout,
                         max_rounds=source.max_rounds, keep_head_fp32=source.keep_head_fp32,
                         hoist_merge=source.hoist_merge, require_compile=True)
        self.source = source
        self._capture_stream = None

    def ensure_built(self):
        if self._graph is not None:
            return
        source = self.source
        if source._graph is None:
            device = next(self.model.parameters()).device
            z = torch.zeros(1, 1, 192, device=device)
            source._build(z, z[:, -1])
        if not source.used_compile:
            raise RuntimeError('The serial control must compile its R1 round before stream capture')
        self._m_exec = source._m_exec
        self._build(source._z, source._target, compiled_round=source._compiled_round,
                    capture_stream=self._capture_stream)

    def launch(self, pixels, goal, seed):
        self._replay(*self._encode(pixels, goal), seed)


# Precision-track and search-changing configurations.
PRECISION_CONFIGS = {
    # Baseline rollout with only the precision changed.
    'baseline_tf32': dict(precision='tf32', layout=None, use_baseline_rollout=True),
    'baseline_bf16': dict(precision='bf16', layout=None, use_baseline_rollout=True),
    'baseline_fp16': dict(precision='fp16', layout=None, use_baseline_rollout=True),
    # Strict-FP32 whole-search CUDA graph, the reference for this track.
    'optimized_tree_fp32_graph': dict(precision='fp32', layout='late'),
    # The 'late' tree (30/30/60/60/300 nodes), 30 rounds, at lower precision.
    'optimized_tree_tf32': dict(precision='tf32', layout='late'),
    'optimized_tree_bf16': dict(precision='bf16', layout='late'),
    'optimized_tree_fp16': dict(precision='fp16', layout='late'),
    'optimized_tree_bf16_safe': dict(precision='bf16', layout='late', keep_head_fp32=True),
    'optimized_tree_bf16_safe_hoist_merge': dict(precision='bf16', layout='late', keep_head_fp32=True,
                                                 hoist_merge=True),
    'optimized_tree_fp16_safe': dict(precision='fp16', layout='late', keep_head_fp32=True),
    'fast_search_bf16_safe': dict(precision='bf16', layout='late', max_rounds=20, min_rounds=20, keep_head_fp32=True),
    # BF16 pre-score of all candidates, then FP32 re-score of the top 60.
    'bf16_prescore_fp32_rescore': dict(precision='bf16', layout='late', prescore_rescore_k=60),
    # Tighter shared-prefix trees (change the search; must pass eval96).
    'optimized_tree_l15x30_fp32': dict(precision='fp32', layout='l15x30'),
    'optimized_tree_l10x20_fp32': dict(precision='fp32', layout='l10x20'),
    'optimized_tree_l10x20_bf16': dict(precision='bf16', layout='l10x20'),
    'optimized_tree_l10x20_fp16': dict(precision='fp16', layout='l10x20'),
    # CEM that stops early once it converges (changes the search; must pass eval96).
    'fast_search_fp32': dict(precision='fp32', layout='late', max_rounds=20, min_rounds=12, std_tol=0.12, mean_tol=0.03),
    'fast_search_bf16': dict(precision='bf16', layout='late', max_rounds=20, min_rounds=12, std_tol=0.12, mean_tol=0.03),
    'fast_search_fp16': dict(precision='fp16', layout='late', max_rounds=20, min_rounds=12, std_tol=0.12, mean_tol=0.03),
    'fast_tree_fp16': dict(precision='fp16', layout='l15x30', max_rounds=20, min_rounds=12, std_tol=0.12, mean_tol=0.03),
    'ultra_fast_bf16': dict(precision='bf16', layout='late', max_rounds=15, min_rounds=10, std_tol=0.15, mean_tol=0.04),
    'ultra_fast_fp16': dict(precision='fp16', layout='late', max_rounds=15, min_rounds=10, std_tol=0.15, mean_tol=0.04),
}
