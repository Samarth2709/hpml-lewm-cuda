"""PRECISION_TRACK (TF32 / BF16 / FP16) and eval96-gated search-changing planners for LeWorldModel.

Strictly separated from the strict-FP32 track (`docs/evaluation-protocol.md` and `docs/optimization-agent-prompt.md`):
  - Every precision mode can be applied symmetrically to both baseline (`baseline_bf16`, `baseline_fp16`, `baseline_tf32`)
    and optimized planners (`optimized_tree_bf16`, `optimized_tree_fp16`, `optimized_tree_tf32`).
  - LayerNorm, BatchNorm, Softmax, and CEM sampling/cost/topk/elite updates remain in FP32 for numerical stability;
    Linear/Conv/Attention GEMMs run in the target precision (Tensor Cores on NVIDIA CUDA, FP16/BF16 ALUs on Apple MPS).
  - Search-changing algorithmic variants (tighter trees, convergence early-stop CEM, BF16 pre-score + FP32 re-score)
    are explicitly labeled and must pass the 288-episode PushT `eval96` quality gate (ci_low > -7.5 pp vs FP32 baseline).
"""
import copy
from contextlib import contextmanager
import importlib.util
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


@torch.inference_mode()
def request_precision(model, pixels, goal, seed, *, precision='bf16', layout='late',
                      use_baseline_rollout=False, max_rounds=M.ROUNDS, min_rounds=M.ROUNDS,
                      std_tol=0.0, mean_tol=0.0, prescore_rescore_k=0, keep_head_fp32=False):
    """Portable (CUDA + MPS + CPU) precision-track & search-changing planning request."""
    device = next(model.parameters()).device
    dev_str = str(device)
    m_exec = get_cast_model(model, precision, keep_head_fp32=keep_head_fp32)
    plan = None if (use_baseline_rollout or layout is None or layout == 'independent') else O.tree_plan(layout, dev_str)
    with precision_context(device, precision):
        z = m_exec.encode({'pixels': pixels.to(device)})['emb'].float()
        target = m_exec.encode({'pixels': goal.to(device)})['emb'][:, -1].float()

    def cost(candidates):
        if use_baseline_rollout:
            with precision_context(device, precision):
                pred = M.baseline_rollout(m_exec, z, candidates).float()
            return (pred - target[:, None]).square().sum(-1)
        with precision_context(device, precision):
            pred = O.rollout(m_exec, z, candidates, layout=layout or 'independent',
                             raw_ops=(precision != 'fp32'), plan=plan).float()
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
    ALL `max_rounds` CEM rounds (plus batched ViT encode) into a SINGLE CUDA Graph so every
    planning request executes with zero Python loop overhead and 100% Tensor Core GEMMs.
    """

    def __init__(self, model, precision='bf16', layout='late', use_baseline_rollout=False,
                 max_rounds=M.ROUNDS, keep_head_fp32=False):
        self.model = model
        self.precision = precision
        self.layout = layout
        self.use_baseline_rollout = use_baseline_rollout
        self.max_rounds = max_rounds
        self.keep_head_fp32 = keep_head_fp32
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

    def _build(self, z, target):
        device = z.device
        t0 = time.perf_counter()
        self._m_exec = get_cast_model(self.model, self.precision, keep_head_fp32=self.keep_head_fp32)
        m_exec = self._m_exec
        plan = None if (self.use_baseline_rollout or self.layout in (None, 'independent')) else O.tree_plan(self.layout, str(device))
        batch_idx = torch.arange(1, device=device).unsqueeze(1).expand(-1, M.ELITES)

        def one_round(z_in, target_in, mean_in, std_in, noise_r):
            cands = noise_r * std_in.unsqueeze(1) + mean_in.unsqueeze(1)
            cands = torch.cat((mean_in.unsqueeze(1), cands[:, 1:]), dim=1)
            if plan is not None:
                cands = plan.materialize(cands[0])
            with precision_context(device, self.precision):
                if self.use_baseline_rollout:
                    pred = M.baseline_rollout(m_exec, z_in, cands).float()
                else:
                    pred = O.rollout(m_exec, z_in, cands, layout=self.layout, raw_ops=True, plan=plan).float()
            costs = (pred - target_in[:, None]).square().sum(-1)
            vals, idx = torch.topk(costs, k=M.ELITES, dim=1, largest=False)
            elites = cands[batch_idx, idx]
            return elites.mean(dim=1), elites.std(dim=1), vals.mean(dim=1)

        with precision_context(device, self.precision):
            self._z = z.clone()
            self._target = target.clone()
            self._noise = torch.randn(self.max_rounds, 1, M.CANDIDATES, M.HORIZON, M.ACTION_DIM, device=device)
            m0 = torch.zeros(1, M.HORIZON, M.ACTION_DIM, device=device)
            s0 = torch.ones_like(m0)
            has_triton = importlib.util.find_spec('triton') is not None
            if has_triton:
                try:
                    compiled = torch.compile(one_round, mode='max-autotune-no-cudagraphs', dynamic=False)
                    for _ in range(3):
                        compiled(self._z, self._target, m0, s0, self._noise[0])
                    self._compiled_round = compiled
                    self.used_compile = True
                except Exception:
                    has_triton = False
            if not has_triton:
                self._compiled_round = one_round
                self.used_compile = False
                for _ in range(3):
                    one_round(self._z, self._target, m0, s0, self._noise[0])
            torch.cuda.synchronize(device)

            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                mean = torch.zeros(1, M.HORIZON, M.ACTION_DIM, device=device)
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
        device = next(self.model.parameters()).device
        m_exec = self._m_exec or get_cast_model(self.model, self.precision, keep_head_fp32=self.keep_head_fp32)
        with precision_context(device, self.precision):
            both = torch.cat((pixels, goal), dim=0).to(device, non_blocking=True)
            embs = m_exec.encode({'pixels': both})['emb'].float()
            z, target = embs[0:1], embs[1:2, -1]
        if self._graph is None:
            self._build(z, target)
        self._z.copy_(z)
        self._target.copy_(target)
        gen = torch.Generator(device=device).manual_seed(seed)
        for r in range(self.max_rounds):
            torch.randn(self._noise[r].shape, generator=gen, device=device, out=self._noise[r])
        with precision_context(device, self.precision):
            self._graph.replay()
        return {
            'actions': self._out_mean.cpu().clone(),
            'std': self._out_std.cpu().clone(),
            'cost': self._out_cost.cpu().clone(),
            'rounds_run': self.max_rounds,
        }


# Registry of precision-track and search-changing configurations
PRECISION_CONFIGS = {
    # Symmetric precision baselines (same unmodified baseline_rollout, precision changed fairly)
    'baseline_tf32': dict(precision='tf32', layout=None, use_baseline_rollout=True),
    'baseline_bf16': dict(precision='bf16', layout=None, use_baseline_rollout=True),
    'baseline_fp16': dict(precision='fp16', layout=None, use_baseline_rollout=True),
    # Strict-FP32 whole-search CUDA Graph reference for PRECISION_TRACK comparisons
    'optimized_tree_fp32_graph': dict(precision='fp32', layout='late'),
    # Precision-track optimized_tree (same 'late' 30->30->60->60->300 tree, 30 rounds)
    'optimized_tree_tf32': dict(precision='tf32', layout='late'),
    'optimized_tree_bf16': dict(precision='bf16', layout='late'),
    'optimized_tree_fp16': dict(precision='fp16', layout='late'),
    'optimized_tree_bf16_safe': dict(precision='bf16', layout='late', keep_head_fp32=True),
    'optimized_tree_fp16_safe': dict(precision='fp16', layout='late', keep_head_fp32=True),
    'fast_search_bf16_safe': dict(precision='bf16', layout='late', max_rounds=20, min_rounds=20, keep_head_fp32=True),
    # Mixed-precision pre-score + FP32 re-score (top-60)
    'bf16_prescore_fp32_rescore': dict(precision='bf16', layout='late', prescore_rescore_k=60),
    # Tighter shared-prefix trees (search-changing, gated on eval96)
    'optimized_tree_l15x30_fp32': dict(precision='fp32', layout='l15x30'),
    'optimized_tree_l10x20_fp32': dict(precision='fp32', layout='l10x20'),
    'optimized_tree_l10x20_bf16': dict(precision='bf16', layout='l10x20'),
    'optimized_tree_l10x20_fp16': dict(precision='fp16', layout='l10x20'),
    # Convergence early-stop / annealed CEM (search-changing, gated on eval96)
    'fast_search_fp32': dict(precision='fp32', layout='late', max_rounds=20, min_rounds=12, std_tol=0.12, mean_tol=0.03),
    'fast_search_bf16': dict(precision='bf16', layout='late', max_rounds=20, min_rounds=12, std_tol=0.12, mean_tol=0.03),
    'fast_search_fp16': dict(precision='fp16', layout='late', max_rounds=20, min_rounds=12, std_tol=0.12, mean_tol=0.03),
    'fast_tree_fp16': dict(precision='fp16', layout='l15x30', max_rounds=20, min_rounds=12, std_tol=0.12, mean_tol=0.03),
    'ultra_fast_bf16': dict(precision='bf16', layout='late', max_rounds=15, min_rounds=10, std_tol=0.15, mean_tol=0.04),
    'ultra_fast_fp16': dict(precision='fp16', layout='late', max_rounds=15, min_rounds=10, std_tol=0.15, mean_tol=0.04),
}
