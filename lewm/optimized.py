"""Optimized FP32 predictor rollout for LeWorldModel CEM planning.

Same weights, same FP32 math, same CEM budget (300 candidates, 30 elites, 30 rounds, horizon 5):
  1. Growing-prefix K/V cache: steps 1-3 only append one token, so earlier keys/values are reused.
     Steps 4-5 shift the 3-position window (positions reset), so they are recomputed exactly.
  2. Last-output pruning: the final block only computes the newest query/MLP row the rollout consumes.
  3. Pointwise fusion: AdaLN modulation and gated residuals are torch.compile'd (matrix ops stay native),
     or unwrapped (`raw_ops=True`) so an outer CUDA torch.compile fuses across the entire rollout.
  4. Short attention: 1-3 key attention as compiled products/reductions (no SDPA dispatch), a Metal
     kernel on MPS, or a custom Triton FP32 kernel on CUDA (`use_cuda_attn=True`).
  5. Shared-prefix tree (layout 'late'): CEM candidates are rewritten so 300 leaves share
     30/30/60/60/300 unique prefixes; every unique transition is predicted once and its latent
     history and K/V are gathered to children. This changes the search proposals, not the model.
  6. Shared sliding window: at a branching window step (step 5 in 'late'), siblings share window
     slots 0-1, so those are computed once per parent and each leaf runs only its newest token.
"""
from functools import lru_cache
import importlib.util
import sys
import numpy as np
import torch
from metal_attention import attend as metal_attend
from cuda_attention import attend as cuda_attend

# Tree layouts: (independent paths, unique tree nodes per predicted step). Every layout ends with 300 leaves.
# Any layout other than 'independent' changes which plans are searched, so results can differ from the baseline.
LAYOUTS = {'independent': (0, (300, 300, 300, 300, 300)),
           'late': (0, (30, 30, 60, 60, 300)),
           'mixed': (75, (15, 15, 45, 45, 225)),
           # Branches at depths 3 and 4, so both window steps share the parent window (I11).
           'late3': (0, (30, 30, 30, 60, 300)),
           # Between 'late' and 'late3' (I15): depth 3 branches x2, depth 4 x3.
           'l50b3': (0, (50, 50, 50, 100, 300)),
           # No branch before depth 4: 60 unique prefixes at depths 0-3.
           'l60': (0, (60, 60, 60, 60, 300)),
           # Depth 3 branches x5 (shared window with 30 parents), depth 4 x2.
           'l30x75': (0, (30, 30, 30, 150, 300)),
           # The 'late3' tree for 240 leaves plus 60 independent paths (84/84/84/108/300 unique nodes).
           'mix3': (60, (24, 24, 24, 48, 240)),
           # Tighter trees, kept only if they pass the eval96 quality gate:
           'l15': (0, (15, 15, 30, 60, 300)),
           'l15x30': (0, (15, 15, 30, 30, 300)),
           'l10x20': (0, (10, 10, 20, 20, 300)),
           'l10x30': (0, (10, 10, 10, 30, 300)),
           'l20x60': (0, (20, 20, 20, 60, 300))}


def modulation(x, shift, scale):
    return x*(1 + scale) + shift


def residual(x, gate, branch):
    return x + gate*branch


def explicit_attention(q, k, v, mask):
    scores = (q.unsqueeze(-2)*k.unsqueeze(-3)).sum(-1)*(q.shape[-1]**-0.5)
    weights = scores.masked_fill(~mask, float('-inf')).softmax(-1)
    return (weights.unsqueeze(-1)*v.unsqueeze(-3)).sum(-2)


RAW_OPS = (modulation, residual, explicit_attention)


# Separate code objects for the dynamic-shape kernels: torch.compile caches (and its 8-recompile
# limit) are per code object, so sharing them with the static kernels would exhaust the limit.
def dynamic_modulation(x, shift, scale):
    return modulation(x, shift, scale)


def dynamic_residual(x, gate, branch):
    return residual(x, gate, branch)


def dynamic_attention(q, k, v, mask):
    return explicit_attention(q, k, v, mask)


@lru_cache(maxsize=2)
def kernels(dynamic):
    """(modulation, residual, attention). Static for the 300-row stages, dynamic for narrower tree stages."""
    fns = (dynamic_modulation, dynamic_residual, dynamic_attention) if dynamic else (modulation, residual, explicit_attention)
    if sys.platform == 'win32' and importlib.util.find_spec('triton') is None:
        return fns
    return tuple(torch.compile(fn, fullgraph=True, dynamic=dynamic) for fn in fns)


@lru_cache(maxsize=12)
def attention_mask(queries, keys, device, causal):
    mask = torch.ones(queries, keys, device=device, dtype=torch.bool)
    return mask.tril() if causal else mask


def heads(attn, t):
    return t.reshape(t.shape[0], t.shape[1], attn.heads, -1).transpose(1, 2)


def short_attention(q, k, v, causal, attend, use_cuda_attn=False):
    if q.device.type == 'mps' and q.dtype == torch.float32:
        return metal_attend(q, k, v, causal)
    if use_cuda_attn and q.device.type == 'cuda' and q.dtype == torch.float32:
        return cuda_attend(q, k, v, causal)
    return attend(q, k, v, attention_mask(q.shape[2], k.shape[2], q.device, causal))


def single_query_attention(q, k, v, attend, use_cuda_attn=False):
    if use_cuda_attn and q.device.type == 'cuda' and q.dtype == torch.float32:
        return cuda_attend(q, k, v, False)
    return attend(q, k, v, attention_mask(1, k.shape[2], q.device, False))


def window_attention(attn, x, attend, use_cuda_attn=False):
    """Causal self-attention over a full 1-3 position window, including both projections."""
    q, k, v = (heads(attn, t) for t in attn.to_qkv(attn.norm(x)).chunk(3, -1))
    value = short_attention(q, k, v, True, attend, use_cuda_attn=use_cuda_attn)
    return attn.to_out(value.transpose(1, 2).reshape(x.shape[0], x.shape[1], -1))


def prefix_step(model, x, c, position, cache, ops, use_cuda_attn=False):
    """Predict from one new token at prefix position 0/1/2, appending its K/V to the per-layer cache."""
    mod, res, attend = ops
    p = model.predictor
    x = p.transformer.input_proj(p.dropout(x + p.pos_embedding[:, position:position+1]))
    c = p.transformer.cond_proj(c)
    cache = [None]*len(p.transformer.layers) if position == 0 else cache
    for i, block in enumerate(p.transformer.layers):
        shift, scale, gate, shift_ff, scale_ff, gate_ff = block.adaLN_modulation(c).chunk(6, -1)
        attn = block.attn
        q, k, v = (heads(attn, t) for t in attn.to_qkv(attn.norm(mod(block.norm1(x), shift, scale))).chunk(3, -1))
        if position:
            k, v = torch.cat((cache[i][0], k), dim=2), torch.cat((cache[i][1], v), dim=2)
        value = single_query_attention(q, k, v, attend, use_cuda_attn=use_cuda_attn)
        x = res(x, gate, attn.to_out(value.transpose(1, 2).reshape(x.shape[0], 1, -1)))
        x = res(x, gate_ff, block.mlp(mod(block.norm2(x), shift_ff, scale_ff)))
        cache[i] = (k, v)
    x = p.transformer.output_proj(p.transformer.norm(x))
    # Position 2 is followed by a window shift, so its cache is never read again.
    return model.pred_proj(x.reshape(-1, x.shape[-1])).reshape(x.shape[0], 1, -1), cache if position < 2 else None


def window_step(model, x, c, ops, use_cuda_attn=False):
    """Predict from a shifted 3-position window; the last block computes only the newest row."""
    mod, res, attend = ops
    p = model.predictor
    x = p.transformer.input_proj(p.dropout(x + p.pos_embedding[:, :x.shape[1]]))
    c = p.transformer.cond_proj(c)
    for block in p.transformer.layers[:-1]:
        sh, sc, ga, shf, scf, gaf = block.adaLN_modulation(c).chunk(6, -1)
        x = res(x, ga, window_attention(block.attn, mod(block.norm1(x), sh, sc), attend, use_cuda_attn=use_cuda_attn))
        x = res(x, gaf, block.mlp(mod(block.norm2(x), shf, scf)))
    block = p.transformer.layers[-1]
    sh, sc, ga, shf, scf, gaf = block.adaLN_modulation(c).chunk(6, -1)
    attn = block.attn
    q, k, v = attn.to_qkv(attn.norm(mod(block.norm1(x), sh, sc))).chunk(3, -1)
    # The newest query sees the whole window, so this is non-causal attention with one query.
    value = single_query_attention(heads(attn, q[:, -1:]), heads(attn, k), heads(attn, v),
                                   attend, use_cuda_attn=use_cuda_attn)
    x = res(x[:, -1:], ga[:, -1:], attn.to_out(value.transpose(1, 2).reshape(x.shape[0], 1, q.shape[-1])))
    x = res(x, gaf[:, -1:], block.mlp(mod(block.norm2(x), shf[:, -1:], scf[:, -1:])))
    x = p.transformer.output_proj(p.transformer.norm(x))
    return model.pred_proj(x.reshape(-1, x.shape[-1])).reshape(x.shape[0], 1, -1)


def shared_window_step(model, x, c, parent, first_child, parent_ops, ops, use_cuda_attn=False):
    """Window step where siblings share window slots 0-1 (same parent): compute those once per parent.

    Attention is causal and action embeddings are per-timestep, so slots 0-1 never see slot 2 and are
    identical across siblings. Each child then runs only its newest token, attending to the parent's
    slot 0-1 keys/values plus its own. x: [P,3,D] parent windows, c: [N,3,D] child conditioning.
    """
    pmod, pres, pattend = parent_ops
    mod, res, attend = ops
    p = model.predictor
    pos = p.pos_embedding[:, :3]
    hp = p.transformer.input_proj(p.dropout(x[:, :2] + pos[:, :2]))
    hc = p.transformer.input_proj(p.dropout(x[:, 2:] + pos[:, 2:])).index_select(0, parent)
    cp = p.transformer.cond_proj(c.index_select(0, first_child)[:, :2])
    cc = p.transformer.cond_proj(c[:, 2:])
    layers = p.transformer.layers
    for index, block in enumerate(layers):
        attn, last = block.attn, index == len(layers) - 1
        psh, psc, pga, pshf, pscf, pgaf = block.adaLN_modulation(cp).chunk(6, -1)
        sh, sc, ga, shf, scf, gaf = block.adaLN_modulation(cc).chunk(6, -1)
        qp, kp, vp = (heads(attn, t) for t in attn.to_qkv(attn.norm(pmod(block.norm1(hp), psh, psc))).chunk(3, -1))
        q, k, v = (heads(attn, t) for t in attn.to_qkv(attn.norm(mod(block.norm1(hc), sh, sc))).chunk(3, -1))
        k = torch.cat((kp.index_select(0, parent), k), dim=2)
        v = torch.cat((vp.index_select(0, parent), v), dim=2)
        if not last:  # the final block's parent slots are only needed as keys/values
            value = short_attention(qp, kp, vp, True, pattend, use_cuda_attn=use_cuda_attn)
            hp = pres(hp, pga, attn.to_out(value.transpose(1, 2).reshape(hp.shape[0], 2, -1)))
            hp = pres(hp, pgaf, block.mlp(pmod(block.norm2(hp), pshf, pscf)))
        value = (short_attention(q, k, v, False, attend, use_cuda_attn=use_cuda_attn) if not last else
                 single_query_attention(q, k, v, attend, use_cuda_attn=use_cuda_attn))
        hc = res(hc, ga, attn.to_out(value.transpose(1, 2).reshape(hc.shape[0], 1, -1)))
        hc = res(hc, gaf, block.mlp(mod(block.norm2(hc), shf, scf)))
    hc = p.transformer.output_proj(p.transformer.norm(hc))
    return model.pred_proj(hc.reshape(-1, hc.shape[-1])).reshape(hc.shape[0], 1, -1)


class TreePlan:
    """Static shared-prefix layout: parent maps between depths and the unique node behind every leaf.

    Supports R >= 1 independent batched planning roots (`batch_size=R`), each with 300 leaves.
    """

    def __init__(self, layout, device, batch_size=1):
        self.layout = layout
        self.batch_size = batch_size
        independent, tree = LAYOUTS[layout]
        single_counts = tuple(independent + n for n in tree)
        self.single_counts = single_counts
        self.counts = tuple(batch_size * c for c in single_counts)
        parents_single = [None]
        for old, new in zip(tree, tree[1:]):
            assert new % old == 0
            parents_single.append(None if old == new else np.concatenate(
                (np.arange(independent), independent + np.repeat(np.arange(old), new//old))))
        leaf_nodes_single = [None]*4 + [np.arange(300)]
        for depth in range(4, 0, -1):
            leaf_nodes_single[depth-1] = (leaf_nodes_single[depth] if parents_single[depth] is None
                                          else parents_single[depth][leaf_nodes_single[depth]])
        reps_single = [np.unique(n, return_index=True)[1] for n in leaf_nodes_single]
        first_child_single = [None if p is None else np.unique(p, return_index=True)[1] for p in parents_single]

        def tile_idx(arr, stride):
            if arr is None:
                return None
            if batch_size == 1:
                return arr
            return np.concatenate([arr + r * stride for r in range(batch_size)])

        tensor = lambda a: torch.tensor(a, dtype=torch.int64, device=device)
        self.parents = tuple(None if p is None else tensor(tile_idx(p, single_counts[d - 1]))
                             for d, p in enumerate(parents_single))
        self.leaf_nodes = tuple(tensor(tile_idx(n, single_counts[d])) for d, n in enumerate(leaf_nodes_single))
        self.representatives = tuple(tensor(tile_idx(r, 300)) for r in reps_single)
        self.first_child = tuple(None if fc is None else tensor(tile_idx(fc, single_counts[d]))
                                 for d, fc in enumerate(first_child_single))
        # Per-depth gather map [300] -> [300] for single-root materialize() (also broadcasts across R).
        self.materialize_idx = tuple(tensor(reps_single[d][leaf_nodes_single[d]]) for d in range(5))

    def materialize(self, samples):
        """Rewrite [300,5,10] (or [R,300,5,10]) samples so leaves sharing a node at depth d share actions up to d."""
        if samples.ndim == 3:
            return torch.stack([samples[:, d].index_select(0, self.materialize_idx[d])
                                for d in range(5)], dim=1).unsqueeze(0)
        return torch.stack([samples[:, :, d].index_select(1, self.materialize_idx[d])
                            for d in range(5)], dim=2)


@lru_cache(maxsize=16)
def tree_plan(layout, device, batch_size=1):
    return TreePlan(layout, device, batch_size=batch_size)


def rollout(model, z, actions, layout='independent', raw_ops=False, use_cuda_attn=False, plan=None, use_shared_window=True):
    """Optimized rollout for R >= 1 roots. `actions` must follow `layout`'s ancestry."""
    if torch.is_grad_enabled() or z.ndim != 3 or z.shape[1:] != (1, 192) or actions.ndim != 4 or actions.shape[1:] != (300, 5, 10) or z.shape[0] != actions.shape[0]:
        raise ValueError(f'Expected inference mode and [R,1,192] / [R,300,5,10], got {tuple(z.shape)} / {tuple(actions.shape)}')
    r = z.shape[0]
    if plan is None:
        plan = tree_plan(layout, str(z.device), batch_size=r)
    acts = actions.reshape(r * 300, 5, 10)
    x = z[:, None].expand(r, plan.single_counts[0], 1, 192).reshape(plan.counts[0], 1, 192).contiguous()
    cache = None
    for depth, count in enumerate(plan.counts):
        ops = RAW_OPS if raw_ops else kernels(plan.single_counts[depth] != 300)
        parent_ops = RAW_OPS if raw_ops else kernels(True)
        parent = plan.parents[depth]
        shared_window = use_shared_window and depth >= 3 and parent is not None
        if parent is not None and not shared_window:  # branch: children inherit latent history and K/V
            x = x.index_select(0, parent)
            if cache is not None:
                cache = [(k.index_select(0, parent), v.index_select(0, parent)) for k, v in cache]
        prefix = acts[:, :depth+1]
        if plan.single_counts[depth] != 300:
            prefix = prefix.index_select(0, plan.representatives[depth])
        c = model.action_encoder(prefix)[:, -3:]
        if depth < 3:
            pred, cache = prefix_step(model, x[:, -1:], c[:, -1:], depth, cache, ops, use_cuda_attn=use_cuda_attn)
        elif shared_window:
            pred = shared_window_step(model, x[:, -3:], c, parent, plan.first_child[depth],
                                      parent_ops, ops, use_cuda_attn=use_cuda_attn)
            x = x.index_select(0, parent)
        else:  # positions shift from here on, so prefix K/V would be invalid
            pred = window_step(model, x[:, -3:], c, ops, use_cuda_attn=use_cuda_attn)
        if depth < 4:
            x = torch.cat((x, pred), dim=1)
    return pred.reshape(r, 300, 192)


# Staged rollout: the same loop as `rollout()`, split so one depth can run (or be profiled) on its own.
def rollout_start(z, plan):
    """Initial staged-rollout latent history: the start latent copied to every depth-0 row."""
    r = z.shape[0]
    x = z[:, None].expand(r, plan.single_counts[0], 1, 192)
    return x.reshape(plan.counts[0], 1, 192).contiguous()


def rollout_depth(model, x, cache, acts, depth, plan, raw_ops=False, use_cuda_attn=False, use_shared_window=True):
    """Exactly one loop iteration of `rollout()` on an explicit state.

    x: latent history rows, cache: per-layer prefix K/V (or None), acts: [R*300, 5, 10] actions.
    Returns the new (x, cache, pred).
    """
    ops = RAW_OPS if raw_ops else kernels(plan.single_counts[depth] != 300)
    parent_ops = RAW_OPS if raw_ops else kernels(True)
    parent = plan.parents[depth]
    shared_window = use_shared_window and depth >= 3 and parent is not None
    if parent is not None and not shared_window:  # branch: children inherit latent history and K/V
        x = x.index_select(0, parent)
        if cache is not None:
            cache = [(k.index_select(0, parent), v.index_select(0, parent)) for k, v in cache]
    prefix = acts[:, :depth+1]
    if plan.single_counts[depth] != 300:
        prefix = prefix.index_select(0, plan.representatives[depth])
    c = model.action_encoder(prefix)[:, -3:]
    if depth < 3:
        pred, cache = prefix_step(model, x[:, -1:], c[:, -1:], depth, cache, ops, use_cuda_attn=use_cuda_attn)
    elif shared_window:
        pred = shared_window_step(model, x[:, -3:], c, parent, plan.first_child[depth],
                                  parent_ops, ops, use_cuda_attn=use_cuda_attn)
        x = x.index_select(0, parent)
    else:  # positions shift from here on, so prefix K/V would be invalid
        pred = window_step(model, x[:, -3:], c, ops, use_cuda_attn=use_cuda_attn)
    if depth < 4:
        x = torch.cat((x, pred), dim=1)
    return x, cache, pred


def rollout_staged(model, z, actions, layout='independent', raw_ops=False, use_cuda_attn=False, plan=None, use_shared_window=True):
    """Same inputs, checks and result as `rollout()`, built from `rollout_start()` + `rollout_depth()`."""
    bad_z = z.ndim != 3 or z.shape[1:] != (1, 192)
    bad_actions = actions.ndim != 4 or actions.shape[1:] != (300, 5, 10)
    if torch.is_grad_enabled() or bad_z or bad_actions or z.shape[0] != actions.shape[0]:
        raise ValueError(f'Expected inference mode and [R,1,192] / [R,300,5,10], got {tuple(z.shape)} / {tuple(actions.shape)}')
    r = z.shape[0]
    if plan is None:
        plan = tree_plan(layout, str(z.device), batch_size=r)
    acts = actions.reshape(r * 300, 5, 10)
    x = rollout_start(z, plan)
    cache = None
    pred = None
    for depth in range(len(plan.counts)):
        x, cache, pred = rollout_depth(model, x, cache, acts, depth, plan, raw_ops=raw_ops,
                                       use_cuda_attn=use_cuda_attn, use_shared_window=use_shared_window)
    return pred.reshape(r, 300, 192)
