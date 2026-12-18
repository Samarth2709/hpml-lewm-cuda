"""Fast predictor rollout for the CEM planner's shared-prefix search tree.

rollout_fast computes the same math as optimized.rollout(..., raw_ops=True), but builds the action
conditioning once per unique tree node and runs each depth through the GEMM, attention and fusion
paths selected by its keyword options. Each option is validated by a check_* function below, and
docs/optimization-history.md lists the step (I01, T02, ...) that introduced it.
"""
import weakref

import torch
import torch.nn.functional as F

import cond_side as CS
import cuda_attention2 as CA2
import epilogue_gemm as EG
import fused_mlp as FM
import l2_discard as L2D
import lt_gemm as LT
import narrow_gemm as NG
import optimized as O
import persistent_prefix as PP

CHUNKS = 6  # shift, scale, gate, shift_ff, scale_ff, gate_ff
ATTN_IMPLS = ('native', 'triton_split')
# GEMM modes passed to the step functions. LT_ROWS: lt_gemm row-strided GEMMs (lt_nocopy, I17).
LT_ROWS = 'cublaslt_rows'
# LT_SKF / LT_SKFN: LT_ROWS, but the N=192 GEMMs with K=1024/2048 run as K-slice partial products whose sum is
# fused into the consumer kernel (I23). LT_SKFN only does this for GEMMs with <= SKF_NARROW_ROWS rows.
LT_SKF = 'cublaslt_rows_skf'
LT_SKFN = 'cublaslt_rows_skfn'
# LT_SKL: tuned cuBLASLt strided-batched partials where the tuner chose them (I26). On CPU it is the LT_SKF path.
LT_SKL = 'cublaslt_rows_skl'
# SN modes: also use the narrow SIMT GEMM kernels where the tuner chose them (I27).
LT_SN = 'cublaslt_rows_sn'
LT_SKL_SN = 'cublaslt_rows_skl_sn'
# NR modes: the narrow dispatch also takes GEMMs with 64 < M <= 192 (I30).
LT_SN_NR = 'cublaslt_rows_sn_nr'
LT_SKL_SN_NR = 'cublaslt_rows_skl_sn_nr'
# NR4 modes: the narrow dispatch takes every GEMM with M <= 480, including the conditioning GEMM (I31).
LT_SN_NR4 = 'cublaslt_rows_sn_nr4'
LT_SKL_SN_NR4 = 'cublaslt_rows_skl_sn_nr4'
# P4 modes: NR, plus the M = 420 partials sites (narrow_gemm.P4_ROWS) (I33).
LT_SN_P4 = 'cublaslt_rows_sn_p4'
LT_SKL_SN_P4 = 'cublaslt_rows_skl_sn_p4'
SKF_MODES = (LT_SKF, LT_SKFN, LT_SKL, LT_SKL_SN, LT_SKL_SN_NR, LT_SKL_SN_NR4, LT_SKL_SN_P4)
ROW_MODES = (LT_ROWS, LT_SKF, LT_SKFN, LT_SKL, LT_SN, LT_SKL_SN, LT_SN_NR, LT_SKL_SN_NR, LT_SN_NR4, LT_SKL_SN_NR4,
             LT_SN_P4, LT_SKL_SN_P4)
SKL_MODES = (LT_SKL, LT_SKL_SN, LT_SKL_SN_NR, LT_SKL_SN_NR4, LT_SKL_SN_P4)
SN_MODES = (LT_SN, LT_SKL_SN, LT_SN_NR, LT_SKL_SN_NR, LT_SN_NR4, LT_SKL_SN_NR4, LT_SN_P4, LT_SKL_SN_P4)
NR_MODES = (LT_SN_NR, LT_SKL_SN_NR)
NR4_MODES = (LT_SN_NR4, LT_SKL_SN_NR4)
P4_MODES = (LT_SN_P4, LT_SKL_SN_P4)
SPLITK_FUSE_MODES = ('off', 'narrow', 'all', 'lt')
NARROW_GEMM_MODES = ('off', 'simt')
SKF_NARROW_ROWS = 60
# (GEMM rows M, K) -> number of K slices for the fused split-K path. The counts follow the split-K choices of the
# exhaustive cuBLASLt search on the L4, rounded to a divisor of K. Shapes not listed keep the lt_gemm GEMM.
SKF_SPLITS = {(30, 1024): 16, (30, 2048): 16, (60, 1024): 8, (60, 2048): 8, (180, 1024): 4, (180, 2048): 4,
              (300, 1024): 16, (300, 2048): 16, (420, 1024): 8, (420, 2048): 16}
SKF_OUT_FEATURES = 192

# model -> {(layout, batch_size, device string): ConditioningTables}. Keyed by plan contents, not
# id(plan), because optimized.tree_plan is an lru_cache that can evict and rebuild plans.
_TABLE_CACHE = weakref.WeakKeyDictionary()


class ConditioningTables:
    """Per (model, tree plan) constants for hoisted conditioning.

    weight / bias: every block's adaLN Linear stacked layer by layer: [layers*6*192, 192] / [layers*6*192].
        This is a copy; the model weights do not change during inference.
    anc[D][t]: int64 map from a node at depth D to its ancestor at depth t <= D.
    unique_counts: unique action blocks per timestep (= tree nodes per depth), as Python ints.
    """

    def __init__(self, model, plan):
        layers = model.predictor.transformer.layers
        with torch.no_grad():
            weights = [block.adaLN_modulation[1].weight for block in layers]
            biases = [block.adaLN_modulation[1].bias for block in layers]
            self.weight = torch.cat(weights, dim=0).detach()
            self.bias = torch.cat(biases, dim=0).detach()
            self.anc = []
            for depth in range(len(plan.counts)):
                maps = []
                for t in range(depth + 1):
                    # node at depth D -> its representative leaf -> that leaf's node at depth t
                    maps.append(plan.leaf_nodes[t].index_select(0, plan.representatives[depth]))
                self.anc.append(maps)
        self.num_layers = len(layers)
        self.unique_counts = [int(count) for count in plan.counts]


def get_conditioning_tables(model, plan):
    """Cached ConditioningTables for (model, plan). Call it eagerly, outside torch.compile."""
    per_model = _TABLE_CACHE.get(model)
    if per_model is None:
        per_model = {}
        _TABLE_CACHE[model] = per_model
    device = str(plan.representatives[0].device)
    key = (plan.layout, plan.batch_size, device)
    tables = per_model.get(key)
    if tables is None:
        tables = ConditioningTables(model, plan)
        per_model[key] = tables
    return tables


def hoisted_conditioning(model, acts, plan, tables, gemm_impl='torch', narrow_mode=None, cond_lt=False,
                         l2_drop=False):
    """AdaLN modulations of every layer for each unique (node, timestep) action block.

    acts: [R*300, 5, 10]. Returns a list `mods` where mods[t] is [U_t, layers, 6, 192] and row i belongs
    to node i at depth t. The other arguments are passed to hoisted_table.
    """
    table = hoisted_table(model, acts, plan, tables, gemm_impl, narrow_mode, cond_lt, l2_drop=l2_drop)
    return split_table(table, tables)


def split_table(table, tables):
    """The hoisted table [sum U_t, layers, 6, 192] -> the `mods` list (views, one entry per timestep)."""
    return list(torch.split(table, tables.unique_counts, dim=0))


def conditioning_narrow_mode(gemm_impl, lt_nocopy, splitk_fuse='off', narrow_gemm='off', narrow_rows=NG.MAX_ROWS):
    """The gemm mode the hoisted adaLN GEMM uses to look up a narrow SIMT kernel, or None (I31).

    Only the narrow_rows=WIDER_MAX_ROWS modes (NR4) send this GEMM to the narrow kernel.
    """
    if narrow_rows != NG.WIDER_MAX_ROWS:
        return None
    if narrow_gemm == 'off' or gemm_impl != 'cublaslt':
        return None
    return step_gemm_impl(gemm_impl, lt_nocopy, splitk_fuse, narrow_gemm, narrow_rows)


def hoisted_table(model, acts, plan, tables, gemm_impl='torch', narrow_mode=None, cond_lt=False, timesteps=None,
                  l2_drop=False):
    """The hoisted conditioning as ONE table [sum U_t, layers, 6, 192], rows ordered by timestep.

    narrow_mode: an NR4 gemm mode lets the adaLN GEMM use the narrow SIMT kernel (I31).
    cond_lt: run the action encoder's Linear layers through lt_gemm (I33).
    timesteps: only build the rows of these timesteps, in this order. None means all timesteps.
    l2_drop: drop the encoder hidden and silu(cond) from L2 once their last reader is done.
        The table itself is kept because later depths read it.
    """
    rows = hoisted_action_rows(acts, plan, timesteps)     # [sum U_t, 10]
    act = conditioning_act(model, rows, gemm_impl, cond_lt, l2_drop=l2_drop)
    # One GEMM for all 6 layers (the weights are concatenated layer by layer, 6 chunks of 192 each).
    flat = adaln_flat(act, tables, gemm_impl, narrow_mode)
    if l2_drop:
        drop_l2(act, [flat], 'cond.adaln_input')   # the adaLN GEMM was its only reader
    return flat.reshape(flat.shape[0], tables.num_layers, CHUNKS, -1)


def hoisted_action_rows(acts, plan, timesteps=None):
    """The action block of every unique (node, timestep), rows ordered by timestep: [sum U_t, 10].

    timesteps: only these timesteps, in this order. None means all timesteps.
    """
    if timesteps is None:
        timesteps = range(len(plan.counts))
    blocks = []
    for t in timesteps:
        block = acts[:, t]
        if plan.single_counts[t] != 300:
            block = block.index_select(0, plan.representatives[t])
        blocks.append(block)
    return torch.cat(blocks, dim=0)


def conditioning_act(model, rows, gemm_impl='torch', cond_lt=False, l2_drop=False):
    """The adaLN input for every hoisted row: silu(cond_proj(action_encoder(rows))), [U, 192].

    With epilogue_gemm.action_mode on, fused kernels are used where the tuner chose them (I40).
    cond_lt runs the encoder's Linear layers through lt_gemm. With l2_drop the encoder hidden is dropped
    from L2 once silu(cond) exists; the caller drops silu(cond) after the adaLN GEMM.
    """
    if EG.active_action() and not cond_lt:
        act = fused_action_condition(model, rows)   # None keeps the path below
        if act is not None:
            return act
    hidden = None
    if cond_lt:
        emb = action_encoder_rows(model.action_encoder, rows)
    elif l2_drop and encoder_parts_ok(model.action_encoder):
        emb, hidden = encoder_with_hidden(model.action_encoder, rows)   # same ops as the module, in the same order
    else:
        emb = model.action_encoder(rows.unsqueeze(1))[:, 0]   # one timestep per row: [U, 192]
    cond = project(model.predictor.transformer.cond_proj, emb, gemm_impl)
    act = F.silu(cond)
    if hidden is not None:
        # hidden's only reader (the second Linear) made emb, so it is done once act exists.
        drop_l2(hidden, [act], 'cond.encoder_hidden')
    return act


def encoder_parts_ok(encoder):
    """True when the action encoder has the layout encoder_with_hidden expects.

    That is patch_embed plus embed = Sequential(Linear, SiLU, Linear).
    """
    embed = getattr(encoder, 'embed', None)
    if not isinstance(embed, torch.nn.Sequential) or len(embed) != 3:
        return False
    if not isinstance(embed[0], torch.nn.Linear) or not isinstance(embed[2], torch.nn.Linear):
        return False
    if not isinstance(embed[1], torch.nn.SiLU):
        return False
    return hasattr(encoder, 'patch_embed')


def encoder_with_hidden(encoder, rows):
    """Return (encoder(rows.unsqueeze(1))[:, 0], the SiLU hidden [U, 1, 4*D]).

    Runs Embedder.forward's ops in the same order, so the output is bitwise equal to the module's.
    The hidden is returned so the caller can drop it from L2 after the second Linear.
    """
    embed = encoder.embed
    x = rows.unsqueeze(1).float()          # [U, 1, 10] (B, T, D)
    x = x.permute(0, 2, 1)
    x = encoder.patch_embed(x)
    x = x.permute(0, 2, 1)
    hidden = embed[1](embed[0](x))
    out = embed[2](hidden)
    return out[:, 0], hidden


def check_cond_lt_options(cond_lt, gemm_impl, hoisted, overlap_conditioning=False):
    """cond_lt needs gemm_impl='cublaslt', hoisted conditioning and no overlap_conditioning."""
    if not cond_lt:
        return
    if gemm_impl != 'cublaslt':
        raise ValueError(f"cond_lt=True needs gemm_impl='cublaslt', got {gemm_impl!r}")
    if not hoisted:
        raise ValueError('cond_lt=True needs hoisted conditioning (hoist_conditioning=True)')
    if overlap_conditioning:
        raise ValueError('cond_lt=True does not combine with overlap_conditioning=True')


def action_encoder_rows(encoder, rows):
    """encoder(rows.unsqueeze(1))[:, 0] with both Linear layers through lt_gemm.linear (I33).

    Maps [U, 10] -> [U, 192]. The Conv1d (kernel 1) and SiLU are the module's own ops, so lt_gemm can
    record and tune the two Linear shapes like every other GEMM. On CPU lt_gemm.linear is F.linear.
    """
    first = encoder.embed[0]
    act = encoder.embed[1]
    second = encoder.embed[2]
    if not isinstance(first, torch.nn.Linear) or not isinstance(second, torch.nn.Linear):
        raise TypeError('action_encoder_rows: expected Embedder.embed = Sequential(Linear, SiLU, Linear)')
    x = rows.unsqueeze(1).float()          # [U, 1, 10] (B, T, D), as hoisted_table passes it
    x = x.permute(0, 2, 1)                 # [U, 10, 1]
    x = encoder.patch_embed(x)             # Conv1d, kernel 1
    x = x.permute(0, 2, 1)                 # [U, 1, 10]
    h = LT.linear(x, first.weight, first.bias)
    h = act(h)
    h = LT.linear(h, second.weight, second.bias)
    return h[:, 0]


def adaln_flat(act, tables, gemm_impl, narrow_mode=None):
    """The hoisted adaLN GEMM on act = silu(cond) [U, 192]: narrow kernel, F.linear or lt_gemm."""
    if narrow_mode in NR4_MODES:
        flat = narrow_linear(act, tables.weight, tables.bias, narrow_mode)
        if flat is None:
            flat = LT.linear(act, tables.weight, tables.bias)
        return flat
    if gemm_impl == 'torch':
        return F.linear(act, tables.weight, tables.bias)
    return LT.linear(act, tables.weight, tables.bias)


def encoder_first_half(encoder, rows):
    """silu(embed[0](patch_embed(rows))) as [U, H], with the same ops as Embedder.forward."""
    x = rows.unsqueeze(1).float()          # [U, 1, I]
    x = x.permute(0, 2, 1)                 # [U, I, 1]
    x = encoder.patch_embed(x)             # Conv1d, kernel 1
    x = x.permute(0, 2, 1)                 # [U, 1, C]
    h = encoder.embed[0](x)
    h = encoder.embed[1](h)
    return h[:, 0]


def fused_action_condition(model, rows):
    """silu(cond_proj(action_encoder(rows))) [U, 192] with fused kernels where the tuner chose them (I40).

    action_embed fuses Conv1d + Linear 10 -> 768 + SiLU; ep_linear_silu fuses Linear 768 -> 192 + SiLU.
    Returns None when neither kernel was chosen, off CUDA, or when the modules do not match. While
    recording, both sites are recorded and None is returned.
    """
    encoder = model.action_encoder
    cond_proj = model.predictor.transformer.cond_proj
    if not isinstance(cond_proj, torch.nn.Identity):
        return None
    conv = encoder.patch_embed
    first = encoder.embed[0]
    act = encoder.embed[1]
    second = encoder.embed[2]
    if not EG.check_embed_modules(conv, first, act):
        return None
    if not isinstance(second, torch.nn.Linear) or second.bias is None:
        return None
    count = rows.shape[0]
    embed_site = EG.EpSite(EG.KIND_EMBED, count, first.weight.shape[0], rows.shape[1])
    silu_site = EG.EpSite(EG.KIND_SILU, count, second.weight.shape[0], second.weight.shape[1])
    if EG.is_recording():
        EG.record(embed_site, EG.embed_params(conv, first))
        EG.record(silu_site, EG.silu_params(second))
        return None
    if rows.device.type != 'cuda':
        return None
    embed_variant = None
    if EG.site_ok(embed_site):
        embed_variant = EG.choice_for(rows.device, embed_site)
    silu_variant = None
    if EG.site_ok(silu_site):
        silu_variant = EG.choice_for(rows.device, silu_site)
    if embed_variant is None and silu_variant is None:
        return None
    if embed_variant is not None:
        h = EG.run_embed(rows, EG.embed_params(conv, first))
    else:
        h = encoder_first_half(encoder, rows)
    if silu_variant is not None:
        return EG.run_silu(h, EG.silu_params(second), silu_variant)
    emb = second(h)
    return F.silu(emb)


# --------------------------------------------------------------------------------------------------
# Split conditioning (I13): the timestep-0 rows first, the other timesteps as a second part
# --------------------------------------------------------------------------------------------------

def check_overlap_options(overlap_conditioning, hoisted, prefix_impl='native'):
    """overlap_conditioning needs hoisted conditioning and the native prefix steps."""
    if not overlap_conditioning:
        return
    if not hoisted:
        raise ValueError('overlap_conditioning=True needs hoisted conditioning (hoist_conditioning=True)')
    if prefix_impl != 'native':
        raise ValueError(f"overlap_conditioning=True needs prefix_impl='native', got {prefix_impl!r}")


def conditioning_rows(model, acts, plan, tables, timesteps, gemm_impl='torch'):
    """hoisted_conditioning for some timesteps only: [mods[t] for t in timesteps], one GEMM for all of them.

    Every row is computed on its own, so the rows equal hoisted_conditioning's up to GEMM rounding
    (the GEMM M is smaller).
    """
    blocks = []
    counts = []
    for t in timesteps:
        block = acts[:, t]
        if plan.single_counts[t] != 300:
            block = block.index_select(0, plan.representatives[t])
        blocks.append(block)
        counts.append(tables.unique_counts[t])
    rows = torch.cat(blocks, dim=0)                       # [sum of U_t over timesteps, 10]
    emb = model.action_encoder(rows.unsqueeze(1))[:, 0]   # one timestep per row
    cond = project(model.predictor.transformer.cond_proj, emb, gemm_impl)
    if gemm_impl == 'torch':
        flat = F.linear(F.silu(cond), tables.weight, tables.bias)
    else:
        flat = LT.linear(F.silu(cond), tables.weight, tables.bias)
    mods = flat.reshape(flat.shape[0], tables.num_layers, CHUNKS, -1)
    return list(torch.split(mods, counts, dim=0))


def first_conditioning(model, acts, plan, tables, gemm_impl='torch'):
    """Main-stream part of the split: mods[0], the only rows depth 0 reads."""
    return conditioning_rows(model, acts, plan, tables, [0], gemm_impl)[0]


def rest_conditioning(model, acts, plan, tables):
    """Side-stream part of the split: [mods[1], ..., mods[T-1]].

    Always uses torch GEMMs. lt_gemm shares one cuBLASLt workspace per device, so calling it from a
    second stream could race with the main stream. torch's cuBLAS keeps one workspace per stream.
    """
    timesteps = list(range(1, len(plan.counts)))
    return conditioning_rows(model, acts, plan, tables, timesteps, 'torch')


def split_conditioning(model, acts, plan, tables, gemm_impl='torch'):
    """The mods list of hoisted_conditioning, built from the two split parts in sequence."""
    mods = [first_conditioning(model, acts, plan, tables, gemm_impl)]
    rest = rest_conditioning(model, acts, plan, tables)
    for rows in rest:
        mods.append(rows)
    return mods


# --------------------------------------------------------------------------------------------------
# GEMM implementation (I08): 'torch' calls the modules, 'cublaslt' routes GEMMs through lt_gemm
# --------------------------------------------------------------------------------------------------

def check_gemm_options(gemm_impl, hoisted, mlp_impl, prefix_impl):
    """gemm_impl must be known; 'cublaslt' needs hoisted conditioning and the native MLP and prefix paths."""
    LT.check_gemm_impl(gemm_impl)
    if gemm_impl == 'torch':
        return
    if not hoisted:
        raise ValueError(f'gemm_impl={gemm_impl!r} needs hoisted conditioning (hoist_conditioning=True)')
    if mlp_impl != 'native':
        raise ValueError(f"gemm_impl={gemm_impl!r} needs mlp_impl='native', got {mlp_impl!r}")
    if prefix_impl != 'native':
        raise ValueError(f"gemm_impl={gemm_impl!r} needs prefix_impl='native', got {prefix_impl!r}")


def check_gelu_options(lt_gelu_epilogue, gemm_impl):
    """lt_gelu_epilogue (I14) needs gemm_impl='cublaslt', since it runs through lt_gemm.linear_gelu."""
    if lt_gelu_epilogue and gemm_impl != 'cublaslt':
        raise ValueError(f"lt_gelu_epilogue=True needs gemm_impl='cublaslt', got {gemm_impl!r}")


def project(module, x, gemm_impl, dead=None):
    """module(x), routed by the gemm mode.

    'torch' calls the module. Other modes send a Linear (or Identity, or attention's to_out) through
    lt_gemm: the row-strided op for ROW_MODES, fused split-K partials for SKF_MODES and the narrow kernel
    for SN_MODES. dead: optional list that receives ('partials', tensor) for K-slice partials summed into
    the output, so the caller can drop them from L2 later.
    """
    if gemm_impl == 'torch':
        return module(x)
    if gemm_impl in SKF_MODES:
        linear = linear_module(module)
        if linear is not None:
            return skf_linear(x, linear.weight, linear.bias, gemm_impl, dead=dead)
    if gemm_impl in SN_MODES:
        linear = linear_module(module)
        if linear is not None:
            return row_linear(x, linear.weight, linear.bias, gemm_impl, dead=dead)
    if gemm_impl in ROW_MODES:
        return LT.module_linear(module, x, row_strided=True)
    return LT.module_linear(module, x)


def feedforward(ff_module, x, mlp_impl, gemm_impl, lt_gelu_epilogue=False):
    """One predictor-block MLP call.

    'torch' uses fused_mlp's dispatch. Other modes use lt_gemm's functional FeedForward (with the
    bias + GELU epilogue when lt_gelu_epilogue). feedforward_dropping is the variant with L2 discards.
    """
    if gemm_impl == 'torch':
        return FM.feedforward(ff_module, x, mlp_impl)
    if gemm_impl in SKF_MODES:
        if lt_gelu_epilogue:
            raise ValueError('splitk_fuse does not combine with lt_gelu_epilogue=True')
        h = feedforward_norm(ff_module, x)
        return feedforward_after_norm(ff_module, h, gemm_impl)
    if gemm_impl in SN_MODES:
        if lt_gelu_epilogue:
            raise ValueError('narrow_gemm does not combine with lt_gelu_epilogue=True')
        h = feedforward_norm(ff_module, x)
        return feedforward_after_norm(ff_module, h, gemm_impl)
    if gemm_impl in ROW_MODES:
        return LT.feedforward(ff_module, x, gelu_epilogue=lt_gelu_epilogue, row_strided=True)
    return LT.feedforward(ff_module, x, gelu_epilogue=lt_gelu_epilogue)


def predict_projection(model, x, gemm_impl):
    """model.pred_proj(x) on [rows, D], or the functional pred_proj MLP of lt_gemm."""
    if gemm_impl == 'torch':
        return model.pred_proj(x)
    if gemm_impl in SKF_MODES or gemm_impl in SN_MODES:
        return skf_projector(model.pred_proj, x, gemm_impl)
    if gemm_impl in ROW_MODES:
        return LT.projector(model.pred_proj, x, row_strided=True)
    return LT.projector(model.pred_proj, x)


# --------------------------------------------------------------------------------------------------
# Fused split-K (I23): K-slice partial products, summed inside the consumer kernel
# --------------------------------------------------------------------------------------------------

def check_splitk_options(splitk_fuse, gemm_impl, lt_nocopy):
    """splitk_fuse must be a known mode. Any mode but 'off' replaces lt_gemm's row-strided GEMMs,
    so it needs gemm_impl='cublaslt' and lt_nocopy=True.
    """
    if splitk_fuse not in SPLITK_FUSE_MODES:
        raise ValueError(f'splitk_fuse must be one of {SPLITK_FUSE_MODES}, got {splitk_fuse!r}')
    if splitk_fuse == 'off':
        return
    if gemm_impl != 'cublaslt' or not lt_nocopy:
        raise ValueError(f"splitk_fuse={splitk_fuse!r} needs gemm_impl='cublaslt' and lt_nocopy=True")


def check_side_norm_options(side_norm, merge_shared_window, attn_impl, lt_nocopy, lt_gelu_epilogue=False):
    """side_norm (I24) changes the merged shared-window step, so it needs merge_shared_window,
    attn_impl='triton_split', lt_nocopy=True and no GELU epilogue.
    """
    if not side_norm:
        return
    if not merge_shared_window:
        raise ValueError('side_norm=True needs merge_shared_window=True')
    if attn_impl != 'triton_split':
        raise ValueError(f"side_norm=True needs attn_impl='triton_split', got {attn_impl!r}")
    if not lt_nocopy:
        raise ValueError('side_norm=True needs lt_nocopy=True')
    if lt_gelu_epilogue:
        raise ValueError('side_norm=True does not combine with lt_gelu_epilogue=True')


def linear_module(module):
    """The nn.Linear inside `module` (an nn.Linear, or attention's to_out = Sequential(Linear, Dropout)), else None."""
    if isinstance(module, torch.nn.Linear):
        return module
    is_pair = isinstance(module, torch.nn.Sequential) and len(module) == 2
    if is_pair and isinstance(module[0], torch.nn.Linear) and isinstance(module[1], torch.nn.Dropout):
        LT.check_eval_mode(module)
        return module[0]
    return None


def skf_splits(rows, width, out_features, gemm_impl):
    """Number of K slices of a fused split-K GEMM [rows, width] x [out_features, width]^T, or 0 (keep lt_gemm)."""
    if gemm_impl not in SKF_MODES:
        return 0
    if out_features != SKF_OUT_FEATURES:
        return 0
    if gemm_impl == LT_SKFN and rows > SKF_NARROW_ROWS:
        return 0
    splits = SKF_SPLITS.get((rows, width), 0)
    if splits and width % splits != 0:
        raise ValueError(f'SKF_SPLITS[({rows}, {width})] = {splits} does not divide K')
    return splits


def partial_products(x2d, weight, splits):
    """[S, M, N] K-slice products: out[s] = x2d[:, s*k:(s+1)*k] @ weight[:, s*k:(s+1)*k]^T with k = K / S.

    ONE strided-batched FP32 GEMM (torch.bmm) on views: no copy of x2d (its row stride is the leading dimension)
    or of the weight.
    """
    rows, width = x2d.shape
    part = width // splits
    x_slices = x2d.unflatten(1, (splits, part)).transpose(0, 1)       # [S, M, k]
    w_slices = weight.unflatten(1, (splits, part)).permute(1, 2, 0)   # [S, k, N]
    return torch.bmm(x_slices, w_slices)


def sum_partials(partials, bias):
    """partials[0] + partials[1] + ... (fixed order) + bias: pointwise, so Inductor fuses it into the consumer."""
    total = partials[0]
    for index in range(1, partials.shape[0]):
        total = total + partials[index]
    if bias is not None:
        total = total + bias
    return total


def skf_linear(x, weight, bias, gemm_impl, dead=None):
    """F.linear(x, weight, bias) as fused split-K partials when skf_splits lists the shape.

    Otherwise lt_gemm's row-strided linear. dead: receives the K-slice partials (see project).
    """
    width = x.shape[-1]
    rows = x.numel() // width
    splits = skf_splits(rows, width, weight.shape[0], gemm_impl)
    if splits == 0:
        return row_linear(x, weight, bias, gemm_impl, dead=dead)
    if gemm_impl in SN_MODES:
        # Try the narrow kernel first (CUDA only; while recording, the site is only recorded).
        out = narrow_linear(x, weight, bias, gemm_impl, dead=dead)
        if out is not None:
            return out
    if gemm_impl in SKL_MODES and x.device.type == 'cuda':
        return skl_linear_cuda(x, weight, bias, dead=dead)
    flat = x.reshape(rows, width)
    partials = partial_products(flat, weight, splits)
    if dead is not None:
        dead.append(('partials', partials))
    out = sum_partials(partials, bias)
    return out.reshape(*x.shape[:-1], weight.shape[0])


def skl_linear_cuda(x, weight, bias, dead=None):
    """Tuned cuBLASLt strided-batched partials + fused sum when lt_gemm chose them for this shape (I26).

    Otherwise lt_gemm's row-strided linear. dead: receives the K-slice partials (see project).
    """
    width = x.shape[-1]
    rows = x.numel() // width
    out_features = weight.shape[0]
    choice = LT.partials_choice(x.device, rows, out_features, width)
    if choice is None:
        return LT.linear(x, weight, bias, row_strided=True)
    splits, index = choice
    flat = x.reshape(rows, width)
    partials = LT.lt_linear_partials(flat, weight, splits, index)
    if dead is not None:
        dead.append(('partials', partials))
    out = sum_partials(partials, bias)
    return out.reshape(*x.shape[:-1], out_features)


def skl_shapes(shapes):
    """The recorded GemmShapes that splitk_fuse='lt' may run as batched partials.

    Keeps bias GEMMs without GELU with N = SKF_OUT_FEATURES and (rows, K) in SKF_SPLITS, in order.
    """
    selected = []
    for shape in shapes:
        shape = LT.GemmShape(*shape)
        if shape.gelu or not shape.has_bias:
            continue
        if shape.n != SKF_OUT_FEATURES:
            continue
        if (shape.m, shape.k) not in SKF_SPLITS:
            continue
        selected.append(shape)
    return selected


# --------------------------------------------------------------------------------------------------
# Narrow SIMT GEMM kernels (narrow_gemm='simt', I27)
# --------------------------------------------------------------------------------------------------

def check_narrow_options(narrow_gemm, gemm_impl, lt_nocopy, splitk_fuse='off', lt_gelu_epilogue=False):
    """narrow_gemm must be a known mode. 'simt' needs gemm_impl='cublaslt', lt_nocopy=True,
    splitk_fuse 'off' or 'lt' and no GELU epilogue.
    """
    if narrow_gemm not in NARROW_GEMM_MODES:
        raise ValueError(f'narrow_gemm must be one of {NARROW_GEMM_MODES}, got {narrow_gemm!r}')
    if narrow_gemm == 'off':
        return
    if gemm_impl != 'cublaslt' or not lt_nocopy:
        raise ValueError(f"narrow_gemm={narrow_gemm!r} needs gemm_impl='cublaslt' and lt_nocopy=True")
    if splitk_fuse not in ('off', 'lt'):
        raise ValueError(f"narrow_gemm={narrow_gemm!r} needs splitk_fuse 'off' or 'lt', got {splitk_fuse!r}")
    if lt_gelu_epilogue:
        raise ValueError(f'narrow_gemm={narrow_gemm!r} does not combine with lt_gelu_epilogue=True')


def narrow_baseline(gemm_impl):
    """The tuning baseline of a gemm mode: 'skl' for the LT_SKL_SN* modes (I26 partials underneath),
    else 'rows'.
    """
    if gemm_impl == LT_SKL_SN or gemm_impl == LT_SKL_SN_NR or gemm_impl == LT_SKL_SN_NR4:
        return 'skl'
    if gemm_impl == LT_SKL_SN_P4:
        return 'skl'
    return 'rows'


def check_narrow_rows_options(narrow_rows, narrow_gemm):
    """narrow_rows must be in narrow_gemm.ROLLOUT_ROWS_OPTIONS. Values other than the default
    need narrow_gemm='simt'.
    """
    if narrow_rows not in NG.ROLLOUT_ROWS_OPTIONS:
        raise ValueError(f'narrow_rows must be one of {NG.ROLLOUT_ROWS_OPTIONS}, got {narrow_rows!r}')
    if narrow_rows != NG.MAX_ROWS and narrow_gemm != 'simt':
        raise ValueError(f"narrow_rows={narrow_rows} needs narrow_gemm='simt', got {narrow_gemm!r}")


def check_narrow_async_options(narrow_async, narrow_gemm):
    """narrow_async (I35) must be a bool; True needs narrow_gemm='simt'.

    The runner holds narrow_gemm.async_mode(narrow_async) while it tunes, traces and captures.
    """
    if not isinstance(narrow_async, bool):
        raise ValueError(f'narrow_async must be True or False, got {narrow_async!r}')
    if narrow_async and narrow_gemm != 'simt':
        raise ValueError(f"narrow_async=True needs narrow_gemm='simt', got {narrow_gemm!r}")


def check_narrow_stages6_options(narrow_stages6, narrow_async):
    """narrow_stages6 (I36) must be a bool; True needs narrow_async=True (deeper pipelines are async)."""
    if not isinstance(narrow_stages6, bool):
        raise ValueError(f'narrow_stages6 must be True or False, got {narrow_stages6!r}')
    if narrow_stages6 and not narrow_async:
        raise ValueError('narrow_stages6=True needs narrow_async=True')


def check_narrow_cold0_options(narrow_cold0, narrow_async):
    """narrow_cold0 (I36) must be a bool; True needs narrow_async=True (cold-L2 choices replace async ones)."""
    if not isinstance(narrow_cold0, bool):
        raise ValueError(f'narrow_cold0 must be True or False, got {narrow_cold0!r}')
    if narrow_cold0 and not narrow_async:
        raise ValueError('narrow_cold0=True needs narrow_async=True')


def check_narrow_async_prefer_options(narrow_async_prefer, narrow_async, narrow_cold0):
    """narrow_async_prefer (I37) is None (off) or a tolerance in [0, narrow_gemm.PREFER_MAX_TOLERANCE].

    A tolerance needs narrow_async=True (it reads the async tuning) and does not combine with narrow_cold0.
    """
    NG.check_prefer_tolerance(narrow_async_prefer)
    if narrow_async_prefer is None:
        return
    if not narrow_async:
        raise ValueError('narrow_async_prefer needs narrow_async=True')
    if narrow_cold0:
        raise ValueError('narrow_async_prefer does not combine with narrow_cold0=True')


def check_narrow_wide192_options(narrow_wide192, narrow_gemm, narrow_rows, narrow_cold0):
    """narrow_wide192 must be a bool. True needs narrow_gemm='simt' and narrow_rows=WIDE_MAX_ROWS
    (its sites are the M = 180 sites of that mode). It does not combine with narrow_cold0, because a
    'c0' choice key must end with 'c0'.
    """
    if not isinstance(narrow_wide192, bool):
        raise ValueError(f'narrow_wide192 must be True or False, got {narrow_wide192!r}')
    if not narrow_wide192:
        return
    if narrow_gemm != 'simt':
        raise ValueError(f"narrow_wide192=True needs narrow_gemm='simt', got {narrow_gemm!r}")
    if narrow_rows != NG.WIDE_MAX_ROWS:
        raise ValueError(f'narrow_wide192=True needs narrow_rows={NG.WIDE_MAX_ROWS}, got {narrow_rows!r}')
    if narrow_cold0:
        raise ValueError('narrow_wide192=True does not combine with narrow_cold0=True')


def check_narrow_bn_gelu_options(narrow_bn_gelu, narrow_gemm):
    """narrow_bn_gelu (I40) must be a bool; True needs narrow_gemm='simt'.

    The pred_proj sites are tuned after the narrow SIMT choices, against their current GEMM path.
    """
    if not isinstance(narrow_bn_gelu, bool):
        raise ValueError(f'narrow_bn_gelu must be True or False, got {narrow_bn_gelu!r}')
    if narrow_bn_gelu and narrow_gemm != 'simt':
        raise ValueError(f"narrow_bn_gelu=True needs narrow_gemm='simt', got {narrow_gemm!r}")


def check_action_fuse_options(action_fuse, narrow_gemm, hoisted, cond_lt=False, overlap_conditioning=False):
    """action_fuse (I40) must be a bool. True needs narrow_gemm='simt' and hoisted conditioning, and
    does not combine with cond_lt (same Linear layers) or overlap_conditioning.
    """
    if not isinstance(action_fuse, bool):
        raise ValueError(f'action_fuse must be True or False, got {action_fuse!r}')
    if not action_fuse:
        return
    if narrow_gemm != 'simt':
        raise ValueError(f"action_fuse=True needs narrow_gemm='simt', got {narrow_gemm!r}")
    if not hoisted:
        raise ValueError('action_fuse=True needs hoisted conditioning (hoist_conditioning=True)')
    if cond_lt:
        raise ValueError('action_fuse=True does not combine with cond_lt=True')
    if overlap_conditioning:
        raise ValueError('action_fuse=True does not combine with overlap_conditioning=True')


def narrow_max_rows(gemm_impl):
    """The largest GEMM M the narrow dispatch of a gemm mode accepts."""
    if gemm_impl in NR_MODES:
        return NG.WIDE_MAX_ROWS
    if gemm_impl in NR4_MODES:
        return NG.WIDER_MAX_ROWS
    if gemm_impl in P4_MODES:
        return NG.P4_MAX_ROWS
    return NG.MAX_ROWS


def p4_dispatch_ok(shape, gemm_impl):
    """False when a P4 mode must not send this shape to the narrow kernel.

    Above WIDE_MAX_ROWS rows, P4 modes only accept K-slice partials sites with M in narrow_gemm.P4_ROWS.
    Every other mode, and every shape with M <= WIDE_MAX_ROWS, returns True.
    """
    if gemm_impl not in P4_MODES:
        return True
    shape = LT.GemmShape(*shape)
    if shape.m <= NG.WIDE_MAX_ROWS:
        return True
    return NG.p4_site_ok(shape, narrow_partials_ok(shape))


def narrow_partials_ok(shape):
    """True when a narrow site may use the K-slice partials form.

    That is a bias GEMM without GELU, N = SKF_OUT_FEATURES and K = 1024 or 2048 (to_out, the MLP
    down-projection, pred_proj's second Linear). Their consumers are pointwise, so the sum fuses into them.
    """
    shape = LT.GemmShape(*shape)
    if shape.gelu or not shape.has_bias:
        return False
    if shape.n != SKF_OUT_FEATURES:
        return False
    return shape.k in (1024, 2048)


def narrow_linear(x, weight, bias, gemm_impl, gelu=False, dead=None):
    """F.linear(x, weight, bias) (plus exact GELU if gelu) with the narrow SIMT kernel the tuner chose (I27).

    Returns None when no kernel was chosen, off CUDA, or while recording (then the site is recorded).
    A partials choice returns sum_partials(partials, bias), so the sum fuses into the consumer.
    dead: receives those partials (see project).
    """
    width = x.shape[-1]
    rows = x.numel() // width
    out_features = weight.shape[0]
    shape = LT.GemmShape(rows, out_features, width, bias is not None, gelu)
    if NG.is_recording():
        NG.record(shape, narrow_partials_ok(shape))
        return None
    if x.device.type != 'cuda':
        return None
    max_rows = narrow_max_rows(gemm_impl)
    if rows > max_rows:
        return None   # wide shapes are only used by the NR / NR4 modes
    if not p4_dispatch_ok(shape, gemm_impl):
        return None   # above 192 rows, P4 modes only take the M = 420 partials sites
    choice = NG.choice_for(x.device, shape, narrow_baseline(gemm_impl), max_rows)
    if choice is None:
        return None
    return run_narrow_choice(x, weight, bias, choice, gelu, dead=dead)


def run_narrow_choice(x, weight, bias, choice, gelu=False, dead=None):
    """F.linear(x, weight, bias) (plus exact GELU) with a narrow_gemm.NarrowChoice.

    Runs the direct kernel with its epilogue, or the K-slice partials + sum_partials. Leading dims of x
    are flattened into GEMM rows. dead: receives the partials (see project).
    """
    width = x.shape[-1]
    rows = x.numel() // width
    out_features = weight.shape[0]
    flat = x.reshape(rows, width)
    if choice.splits > 0:
        if gelu:
            raise ValueError('run_narrow_choice: the partials form has no GELU epilogue')
        partials = NG.run_partials(flat, weight, choice.splits, choice.variant)
        if dead is not None:
            dead.append(('partials', partials))
        out = sum_partials(partials, bias)
    else:
        epilogue = NG.epilogue_of(bias is not None, gelu)
        out = NG.run_linear(flat, weight, bias, choice.variant, epilogue)
    return out.reshape(*x.shape[:-1], out_features)


def row_linear(x, weight, bias, gemm_impl, dead=None):
    """lt_gemm's row-strided linear. SN modes try the narrow kernel first.

    dead: receives narrow partials (see project).
    """
    if gemm_impl in SN_MODES:
        out = narrow_linear(x, weight, bias, gemm_impl, dead=dead)
        if out is not None:
            return out
    return LT.linear(x, weight, bias, row_strided=True)


def sn_linear_gelu(x, weight, bias, gemm_impl, approximate='none'):
    """gelu(linear(x)) of a FeedForward up-projection.

    Uses ONE narrow kernel with a bias + exact GELU epilogue when chosen, else row_linear + GELU.
    """
    if approximate == 'none' and bias is not None:
        out = narrow_linear(x, weight, bias, gemm_impl, gelu=True)
        if out is not None:
            return out
        if NG.is_recording():
            # Record it only as a GELU site; the tuner adds the plain twin.
            return F.gelu(F.linear(x, weight, bias), approximate=approximate)
    h = row_linear(x, weight, bias, gemm_impl)
    return F.gelu(h, approximate=approximate)


def feedforward_norm(ff_module, x):
    """The FeedForward's own LayerNorm (net[0]) on x."""
    norm = ff_module.net[0]
    return F.layer_norm(x, norm.normalized_shape, norm.weight, norm.bias, norm.eps)


def feedforward_after_norm(ff_module, h, gemm_impl, dead=None):
    """The FeedForward after its LayerNorm: Linear -> exact GELU -> Linear, with row-strided GEMMs.

    The second Linear goes through skf_linear in SKF modes. dead: receives ('hidden', GELU output) and
    the second Linear's K-slice partials (see project).
    """
    LT.check_eval_mode(ff_module)
    net = ff_module.net
    first = net[1]
    act = net[2]
    second = net[4]
    if gemm_impl in SN_MODES:
        h = sn_linear_gelu(h, first.weight, first.bias, gemm_impl, act.approximate)
    else:
        h = LT.linear(h, first.weight, first.bias, row_strided=True)
        h = F.gelu(h, approximate=act.approximate)
    if dead is not None:
        dead.append(('hidden', h))
    if gemm_impl in SKF_MODES:
        return skf_linear(h, second.weight, second.bias, gemm_impl, dead=dead)
    return row_linear(h, second.weight, second.bias, gemm_impl, dead=dead)


def skf_projector(mlp_module, x, gemm_impl):
    """pred_proj (Linear -> BatchNorm -> GELU -> Linear) for the SKF and SN modes.

    The second Linear goes through skf_linear in SKF modes; otherwise both use row_linear.
    """
    LT.check_eval_mode(mlp_module)
    net = mlp_module.net
    first = net[0]
    norm = net[1]
    act = net[2]
    second = net[3]
    if not isinstance(norm, torch.nn.BatchNorm1d) or norm.running_mean is None:
        raise TypeError('skf_projector: expected a BatchNorm1d with running statistics')
    h = None
    if EG.active_bn_gelu() and gemm_impl in SN_MODES:
        h = bn_gelu_projector_up(x, first, norm, act, gemm_impl)   # None if the fused kernel was not chosen (I40)
    if h is None:
        h = row_linear(x, first.weight, first.bias, gemm_impl)
        h = F.batch_norm(h, norm.running_mean, norm.running_var, norm.weight, norm.bias,
                         training=False, momentum=0.0, eps=norm.eps)
        h = F.gelu(h, approximate=act.approximate)
    if gemm_impl in SKF_MODES:
        return skf_linear(h, second.weight, second.bias, gemm_impl)
    return row_linear(h, second.weight, second.bias, gemm_impl)


def bn_gelu_projector_up(x, first, norm, act, gemm_impl):
    """GELU(BatchNorm1d_eval(first(x))) of pred_proj as ONE fused SIMT kernel, or None (I40).

    Returns None when the tuner did not choose the kernel for this site, off CUDA, or while recording
    (then the site is recorded). The caller then runs the separate ops.
    """
    if not EG.check_bn_gelu_modules(first, norm, act):
        return None
    width = x.shape[-1]
    rows = x.numel() // width
    site = EG.EpSite(EG.KIND_BN_GELU, rows, first.weight.shape[0], width)
    if EG.is_recording():
        EG.record(site, EG.bn_gelu_params(first, norm))
        return None
    if x.device.type != 'cuda':
        return None
    if not EG.site_ok(site):
        return None
    variant = EG.choice_for(x.device, site, narrow_baseline(gemm_impl), narrow_max_rows(gemm_impl))
    if variant is None:
        return None
    flat = x.reshape(rows, width)
    out = EG.run_bn_gelu(flat, EG.bn_gelu_params(first, norm), variant)
    return out.reshape(*x.shape[:-1], first.weight.shape[0])


def window_attention(attn, x, attend, use_cuda_attn, gemm_impl, attn_impl='native'):
    """optimized.window_attention with both projections through `project`.

    attn_impl 'triton_split' uses cuda_attention2.attend_split with one key part.
    """
    if gemm_impl == 'torch' and attn_impl == 'native':
        return O.window_attention(attn, x, attend, use_cuda_attn=use_cuda_attn)
    qkv = project(attn.to_qkv, attn.norm(x), gemm_impl)
    q, k, v = (O.heads(attn, t) for t in qkv.chunk(3, -1))
    if attn_impl == 'triton_split':
        value = CA2.attend_split(q, None, None, None, k, v, True)
    else:
        value = O.short_attention(q, k, v, True, attend, use_cuda_attn=use_cuda_attn)
    return project(attn.to_out, value.transpose(1, 2).reshape(x.shape[0], x.shape[1], -1), gemm_impl)


# --------------------------------------------------------------------------------------------------
# Per-side partial sums in the merged shared-window step (fuse_partials, I28)
# --------------------------------------------------------------------------------------------------

def check_fuse_partials_options(fuse_partials, merge_shared_window, attn_impl, splitk_fuse='off', narrow_gemm='off'):
    """fuse_partials (I28) needs merge_shared_window, attn_impl='triton_split' and a gemm mode that
    produces K-slice partials (splitk_fuse != 'off' or narrow_gemm='simt').
    """
    if not fuse_partials:
        return
    if not merge_shared_window:
        raise ValueError('fuse_partials=True needs merge_shared_window=True')
    if attn_impl != 'triton_split':
        raise ValueError(f"fuse_partials=True needs attn_impl='triton_split', got {attn_impl!r}")
    if splitk_fuse == 'off' and narrow_gemm == 'off':
        raise ValueError("fuse_partials=True needs splitk_fuse != 'off' or narrow_gemm='simt'")


class RowsOutput:
    """Output [rows, N] of a linear layer: summed (`out`), or K-slice partials [S, rows, N] + `bias`.

    The consumer sums the partials later (sum_partials, fixed order).
    """

    def __init__(self, out=None, partials=None, bias=None):
        if (out is None) == (partials is None):
            raise ValueError('RowsOutput needs exactly one of out and partials')
        self.out = out
        self.partials = partials
        self.bias = bias

    def split(self, sizes):
        """Split the rows like torch.split(..., sizes, dim=0). Partials are split along their row dimension (views)."""
        pieces = []
        if self.partials is None:
            for part in torch.split(self.out, sizes, dim=0):
                pieces.append(RowsOutput(out=part))
            return pieces
        for part in torch.split(self.partials, sizes, dim=1):
            pieces.append(RowsOutput(partials=part, bias=self.bias))
        return pieces

    def total(self):
        """The summed [rows, N] output (partials 0..S-1, then + bias)."""
        if self.partials is None:
            return self.out
        return sum_partials(self.partials, self.bias)


def narrow_rows_output(x2d, weight, bias, gemm_impl):
    """narrow_linear on [rows, K] as a RowsOutput (partials are not summed).

    Returns None when no kernel was chosen, off CUDA, or while recording.
    """
    rows, width = x2d.shape
    shape = LT.GemmShape(rows, weight.shape[0], width, bias is not None, False)
    if NG.is_recording():
        NG.record(shape, narrow_partials_ok(shape))
        return None
    if x2d.device.type != 'cuda':
        return None
    max_rows = narrow_max_rows(gemm_impl)
    if rows > max_rows:
        return None   # wide shapes are only used by the NR / NR4 modes
    if not p4_dispatch_ok(shape, gemm_impl):
        return None   # above 192 rows, P4 modes only take the M = 420 partials sites
    choice = NG.choice_for(x2d.device, shape, narrow_baseline(gemm_impl), max_rows)
    if choice is None:
        return None
    if choice.splits == 0:
        return RowsOutput(out=run_narrow_choice(x2d, weight, bias, choice))
    partials = NG.run_partials(x2d, weight, choice.splits, choice.variant)
    return RowsOutput(partials=partials, bias=bias)


def row_rows_output(x2d, weight, bias, gemm_impl):
    """row_linear on [rows, K] as a RowsOutput."""
    if gemm_impl in SN_MODES:
        output = narrow_rows_output(x2d, weight, bias, gemm_impl)
        if output is not None:
            return output
    return RowsOutput(out=LT.linear(x2d, weight, bias, row_strided=True))


def skl_rows_output_cuda(x2d, weight, bias):
    """skl_linear_cuda on [rows, K] as a RowsOutput (the cuBLASLt partials are not summed)."""
    rows, width = x2d.shape
    out_features = weight.shape[0]
    choice = LT.partials_choice(x2d.device, rows, out_features, width)
    if choice is None:
        return RowsOutput(out=LT.linear(x2d, weight, bias, row_strided=True))
    splits, index = choice
    partials = LT.lt_linear_partials(x2d, weight, splits, index)
    return RowsOutput(partials=partials, bias=bias)


def linear_rows_output(x2d, weight, bias, gemm_impl):
    """F.linear on [rows, K] as a RowsOutput, using the same GEMM path as skf_linear / row_linear.

    K-slice partials are returned without their sum.
    """
    rows, width = x2d.shape
    splits = skf_splits(rows, width, weight.shape[0], gemm_impl)
    if splits == 0:
        return row_rows_output(x2d, weight, bias, gemm_impl)
    if gemm_impl in SN_MODES:
        output = narrow_rows_output(x2d, weight, bias, gemm_impl)
        if output is not None:
            return output
    if gemm_impl in SKL_MODES and x2d.device.type == 'cuda':
        return skl_rows_output_cuda(x2d, weight, bias)
    partials = partial_products(x2d, weight, splits)
    return RowsOutput(partials=partials, bias=bias)


def project_rows_output(module, x2d, gemm_impl):
    """project(module, x2d, gemm_impl) on [rows, K] as a RowsOutput (ROW_MODES only)."""
    if gemm_impl not in ROW_MODES:
        raise ValueError(f'project_rows_output needs a row-strided gemm mode, got {gemm_impl!r}')
    linear = linear_module(module)
    if linear is None:
        return RowsOutput(out=project(module, x2d, gemm_impl))
    return linear_rows_output(x2d, linear.weight, linear.bias, gemm_impl)


def feedforward_after_norm_rows_output(ff_module, h, gemm_impl, dead=None):
    """feedforward_after_norm with the down-projection returned as a RowsOutput.

    dead: receives ('hidden', GELU output); the partials stay in the RowsOutput.
    """
    if gemm_impl not in SKF_MODES and gemm_impl not in SN_MODES:
        raise ValueError(f'feedforward_after_norm_rows_output needs an SKF or SN gemm mode, got {gemm_impl!r}')
    LT.check_eval_mode(ff_module)
    net = ff_module.net
    first = net[1]
    act = net[2]
    second = net[4]
    if gemm_impl in SN_MODES:
        h = sn_linear_gelu(h, first.weight, first.bias, gemm_impl, act.approximate)
    else:
        h = LT.linear(h, first.weight, first.bias, row_strided=True)
        h = F.gelu(h, approximate=act.approximate)
    if dead is not None:
        dead.append(('hidden', h))
    return linear_rows_output(h, second.weight, second.bias, gemm_impl)


def check_fuse_attn_out_options(fuse_attn_out, narrow_gemm, attn_impl, kv_slots):
    """fuse_attn_out (I29) needs narrow_gemm='simt', attn_impl='triton_split' and kv_slots=True
    (its prefix sites are on the kv_slots path).
    """
    if not fuse_attn_out:
        return
    if narrow_gemm != 'simt':
        raise ValueError(f"fuse_attn_out=True needs narrow_gemm='simt', got {narrow_gemm!r}")
    if attn_impl != 'triton_split':
        raise ValueError(f"fuse_attn_out=True needs attn_impl='triton_split', got {attn_impl!r}")
    if not kv_slots:
        raise ValueError('fuse_attn_out=True needs kv_slots=True')


def attn_out_fused(attn, q, keys, gemm_impl):
    """to_out(attention of q over `keys`) as [M, 1, N] with ONE fused narrow kernel, or None (I29).

    q: [M, 16, 1, 64] heads view; keys: a narrow_gemm.AttnKeys. With 16 heads of 64, each K slice of
    to_out is one head, so the kernel computes each head's attention and its to_out partial together.
    Returns None if the tuner did not choose it, off CUDA, or while recording.
    """
    if gemm_impl not in SN_MODES:
        return None
    linear = linear_module(attn.to_out)
    if linear is None:
        return None
    site = NG.attn_site(q, keys, linear.weight, linear.bias)
    if site is None:
        return None
    if NG.is_attn_recording():
        NG.record_attn(site)
        return None
    if q.device.type != 'cuda':
        return None
    variant = NG.attn_choice_for(q.device, site, narrow_baseline(gemm_impl))
    if variant is None:
        return None
    partials = NG.attn_out_partials(q, keys, linear.weight, variant)
    out = sum_partials(partials, linear.bias)
    return out.reshape(site.m, 1, site.n)


def split_output_rows(output, parent_count, child_count):
    """split_rows for a RowsOutput: (parent rows [P, 2, N], child rows [N, 1, N]).

    Each side sums only its own partials, so each sum fuses into that side's residual + LayerNorm kernel.
    """
    parent_part, child_part = output.split([parent_count * 2, child_count])
    parent_rows = parent_part.total()
    child_rows = child_part.total()
    width = parent_rows.shape[-1]
    parent_rows = parent_rows.reshape(parent_count, 2, width)
    child_rows = child_rows.reshape(child_count, 1, width)
    return parent_rows, child_rows


# --------------------------------------------------------------------------------------------------
# L2 discard of dead intermediates (l2_discard)
# --------------------------------------------------------------------------------------------------

def check_l2_discard_options(l2_discard, merged_stream, window_ahead):
    """l2_discard must be None, 'd4' or 'all'.

    Any value needs merged_stream=True (the depth-4 sites). 'all' also needs window_ahead=True, so
    every step the rollout runs has discard sites.
    """
    L2D.check_mode(l2_discard)
    if l2_discard is None:
        return
    if not merged_stream:
        raise ValueError(f'l2_discard={l2_discard!r} needs merged_stream=True')
    if l2_discard == 'all' and not window_ahead:
        raise ValueError("l2_discard='all' needs window_ahead=True")


def new_dead(enabled):
    """The `dead` list of one step (GEMM helpers append (name, tensor) to it), or None when off."""
    if enabled:
        return []
    return None


def drop_l2(tensor, after, label):
    """Drop `tensor` from L2 once every tensor in `after` exists (l2_discard.discard)."""
    L2D.discard(tensor, after, label)


def drop_dead(dead, after, site):
    """Drop every (name, tensor) in `dead` once `after` exists, then clear the list. None: no-op."""
    if dead is None:
        return
    for name, tensor in dead:
        L2D.discard(tensor, after, f'{site}.{name}')
    dead.clear()   # dynamo traces list.clear; `del dead[:]` would break the graph


def drop_partials(output, after, label):
    """Drop a RowsOutput's K-slice partials once `after` exists.

    A summed `out` is kept: Inductor may reuse its buffer in place for the residual.
    """
    if output.partials is not None:
        L2D.discard(output.partials, after, label)


def feedforward_dropping(ff_module, x, gemm_impl, dead, drops, site):
    """feedforward for the SKF / SN modes, with L2 discards right after the LayerNorm.

    Once the LayerNorm output exists, drops each (label, tensor) in `drops` and every entry of `dead`.
    Afterwards `dead` holds the MLP hidden and down-projection partials, to drop after the next LayerNorm.
    """
    if gemm_impl not in SKF_MODES and gemm_impl not in SN_MODES:
        raise ValueError(f'feedforward_dropping needs an SKF or SN gemm mode, got {gemm_impl!r}')
    h = feedforward_norm(ff_module, x)
    for label, tensor in drops:
        drop_l2(tensor, [h], f'{site}.{label}')
    drop_dead(dead, [h], f'{site}.to_out')
    return feedforward_after_norm(ff_module, h, gemm_impl, dead=dead)


# --------------------------------------------------------------------------------------------------
# Attention and no-copy GEMM options (I16, I17)
# --------------------------------------------------------------------------------------------------

def check_attn_options(attn_impl, use_cuda_attn):
    """attn_impl must be known. 'triton_split' replaces the use_cuda_attn kernel, so they do not combine."""
    if attn_impl not in ATTN_IMPLS:
        raise ValueError(f'attn_impl must be one of {ATTN_IMPLS}, got {attn_impl!r}')
    if attn_impl != 'native' and use_cuda_attn:
        raise ValueError(f'attn_impl={attn_impl!r} does not combine with use_cuda_attn=True')


def check_nocopy_options(lt_nocopy, gemm_impl):
    """lt_nocopy (I17) changes how lt_gemm is called, so it needs gemm_impl='cublaslt'."""
    if lt_nocopy and gemm_impl != 'cublaslt':
        raise ValueError(f"lt_nocopy=True needs gemm_impl='cublaslt', got {gemm_impl!r}")


def check_search_options(lt_search, gemm_impl, lt_gelu_epilogue=False):
    """lt_search must be known (I18). The exhaustive modes need gemm_impl='cublaslt' and no GELU epilogue."""
    LT.check_search(lt_search)
    if lt_search == 'heuristic':
        return
    if gemm_impl != 'cublaslt':
        raise ValueError(f"lt_search={lt_search!r} needs gemm_impl='cublaslt', got {gemm_impl!r}")
    if lt_gelu_epilogue:
        raise ValueError(f'lt_search={lt_search!r} does not support lt_gelu_epilogue=True')


def step_gemm_impl(gemm_impl, lt_nocopy, splitk_fuse='off', narrow_gemm='off', narrow_rows=NG.MAX_ROWS):
    """The gemm mode passed to the step functions.

    lt_nocopy gives LT_ROWS, and splitk_fuse 'all' / 'narrow' / 'lt' give LT_SKF / LT_SKFN / LT_SKL.
    narrow_gemm='simt' turns LT_ROWS into an SN mode and LT_SKL into an SKL_SN mode; narrow_rows picks
    the plain, NR (192), NR4 (480) or P4 (420) variant.
    """
    mode = base_step_gemm_impl(gemm_impl, lt_nocopy, splitk_fuse)
    if narrow_gemm == 'off':
        return mode
    wide = narrow_rows == NG.WIDE_MAX_ROWS
    wider = narrow_rows == NG.WIDER_MAX_ROWS
    p4 = narrow_rows == NG.P4_MAX_ROWS
    if mode == LT_ROWS:
        if wide:
            return LT_SN_NR
        if wider:
            return LT_SN_NR4
        if p4:
            return LT_SN_P4
        return LT_SN
    if mode == LT_SKL:
        if wide:
            return LT_SKL_SN_NR
        if wider:
            return LT_SKL_SN_NR4
        if p4:
            return LT_SKL_SN_P4
        return LT_SKL_SN
    raise ValueError(f'narrow_gemm={narrow_gemm!r} does not combine with the gemm mode {mode!r}')


def base_step_gemm_impl(gemm_impl, lt_nocopy, splitk_fuse='off'):
    """step_gemm_impl without the narrow_gemm variants."""
    if lt_nocopy and splitk_fuse == 'all':
        return LT_SKF
    if lt_nocopy and splitk_fuse == 'narrow':
        return LT_SKFN
    if lt_nocopy and splitk_fuse == 'lt':
        return LT_SKL
    if lt_nocopy:
        return LT_ROWS
    return gemm_impl


# --------------------------------------------------------------------------------------------------
# Per-layer modulation tuples: hoisted path (slices of mods) or original path (adaLN per depth)
# --------------------------------------------------------------------------------------------------

def layer_tuples(rows):
    """rows: [N, T, layers, 6, 192] -> per layer a tuple of six [N, T, 192] chunks.

    The T dimension is always kept, so the chunks broadcast against [N, T, 192] activations
    (a [N, 192] chunk would silently broadcast to [N, N, 192]).
    """
    out = []
    for layer in range(rows.shape[2]):
        m = rows[:, :, layer]
        chunks = []
        for k in range(CHUNKS):
            chunks.append(m[:, :, k])
        out.append(tuple(chunks))
    return out


def adaln_tuples(model, cond):
    """Original path: per layer block.adaLN_modulation(cond).chunk(6, -1), each [N, T, 192]."""
    out = []
    for block in model.predictor.transformer.layers:
        out.append(tuple(block.adaLN_modulation(cond).chunk(CHUNKS, -1)))
    return out


def gather_positions(mods, tables, depth, timesteps):
    """Hoisted rows of the nodes at `depth` for each timestep in `timesteps`: [N, len(timesteps), layers, 6, 192]."""
    rows = []
    for t in timesteps:
        if t == depth:
            rows.append(mods[t])  # a node's own timestep: identity map
        else:
            rows.append(mods[t].index_select(0, tables.anc[depth][t]))
    return torch.stack(rows, dim=1)


def encoded_actions(model, acts, depth, plan):
    """Original path, as optimized.rollout_depth: action-encode the node prefixes -> c [N, <=3, 192]."""
    prefix = acts[:, :depth+1]
    if plan.single_counts[depth] != 300:
        prefix = prefix.index_select(0, plan.representatives[depth])
    return model.action_encoder(prefix)[:, -3:]


def prefix_modulations(model, acts, depth, plan, mods):
    """Single-position rows (prefix depth d < 3, timestep d): per-layer tuples of [N, 1, 192]."""
    if mods is not None:
        return layer_tuples(mods[depth].unsqueeze(1))
    c = encoded_actions(model, acts, depth, plan)[:, -1:]
    return adaln_tuples(model, model.predictor.transformer.cond_proj(c))


def window_modulations(model, acts, depth, plan, mods, tables):
    """Full window rows (timesteps d-2, d-1, d of each depth-d node): per-layer tuples of [N, 3, 192]."""
    if mods is not None:
        timesteps = [depth - 2, depth - 1, depth]
        return layer_tuples(gather_positions(mods, tables, depth, timesteps))
    c = encoded_actions(model, acts, depth, plan)
    return adaln_tuples(model, model.predictor.transformer.cond_proj(c))


def shared_window_modulations(model, acts, depth, plan, mods, tables):
    """Shared-window rows: parents (depth d-1 nodes, timesteps d-2, d-1) -> tuples of [P, 2, 192];
    children (depth d nodes, timestep d) -> tuples of [N, 1, 192]."""
    if mods is not None:
        parent_rows = gather_positions(mods, tables, depth - 1, [depth - 2, depth - 1])
        child_rows = mods[depth].unsqueeze(1)
        return layer_tuples(parent_rows), layer_tuples(child_rows)
    c = encoded_actions(model, acts, depth, plan)
    cond_proj = model.predictor.transformer.cond_proj
    cp = cond_proj(c.index_select(0, plan.first_child[depth])[:, :2])
    cc = cond_proj(c[:, 2:])
    return adaln_tuples(model, cp), adaln_tuples(model, cc)


# --------------------------------------------------------------------------------------------------
# Flat conditioning gather (I21): one index_select into the concatenated hoisted table
# --------------------------------------------------------------------------------------------------

# (layout, batch_size, device string) -> FlatGather. Keyed by plan contents, like _SLOT_MAP_CACHE.
_FLAT_GATHER_CACHE = {}


class FlatGather:
    """Flat int64 row indices into the hoisted table [sum U_t, layers, 6, 192] (rows ordered by timestep).

    window[d]: [N_d * 3] rows of the plain window step at depth d (node n, slot j -> index n * 3 + j;
        timesteps d-2, d-1, d), the same rows as gather_positions(mods, tables, d, [d-2, d-1, d]).
    parents[d]: [N_(d-1) * 2] rows of the shared-window parents at depth d (depth d-1 nodes, timesteps
        d-2, d-1), the same rows as gather_positions(mods, tables, d-1, [d-2, d-1]).
    merged[d] (I32): [N_(d-1) * 2 + N_d] rows: parents[d], then the depth-d nodes' own rows (mods[d] in node order),
        the row order of merge_rows(parent rows, child rows).
    Built for every depth >= 3 (window and shared-window depths).
    """

    def __init__(self, plan):
        counts = [int(count) for count in plan.counts]
        offsets = []
        total = 0
        for count in counts:
            offsets.append(total)
            total += count
        self.offsets = offsets
        self.window = {}
        self.parents = {}
        self.merged = {}
        self.groups = {}  # group count -> [GroupFlatGather] (get_group_flat_gathers)
        for depth in range(3, len(counts)):
            self.window[depth] = flat_rows(plan, offsets, depth, [depth - 2, depth - 1, depth])
            self.parents[depth] = flat_rows(plan, offsets, depth - 1, [depth - 2, depth - 1])
            self.merged[depth] = merged_flat_rows(self.parents[depth], offsets[depth], counts[depth])


def flat_rows(plan, offsets, depth, timesteps):
    """[N * len(timesteps)] table rows of the depth nodes for each timestep, node-major (gather_positions order)."""
    count = int(plan.counts[depth])
    if plan.representatives[depth].shape[0] != count:
        raise ValueError(f'depth {depth}: {plan.representatives[depth].shape[0]} representatives for {count} nodes')
    device = plan.representatives[depth].device
    columns = []
    for t in timesteps:
        if t == depth:
            nodes = torch.arange(count, device=device)  # a node's own timestep: identity map
        else:
            # node at `depth` -> its representative leaf -> that leaf's node at depth t (ConditioningTables.anc)
            nodes = plan.leaf_nodes[t].index_select(0, plan.representatives[depth])
        columns.append(nodes + offsets[t])
    return torch.stack(columns, dim=1).reshape(-1)


def merged_flat_rows(parent_rows, offset, count):
    """The parents' flat rows, then the `count` child rows starting at offset (mods[d] in node order)."""
    children = torch.arange(count, device=parent_rows.device) + offset
    return torch.cat((parent_rows, children), dim=0)


def get_flat_gather(plan):
    """Cached FlatGather(plan). Call it eagerly, outside torch.compile."""
    device = str(plan.representatives[0].device)
    key = (plan.layout, plan.batch_size, device)
    gather = _FLAT_GATHER_CACHE.get(key)
    if gather is None:
        gather = FlatGather(plan)
        _FLAT_GATHER_CACHE[key] = gather
    return gather


def gather_flat(table, index, positions):
    """ONE index_select of `index` rows of the table, viewed as [N, positions, layers, 6, 192]."""
    rows = table.index_select(0, index)
    nodes = index.shape[0] // positions
    return rows.view(nodes, positions, table.shape[1], table.shape[2], table.shape[3])


def flat_window_modulations(table, gather, depth):
    """window_modulations from the flat table: per-layer tuples of [N, 3, 192]."""
    return layer_tuples(gather_flat(table, gather.window[depth], 3))


def flat_shared_window_modulations(table, mods, gather, depth):
    """shared_window_modulations from the flat table: parents [P, 2, 192] (one index_select), children
    [N, 1, 192] (mods[depth], already in node order)."""
    parent_rows = gather_flat(table, gather.parents[depth], 2)
    child_rows = mods[depth].unsqueeze(1)
    return layer_tuples(parent_rows), layer_tuples(child_rows)


def check_flat_options(flat_mod_gather, hoisted, overlap_conditioning=False):
    """flat_mod_gather (I21) reads the single hoisted table, so it needs hoisting and no overlap_conditioning."""
    if not flat_mod_gather:
        return
    if not hoisted:
        raise ValueError('flat_mod_gather=True needs hoisted conditioning (hoist_conditioning=True)')
    if overlap_conditioning:
        raise ValueError('flat_mod_gather=True does not combine with overlap_conditioning=True')


# --------------------------------------------------------------------------------------------------
# Per-depth conditioning tables (cond_per_depth, I50): the adaLN GEMM per group of depths
# --------------------------------------------------------------------------------------------------

# (layout, batch_size, device string, groups) -> CondSchedule. Keyed by plan contents, like _FLAT_GATHER_CACHE.
_COND_SCHEDULE_CACHE = {}


def check_cond_per_depth_options(cond_per_depth, hoisted, flat_mod_gather, overlap_conditioning=False,
                                 wide_chunk_roots=0, window_ahead=False):
    """cond_per_depth (I50) needs hoisting and flat_mod_gather.

    It does not combine with overlap_conditioning or wide_chunk_roots (both build the table differently)
    or window_ahead (its prefix steps read window rows).
    """
    if not cond_per_depth:
        return
    if not hoisted:
        raise ValueError('cond_per_depth=True needs hoisted conditioning (hoist_conditioning=True)')
    if not flat_mod_gather:
        raise ValueError('cond_per_depth=True needs flat_mod_gather=True')
    if overlap_conditioning:
        raise ValueError('cond_per_depth=True does not combine with overlap_conditioning=True')
    if wide_chunk_roots > 0:
        raise ValueError('cond_per_depth=True does not combine with wide_chunk_roots > 0')
    if window_ahead:
        raise ValueError('cond_per_depth=True does not combine with window_ahead=True')


def read_timesteps(depth):
    """The timesteps whose hoisted rows the step at `depth` reads.

    d for a prefix depth (d < 3), d-2 .. d for a window depth.
    """
    if depth < 3:
        return [depth]
    return [depth - 2, depth - 1, depth]


def cond_depth_groups(depth_count):
    """Default groups: all depths but the last, then the last depth alone.

    For 'late' (5 depths): ((0, 1, 2, 3), (4,)).
    """
    if depth_count < 2:
        return (tuple(range(depth_count)),)
    first = tuple(range(depth_count - 1))
    last = (depth_count - 1,)
    return (first, last)


def check_cond_groups(groups, depth_count):
    """The groups must list every depth 0 .. depth_count-1 once, in order, each group a run of consecutive depths."""
    expected = 0
    for group in groups:
        if len(group) == 0:
            raise ValueError(f'cond groups {groups!r}: empty group')
        for depth in group:
            if depth != expected:
                raise ValueError(f'cond groups {groups!r}: expected depth {expected}, got {depth}')
            expected += 1
    if expected != depth_count:
        raise ValueError(f'cond groups {groups!r}: they cover {expected} of {depth_count} depths')


class GroupTableGather:
    """FlatGather indices for one group's depths, as rows of that group's table.

    Each index is FlatGather's minus `offset` (the global row of the group's first timestep). Same order.
    """

    def __init__(self, gather, depths, offset):
        self.window = {}
        self.parents = {}
        self.merged = {}
        for depth in depths:
            if depth in gather.window:
                self.window[depth] = gather.window[depth] - offset
            if depth in gather.parents:
                self.parents[depth] = gather.parents[depth] - offset
            if depth in gather.merged:
                self.merged[depth] = gather.merged[depth] - offset


class CondGroup:
    """One group of consecutive depths and the hoisted rows its table holds.

    depths: the group's depths; first_depth: depths[0] (the table is built just before it).
    timesteps: the contiguous timesteps its depths read. row_start / row_stop: those rows in the global
    table order, so the group's embeddings are act[row_start:row_stop].
    gather: GroupTableGather into the group's table.
    """

    def __init__(self, plan, depths, offsets, flat_gather):
        counts = [int(count) for count in plan.counts]
        self.depths = tuple(depths)
        self.first_depth = self.depths[0]
        first_timestep = self.first_depth
        for depth in self.depths:
            first_timestep = min(first_timestep, read_timesteps(depth)[0])
        last_timestep = self.depths[-1]
        self.timesteps = list(range(first_timestep, last_timestep + 1))
        self.row_start = offsets[first_timestep]
        self.row_stop = offsets[last_timestep] + counts[last_timestep]
        self.rows = self.row_stop - self.row_start
        self.gather = GroupTableGather(flat_gather, self.depths, self.row_start)


class CondSchedule:
    """The conditioning groups of a plan and which group each depth uses.

    groups: [CondGroup]; group_at[d]: index of depth d's group; starts: depths where a table is built.
    total_rows: adaLN rows computed per round (rows read by two groups count twice).
    """

    def __init__(self, plan, groups=None):
        depth_count = len(plan.counts)
        if groups is None:
            groups = cond_depth_groups(depth_count)
        check_cond_groups(groups, depth_count)
        flat_gather = get_flat_gather(plan)
        offsets = flat_gather.offsets
        self.group_tuples = tuple(tuple(group) for group in groups)
        self.groups = []
        self.group_at = {}
        self.starts = []
        for index, depths in enumerate(self.group_tuples):
            group = CondGroup(plan, depths, offsets, flat_gather)
            self.groups.append(group)
            self.starts.append(group.first_depth)
            for depth in depths:
                self.group_at[depth] = index
        self.total_rows = 0
        for group in self.groups:
            self.total_rows += group.rows

    def group_for(self, depth):
        return self.groups[self.group_at[depth]]

    def summary(self):
        """A small dict for reports: per group its depths, timesteps and rows; the GEMM count and the total rows."""
        groups = []
        for group in self.groups:
            groups.append(dict(depths=list(group.depths), timesteps=list(group.timesteps), rows=group.rows))
        return dict(groups=groups, gemms_per_round=len(self.groups), total_rows=self.total_rows)


def get_cond_schedule(plan, groups=None):
    """Cached CondSchedule(plan, groups). Call it eagerly, outside torch.compile."""
    if groups is None:
        groups = cond_depth_groups(len(plan.counts))
    groups = tuple(tuple(group) for group in groups)
    device = str(plan.representatives[0].device)
    key = (plan.layout, plan.batch_size, device, groups)
    schedule = _COND_SCHEDULE_CACHE.get(key)
    if schedule is None:
        schedule = CondSchedule(plan, groups)
        _COND_SCHEDULE_CACHE[key] = schedule
    return schedule


def cond_group_table(act, group, tables, gemm_impl='torch', narrow_mode=None):
    """The adaLN table of one group: adaln_flat on the group's rows of act -> [rows, layers, 6, 192]."""
    rows = act[group.row_start:group.row_stop]
    flat = adaln_flat(rows, tables, gemm_impl, narrow_mode)
    return flat.reshape(flat.shape[0], tables.num_layers, CHUNKS, -1)


def group_mods(table, group, tables):
    """The `mods` list for one group: views of the group's table for its timesteps, None elsewhere."""
    mods = []
    for _ in tables.unique_counts:
        mods.append(None)
    start = 0
    for t in group.timesteps:
        count = tables.unique_counts[t]
        mods[t] = table[start:start + count]
        start += count
    return mods


# --------------------------------------------------------------------------------------------------
# Side-stream conditioning (cond_side, I53): timestep 1-4 rows of the table on a second CUDA stream
# --------------------------------------------------------------------------------------------------

def check_cond_side_options(cond_side, hoisted, flat_mod_gather, overlap_conditioning=False, cond_per_depth=False,
                            wide_chunk_roots=0, window_ahead=False, narrow_rows=NG.MAX_ROWS):
    """cond_side (I53) needs hoisting and flat_mod_gather.

    It does not combine with options that build or slice the table differently (overlap_conditioning,
    cond_per_depth, wide_chunk_roots), with window_ahead (its prefix steps read window rows before
    depth 1), or with narrow_rows=480 (narrow adaLN GEMM).
    """
    CS.check_mode(cond_side)
    if cond_side == 'off':
        return
    if not hoisted:
        raise ValueError(f'cond_side={cond_side!r} needs hoisted conditioning (hoist_conditioning=True)')
    if not flat_mod_gather:
        raise ValueError(f'cond_side={cond_side!r} needs flat_mod_gather=True')
    if overlap_conditioning:
        raise ValueError(f'cond_side={cond_side!r} does not combine with overlap_conditioning=True')
    if cond_per_depth:
        raise ValueError(f'cond_side={cond_side!r} does not combine with cond_per_depth=True')
    if wide_chunk_roots > 0:
        raise ValueError(f'cond_side={cond_side!r} does not combine with wide_chunk_roots > 0')
    if window_ahead:
        raise ValueError(f'cond_side={cond_side!r} does not combine with window_ahead=True')
    if narrow_rows == NG.WIDER_MAX_ROWS:
        raise ValueError(f'cond_side={cond_side!r} does not combine with narrow_rows={NG.WIDER_MAX_ROWS}')


def check_depth_chunk_cond_options(chunk_roots_by_depth, cond_per_depth=False, cond_side='off'):
    """chunk_roots_by_depth slices the table per group size like wide_chunk_roots, so it does not
    combine with cond_per_depth or cond_side either.
    """
    if chunk_roots_by_depth is None:
        return
    if cond_per_depth:
        raise ValueError('chunk_roots_by_depth does not combine with cond_per_depth=True')
    if cond_side != 'off':
        raise ValueError(f'chunk_roots_by_depth does not combine with cond_side={cond_side!r}')


def cond_side_groups(depth_count):
    """The two cond_side groups: depth 0 alone (main stream), then all later depths (side stream).

    For 'late': ((0,), (1, 2, 3, 4)).
    """
    if depth_count < 2:
        raise ValueError(f'cond_side needs at least 2 depths, got {depth_count}')
    return ((0,), tuple(range(1, depth_count)))


def cond_side_split(plan):
    """Row count of the main-stream group (timestep 0).

    Checks that the two groups split the table with no row computed twice.
    """
    schedule = get_cond_schedule(plan, cond_side_groups(len(plan.counts)))
    first, second = schedule.groups
    total = 0
    for count in plan.counts:
        total += int(count)
    if first.row_start != 0 or first.row_stop != second.row_start or second.row_stop != total:
        raise ValueError(f'cond_side: groups {schedule.summary()} do not split the {total} table rows')
    if schedule.total_rows != total:
        raise ValueError(f'cond_side: {schedule.total_rows} rows computed for a {total}-row table')
    return first.rows


def side_main_rows(tables):
    """The main-stream row count (timestep 0) as a plain int, safe under torch.compile.

    Equal to cond_side_split(plan), which the planner checks eagerly.
    """
    return tables.unique_counts[0]


def side_fork_conditioning(act, tables, main_rows, cond_side):
    """Fork: build the flat table [sum U_t, 6912], with rows >= main_rows on the side stream.

    Those rows may only be read after side_join_conditioning.
    """
    chunks = CS.chunk_count(cond_side, tables.num_layers)
    return CS.fork_table(act, tables.weight, tables.bias, main_rows, chunks)


def side_join_conditioning(flat, after, act):
    """Join: the current stream waits for the side rows of `flat`.

    `after` (depth 0's prediction) orders the join after depth 0; `act` keeps the fork's input alive.
    """
    CS.join_table(flat, after, act)


def side_table(flat, tables):
    """The flat table [sum U_t, 6912] as hoisted_table's [sum U_t, layers, 6, 192] (a view)."""
    return flat.reshape(flat.shape[0], tables.num_layers, CHUNKS, -1)


# --------------------------------------------------------------------------------------------------
# Step functions: optimized.py's raw-ops steps with modulation tuples in and a selectable MLP
# --------------------------------------------------------------------------------------------------

def fast_prefix_step(model, x, layer_mods, position, cache, mlp_impl='native', use_cuda_attn=False,
                     gemm_impl='torch', lt_gelu_epilogue=False, attn_impl='native', cache_rows=None,
                     d0_shortcut=False, kv_slots=False, d2_three_part=False, fuse_attn_out=False, l2_drop=False,
                     native_ops=None):
    """optimized.prefix_step with precomputed modulations. Returns (pred, new cache list or None).

    Unlike prefix_step it builds a new cache list instead of writing into the caller's list.
    attn_impl 'triton_split' (I16): attention reads the cache and this position's K/V as two parts.
    cache_rows: the branch's parent map when the cache was not gathered (only with 'triton_split').
    d0_shortcut (I20): position 0 computes only K/V and skips attention (the output is v).
    kv_slots (I22): each cache entry is one K|V buffer [N, P, 2*inner] instead of a (k, v) pair.
    d2_three_part (I25, with kv_slots): position 2 reads position 0's and 1's K|V rows in place.
    fuse_attn_out (I29, with kv_slots): attention + to_out as one fused narrow kernel where chosen.
    l2_drop: drop the to_out partials and MLP hidden from L2 after their last reader. The QKV output
    is kept because it holds the cached K|V rows.
    """
    mod, res, attend = O.RAW_OPS if native_ops is None else native_ops.OPS
    p = model.predictor
    x = project(p.transformer.input_proj, p.dropout(x + p.pos_embedding[:, position:position+1]), gemm_impl)
    new_cache = []
    dead = new_dead(l2_drop)
    site = f'prefix{position}'
    for i, block in enumerate(p.transformer.layers):
        shift, scale, gate, shift_ff, scale_ff, gate_ff = layer_mods[i]
        attn = block.attn
        attn_in = attn.norm(mod(block.norm1(x), shift, scale))
        drop_dead(dead, [attn_in], f'{site}.mlp')   # previous block's MLP hidden / partials
        attn_out = None
        if d0_shortcut and position == 0:
            value_rows, entry = depth0_shortcut_attention(attn, attn_in, gemm_impl, kv_slots)
        elif kv_slots and fuse_attn_out:
            value_rows, attn_out, entry = fused_slot_prefix_attention(attn, attn_in, position, cache, i, cache_rows,
                                                                      gemm_impl, d2_three_part)
        elif kv_slots:
            value_rows, entry = slot_prefix_attention(attn, attn_in, position, cache, i, cache_rows, gemm_impl,
                                                      d2_three_part)
        else:
            qkv = project(attn.to_qkv, attn_in, gemm_impl)
            q, k, v = (O.heads(attn, t) for t in qkv.chunk(3, -1))
            if attn_impl == 'triton_split':
                value, k, v = split_prefix_attention(q, k, v, position, cache, i, cache_rows)
            else:
                if position:
                    k = torch.cat((cache[i][0], k), dim=2)
                    v = torch.cat((cache[i][1], v), dim=2)
                value = O.single_query_attention(q, k, v, attend, use_cuda_attn=use_cuda_attn)
            value_rows = value.transpose(1, 2).reshape(x.shape[0], 1, -1)
            entry = (k, v)
        if attn_out is None:
            attn_out = project(attn.to_out, value_rows, gemm_impl, dead=dead)
        x = res(x, gate, attn_out)
        h = mod(block.norm2(x), shift_ff, scale_ff)
        if l2_drop:
            mlp_out = feedforward_dropping(block.mlp, h, gemm_impl, dead, [], site)   # drops the to_out partials
        else:
            mlp_out = feedforward(block.mlp, h, mlp_impl, gemm_impl, lt_gelu_epilogue)
        x = res(x, gate_ff, mlp_out)
        new_cache.append(entry)
    final_in = p.transformer.norm(x)
    drop_dead(dead, [final_in], f'{site}.last.mlp')   # last block's MLP hidden / partials
    x = project(p.transformer.output_proj, final_in, gemm_impl)
    pred = predict_projection(model, x.reshape(-1, x.shape[-1]), gemm_impl).reshape(x.shape[0], 1, -1)
    # Position 2 is followed by a window shift, so its cache is never read again.
    if position < 2:
        return pred, new_cache
    return pred, None


def split_prefix_attention(q, k, v, position, cache, layer, cache_rows):
    """Prefix attention over the cached K/V (part a, gathered by cache_rows), then this position's K/V.

    Returns (value, k, v), where k / v hold all positions so far for the next position. Only position 1
    concatenates; position 2's cache is never read again.
    """
    if position == 0:
        value = CA2.attend_split(q, None, None, None, k, v, False)
        return value, k, v
    cache_k, cache_v = cache[layer]
    value = CA2.attend_split(q, cache_k, cache_v, cache_rows, k, v, False)
    if position >= 2:
        return value, None, None
    if cache_rows is not None:
        cache_k = cache_k.index_select(0, cache_rows)
        cache_v = cache_v.index_select(0, cache_rows)
    k = torch.cat((cache_k, k), dim=2)
    v = torch.cat((cache_v, v), dim=2)
    return value, k, v


def kv_projection(to_qkv, x, gemm_impl):
    """Only the K and V outputs of to_qkv: one GEMM with the weight rows [inner:] (a view). Returns [.., 2*inner].

    Same routing as `project` (F.linear, lt_gemm, or lt_gemm's row-strided op for LT_ROWS), so the narrower
    GEMM shape is recorded and tuned like every other predictor GEMM.
    """
    if not isinstance(to_qkv, torch.nn.Linear):
        raise TypeError(f'kv_projection needs an nn.Linear to_qkv, got {type(to_qkv).__name__}')
    inner = to_qkv.weight.shape[0] // 3
    weight = to_qkv.weight[inner:]
    bias = None
    if to_qkv.bias is not None:
        bias = to_qkv.bias[inner:]
    if gemm_impl == 'torch':
        return F.linear(x, weight, bias)
    if gemm_impl in ROW_MODES:
        return row_linear(x, weight, bias, gemm_impl)
    return LT.linear(x, weight, bias)


def depth0_shortcut_attention(attn, attn_in, gemm_impl, kv_slots):
    """Attention at prefix position 0, where each query has exactly one key, its own (I20).

    The softmax over one score is exactly 1, so the output equals v and only the K and V rows of to_qkv
    are computed. Returns (to_out input [N, 1, inner], cache entry): the K|V rows [N, 1, 2*inner] with
    kv_slots, else a (k, v) pair of head views.
    """
    kv = kv_projection(attn.to_qkv, attn_in, gemm_impl)
    inner = kv.shape[-1] // 2
    k_rows = kv[..., :inner]
    v_rows = kv[..., inner:]
    if kv_slots:
        entry = kv
    else:
        entry = (O.heads(attn, k_rows), O.heads(attn, v_rows))
    # v_rows has row stride 2*inner. lt_gemm's row-strided op reads it in place on CUDA. Elsewhere it is made
    # contiguous, because CPU BLAS rounds a strided input differently from a contiguous one.
    in_place = gemm_impl in ROW_MODES and v_rows.device.type == 'cuda'
    if not in_place:
        v_rows = v_rows.contiguous()
    return v_rows, entry


def slot_heads(attn, slots):
    """K and V heads views [N, H, P, 64] of a K|V slot buffer [N, P, 2*inner] (no copy)."""
    inner = slots.shape[-1] // 2
    return O.heads(attn, slots[..., :inner]), O.heads(attn, slots[..., inner:])


def slot_prefix_attention(attn, attn_in, position, cache, layer, cache_rows, gemm_impl, d2_three_part=False):
    """Prefix attention with K|V slot buffers (I22). Returns (to_out input [N, 1, inner], cache entry).

    Position 0 uses only its own K/V. Positions 1-2 read the cached slots (gathered by cache_rows in the
    kernel), then this position's K/V. The next entry is next_slot_buffer at position 1, None at position 2.
    d2_three_part (I25): position 1 keeps a pair of K|V row buffers and position 2 reads all three parts.
    """
    qkv = project(attn.to_qkv, attn_in, gemm_impl)
    inner = qkv.shape[-1] // 3
    q = O.heads(attn, qkv[..., :inner])
    kv = qkv[..., inner:]                       # this position's K|V rows [N, 1, 2*inner]
    k, v = slot_heads(attn, kv)
    if position == 0:
        value = CA2.attend_split(q, None, None, None, k, v, False)
        entry = kv
    elif position == 2 and d2_three_part:
        value = three_part_attention(attn, q, k, v, cache[layer], cache_rows)
        entry = None
    else:
        slots = cache[layer]
        cache_k, cache_v = slot_heads(attn, slots)
        value = CA2.attend_split(q, cache_k, cache_v, cache_rows, k, v, False)
        entry = None
        if position < 2 and d2_three_part:
            entry = three_part_entry(slots, kv, cache_rows)
        elif position < 2:
            entry = next_slot_buffer(slots, kv, cache_rows)
    value_rows = value.transpose(1, 2).reshape(qkv.shape[0], 1, -1)
    return value_rows, entry


def fused_slot_prefix_attention(attn, attn_in, position, cache, layer, cache_rows, gemm_impl, d2_three_part=False):
    """slot_prefix_attention with attention + to_out as ONE fused narrow kernel where chosen (I29).

    Returns (to_out input or None, to_out output or None, cache entry); exactly one of the first two
    is set. Keys, key order and cache entries match slot_prefix_attention.
    """
    qkv = project(attn.to_qkv, attn_in, gemm_impl)
    inner = qkv.shape[-1] // 3
    q = O.heads(attn, qkv[..., :inner])
    kv = qkv[..., inner:]                       # this position's K|V rows [N, 1, 2*inner]
    k, v = slot_heads(attn, kv)
    if position == 0:
        keys = NG.split_keys(None, None, None, k, v)
        entry = kv
    elif position == 2 and d2_three_part:
        first, second = cache[layer]
        k0, v0 = slot_heads(attn, first)
        k1, v1 = slot_heads(attn, second)
        keys = NG.split3_keys(k0, v0, k1, v1, cache_rows, k, v)
        entry = None
    else:
        slots = cache[layer]
        cache_k, cache_v = slot_heads(attn, slots)
        keys = NG.split_keys(cache_k, cache_v, cache_rows, k, v)
        entry = None
        if position < 2 and d2_three_part:
            entry = three_part_entry(slots, kv, cache_rows)
        elif position < 2:
            entry = next_slot_buffer(slots, kv, cache_rows)
    out = attn_out_fused(attn, q, keys, gemm_impl)
    if out is not None:
        return None, out, entry
    value = NG.attend_keys(q, keys)
    value_rows = value.transpose(1, 2).reshape(qkv.shape[0], 1, -1)
    return value_rows, None, entry


def next_slot_buffer(slots, kv, cache_rows):
    """The K|V slot buffer of the next position: [N, P+1, 2*inner] with slots 0..P-1 from the cache (rows
    gathered by cache_rows on a branch) and slot P from this position. Allocated here (static shape) and
    written slot by slot; Inductor emits one kernel for both writes."""
    if cache_rows is not None:
        slots = slots.index_select(0, cache_rows)
    rows = kv.shape[0]
    cached = slots.shape[1]
    buffer = kv.new_empty((rows, cached + 1, kv.shape[-1]))
    buffer[:, :cached] = slots
    buffer[:, cached:] = kv
    return buffer


def three_part_entry(slots, kv, cache_rows):
    """Position 1's cache entry as a pair: (position 0's K|V rows, this position's K|V rows) (I25).

    Both stay where their GEMMs wrote them and position 2 reads them in place. Position 0's rows are only
    gathered here if position 1 branches, which no current layout does.
    """
    if cache_rows is not None:
        slots = slots.index_select(0, cache_rows)
    return (slots, kv)


def three_part_attention(attn, q, k, v, parts, cache_rows):
    """Position 2's attention over position 0's and 1's K/V (gathered by cache_rows) and its own K/V.

    Same keys in the same order as the [N, 2, 2*inner] slot buffer path.
    """
    first, second = parts
    k0, v0 = slot_heads(attn, first)
    k1, v1 = slot_heads(attn, second)
    return CA2.attend_split3(q, k0, v0, k1, v1, cache_rows, k, v, False)


def check_prefix_cache_options(d0_shortcut, kv_slots, attn_impl, prefix_impl='native'):
    """d0_shortcut (I20) and kv_slots (I22) change fast_prefix_step, so they need prefix_impl='native';
    kv_slots also needs the split attention (it reads the slot buffer as strided K/V parts)."""
    if d0_shortcut and prefix_impl != 'native':
        raise ValueError(f"d0_shortcut=True needs prefix_impl='native', got {prefix_impl!r}")
    if not kv_slots:
        return
    if prefix_impl != 'native':
        raise ValueError(f"kv_slots=True needs prefix_impl='native', got {prefix_impl!r}")
    if attn_impl != 'triton_split':
        raise ValueError(f"kv_slots=True needs attn_impl='triton_split', got {attn_impl!r}")


def check_three_part_options(d2_three_part, kv_slots):
    """d2_three_part (I25) changes the kv_slots prefix path, so it needs kv_slots=True."""
    if d2_three_part and not kv_slots:
        raise ValueError('d2_three_part=True needs kv_slots=True')


def kernel_prefix_step(model, x, mods_rows, position, cache, packed, prefix_impl, prefix_variant='default'):
    """fast_prefix_step with all 6 blocks in one call (I07). Returns (pred, new cache list or None).

    mods_rows: the hoisted rows of this depth [N, layers, 6, 192] (mods[depth]). prefix_impl
    'persistent' runs the blocks as one cooperative CUDA kernel (variant `prefix_variant`), 'reference'
    runs the same phases in plain PyTorch. The new cache is a list of per-layer (k, v) views
    [N, 16, position + 1, 64], the same layout as fast_prefix_step's.
    """
    p = model.predictor
    x = p.transformer.input_proj(p.dropout(x + p.pos_embedding[:, position:position+1]))
    rows = x.shape[0]
    x0 = x.reshape(rows, -1)
    k_cache, v_cache = PP.pack_cache(cache, x0, position)
    if prefix_impl == 'persistent':
        x_out, k_full, v_full = PP.persistent_blocks(x0, mods_rows, k_cache, v_cache, packed, position,
                                                     variant=prefix_variant)
    elif prefix_impl == 'reference':
        x_out, k_full, v_full = PP.reference_blocks(x0, mods_rows, k_cache, v_cache, packed, position)
    else:
        raise ValueError(f"kernel_prefix_step: prefix_impl must be 'persistent' or 'reference', got {prefix_impl!r}")
    x = x_out.reshape(rows, 1, -1)
    x = p.transformer.output_proj(p.transformer.norm(x))
    pred = model.pred_proj(x.reshape(-1, x.shape[-1])).reshape(rows, 1, -1)
    # Position 2 is followed by a window shift, so its cache is never read again.
    if position < 2:
        return pred, PP.unpack_cache(k_full, v_full)
    return pred, None


def check_prefix_options(prefix_impl, hoisted, prefix_variant=PP.DEFAULT_VARIANT):
    """prefix_impl and prefix_variant must be known, the non-native prefix paths need hoisted
    conditioning, and a non-default kernel variant needs the kernel (prefix_impl='persistent')."""
    PP.check_prefix_impl(prefix_impl)
    PP.check_variant(prefix_variant)
    if prefix_impl != 'native' and not hoisted:
        raise ValueError(f'prefix_impl={prefix_impl!r} needs hoisted conditioning (hoist_conditioning=True)')
    if prefix_variant != PP.DEFAULT_VARIANT and prefix_impl != 'persistent':
        raise ValueError(f"prefix_variant={prefix_variant!r} needs prefix_impl='persistent', got {prefix_impl!r}")


def fast_window_step(model, x, layer_mods, mlp_impl='native', use_cuda_attn=False, gemm_impl='torch',
                     lt_gelu_epilogue=False, attn_impl='native', fuse_attn_out=False, native_ops=None):
    """optimized.window_step with precomputed modulations; the last block computes only the newest row.

    fuse_attn_out (I29): the last block's attention + to_out as one fused narrow kernel where chosen.
    """
    mod, res, attend = O.RAW_OPS if native_ops is None else native_ops.OPS
    p = model.predictor
    x = project(p.transformer.input_proj, p.dropout(x + p.pos_embedding[:, :x.shape[1]]), gemm_impl)
    layers = p.transformer.layers
    for i, block in enumerate(layers[:-1]):
        sh, sc, ga, shf, scf, gaf = layer_mods[i]
        attn_out = window_attention(block.attn, mod(block.norm1(x), sh, sc), attend, use_cuda_attn, gemm_impl,
                                    attn_impl)
        x = res(x, ga, attn_out)
        x = res(x, gaf, feedforward(block.mlp, mod(block.norm2(x), shf, scf), mlp_impl, gemm_impl, lt_gelu_epilogue))
    block = layers[-1]
    sh, sc, ga, shf, scf, gaf = layer_mods[len(layers) - 1]
    attn = block.attn
    q, k, v = project(attn.to_qkv, attn.norm(mod(block.norm1(x), sh, sc)), gemm_impl).chunk(3, -1)
    # The newest query sees the whole window, so this is non-causal attention with one query.
    out = None
    if fuse_attn_out:
        keys = NG.split_keys(None, None, None, O.heads(attn, k), O.heads(attn, v))
        out = attn_out_fused(attn, O.heads(attn, q[:, -1:]), keys, gemm_impl)
    if out is None:
        if attn_impl == 'triton_split':
            value = CA2.attend_split(O.heads(attn, q[:, -1:]), None, None, None, O.heads(attn, k),
                                     O.heads(attn, v), False)
        else:
            value = O.single_query_attention(O.heads(attn, q[:, -1:]), O.heads(attn, k), O.heads(attn, v),
                                             attend, use_cuda_attn=use_cuda_attn)
        out = project(attn.to_out, value.transpose(1, 2).reshape(x.shape[0], 1, q.shape[-1]), gemm_impl)
    x = res(x[:, -1:], ga[:, -1:], out)
    h = mod(block.norm2(x), shf[:, -1:], scf[:, -1:])
    x = res(x, gaf[:, -1:], feedforward(block.mlp, h, mlp_impl, gemm_impl, lt_gelu_epilogue))
    x = project(p.transformer.output_proj, p.transformer.norm(x), gemm_impl)
    return predict_projection(model, x.reshape(-1, x.shape[-1]), gemm_impl).reshape(x.shape[0], 1, -1)


def fast_shared_window_step(model, x, parent_mods, child_mods, parent, mlp_impl='native', use_cuda_attn=False,
                            gemm_impl='torch', lt_gelu_epilogue=False, attn_impl='native'):
    """optimized.shared_window_step with precomputed modulations.

    x: [P, 3, D] parent windows. parent_mods: per-layer tuples of [P, 2, D] (window slots 0-1),
    child_mods: per-layer tuples of [N, 1, D] (each child's newest slot).
    """
    mod, res, attend = O.RAW_OPS
    p = model.predictor
    pos = p.pos_embedding[:, :3]
    hp = project(p.transformer.input_proj, p.dropout(x[:, :2] + pos[:, :2]), gemm_impl)
    hc = project(p.transformer.input_proj, p.dropout(x[:, 2:] + pos[:, 2:]), gemm_impl).index_select(0, parent)
    layers = p.transformer.layers
    for index, block in enumerate(layers):
        attn = block.attn
        last = index == len(layers) - 1
        psh, psc, pga, pshf, pscf, pgaf = parent_mods[index]
        sh, sc, ga, shf, scf, gaf = child_mods[index]
        parent_qkv = project(attn.to_qkv, attn.norm(mod(block.norm1(hp), psh, psc)), gemm_impl)
        qp, kp, vp = (O.heads(attn, t) for t in parent_qkv.chunk(3, -1))
        child_qkv = project(attn.to_qkv, attn.norm(mod(block.norm1(hc), sh, sc)), gemm_impl)
        q, k, v = (O.heads(attn, t) for t in child_qkv.chunk(3, -1))
        if attn_impl == 'triton_split':
            # Children read the parent slots in place (a_rows = parent); same output as the native path.
            if not last:
                value = CA2.attend_split(qp, None, None, None, kp, vp, True)
                out = project(attn.to_out, value.transpose(1, 2).reshape(hp.shape[0], 2, -1), gemm_impl)
                hp = res(hp, pga, out)
                parent_mlp = feedforward(block.mlp, mod(block.norm2(hp), pshf, pscf), mlp_impl, gemm_impl,
                                         lt_gelu_epilogue)
                hp = res(hp, pgaf, parent_mlp)
            value = CA2.attend_split(q, kp, vp, parent, k, v, False)
            hc = res(hc, ga, project(attn.to_out, value.transpose(1, 2).reshape(hc.shape[0], 1, -1), gemm_impl))
            hc = res(hc, gaf, feedforward(block.mlp, mod(block.norm2(hc), shf, scf), mlp_impl, gemm_impl,
                                          lt_gelu_epilogue))
            continue
        k = torch.cat((kp.index_select(0, parent), k), dim=2)
        v = torch.cat((vp.index_select(0, parent), v), dim=2)
        if not last:  # the final block's parent slots are only needed as keys/values
            value = O.short_attention(qp, kp, vp, True, attend, use_cuda_attn=use_cuda_attn)
            out = project(attn.to_out, value.transpose(1, 2).reshape(hp.shape[0], 2, -1), gemm_impl)
            hp = res(hp, pga, out)
            parent_mlp = feedforward(block.mlp, mod(block.norm2(hp), pshf, pscf), mlp_impl, gemm_impl,
                                     lt_gelu_epilogue)
            hp = res(hp, pgaf, parent_mlp)
        if not last:
            value = O.short_attention(q, k, v, False, attend, use_cuda_attn=use_cuda_attn)
        else:
            value = O.single_query_attention(q, k, v, attend, use_cuda_attn=use_cuda_attn)
        hc = res(hc, ga, project(attn.to_out, value.transpose(1, 2).reshape(hc.shape[0], 1, -1), gemm_impl))
        hc = res(hc, gaf, feedforward(block.mlp, mod(block.norm2(hc), shf, scf), mlp_impl, gemm_impl, lt_gelu_epilogue))
    hc = project(p.transformer.output_proj, p.transformer.norm(hc), gemm_impl)
    return predict_projection(model, hc.reshape(-1, hc.shape[-1]), gemm_impl).reshape(hc.shape[0], 1, -1)


def merge_rows(parent_rows, child_rows):
    """Parent rows [P, 2, W] and child rows [N, 1, W] -> one [P*2 + N, W] matrix, parents first."""
    width = parent_rows.shape[-1]
    flat_parents = parent_rows.reshape(-1, width)
    flat_children = child_rows.reshape(-1, width)
    return torch.cat((flat_parents, flat_children), dim=0)


def split_rows(rows, parent_count, child_count):
    """Undo merge_rows: [P*2 + N, W] -> (parent rows [P, 2, W], child rows [N, 1, W])."""
    width = rows.shape[-1]
    flat_parents, flat_children = torch.split(rows, [parent_count * 2, child_count], dim=0)
    parent_rows = flat_parents.reshape(parent_count, 2, width)
    child_rows = flat_children.reshape(child_count, 1, width)
    return parent_rows, child_rows


def fast_merged_shared_window_step(model, x, parent_mods, child_mods, parent, mlp_impl='native',
                                   use_cuda_attn=False, gemm_impl='torch', lt_gelu_epilogue=False,
                                   attn_impl='native', side_norm=False, fuse_partials=False, native_ops=None):
    """fast_shared_window_step with one GEMM per shared linear layer (I04). Same inputs and output.

    Before to_qkv, to_out and the MLP, the parent rows hp [P, 2, D] and child rows hc [N, 1, D] are
    merged into one [P*2 + N, D] matrix (merge_rows) and split back afterwards (split_rows). Small-M
    GEMMs have a large fixed cost, so one larger GEMM is cheaper than two. Each row is still computed on
    its own. The last block only merges to_qkv, because the parents only supply keys and values there.
    attn_impl 'triton_split' (I16): children read the parent K/V in place. With a ROW_MODES gemm mode
    (I17), both attentions are one attend_merged call that writes the merged to_out input directly.
    side_norm (I24): the LayerNorms before the merged GEMMs run per side and fuse into that side's kernel.
    fuse_partials (I28): the merged to_out / MLP down-projection partials are summed per side.
    """
    if fuse_partials and attn_impl != 'triton_split':
        raise ValueError(f"fuse_partials=True needs attn_impl='triton_split', got {attn_impl!r}")
    mod, res, attend = O.RAW_OPS if native_ops is None else native_ops.OPS
    p = model.predictor
    pos = p.pos_embedding[:, :3]
    hp = project(p.transformer.input_proj, p.dropout(x[:, :2] + pos[:, :2]), gemm_impl)
    hc = project(p.transformer.input_proj, p.dropout(x[:, 2:] + pos[:, 2:]), gemm_impl).index_select(0, parent)
    # Python ints: static under torch.compile(dynamic=False).
    parent_count = hp.shape[0]
    child_count = hc.shape[0]
    layers = p.transformer.layers
    for index, block in enumerate(layers):
        attn = block.attn
        last = index == len(layers) - 1
        psh, psc, pga, pshf, pscf, pgaf = parent_mods[index]
        sh, sc, ga, shf, scf, gaf = child_mods[index]

        # One to_qkv GEMM for both sides. attn.norm is a per-row LayerNorm, so it runs on the merged rows.
        parent_in = mod(block.norm1(hp), psh, psc)
        child_in = mod(block.norm1(hc), sh, sc)
        if side_norm:
            merged_in = merge_rows(attn.norm(parent_in), attn.norm(child_in))
        else:
            merged_in = attn.norm(merge_rows(parent_in, child_in))
        qkv = project(attn.to_qkv, merged_in, gemm_impl)
        parent_qkv, child_qkv = split_rows(qkv, parent_count, child_count)
        qp, kp, vp = (O.heads(attn, t) for t in parent_qkv.chunk(3, -1))
        q, k, v = (O.heads(attn, t) for t in child_qkv.chunk(3, -1))
        if attn_impl == 'triton_split':
            hp, hc = split_merged_block(block, hp, hc, qp, kp, vp, q, k, v, parent, parent_mods[index],
                                        child_mods[index], last, mlp_impl, gemm_impl, lt_gelu_epilogue,
                                        side_norm=side_norm, fuse_partials=fuse_partials)
            continue
        if native_ops is not None:
            child_value = native_ops.child_attention(q, kp, vp, k, v, parent)
        else:
            k = torch.cat((kp.index_select(0, parent), k), dim=2)
            v = torch.cat((vp.index_select(0, parent), v), dim=2)

        if last:
            # The final block's parent slots are only needed as keys/values: children only from here.
            value = (child_value if native_ops is not None else
                     O.single_query_attention(q, k, v, attend, use_cuda_attn=use_cuda_attn))
            hc = res(hc, ga, project(attn.to_out, value.transpose(1, 2).reshape(child_count, 1, -1), gemm_impl))
            child_mlp = feedforward(block.mlp, mod(block.norm2(hc), shf, scf), mlp_impl, gemm_impl,
                                    lt_gelu_epilogue)
            hc = res(hc, gaf, child_mlp)
            continue

        # Attention stays per side: parents causal over their 2 slots, children over parent K/V + their own.
        parent_value = O.short_attention(qp, kp, vp, True, attend, use_cuda_attn=use_cuda_attn)
        if native_ops is None:
            child_value = O.short_attention(q, k, v, False, attend, use_cuda_attn=use_cuda_attn)
        parent_value = parent_value.transpose(1, 2).reshape(parent_count, 2, -1)
        child_value = child_value.transpose(1, 2).reshape(child_count, 1, -1)

        # One to_out GEMM for both sides; each side keeps its own gate.
        out = project(attn.to_out, merge_rows(parent_value, child_value), gemm_impl)
        parent_out, child_out = split_rows(out, parent_count, child_count)
        hp = res(hp, pga, parent_out)
        hc = res(hc, ga, child_out)

        # One MLP call for both sides.
        parent_in = mod(block.norm2(hp), pshf, pscf)
        child_in = mod(block.norm2(hc), shf, scf)
        mlp_out = feedforward(block.mlp, merge_rows(parent_in, child_in), mlp_impl, gemm_impl, lt_gelu_epilogue)
        parent_out, child_out = split_rows(mlp_out, parent_count, child_count)
        hp = res(hp, pgaf, parent_out)
        hc = res(hc, gaf, child_out)
    hc = project(p.transformer.output_proj, p.transformer.norm(hc), gemm_impl)
    return predict_projection(model, hc.reshape(-1, hc.shape[-1]), gemm_impl).reshape(hc.shape[0], 1, -1)


# --------------------------------------------------------------------------------------------------
# Causal slot sharing in the plain window step (slot_share_window, I10)
# --------------------------------------------------------------------------------------------------

# (layout, batch_size, device string) -> {depth: (ancestor, representative)}. Keyed by plan contents,
# like _TABLE_CACHE. The maps only depend on the plan, not on the model.
_SLOT_MAP_CACHE = {}


def build_slot_share_maps(plan):
    """{depth: (ancestor, representative)} for every window depth where slot sharing saves rows.

    At window depth d, slot 0 holds the latent of timestep d-3 with the action of timestep d-2. Attention
    is causal, so slot 0 only depends on the node's depth-(d-2) ancestor. Sharing only pays off when
    depth d-2 has fewer nodes than depth d.
    ancestor: [N] int64, depth-d node -> its depth-(d-2) ancestor.
    representative: [U0] int64, depth-(d-2) node -> one depth-d node below it.
    """
    maps = {}
    for depth in range(3, len(plan.counts)):
        if plan.counts[depth - 2] >= plan.counts[depth]:
            continue
        # node -> its representative leaf -> that leaf's node at the other depth
        ancestor = plan.leaf_nodes[depth - 2].index_select(0, plan.representatives[depth])
        representative = plan.leaf_nodes[depth].index_select(0, plan.representatives[depth - 2])
        maps[depth] = (ancestor, representative)
    return maps


def get_slot_share_maps(plan):
    """Cached build_slot_share_maps(plan). Call it eagerly, outside torch.compile."""
    device = str(plan.representatives[0].device)
    key = (plan.layout, plan.batch_size, device)
    maps = _SLOT_MAP_CACHE.get(key)
    if maps is None:
        maps = build_slot_share_maps(plan)
        _SLOT_MAP_CACHE[key] = maps
    return maps


def check_slot_options(slot_share_window, hoisted):
    """slot_share_window needs hoisted conditioning (its slot-0 rows come from the hoisted table)."""
    if slot_share_window and not hoisted:
        raise ValueError('slot_share_window=True needs hoisted conditioning (hoist_conditioning=True)')


def slot_share_modulations(mods, tables, depth):
    """Slot-share rows: slot 0 (depth d-2 nodes, timestep d-2) -> tuples of [U0, 1, 192];
    slots 1-2 (depth d nodes, timesteps d-1, d) -> tuples of [N, 2, 192]."""
    slot0_rows = mods[depth - 2].unsqueeze(1)  # row i of mods[d-2] belongs to depth-(d-2) node i
    later_rows = gather_positions(mods, tables, depth, [depth - 1, depth])
    return layer_tuples(slot0_rows), layer_tuples(later_rows)


def merge_slot_rows(slot0_rows, later_rows):
    """Slot-0 rows [U0, 1, W] and slot-1/2 rows [N, 2, W] -> one [U0 + N*2, W] matrix, slot 0 first."""
    width = slot0_rows.shape[-1]
    flat_slot0 = slot0_rows.reshape(-1, width)
    flat_later = later_rows.reshape(-1, width)
    return torch.cat((flat_slot0, flat_later), dim=0)


def split_slot_rows(rows, slot0_count, node_count):
    """Undo merge_slot_rows: [U0 + N*2, W] -> (slot-0 rows [U0, 1, W], slot-1/2 rows [N, 2, W])."""
    width = rows.shape[-1]
    flat_slot0, flat_later = torch.split(rows, [slot0_count, node_count * 2], dim=0)
    slot0_rows = flat_slot0.reshape(slot0_count, 1, width)
    later_rows = flat_later.reshape(node_count, 2, width)
    return slot0_rows, later_rows


def slot_window_qkv(block, h0, h12, mods0, mods12, ancestor, gemm_impl):
    """One merged to_qkv GEMM for slot 0 and slots 1-2.

    Returns (slot-0 qkv [U0, 1, 3D], window qkv [N, 3, 3D]): each node's window is its ancestor's
    slot-0 row followed by its own slots 1-2.
    """
    mod = O.RAW_OPS[0]
    attn = block.attn
    sh0, sc0 = mods0[0], mods0[1]
    sh, sc = mods12[0], mods12[1]
    slot0_in = mod(block.norm1(h0), sh0, sc0)
    later_in = mod(block.norm1(h12), sh, sc)
    # attn.norm is a per-row LayerNorm, so it runs on the merged rows.
    qkv = project(attn.to_qkv, attn.norm(merge_slot_rows(slot0_in, later_in)), gemm_impl)
    qkv0, qkv12 = split_slot_rows(qkv, h0.shape[0], h12.shape[0])
    window_qkv = torch.cat((qkv0.index_select(0, ancestor), qkv12), dim=1)
    return qkv0, window_qkv


def split_merged_block(block, hp, hc, qp, kp, vp, q, k, v, parent, pmods, cmods, last, mlp_impl, gemm_impl,
                       lt_gelu_epilogue, side_norm=False, fuse_partials=False):
    """The rest of one merged shared-window block after to_qkv, using split attention (I16).

    Returns (hp, hc). Same math as the native branch of fast_merged_shared_window_step. With a ROW_MODES
    gemm mode (I17), both attentions are one attend_merged call. fuse_partials (I28): the merged to_out
    and MLP outputs are split as partials, so each side's residual kernel sums its own rows.
    """
    mod, res, _ = O.RAW_OPS
    attn = block.attn
    _, _, pga, pshf, pscf, pgaf = pmods
    _, _, ga, shf, scf, gaf = cmods
    parent_count = hp.shape[0]
    child_count = hc.shape[0]
    if last:
        # The final block's parent slots are only needed as keys/values: children only from here.
        value = CA2.attend_split(q, kp, vp, parent, k, v, False)
        hc = res(hc, ga, project(attn.to_out, value.transpose(1, 2).reshape(child_count, 1, -1), gemm_impl))
        child_mlp = feedforward(block.mlp, mod(block.norm2(hc), shf, scf), mlp_impl, gemm_impl, lt_gelu_epilogue)
        hc = res(hc, gaf, child_mlp)
        return hp, hc

    if gemm_impl in ROW_MODES:
        merged_value = CA2.attend_merged(qp, kp, vp, q, k, v, parent)
    else:
        parent_value = CA2.attend_split(qp, None, None, None, kp, vp, True)
        child_value = CA2.attend_split(q, kp, vp, parent, k, v, False)
        parent_value = parent_value.transpose(1, 2).reshape(parent_count, 2, -1)
        child_value = child_value.transpose(1, 2).reshape(child_count, 1, -1)
        merged_value = merge_rows(parent_value, child_value)

    # One to_out GEMM for both sides; each side keeps its own gate.
    if fuse_partials:
        # Each side sums its own rows of the K-slice partials inside its residual kernel.
        output = project_rows_output(attn.to_out, merged_value, gemm_impl)
        parent_out, child_out = split_output_rows(output, parent_count, child_count)
    else:
        out = project(attn.to_out, merged_value, gemm_impl)
        parent_out, child_out = split_rows(out, parent_count, child_count)
    hp = res(hp, pga, parent_out)
    hc = res(hc, ga, child_out)

    # One MLP call for both sides.
    parent_in = mod(block.norm2(hp), pshf, pscf)
    child_in = mod(block.norm2(hc), shf, scf)
    if fuse_partials:
        # Same MLP math as below; in these modes feedforward is its LayerNorm + feedforward_after_norm.
        if side_norm:
            merged_in = merge_rows(feedforward_norm(block.mlp, parent_in), feedforward_norm(block.mlp, child_in))
        else:
            merged_in = feedforward_norm(block.mlp, merge_rows(parent_in, child_in))
        output = feedforward_after_norm_rows_output(block.mlp, merged_in, gemm_impl)
        parent_out, child_out = split_output_rows(output, parent_count, child_count)
    else:
        if side_norm:
            # The FeedForward's LayerNorm per side (I24), then the rest of the MLP on the merged rows.
            merged_in = merge_rows(feedforward_norm(block.mlp, parent_in), feedforward_norm(block.mlp, child_in))
            mlp_out = feedforward_after_norm(block.mlp, merged_in, gemm_impl)
        else:
            mlp_out = feedforward(block.mlp, merge_rows(parent_in, child_in), mlp_impl, gemm_impl, lt_gelu_epilogue)
        parent_out, child_out = split_rows(mlp_out, parent_count, child_count)
    hp = res(hp, pgaf, parent_out)
    hc = res(hc, gaf, child_out)
    return hp, hc


# --------------------------------------------------------------------------------------------------
# Merged residual stream in the merged shared-window step (merged_stream, I32)
# --------------------------------------------------------------------------------------------------

def check_merged_stream_options(merged_stream, merge_shared_window, attn_impl, fuse_partials, flat_mod_gather):
    """merged_stream (I32) needs merge_shared_window, attn_impl='triton_split', fuse_partials and
    flat_mod_gather (its modulation rows come from the single hoisted table).
    """
    if not merged_stream:
        return
    if not merge_shared_window:
        raise ValueError('merged_stream=True needs merge_shared_window=True')
    if attn_impl != 'triton_split':
        raise ValueError(f"merged_stream=True needs attn_impl='triton_split', got {attn_impl!r}")
    if not fuse_partials:
        raise ValueError('merged_stream=True needs fuse_partials=True')
    if not flat_mod_gather:
        raise ValueError('merged_stream=True needs flat_mod_gather=True')


def merged_stream_modulations(table, gather, depth):
    """Per layer, six [P*2 + N, 192] modulation chunks in merged row order.

    The parents' two slots come first (node-major), then the children. They are gathered with ONE
    index_select of FlatGather.merged[depth].
    """
    rows = table.index_select(0, gather.merged[depth])   # [P*2 + N, layers, 6, 192]
    return merged_layer_tuples(rows)


def merged_layer_tuples(rows):
    """rows [M, layers, 6, 192] -> per layer a tuple of six [M, 192] chunks (views)."""
    out = []
    for layer in range(rows.shape[1]):
        chunks = []
        for k in range(CHUNKS):
            chunks.append(rows[:, layer, k])
        out.append(tuple(chunks))
    return out


def mods_merged_stream_modulations(mods, tables, depth):
    """merged_stream_modulations built from the mods list instead of one table.

    Used by chunk_conditioning group steps, whose rows come from two places. Same rows in the same order
    as FlatGather.merged[depth].
    """
    parent_rows = gather_positions(mods, tables, depth - 1, [depth - 2, depth - 1])   # [P, 2, layers, 6, 192]
    parent_rows = parent_rows.reshape(-1, parent_rows.shape[2], parent_rows.shape[3], parent_rows.shape[4])
    rows = torch.cat((parent_rows, mods[depth]), dim=0)   # [P*2 + N, layers, 6, 192]
    return merged_layer_tuples(rows)


def child_chunk(chunk, parent_rows, child_count):
    """The child rows of a merged [P*2 + N, W] chunk as [N, 1, W] (a view)."""
    return chunk[parent_rows:].reshape(child_count, 1, -1)


def fast_merged_stream_step(model, x, merged_mods, parent, gemm_impl, mlp_impl='native', lt_gelu_epilogue=False,
                            l2_drop=False):
    """fast_merged_shared_window_step with ONE merged residual stream (I32). Returns pred [N, 1, D].

    h = merge_rows(hp, hc) is the residual stream [P*2 + N, D] for the whole step, and merged_mods holds
    the modulation rows in the same order. So each residual + LayerNorm is one kernel over all rows
    instead of one per side. Attention stays per side (one attend_merged call). In the last block only
    the children continue, as in split_merged_block. Per-row math matches fast_merged_shared_window_step.
    l2_drop: drop each block's QKV output, attention output, to_out partials, MLP hidden and partials
    from L2 right after their last reader. Only discard calls are added; the ops and order are unchanged.
    """
    mod, res, _ = O.RAW_OPS
    p = model.predictor
    pos = p.pos_embedding[:, :3]
    hp = project(p.transformer.input_proj, p.dropout(x[:, :2] + pos[:, :2]), gemm_impl)
    hc = project(p.transformer.input_proj, p.dropout(x[:, 2:] + pos[:, 2:]), gemm_impl).index_select(0, parent)
    # Python ints: static under torch.compile(dynamic=False).
    parent_count = hp.shape[0]
    child_count = hc.shape[0]
    parent_rows = parent_count * 2
    h = merge_rows(hp, hc)   # [P*2 + N, D]
    layers = p.transformer.layers
    last_index = len(layers) - 1
    dead = new_dead(l2_drop)
    for index in range(last_index):
        block = layers[index]
        attn = block.attn
        sh, sc, ga, shf, scf, gaf = merged_mods[index]
        merged_in = attn.norm(mod(block.norm1(h), sh, sc))
        drop_dead(dead, [merged_in], 'd4.mlp')   # previous block's MLP hidden / partials
        qkv = project(attn.to_qkv, merged_in, gemm_impl)
        parent_qkv, child_qkv = split_rows(qkv, parent_count, child_count)
        qp, kp, vp = (O.heads(attn, t) for t in parent_qkv.chunk(3, -1))
        q, k, v = (O.heads(attn, t) for t in child_qkv.chunk(3, -1))
        merged_value = CA2.attend_merged(qp, kp, vp, q, k, v, parent)
        if l2_drop:
            drop_l2(qkv, [merged_value], 'd4.qkv')   # every view of qkv is only read by attend_merged
        output = project_rows_output(attn.to_out, merged_value, gemm_impl)
        h = res(h, ga, output.total())
        merged_in = feedforward_norm(block.mlp, mod(block.norm2(h), shf, scf))
        if l2_drop:
            # to_out read merged_value, the residual summed the partials, and merged_in comes from it.
            drop_l2(merged_value, [merged_in], 'd4.value')
            drop_partials(output, [merged_in], 'd4.to_out.partials')
        output = feedforward_after_norm_rows_output(block.mlp, merged_in, gemm_impl, dead=dead)
        h = res(h, gaf, output.total())
        if l2_drop and output.partials is not None:
            dead.append(('partials', output.partials))   # dropped with the hidden after the next LayerNorm

    # The last block: to_qkv on the merged rows (the children need the parents' keys / values), then children only.
    block = layers[last_index]
    attn = block.attn
    sh, sc, ga, shf, scf, gaf = merged_mods[last_index]
    merged_in = attn.norm(mod(block.norm1(h), sh, sc))
    drop_dead(dead, [merged_in], 'd4.mlp')   # previous block's MLP hidden / partials
    qkv = project(attn.to_qkv, merged_in, gemm_impl)
    parent_qkv, child_qkv = split_rows(qkv, parent_count, child_count)
    _, kp, vp = (O.heads(attn, t) for t in parent_qkv.chunk(3, -1))
    q, k, v = (O.heads(attn, t) for t in child_qkv.chunk(3, -1))
    hc = child_chunk(h, parent_rows, child_count)
    ga = child_chunk(ga, parent_rows, child_count)
    shf = child_chunk(shf, parent_rows, child_count)
    scf = child_chunk(scf, parent_rows, child_count)
    gaf = child_chunk(gaf, parent_rows, child_count)
    value = CA2.attend_split(q, kp, vp, parent, k, v, False)
    if l2_drop:
        drop_l2(qkv, [value], 'd4.last.qkv')   # the parents' K/V and the children's Q/K/V views end here
    value_rows = value.transpose(1, 2).reshape(child_count, 1, -1)
    hc = res(hc, ga, project(attn.to_out, value_rows, gemm_impl, dead=dead))
    ff_in = mod(block.norm2(hc), shf, scf)
    if l2_drop:
        # value_rows and the to_out partials, after the MLP's LayerNorm.
        child_mlp = feedforward_dropping(block.mlp, ff_in, gemm_impl, dead, [('value', value_rows)], 'd4.last')
    else:
        child_mlp = feedforward(block.mlp, ff_in, mlp_impl, gemm_impl, lt_gelu_epilogue)
    hc = res(hc, gaf, child_mlp)
    final_in = p.transformer.norm(hc)
    drop_dead(dead, [final_in], 'd4.last.mlp')   # last block's MLP hidden / partials
    hc = project(p.transformer.output_proj, final_in, gemm_impl)
    return predict_projection(model, hc.reshape(-1, hc.shape[-1]), gemm_impl).reshape(hc.shape[0], 1, -1)


def fast_slot_window_step(model, x, slot0_mods, later_mods, ancestor, representative, mlp_impl='native',
                          use_cuda_attn=False, gemm_impl='torch', lt_gelu_epilogue=False, attn_impl='native'):
    """fast_window_step with window slot 0 computed once per depth-(d-2) ancestor (I10). Same output.

    x: [N, 3, D] windows of the depth-d nodes. slot0_mods: per-layer tuples of [U0, 1, D], one row per
    depth-(d-2) node. later_mods: per-layer tuples of [N, 2, D] for slots 1-2. ancestor: [N] maps a
    depth-d node to its slot-0 row; representative: [U0] maps a slot-0 row to one depth-d node below it.
    Every linear layer runs once on the merged [U0 + N*2, D] rows, slot 0 first. Slot 0 only attends to
    itself, so its attention output is its own value. Slots 1-2 attend causally over the gathered slot 0
    plus their own slots. The last block only needs slot 2's output row.
    With attn_impl 'triton_split', slot 0 is still gathered with index_select + cat: attend_split's
    causal mask assumes the queries start at key 0, so slot 0 cannot be passed as an in-place part.
    """
    mod, res, attend = O.RAW_OPS
    p = model.predictor
    pos = p.pos_embedding[:, :3]
    slot0_x = x[:, :1].index_select(0, representative)
    slot0_in = p.dropout(slot0_x + pos[:, :1])
    later_in = p.dropout(x[:, 1:] + pos[:, 1:])
    # Python ints: static under torch.compile(dynamic=False).
    slot0_count = slot0_in.shape[0]
    node_count = later_in.shape[0]
    h = project(p.transformer.input_proj, merge_slot_rows(slot0_in, later_in), gemm_impl)
    h0, h12 = split_slot_rows(h, slot0_count, node_count)
    layers = p.transformer.layers
    for index, block in enumerate(layers[:-1]):
        attn = block.attn
        _, _, ga0, shf0, scf0, gaf0 = slot0_mods[index]  # shift / scale are used in slot_window_qkv
        _, _, ga, shf, scf, gaf = later_mods[index]
        qkv0, window_qkv = slot_window_qkv(block, h0, h12, slot0_mods[index], later_mods[index],
                                           ancestor, gemm_impl)

        # Slot 0 attends only to itself: its softmax weight is exactly 1, so its output is its value.
        value0 = qkv0.chunk(3, -1)[2]
        # Slots 1-2: causal attention over the 3-slot window; the slot-0 query row is dropped.
        q, k, v = (O.heads(attn, t) for t in window_qkv.chunk(3, -1))
        if attn_impl == 'triton_split':
            value = CA2.attend_split(q, None, None, None, k, v, True)
        else:
            value = O.short_attention(q, k, v, True, attend, use_cuda_attn=use_cuda_attn)
        value12 = value.transpose(1, 2).reshape(node_count, 3, -1)[:, 1:]

        # One to_out GEMM for both sides; each side keeps its own gate.
        out = project(attn.to_out, merge_slot_rows(value0, value12), gemm_impl)
        out0, out12 = split_slot_rows(out, slot0_count, node_count)
        h0 = res(h0, ga0, out0)
        h12 = res(h12, ga, out12)

        # One MLP call for both sides.
        mlp_in0 = mod(block.norm2(h0), shf0, scf0)
        mlp_in12 = mod(block.norm2(h12), shf, scf)
        mlp_out = feedforward(block.mlp, merge_slot_rows(mlp_in0, mlp_in12), mlp_impl, gemm_impl,
                              lt_gelu_epilogue)
        out0, out12 = split_slot_rows(mlp_out, slot0_count, node_count)
        h0 = res(h0, gaf0, out0)
        h12 = res(h12, gaf, out12)

    last = len(layers) - 1
    block = layers[last]
    attn = block.attn
    _, _, ga, shf, scf, gaf = later_mods[last]
    _, window_qkv = slot_window_qkv(block, h0, h12, slot0_mods[last], later_mods[last], ancestor, gemm_impl)
    q, k, v = window_qkv.chunk(3, -1)
    # Slot 2's query sees the whole window, so this is non-causal attention with one query.
    if attn_impl == 'triton_split':
        value = CA2.attend_split(O.heads(attn, q[:, 2:]), None, None, None, O.heads(attn, k), O.heads(attn, v),
                                 False)
    else:
        value = O.single_query_attention(O.heads(attn, q[:, 2:]), O.heads(attn, k), O.heads(attn, v),
                                         attend, use_cuda_attn=use_cuda_attn)
    out = project(attn.to_out, value.transpose(1, 2).reshape(node_count, 1, -1), gemm_impl)
    hc = res(h12[:, 1:], ga[:, 1:], out)
    mlp_in = mod(block.norm2(hc), shf[:, 1:], scf[:, 1:])
    hc = res(hc, gaf[:, 1:], feedforward(block.mlp, mlp_in, mlp_impl, gemm_impl, lt_gelu_epilogue))
    hc = project(p.transformer.output_proj, p.transformer.norm(hc), gemm_impl)
    return predict_projection(model, hc.reshape(-1, hc.shape[-1]), gemm_impl).reshape(node_count, 1, -1)


# --------------------------------------------------------------------------------------------------
# Root-group chunking of the wide depths (wide_chunk_roots, T02)
# --------------------------------------------------------------------------------------------------

def check_chunk_int(name, value):
    """`value` must be an int >= 0 (bool is rejected)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f'{name} must be an int >= 0, got {value!r}')
    if value < 0:
        raise ValueError(f'{name} must be an int >= 0, got {value!r}')


def check_chunk_options(wide_chunk_roots, wide_chunk_min_depth, hoisted, mlp_impl='native',
                        prefix_impl='native', slot_share_window=False, overlap_conditioning=False):
    """wide_chunk_roots (T02) needs hoisted conditioning, the native MLP and prefix paths and no
    overlap_conditioning. Both options must be ints >= 0; wide_chunk_roots=0 is off.

    Every other per-step option works with chunking and needs no check here: each group runs the same
    step on its own contiguous rows, using the index maps of the g-root plan. A group's GEMMs have the
    group's row count, and the runner records and tunes those shapes. slot_share_window is kept as an
    argument so the callers stay unchanged.
    """
    check_chunk_int('wide_chunk_roots', wide_chunk_roots)
    check_chunk_int('wide_chunk_min_depth', wide_chunk_min_depth)
    if wide_chunk_roots == 0:
        return
    if not hoisted:
        raise ValueError('wide_chunk_roots > 0 needs hoisted conditioning (hoist_conditioning=True)')
    if mlp_impl != 'native':
        raise ValueError(f"wide_chunk_roots > 0 needs mlp_impl='native', got {mlp_impl!r}")
    if prefix_impl != 'native':
        raise ValueError(f"wide_chunk_roots > 0 needs prefix_impl='native', got {prefix_impl!r}")
    if overlap_conditioning:
        raise ValueError('wide_chunk_roots > 0 does not support overlap_conditioning=True')


def chunk_group_count(batch_size, wide_chunk_roots):
    """Number of sequential root groups of a chunked depth. 1 means no chunking (option off, or R <= g).

    Raises ValueError when g = wide_chunk_roots does not divide R = batch_size (and R > g).
    """
    if wide_chunk_roots == 0:
        return 1
    if batch_size <= wide_chunk_roots:
        return 1
    if batch_size % wide_chunk_roots != 0:
        raise ValueError(f'wide_chunk_roots={wide_chunk_roots} must divide the batch size, '
                         f'got batch size {batch_size}')
    return batch_size // wide_chunk_roots


def get_chunk_plan(plan, wide_chunk_roots):
    """The tree plan of one root group: the same layout and device as `plan`, batch size g.

    Every root has the same layout, so these index maps are the same for every group, and they point
    into the group's own rows. Call it eagerly, outside torch.compile (like tree_plan).
    """
    device = str(plan.representatives[0].device)
    return O.tree_plan(plan.layout, device, batch_size=wide_chunk_roots)


def group_rows(rows, group, group_count):
    """Group `group` of `group_count` equal, contiguous row blocks of `rows` (dim 0).

    Every per-depth row tensor is root-major, so the rows of consecutive roots are one block.
    """
    size = rows.shape[0] // group_count
    start = group * size
    return rows[start:start + size]


def group_cache_entry(entry, group, group_count):
    """One layer's cache rows for a group: a (k, v) pair of slices, or a slice of a K|V slot buffer."""
    if isinstance(entry, torch.Tensor):
        return group_rows(entry, group, group_count)
    k, v = entry
    return (group_rows(k, group, group_count), group_rows(v, group, group_count))


def group_cache(cache, group, group_count):
    """The rows of one group in every layer's cache entry, or None when there is no cache.

    An entry is a (k, v) pair or one K|V slot buffer [N, P, 2*inner]. With window_ahead the cache
    between depths 1 and 3 is a dict ('prefix' / 'slot0' / 'slot1'), sliced value by value.
    """
    if cache is None:
        return None
    if isinstance(cache, dict):
        out = {}
        for name, value in cache.items():
            out[name] = group_cache(value, group, group_count)
        return out
    out = []
    for entry in cache:
        out.append(group_cache_entry(entry, group, group_count))
    return out


def concat_caches(caches):
    """Per-group caches -> one per-layer list in group order, or None when the step has no cache.

    (k, v) pairs are concatenated pairwise, K|V slot buffers directly, and window_ahead dicts per value.
    """
    if caches[0] is None:
        return None
    if isinstance(caches[0], dict):
        out = {}
        for name in caches[0]:
            values = []
            for cache in caches:
                values.append(cache[name])
            out[name] = concat_caches(values)
        return out
    out = []
    for layer in range(len(caches[0])):
        if isinstance(caches[0][layer], torch.Tensor):
            buffers = []
            for cache in caches:
                buffers.append(cache[layer])
            out.append(torch.cat(buffers, dim=0))
            continue
        keys = []
        values = []
        for cache in caches:
            keys.append(cache[layer][0])
            values.append(cache[layer][1])
        out.append((torch.cat(keys, dim=0), torch.cat(values, dim=0)))
    return out


class GroupFlatGather:
    """FlatGather indices of one root group, as slices of the full plan's indices.

    The indices are node-major and nodes are root-major, so a group's indices are one contiguous block.
    They index the FULL hoisted table, so no per-group copy of the table is needed. merged[d] is the
    group's parent block followed by its child block.
    """

    def __init__(self, gather, group, group_count):
        self.window = {}
        self.parents = {}
        self.merged = {}
        for depth, index in gather.window.items():
            self.window[depth] = group_rows(index, group, group_count)
        for depth, index in gather.parents.items():
            self.parents[depth] = group_rows(index, group, group_count)
        # merged[d] is all parent rows, then all child rows. Both parts are root-major, so the group's rows are one
        # block of each part, in merge_rows order.
        for depth, index in gather.merged.items():
            parent_count = gather.parents[depth].shape[0]
            parent_part = group_rows(index[:parent_count], group, group_count)
            child_part = group_rows(index[parent_count:], group, group_count)
            self.merged[depth] = torch.cat((parent_part, child_part), dim=0)


def get_group_flat_gathers(gather, group_count):
    """[GroupFlatGather of group 0, 1, ...] of a FlatGather, cached on it. Call it eagerly, outside torch.compile."""
    groups = gather.groups.get(group_count)
    if groups is None:
        groups = []
        for group in range(group_count):
            groups.append(GroupFlatGather(gather, group, group_count))
        gather.groups[group_count] = groups
    return groups


# --------------------------------------------------------------------------------------------------
# Per-depth root-group sizes (chunk_roots_by_depth)
# --------------------------------------------------------------------------------------------------

def check_chunk_roots_by_depth(chunk_roots_by_depth, wide_chunk_roots=0, hoisted=True, mlp_impl='native',
                               prefix_impl='native', overlap_conditioning=False, chunk_conditioning=False):
    """chunk_roots_by_depth is None (off) or a non-empty tuple of (depth, g) pairs, e.g. ((2, 16), (4, 4)).

    A listed depth runs as R / g sequential groups of g roots; an unlisted depth runs over all R roots.
    Each depth may appear once, with depth >= 0 and g >= 1. It replaces wide_chunk_roots, so the two do
    not combine. Like wide_chunk_roots it needs hoisted conditioning, the native MLP and prefix paths and
    no overlap_conditioning. chunk_conditioning is rejected because it assumes one group size for all
    chunked depths.
    """
    if chunk_roots_by_depth is None:
        return
    if not isinstance(chunk_roots_by_depth, tuple) or len(chunk_roots_by_depth) == 0:
        raise ValueError(f'chunk_roots_by_depth must be None or a non-empty tuple of (depth, g) pairs, '
                         f'got {chunk_roots_by_depth!r}')
    seen = set()
    for pair in chunk_roots_by_depth:
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError(f'chunk_roots_by_depth entries must be (depth, g) pairs, got {pair!r}')
        depth, roots = pair
        check_chunk_int('chunk_roots_by_depth depth', depth)
        check_chunk_int('chunk_roots_by_depth group size g', roots)
        if roots == 0:
            raise ValueError(f'chunk_roots_by_depth group size g must be >= 1, got {pair!r}')
        if depth in seen:
            raise ValueError(f'chunk_roots_by_depth lists depth {depth} twice: {chunk_roots_by_depth!r}')
        seen.add(depth)
    if wide_chunk_roots != 0:
        raise ValueError('chunk_roots_by_depth does not combine with wide_chunk_roots > 0 (it replaces '
                         f'wide_chunk_roots / wide_chunk_min_depth), got wide_chunk_roots={wide_chunk_roots!r}')
    if not hoisted:
        raise ValueError('chunk_roots_by_depth needs hoisted conditioning (hoist_conditioning=True)')
    if mlp_impl != 'native':
        raise ValueError(f"chunk_roots_by_depth needs mlp_impl='native', got {mlp_impl!r}")
    if prefix_impl != 'native':
        raise ValueError(f"chunk_roots_by_depth needs prefix_impl='native', got {prefix_impl!r}")
    if overlap_conditioning:
        raise ValueError('chunk_roots_by_depth does not support overlap_conditioning=True')
    if chunk_conditioning:
        raise ValueError('chunk_roots_by_depth does not combine with chunk_conditioning=True (T21 keeps one group '
                         'size for every chunked depth)')


def depth_chunk_roots(chunk_roots_by_depth, batch_size, depth_count):
    """The group size of every depth for batch size R: [g of depth 0, 1, ...], 0 = unchunked.

    An unlisted depth, or one with g >= R, is unchunked. Raises ValueError if a listed depth is outside
    the tree or a g < R does not divide R. Call check_chunk_roots_by_depth first.
    """
    roots = [0] * depth_count
    for depth, g in chunk_roots_by_depth:
        if depth >= depth_count:
            raise ValueError(f'chunk_roots_by_depth: depth {depth} is not a depth of the tree '
                             f'(0 .. {depth_count - 1})')
        if g >= batch_size:
            continue
        if batch_size % g != 0:
            raise ValueError(f'chunk_roots_by_depth: g={g} of depth {depth} must divide the batch size, '
                             f'got batch size {batch_size}')
        roots[depth] = g
    return roots


def get_depth_chunk_parts(model, plan, roots, slot_share_window=False, flat_gather=None):
    """Eager pieces for every group size in `roots`: g -> dict(chunk_plan, chunk_tables,
    chunk_slot_maps, chunk_flat_gathers). Depths with the same g share them. Call it outside torch.compile.
    """
    parts = {}
    for g in roots:
        if g == 0 or g in parts:
            continue
        chunk_plan = get_chunk_plan(plan, g)
        chunk_tables = get_conditioning_tables(model, chunk_plan)
        chunk_slot_maps = None
        if slot_share_window:
            chunk_slot_maps = get_slot_share_maps(chunk_plan)
        chunk_flat_gathers = None
        if flat_gather is not None:
            chunk_flat_gathers = get_group_flat_gathers(flat_gather, plan.batch_size // g)
        parts[g] = dict(chunk_plan=chunk_plan, chunk_tables=chunk_tables, chunk_slot_maps=chunk_slot_maps,
                        chunk_flat_gathers=chunk_flat_gathers)
    return parts


def depth_chunk_options(roots, depth, parts):
    """The chunking keyword arguments of rollout_fast_depth at one depth.

    g becomes wide_chunk_roots (0 = unchunked) and wide_chunk_min_depth = depth, so only this depth runs
    in groups, with the pieces of that g from `parts`.
    """
    g = roots[depth]
    if g == 0:
        return dict(wide_chunk_roots=0, wide_chunk_min_depth=depth, chunk_plan=None, chunk_tables=None,
                    chunk_slot_maps=None, chunk_flat_gathers=None)
    if g not in parts:
        raise ValueError(f'depth_chunk_parts has no pieces for g={g} (depth {depth}); build them with '
                         'get_depth_chunk_parts')
    options = dict(wide_chunk_roots=g, wide_chunk_min_depth=depth)
    options.update(parts[g])
    return options


# --------------------------------------------------------------------------------------------------
# Chunked conditioning (chunk_conditioning): rows read only by chunked depths are built per root group
# --------------------------------------------------------------------------------------------------

def check_chunk_conditioning_options(chunk_conditioning, wide_chunk_roots, hoisted, overlap_conditioning=False):
    """chunk_conditioning builds hoisted rows inside the root-group loop.

    Depth d reads only timesteps d-2 .. d, so the rows of timesteps >= wide_chunk_min_depth are read only
    by chunked depths. Each group builds them right before its step, so they are still in L2 when read.
    Needs wide_chunk_roots > 0, hoisted conditioning and no overlap_conditioning.
    """
    if not chunk_conditioning:
        return
    if not hoisted:
        raise ValueError('chunk_conditioning=True needs hoisted conditioning (hoist_conditioning=True)')
    if isinstance(wide_chunk_roots, bool) or not isinstance(wide_chunk_roots, int) or wide_chunk_roots <= 0:
        raise ValueError(f'chunk_conditioning=True needs wide_chunk_roots > 0, got {wide_chunk_roots!r}')
    if overlap_conditioning:
        raise ValueError('chunk_conditioning=True does not combine with overlap_conditioning=True')


def upfront_timesteps(depth_count, wide_chunk_min_depth):
    """Timesteps built up front: 0 .. d0-1 (each read by its own unchunked depth)."""
    return list(range(min(wide_chunk_min_depth, depth_count)))


def group_timesteps(depth_count, wide_chunk_min_depth):
    """Timesteps built per root group: d0 .. T-1 (read only by chunked depths)."""
    return list(range(min(wide_chunk_min_depth, depth_count), depth_count))


def upfront_conditioning(model, acts, plan, tables, timesteps, gemm_impl='torch', narrow_mode=None, cond_lt=False,
                         l2_drop=False):
    """The hoisted table of only `timesteps` (0 .. k-1) and a mods list with None for the others.

    FlatGather offsets of the kept rows are unchanged. Returns (table, or None if no timesteps, mods).
    """
    mods = [None] * len(plan.counts)
    if len(timesteps) == 0:
        return None, mods
    table = hoisted_table(model, acts, plan, tables, gemm_impl, narrow_mode, cond_lt, timesteps=timesteps,
                          l2_drop=l2_drop)
    counts = []
    for t in timesteps:
        counts.append(tables.unique_counts[t])
    parts = torch.split(table, counts, dim=0)
    for t, rows in zip(timesteps, parts):
        mods[t] = rows
    return table, mods


def group_conditioning(model, group_acts, chunk_plan, chunk_tables, timesteps, gemm_impl='torch', narrow_mode=None,
                       cond_lt=False, l2_drop=False):
    """One root group's hoisted rows of `timesteps`: a list with one [U_t, layers, 6, 192] entry each.

    The g-root plan's representatives index the group's own action rows. Same per-row math as
    hoisted_table; only the GEMM M differs.
    """
    table = hoisted_table(model, group_acts, chunk_plan, chunk_tables, gemm_impl, narrow_mode, cond_lt,
                          timesteps=timesteps, l2_drop=l2_drop)
    counts = []
    for t in timesteps:
        counts.append(chunk_tables.unique_counts[t])
    return list(torch.split(table, counts, dim=0))


def new_group_conditioning(group_count, depth_count):
    """Per-round store of the per-group rows: store[group][t], None until built."""
    store = []
    for _ in range(group_count):
        store.append([None] * depth_count)
    return store


def missing_group_timesteps(store_row, depth, first_timestep):
    """Timesteps >= first_timestep that `depth` reads (d-2 .. d) and the group has not built yet.

    In rollout_fast only timestep `depth` is missing.
    """
    missing = []
    for t in range(max(first_timestep, depth - 2), depth + 1):
        if store_row[t] is None:
            missing.append(t)
    return missing


def fill_group_conditioning(model, group_acts, depth, chunk_plan, chunk_tables, store_row, cond_options):
    """Build and store one group's missing rows for `depth`, right before its step.

    cond_options: gemm_impl, narrow_mode, cond_lt, first_timestep (d0) and optionally l2_drop.
    """
    missing = missing_group_timesteps(store_row, depth, cond_options['first_timestep'])
    if len(missing) == 0:
        return
    rows = group_conditioning(model, group_acts, chunk_plan, chunk_tables, missing,
                              gemm_impl=cond_options['gemm_impl'], narrow_mode=cond_options['narrow_mode'],
                              cond_lt=cond_options['cond_lt'], l2_drop=cond_options.get('l2_drop', False))
    for t, part in zip(missing, rows):
        store_row[t] = part


def chunked_rollout_depth(model, x, cache, acts, depth, mods, chunk_plan, chunk_tables, group_count,
                          step_options, group_gathers=None, group_cond=None, cond_options=None):
    """rollout_fast_depth at one depth as `group_count` sequential groups of consecutive roots (T02).

    Each group's rows of x, the cache, every mods[t] and acts are sliced out, the step runs on them with
    the g-root plan (chunk_plan / chunk_tables), and the outputs are concatenated in root order.
    step_options: the rollout_fast_depth keyword arguments of the step (chunking is off inside).
    group_gathers: one GroupFlatGather per group, passed as that group's flat_gather.
    group_cond: the per-group conditioning store (chunk_conditioning). Each group builds its missing
    rows right before its step and then gathers from its mods list.
    Returns the new (x, cache, pred), like rollout_fast_depth.
    """
    if group_gathers is not None and len(group_gathers) != group_count:
        raise ValueError(f'chunked_rollout_depth: {len(group_gathers)} group gathers for {group_count} groups')
    if group_cond is not None and len(group_cond) != group_count:
        raise ValueError(f'chunked_rollout_depth: {len(group_cond)} conditioning stores for {group_count} groups')
    xs = []
    caches = []
    preds = []
    for group in range(group_count):
        group_x = group_rows(x, group, group_count)
        group_kv = group_cache(cache, group, group_count)
        group_acts = group_rows(acts, group, group_count)
        group_mods = []
        for rows in mods:
            if rows is None:
                group_mods.append(None)  # a timestep built per group
            else:
                group_mods.append(group_rows(rows, group, group_count))
        options = step_options
        if group_cond is not None:
            # Build this group's rows right before its step, so they are still in L2 when it reads them.
            store_row = group_cond[group]
            fill_group_conditioning(model, group_acts, depth, chunk_plan, chunk_tables, store_row, cond_options)
            for t, rows in enumerate(store_row):
                if rows is not None:
                    group_mods[t] = rows
            options = dict(step_options, mod_table=None, flat_gather=None)
        elif group_gathers is not None:
            options = dict(step_options, flat_gather=group_gathers[group])
        out_x, out_cache, out_pred = rollout_fast_depth(model, group_x, group_kv, group_acts, depth, chunk_plan,
                                                        mods=group_mods, tables=chunk_tables, **options)
        xs.append(out_x)
        caches.append(out_cache)
        preds.append(out_pred)
    x = torch.cat(xs, dim=0)
    pred = torch.cat(preds, dim=0)
    return x, concat_caches(caches), pred


# --------------------------------------------------------------------------------------------------
# Window ahead (window_ahead, I38): the depth-3 window's slots 0 and 1 run one and two depths early
# --------------------------------------------------------------------------------------------------

def check_window_ahead_options(window_ahead, hoisted, d0_shortcut, kv_slots, d2_three_part, attn_impl,
                               prefix_impl='native', slot_share_window=False, fuse_attn_out=False,
                               lt_gelu_epilogue=False):
    """window_ahead (I38) replaces the prefix steps at positions 1-2 and the plain depth-3 window step.

    It builds on the prefix path with hoisted conditioning, d0_shortcut, kv_slots + d2_three_part (whose
    K|V row buffers it reads in place) and attn_impl='triton_split'.
    """
    if not window_ahead:
        return
    if not hoisted:
        raise ValueError('window_ahead=True needs hoisted conditioning (hoist_conditioning=True)')
    if not d0_shortcut:
        raise ValueError('window_ahead=True needs d0_shortcut=True')
    if not kv_slots or not d2_three_part:
        raise ValueError('window_ahead=True needs kv_slots=True and d2_three_part=True')
    if attn_impl != 'triton_split':
        raise ValueError(f"window_ahead=True needs attn_impl='triton_split', got {attn_impl!r}")
    if prefix_impl != 'native':
        raise ValueError(f"window_ahead=True needs prefix_impl='native', got {prefix_impl!r}")
    if slot_share_window:
        raise ValueError('window_ahead=True does not combine with slot_share_window=True')
    if fuse_attn_out:
        raise ValueError('window_ahead=True does not combine with fuse_attn_out=True')
    if lt_gelu_epilogue:
        raise ValueError('window_ahead=True does not combine with lt_gelu_epilogue=True')


def check_window_ahead_plan(plan):
    """The tree shape window_ahead needs: 5 depths, no branch at depths 1 and 3, a branch at depth 2 (layout
    'late'). Then a depth-3 node is a depth-2 node, and its depth-1 ancestor is plan.parents[2] of it."""
    if len(plan.counts) != 5:
        raise ValueError(f'window_ahead needs 5 depths, got {len(plan.counts)}')
    if plan.parents[1] is not None or plan.parents[3] is not None:
        raise ValueError(f'window_ahead needs no branch at depths 1 and 3 (layout {plan.layout!r})')
    if plan.parents[2] is None:
        raise ValueError(f'window_ahead needs a branch at depth 2 (layout {plan.layout!r})')


def window_ahead_parts(attn, position, prefix_cache, layer, cache_rows, k, v):
    """Key parts for the prefix rows (group A) at position 1 or 2, in kv_slots + d2_three_part order.

    Position 1: [position 0's K|V rows, own]. Position 2: [position 0's, position 1's (both gathered by
    cache_rows), own]. prefix_cache: the previous position's prefix entries, per layer.
    """
    if position == 1:
        cache_k, cache_v = slot_heads(attn, prefix_cache[layer])
        return [(cache_k, cache_v, cache_rows), (k, v, None)]
    first, second = prefix_cache[layer]
    k0, v0 = slot_heads(attn, first)
    k1, v1 = slot_heads(attn, second)
    return [(k0, v0, cache_rows), (k1, v1, cache_rows), (k, v, None)]


def window_slot_parts(attn, position, cache, layer, cache_rows, k, v):
    """Key parts of the window rows (group B): position 1 runs window slot 0 (its only key is its own), position 2
    runs window slot 1 (slot 0's K|V rows from position 1, gathered by cache_rows, then its own)."""
    if position == 1:
        return [(k, v, None)]
    slot0_k, slot0_v = slot_heads(attn, cache['slot0'][layer])
    return [(slot0_k, slot0_v, cache_rows), (k, v, None)]


def window_ahead_prefix_step(model, x, layer_mods, position, cache, gemm_impl, mlp_impl='native', cache_rows=None,
                             l2_drop=False):
    """Prefix position 1 or 2 together with one slot of the depth-3 window, in one residual stream (I38).

    The depth-3 window is causal, so its slot 0 (the depth-1 prediction) depends only on itself and its
    slot 1 (the depth-2 prediction) only on slot 0 and itself. Both are known one depth early and use the
    same token and modulation rows as that depth's prefix row; only the position embedding and the keys
    differ. So position 1 also runs window slot 0 and position 2 also runs window slot 1:

      h = [prefix rows (group A); window rows (group B)]   ([2, N, 1, D])

    Every GEMM runs once on the 2N rows, and one attend_groups call computes both groups' attention.
    The last block runs QKV on all 2N rows (the window rows need their K/V), then only the prefix rows.
    x: [N, 1, D] this depth's token. cache: at position 1, fast_prefix_step's position-0 entries; at
    position 2, this function's dict from position 1. Returns (pred, next cache dict with 'prefix',
    'slot0' and, at position 2, 'slot1').
    l2_drop: drop the attention output, to_out partials and MLP hidden from L2 after their last reader.
    The QKV output is kept because its K|V columns are the returned cache entries.
    """
    mod, res, attend = O.RAW_OPS
    p = model.predictor
    pos = p.pos_embedding
    rows = x.shape[0]
    if position == 1:
        prefix_cache = cache
    else:
        prefix_cache = cache['prefix']
    prefix_in = x + pos[:, position:position + 1]
    window_in = x + pos[:, position - 1:position]
    h = torch.stack((prefix_in, window_in), dim=0)  # [2, N, 1, D]: group A, then group B
    h = project(p.transformer.input_proj, p.dropout(h), gemm_impl)
    layers = p.transformer.layers
    last = len(layers) - 1
    prefix_entries = []
    slot_entries = []
    prefix_out = None
    dead = new_dead(l2_drop)
    site = f'wa{position}'
    for i, block in enumerate(layers):
        shift, scale, gate, shift_ff, scale_ff, gate_ff = layer_mods[i]
        attn = block.attn
        attn_in = attn.norm(mod(block.norm1(h), shift, scale))
        attn_in = attn_in.reshape(2 * rows, 1, attn_in.shape[-1])
        drop_dead(dead, [attn_in], f'{site}.mlp')   # previous block's MLP hidden / partials
        qkv = project(attn.to_qkv, attn_in, gemm_impl)
        inner = qkv.shape[-1] // 3
        q = O.heads(attn, qkv[..., :inner])
        kv = qkv[..., inner:]  # [2N, 1, 2*inner] K|V rows
        k, v = slot_heads(attn, kv)
        q_prefix = q[:rows]
        k_prefix = k[:rows]
        v_prefix = v[:rows]
        kv_prefix = kv[:rows]
        kv_window = kv[rows:]
        if position == 1:
            prefix_entries.append(three_part_entry(prefix_cache[i], kv_prefix, cache_rows))
        slot_entries.append(kv_window)
        parts_a = window_ahead_parts(attn, position, prefix_cache, i, cache_rows, k_prefix, v_prefix)
        if i < last:
            parts_b = window_slot_parts(attn, position, cache, i, cache_rows, k[rows:], v[rows:])
            value = CA2.attend_groups(q_prefix, parts_a, q[rows:], parts_b)  # [2N, H*64]
            value_rows = value.reshape(2 * rows, 1, value.shape[-1])
            attn_out = project(attn.to_out, value_rows, gemm_impl, dead=dead)
            attn_out = attn_out.reshape(2, rows, 1, attn_out.shape[-1])
            h = res(h, gate, attn_out)
            ff_in = mod(block.norm2(h), shift_ff, scale_ff)
            ff_in = ff_in.reshape(2 * rows, 1, ff_in.shape[-1])
            if l2_drop:
                # value and the to_out partials, after the MLP's LayerNorm.
                ff_out = feedforward_dropping(block.mlp, ff_in, gemm_impl, dead, [('value', value)], site)
            else:
                ff_out = feedforward(block.mlp, ff_in, mlp_impl, gemm_impl)
            h = res(h, gate_ff, ff_out.reshape(2, rows, 1, ff_out.shape[-1]))
        else:
            # Last block: the window rows only needed their keys / values; the prefix rows run as fast_prefix_step.
            if position == 1:
                value = CA2.attend_split(q_prefix, parts_a[0][0], parts_a[0][1], cache_rows, k_prefix, v_prefix,
                                         False)
            else:
                value = CA2.attend_split3(q_prefix, parts_a[0][0], parts_a[0][1], parts_a[1][0], parts_a[1][1],
                                          cache_rows, k_prefix, v_prefix, False)
            value_rows = value.transpose(1, 2).reshape(rows, 1, -1)
            attn_out = project(attn.to_out, value_rows, gemm_impl, dead=dead)
            prefix_out = res(h[0], gate, attn_out)
            ff_in = mod(block.norm2(prefix_out), shift_ff, scale_ff)
            if l2_drop:
                # value_rows and the to_out partials, after the MLP's LayerNorm.
                ff_out = feedforward_dropping(block.mlp, ff_in, gemm_impl, dead, [('value', value_rows)],
                                              f'{site}.last')
            else:
                ff_out = feedforward(block.mlp, ff_in, mlp_impl, gemm_impl)
            prefix_out = res(prefix_out, gate_ff, ff_out)
    final_in = p.transformer.norm(prefix_out)
    drop_dead(dead, [final_in], f'{site}.last.mlp')   # last block's MLP hidden / partials
    out = project(p.transformer.output_proj, final_in, gemm_impl)
    pred = predict_projection(model, out.reshape(-1, out.shape[-1]), gemm_impl).reshape(rows, 1, -1)
    if position == 1:
        next_cache = {'prefix': prefix_entries, 'slot0': slot_entries}
    else:
        next_cache = {'prefix': None, 'slot0': cache['slot0'], 'slot1': slot_entries}
    return pred, next_cache


def window_ahead_slot2_step(model, x, layer_mods, cache, gemm_impl, mlp_impl='native', slot0_rows=None,
                            l2_drop=False):
    """The depth-3 window step when slots 0 and 1 already ran at positions 1 and 2 (I38).

    Only slot 2 runs: one query per node over [slot 0's K|V (gathered by slot0_rows), slot 1's K|V, its
    own], the same keys in the same order as the causal window. Every GEMM has N rows instead of 3N.
    x: [N, 1, D] this depth's token. Returns pred [N, 1, D].
    l2_drop: drop the QKV output, attention output, to_out partials and MLP hidden from L2 after their
    last reader. Slot 2's K/V is not cached because depth 4 starts again from x.
    """
    mod, res, attend = O.RAW_OPS
    p = model.predictor
    rows = x.shape[0]
    h = project(p.transformer.input_proj, p.dropout(x + p.pos_embedding[:, 2:3]), gemm_impl)
    dead = new_dead(l2_drop)
    for i, block in enumerate(p.transformer.layers):
        shift, scale, gate, shift_ff, scale_ff, gate_ff = layer_mods[i]
        attn = block.attn
        attn_in = attn.norm(mod(block.norm1(h), shift, scale))
        drop_dead(dead, [attn_in], 'd3.mlp')   # previous block's MLP hidden / partials
        qkv = project(attn.to_qkv, attn_in, gemm_impl)
        inner = qkv.shape[-1] // 3
        q = O.heads(attn, qkv[..., :inner])
        k, v = slot_heads(attn, qkv[..., inner:])
        slot0_k, slot0_v = slot_heads(attn, cache['slot0'][i])
        slot1_k, slot1_v = slot_heads(attn, cache['slot1'][i])
        parts = [(slot0_k, slot0_v, slot0_rows), (slot1_k, slot1_v, None), (k, v, None)]
        value = CA2.attend_groups(q, parts)  # [N, H*64]
        if l2_drop:
            drop_l2(qkv, [value], 'd3.qkv')   # q, k, v (views of qkv) are only read by attend_groups
        value_rows = value.reshape(rows, 1, value.shape[-1])
        h = res(h, gate, project(attn.to_out, value_rows, gemm_impl, dead=dead))
        ff_in = mod(block.norm2(h), shift_ff, scale_ff)
        if l2_drop:
            # value and the to_out partials, after the MLP's LayerNorm.
            ff_out = feedforward_dropping(block.mlp, ff_in, gemm_impl, dead, [('value', value)], 'd3')
        else:
            ff_out = feedforward(block.mlp, ff_in, mlp_impl, gemm_impl)
        h = res(h, gate_ff, ff_out)
    final_in = p.transformer.norm(h)
    drop_dead(dead, [final_in], 'd3.last.mlp')   # last block's MLP hidden / partials
    out = project(p.transformer.output_proj, final_in, gemm_impl)
    return predict_projection(model, out.reshape(-1, out.shape[-1]), gemm_impl).reshape(rows, 1, -1)


# --------------------------------------------------------------------------------------------------
# Rollout
# --------------------------------------------------------------------------------------------------

def rollout_fast_depth(model, x, cache, acts, depth, plan, mods=None, tables=None, use_shared_window=True,
                       mlp_impl='native', use_cuda_attn=False, merge_shared_window=False,
                       prefix_impl='native', packed=None, prefix_variant='default', gemm_impl='torch',
                       slot_share_window=False, slot_maps=None, lt_gelu_epilogue=False, attn_impl='native',
                       lt_nocopy=False, d0_shortcut=False, kv_slots=False, mod_table=None, flat_gather=None,
                       wide_chunk_roots=0, wide_chunk_min_depth=3, chunk_plan=None, chunk_tables=None,
                       chunk_slot_maps=None, chunk_flat_gathers=None, splitk_fuse='off', side_norm=False,
                       d2_three_part=False, narrow_gemm='off', fuse_partials=False, fuse_attn_out=False,
                       narrow_rows=NG.MAX_ROWS, merged_stream=False, window_ahead=False, cond_lt=False,
                       chunk_conditioning=False, group_cond=None, l2_discard=None, native_ops=None):
    """One depth of the rollout, mirroring optimized.rollout_depth with raw_ops=True.

    x: latent history rows; cache: per-layer prefix K/V or None; acts: [R*300, 5, 10] actions.
    mods / tables: hoisted modulations and their ConditioningTables, or None for per-depth conditioning.
    mod_table / flat_gather: the single hoisted table and its flat indices (flat_mod_gather).
    The other options select the step implementation; rollout_fast lists them. With wide_chunk_roots > 0
    and depth >= wide_chunk_min_depth, this depth runs as R / g root groups (chunked_rollout_depth), and
    each group's step gets the same options. group_cond: the per-group store of chunk_conditioning.
    Returns the new (x, cache, pred).
    """
    FM.check_mlp_impl(mlp_impl)
    check_prefix_options(prefix_impl, mods is not None, prefix_variant)
    check_gemm_options(gemm_impl, mods is not None, mlp_impl, prefix_impl)
    check_slot_options(slot_share_window, mods is not None)
    check_gelu_options(lt_gelu_epilogue, gemm_impl)
    check_attn_options(attn_impl, use_cuda_attn)
    check_nocopy_options(lt_nocopy, gemm_impl)
    check_prefix_cache_options(d0_shortcut, kv_slots, attn_impl, prefix_impl)
    check_flat_options(mod_table is not None, mods is not None)
    check_chunk_options(wide_chunk_roots, wide_chunk_min_depth, mods is not None, mlp_impl, prefix_impl,
                        slot_share_window)
    check_splitk_options(splitk_fuse, gemm_impl, lt_nocopy)
    check_side_norm_options(side_norm, merge_shared_window, attn_impl, lt_nocopy, lt_gelu_epilogue)
    check_three_part_options(d2_three_part, kv_slots)
    check_narrow_options(narrow_gemm, gemm_impl, lt_nocopy, splitk_fuse, lt_gelu_epilogue)
    check_fuse_partials_options(fuse_partials, merge_shared_window, attn_impl, splitk_fuse, narrow_gemm)
    check_fuse_attn_out_options(fuse_attn_out, narrow_gemm, attn_impl, kv_slots)
    check_narrow_rows_options(narrow_rows, narrow_gemm)
    # chunk_conditioning group steps gather the merged rows from their mods list (no single table).
    has_merged_rows = mod_table is not None or mods is not None
    check_merged_stream_options(merged_stream, merge_shared_window, attn_impl, fuse_partials, has_merged_rows)
    check_window_ahead_options(window_ahead, mods is not None, d0_shortcut, kv_slots, d2_three_part, attn_impl,
                               prefix_impl, slot_share_window, fuse_attn_out, lt_gelu_epilogue)
    check_chunk_conditioning_options(chunk_conditioning, wide_chunk_roots, mods is not None)
    check_l2_discard_options(l2_discard, merged_stream, window_ahead)
    if window_ahead:
        check_window_ahead_plan(plan)
    step_gemm = step_gemm_impl(gemm_impl, lt_nocopy, splitk_fuse, narrow_gemm, narrow_rows)
    # Which steps drop dead intermediates from L2.
    drop_d4 = l2_discard is not None
    drop_all = l2_discard == 'all'
    # Tag narrow sites with their depth (only while recording or in cold0_mode, I36).
    tag_depth = NG.depth_tags_wanted()
    if tag_depth:
        NG.set_site_depth(depth)
    if mod_table is not None and flat_gather is None:
        flat_gather = get_flat_gather(plan)
    if mods is not None and tables is None:
        raise ValueError('rollout_fast_depth: hoisted mods need their ConditioningTables (tables=...)')
    group_count = chunk_group_count(plan.batch_size, wide_chunk_roots)
    if group_count > 1 and depth >= wide_chunk_min_depth:  # wide depth: run in groups of g roots
        if chunk_plan is None:
            chunk_plan = get_chunk_plan(plan, wide_chunk_roots)
        if chunk_tables is None:
            chunk_tables = get_conditioning_tables(model, chunk_plan)
        if chunk_plan.batch_size != wide_chunk_roots or chunk_plan.layout != plan.layout:
            raise ValueError(f'chunk_plan must be the {plan.layout!r} plan for {wide_chunk_roots} roots, '
                             f'got {chunk_plan.layout!r} for {chunk_plan.batch_size} roots')
        # Group steps index the group's own rows, so they need the g-root plan's slot maps.
        group_slot_maps = None
        if slot_share_window:
            group_slot_maps = chunk_slot_maps
            if group_slot_maps is None:
                group_slot_maps = get_slot_share_maps(chunk_plan)
        # chunk_conditioning: the per-group store, and how its rows are built (as for the up-front table).
        group_store = None
        cond_options = None
        if chunk_conditioning:
            group_store = group_cond
            if group_store is None:
                group_store = new_group_conditioning(group_count, len(plan.counts))
            cond_mode = conditioning_narrow_mode(gemm_impl, lt_nocopy, splitk_fuse, narrow_gemm, narrow_rows)
            cond_options = dict(gemm_impl=gemm_impl, narrow_mode=cond_mode, cond_lt=cond_lt,
                                first_timestep=wide_chunk_min_depth, l2_drop=drop_all)
        # Each group gathers from the FULL hoisted table with its own block of flat indices
        # (not with chunk_conditioning: those steps gather from their mods lists).
        group_gathers = None
        if mod_table is not None and group_store is None:
            group_gathers = chunk_flat_gathers
            if group_gathers is None:
                group_gathers = get_group_flat_gathers(flat_gather, group_count)
        # Every per-step option goes to each group's step, where chunking is off. prefix_impl is always 'native'
        # here (check_chunk_options). Pass gemm_impl and its flags, not step_gemm: the group step derives its own mode.
        step_options = dict(use_shared_window=use_shared_window, mlp_impl=mlp_impl, use_cuda_attn=use_cuda_attn,
                            merge_shared_window=merge_shared_window, gemm_impl=gemm_impl,
                            slot_share_window=slot_share_window, slot_maps=group_slot_maps,
                            lt_gelu_epilogue=lt_gelu_epilogue, attn_impl=attn_impl, lt_nocopy=lt_nocopy,
                            d0_shortcut=d0_shortcut, kv_slots=kv_slots, mod_table=mod_table,
                            splitk_fuse=splitk_fuse, side_norm=side_norm, d2_three_part=d2_three_part,
                            narrow_gemm=narrow_gemm, fuse_partials=fuse_partials, fuse_attn_out=fuse_attn_out,
                            narrow_rows=narrow_rows, merged_stream=merged_stream, window_ahead=window_ahead,
                            l2_discard=l2_discard)
        return chunked_rollout_depth(model, x, cache, acts, depth, mods, chunk_plan, chunk_tables, group_count,
                                     step_options, group_gathers, group_store, cond_options)
    if prefix_impl != 'native' and packed is None:
        packed = PP.get_packed_weights(model, x.device)
    if slot_share_window and slot_maps is None:
        slot_maps = get_slot_share_maps(plan)
    parent = plan.parents[depth]
    shared_window = use_shared_window and depth >= 3 and parent is not None
    cache_rows = None
    if parent is not None and not shared_window:  # branch: children inherit latent history and K/V
        x = x.index_select(0, parent)
        if cache is not None and attn_impl == 'triton_split' and prefix_impl == 'native':
            cache_rows = parent  # the split attention reads the parents' cache rows in place (I16)
        elif cache is not None:
            cache = [(k.index_select(0, parent), v.index_select(0, parent)) for k, v in cache]
    if window_ahead and depth in (1, 2):
        # Prefix rows and one depth-3 window slot in one stream (I38).
        layer_mods = prefix_modulations(model, acts, depth, plan, mods)
        pred, cache = window_ahead_prefix_step(model, x[:, -1:], layer_mods, depth, cache, step_gemm,
                                               mlp_impl=mlp_impl, cache_rows=cache_rows, l2_drop=drop_all)
    elif window_ahead and depth == 3:
        # Only window slot 2 runs, with its own timestep-3 rows.
        layer_mods = prefix_modulations(model, acts, depth, plan, mods)
        pred = window_ahead_slot2_step(model, x[:, -1:], layer_mods, cache, step_gemm, mlp_impl=mlp_impl,
                                       slot0_rows=plan.parents[2], l2_drop=drop_all)
        cache = None
    elif depth < 3 and prefix_impl != 'native' and PP.uses_kernel(x.shape[0], depth):
        pred, cache = kernel_prefix_step(model, x[:, -1:], mods[depth], depth, cache, packed, prefix_impl,
                                         prefix_variant=prefix_variant)
    elif depth < 3:
        layer_mods = prefix_modulations(model, acts, depth, plan, mods)
        pred, cache = fast_prefix_step(model, x[:, -1:], layer_mods, depth, cache,
                                       mlp_impl=mlp_impl, use_cuda_attn=use_cuda_attn, gemm_impl=step_gemm,
                                       lt_gelu_epilogue=lt_gelu_epilogue, attn_impl=attn_impl,
                                       cache_rows=cache_rows, d0_shortcut=d0_shortcut, kv_slots=kv_slots,
                                       d2_three_part=d2_three_part, fuse_attn_out=fuse_attn_out, l2_drop=drop_all,
                                       native_ops=native_ops)
    elif shared_window and merged_stream:
        # One merged residual stream (I32). The merged modulation rows come from one gather into the hoisted
        # table, or from the mods list for chunk_conditioning group steps.
        if mod_table is not None:
            merged_mods = merged_stream_modulations(mod_table, flat_gather, depth)
        else:
            merged_mods = mods_merged_stream_modulations(mods, tables, depth)
        pred = fast_merged_stream_step(model, x[:, -3:], merged_mods, parent, step_gemm, mlp_impl=mlp_impl,
                                       lt_gelu_epilogue=lt_gelu_epilogue, l2_drop=drop_d4)
        x = x.index_select(0, parent)
    elif shared_window:
        if mod_table is not None:
            parent_mods, child_mods = flat_shared_window_modulations(mod_table, mods, flat_gather, depth)
        else:
            parent_mods, child_mods = shared_window_modulations(model, acts, depth, plan, mods, tables)
        if merge_shared_window:
            pred = fast_merged_shared_window_step(model, x[:, -3:], parent_mods, child_mods, parent,
                                                  mlp_impl=mlp_impl, use_cuda_attn=use_cuda_attn,
                                                  gemm_impl=step_gemm, lt_gelu_epilogue=lt_gelu_epilogue,
                                                  attn_impl=attn_impl, side_norm=side_norm,
                                                  fuse_partials=fuse_partials, native_ops=native_ops)
        else:
            pred = fast_shared_window_step(model, x[:, -3:], parent_mods, child_mods, parent,
                                           mlp_impl=mlp_impl, use_cuda_attn=use_cuda_attn, gemm_impl=step_gemm,
                                           lt_gelu_epilogue=lt_gelu_epilogue, attn_impl=attn_impl)
        x = x.index_select(0, parent)
    elif slot_share_window and depth in slot_maps:  # plain window step with a shared slot 0 (I10)
        slot0_mods, later_mods = slot_share_modulations(mods, tables, depth)
        ancestor, representative = slot_maps[depth]
        pred = fast_slot_window_step(model, x[:, -3:], slot0_mods, later_mods, ancestor, representative,
                                     mlp_impl=mlp_impl, use_cuda_attn=use_cuda_attn, gemm_impl=step_gemm,
                                     lt_gelu_epilogue=lt_gelu_epilogue, attn_impl=attn_impl)
    else:  # positions shift from here on, so prefix K/V would be invalid
        if mod_table is not None:
            layer_mods = flat_window_modulations(mod_table, flat_gather, depth)
        else:
            layer_mods = window_modulations(model, acts, depth, plan, mods, tables)
        pred = fast_window_step(model, x[:, -3:], layer_mods, mlp_impl=mlp_impl, use_cuda_attn=use_cuda_attn,
                                gemm_impl=step_gemm, lt_gelu_epilogue=lt_gelu_epilogue, attn_impl=attn_impl,
                                fuse_attn_out=fuse_attn_out, native_ops=native_ops)
    if depth < 4:
        x = torch.cat((x, pred), dim=1)
    if tag_depth:
        NG.set_site_depth(None)
    return x, cache, pred


def check_rollout_inputs(z, actions):
    """Same checks as optimized.rollout."""
    bad_z = z.ndim != 3 or z.shape[1:] != (1, 192)
    bad_actions = actions.ndim != 4 or actions.shape[1:] != (300, 5, 10)
    if torch.is_grad_enabled() or bad_z or bad_actions or z.shape[0] != actions.shape[0]:
        raise ValueError(f'Expected inference mode and [R,1,192] / [R,300,5,10], got {tuple(z.shape)} / {tuple(actions.shape)}')


def rollout_fast(model, z, actions, layout='independent', plan=None, use_shared_window=True,
                 hoist_conditioning=True, mlp_impl='native', use_cuda_attn=False, tables=None,
                 merge_shared_window=False, prefix_impl='native', packed=None, prefix_variant='default',
                 gemm_impl='torch', slot_share_window=False, slot_maps=None, overlap_conditioning=False,
                 lt_gelu_epilogue=False, attn_impl='native', lt_nocopy=False, d0_shortcut=False,
                 flat_mod_gather=False, kv_slots=False, flat_gather=None, wide_chunk_roots=0,
                 wide_chunk_min_depth=3, chunk_plan=None, chunk_tables=None, chunk_slot_maps=None,
                 chunk_flat_gathers=None, splitk_fuse='off', side_norm=False, d2_three_part=False,
                 narrow_gemm='off', fuse_partials=False, fuse_attn_out=False, narrow_rows=NG.MAX_ROWS,
                 merged_stream=False, cond_lt=False, window_ahead=False, chunk_conditioning=False, l2_discard=None,
                 chunk_roots_by_depth=None, depth_chunk_parts=None, cond_per_depth=False, cond_schedule=None,
                 cond_side='off', native_ops=None):
    """Rollout for R >= 1 roots with the same math as optimized.rollout(..., raw_ops=True).

    `actions` must follow `layout`'s ancestry. Returns [R, 300, 192]. Under torch.compile, build the
    cached helpers eagerly and pass them in: tables, packed, slot_maps, flat_gather, chunk_plan,
    chunk_tables, chunk_slot_maps, chunk_flat_gathers, depth_chunk_parts and cond_schedule.

    Options (step in docs/optimization-history.md in parentheses). Options that change the GEMM shapes
    can change results by FP32 rounding only.
    - hoist_conditioning (I01): adaLN modulations once per unique (node, timestep).
    - merge_shared_window (I04): parents and children share one GEMM per layer at the shared-window depth.
    - prefix_impl / prefix_variant (I07): one persistent CUDA kernel for the narrow prefix steps.
    - gemm_impl='cublaslt' (I08): per-shape tuned cuBLASLt GEMMs.
    - slot_share_window (I10): window slot 0 computed once per depth-(d-2) ancestor.
    - overlap_conditioning (I13): conditioning in two parts; cuda_planner.SplitRound overlaps them.
    - lt_gelu_epilogue (I14): FeedForward up-projection + GELU as one GEMM epilogue.
    - attn_impl='triton_split' (I16): split-K/V Triton attention that reads K/V in place.
    - lt_nocopy (I17): row-strided GEMM inputs, read without copies.
    - d0_shortcut (I20): depth 0 skips the query projection and attention (the output is v).
    - flat_mod_gather (I21): one index_select gathers a window step's modulation rows.
    - kv_slots (I22), d2_three_part (I25): prefix K/V cache as K|V row buffers read in place.
    - splitk_fuse (I23, I26): K-slice partial products summed inside the consumer kernel.
    - side_norm (I24): per-side LayerNorm before the merged GEMMs.
    - narrow_gemm='simt' (I27), narrow_rows (I30, I31, I33): custom SIMT kernels for narrow GEMMs.
    - fuse_partials (I28): per-side partial sums in the merged shared-window step.
    - fuse_attn_out (I29): attention fused into the to_out partials kernel.
    - merged_stream (I32): one merged residual stream at the shared-window depth.
    - cond_lt (I33): the action encoder's Linear layers through lt_gemm.
    - window_ahead (I38): depth-3 window slots 0 and 1 run at depths 1 and 2.
    - cond_per_depth (I50): one adaLN table per group of depths, built right before the group.
    - cond_side (I53): timestep 1-4 rows of the table on a side CUDA stream, joined before depth 1.
    - wide_chunk_roots, wide_chunk_min_depth (T02): wide depths run as sequential groups of g roots.
    - chunk_roots_by_depth: a group size per depth, replacing the two options above.
    - chunk_conditioning: rows read only by chunked depths are built per root group.
    - l2_discard: 'd4' or 'all' drops dead FP32 intermediates from L2 after their last reader. Under
      torch.compile the device's l2_discard token must exist first (l2_discard.prepare).
    - native_ops: replacement (modulation, residual, attention) ops, used by bf16_xpu_fused.
    """
    FM.check_mlp_impl(mlp_impl)
    check_prefix_options(prefix_impl, hoist_conditioning, prefix_variant)
    check_gemm_options(gemm_impl, hoist_conditioning, mlp_impl, prefix_impl)
    check_slot_options(slot_share_window, hoist_conditioning)
    check_overlap_options(overlap_conditioning, hoist_conditioning, prefix_impl)
    check_gelu_options(lt_gelu_epilogue, gemm_impl)
    check_attn_options(attn_impl, use_cuda_attn)
    check_nocopy_options(lt_nocopy, gemm_impl)
    check_prefix_cache_options(d0_shortcut, kv_slots, attn_impl, prefix_impl)
    check_flat_options(flat_mod_gather, hoist_conditioning, overlap_conditioning)
    check_chunk_options(wide_chunk_roots, wide_chunk_min_depth, hoist_conditioning, mlp_impl, prefix_impl,
                        slot_share_window, overlap_conditioning)
    check_splitk_options(splitk_fuse, gemm_impl, lt_nocopy)
    check_side_norm_options(side_norm, merge_shared_window, attn_impl, lt_nocopy, lt_gelu_epilogue)
    check_three_part_options(d2_three_part, kv_slots)
    check_narrow_options(narrow_gemm, gemm_impl, lt_nocopy, splitk_fuse, lt_gelu_epilogue)
    check_fuse_partials_options(fuse_partials, merge_shared_window, attn_impl, splitk_fuse, narrow_gemm)
    check_fuse_attn_out_options(fuse_attn_out, narrow_gemm, attn_impl, kv_slots)
    check_narrow_rows_options(narrow_rows, narrow_gemm)
    check_merged_stream_options(merged_stream, merge_shared_window, attn_impl, fuse_partials, flat_mod_gather)
    check_cond_lt_options(cond_lt, gemm_impl, hoist_conditioning, overlap_conditioning)
    check_window_ahead_options(window_ahead, hoist_conditioning, d0_shortcut, kv_slots, d2_three_part, attn_impl,
                               prefix_impl, slot_share_window, fuse_attn_out, lt_gelu_epilogue)
    # Check chunk_roots_by_depth first, so a chunk_conditioning conflict gets its message.
    check_chunk_roots_by_depth(chunk_roots_by_depth, wide_chunk_roots, hoist_conditioning, mlp_impl, prefix_impl,
                               overlap_conditioning, chunk_conditioning)
    check_chunk_conditioning_options(chunk_conditioning, wide_chunk_roots, hoist_conditioning, overlap_conditioning)
    check_l2_discard_options(l2_discard, merged_stream, window_ahead)
    check_cond_per_depth_options(cond_per_depth, hoist_conditioning, flat_mod_gather, overlap_conditioning,
                                 wide_chunk_roots, window_ahead)
    check_cond_side_options(cond_side, hoist_conditioning, flat_mod_gather, overlap_conditioning, cond_per_depth,
                            wide_chunk_roots, window_ahead, narrow_rows)
    # Per-depth group sizes do not combine with per-group or side-stream conditioning.
    check_depth_chunk_cond_options(chunk_roots_by_depth, cond_per_depth, cond_side)
    check_rollout_inputs(z, actions)
    cond_drop = l2_discard == 'all'   # the conditioning also drops its intermediates
    r = z.shape[0]
    if plan is None:
        plan = O.tree_plan(layout, str(z.device), batch_size=r)
    # Group size of every depth (raises if a g < R does not divide R). None keeps wide_chunk_roots.
    depth_roots = None
    if chunk_roots_by_depth is not None:
        depth_roots = depth_chunk_roots(chunk_roots_by_depth, r, len(plan.counts))
    if cond_side != 'off':
        cond_side_groups(len(plan.counts))   # the join needs a depth 1 (raises with fewer depths)
    # Raises when g does not divide R; built once here so every chunked depth reuses them.
    group_count = chunk_group_count(r, wide_chunk_roots)
    if group_count > 1:
        if chunk_plan is None:
            chunk_plan = get_chunk_plan(plan, wide_chunk_roots)
        if chunk_tables is None:
            chunk_tables = get_conditioning_tables(model, chunk_plan)
        if slot_share_window and chunk_slot_maps is None:
            chunk_slot_maps = get_slot_share_maps(chunk_plan)
    acts = actions.reshape(r * 300, 5, 10)
    mods = None
    mod_table = None
    group_cond = None  # chunk_conditioning: per-group rows, store[group][t]
    cond_mode = None
    cond_act = None
    side_flat = None  # cond_side: the forked flat table; its side rows are read only after the join
    if hoist_conditioning:
        if tables is None:
            tables = get_conditioning_tables(model, plan)
        # None unless narrow_rows=480; then the adaLN GEMM tries the narrow kernel first.
        cond_mode = conditioning_narrow_mode(gemm_impl, lt_nocopy, splitk_fuse, narrow_gemm, narrow_rows)
        if overlap_conditioning:
            mods = split_conditioning(model, acts, plan, tables, gemm_impl=gemm_impl)
        elif chunk_conditioning and group_count > 1:
            # Build only the timesteps the unchunked depths read; the rest are built per root group.
            timesteps = upfront_timesteps(len(plan.counts), wide_chunk_min_depth)
            mod_table, mods = upfront_conditioning(model, acts, plan, tables, timesteps, gemm_impl=gemm_impl,
                                                   narrow_mode=cond_mode, cond_lt=cond_lt, l2_drop=cond_drop)
            if not flat_mod_gather:
                mod_table = None
            group_cond = new_group_conditioning(group_count, len(plan.counts))
        elif cond_per_depth:
            # Embeddings of all rows now; each group's adaLN table is built right before its first depth.
            cond_act = conditioning_act(model, hoisted_action_rows(acts, plan), gemm_impl, cond_lt)
        elif cond_side != 'off':
            # Embeddings of all rows, then the table with its timestep 1-4 rows forked to the side stream.
            cond_act = conditioning_act(model, hoisted_action_rows(acts, plan), gemm_impl, cond_lt)
            side_flat = side_fork_conditioning(cond_act, tables, side_main_rows(tables), cond_side)
            mod_table = side_table(side_flat, tables)
            mods = split_table(mod_table, tables)   # depth 0 reads only mods[0] (the current stream's rows)
        elif flat_mod_gather:
            mod_table = hoisted_table(model, acts, plan, tables, gemm_impl=gemm_impl, narrow_mode=cond_mode,
                                      cond_lt=cond_lt, l2_drop=cond_drop)
            mods = split_table(mod_table, tables)
        else:
            mods = hoisted_conditioning(model, acts, plan, tables, gemm_impl=gemm_impl, narrow_mode=cond_mode,
                                        cond_lt=cond_lt, l2_drop=cond_drop)
    if flat_mod_gather and flat_gather is None:
        flat_gather = get_flat_gather(plan)
    if cond_per_depth and cond_schedule is None:
        cond_schedule = get_cond_schedule(plan)
    if flat_mod_gather and group_count > 1 and chunk_flat_gathers is None:
        chunk_flat_gathers = get_group_flat_gathers(flat_gather, group_count)
    if depth_roots is not None and depth_chunk_parts is None:
        # Pieces for every group size (chunk plan, tables, slot maps and flat gathers per g).
        depth_chunk_parts = get_depth_chunk_parts(model, plan, depth_roots, slot_share_window, flat_gather)
    if prefix_impl != 'native' and packed is None:
        packed = PP.get_packed_weights(model, z.device)
    if slot_share_window and slot_maps is None:
        slot_maps = get_slot_share_maps(plan)
    x = O.rollout_start(z, plan)
    cache = None
    pred = None
    # Same chunk options at every depth; rollout_fast_depth chunks depths >= wide_chunk_min_depth.
    chunk_options = dict(wide_chunk_roots=wide_chunk_roots, wide_chunk_min_depth=wide_chunk_min_depth,
                         chunk_plan=chunk_plan, chunk_tables=chunk_tables, chunk_slot_maps=chunk_slot_maps,
                         chunk_flat_gathers=chunk_flat_gathers)
    for depth in range(len(plan.counts)):
        if depth_roots is not None:
            # This depth's own group size (0 = all R roots) and the pieces of that g.
            chunk_options = depth_chunk_options(depth_roots, depth, depth_chunk_parts)
        if cond_per_depth and depth in cond_schedule.starts:
            # This group's table (only its timesteps' rows), its per-timestep views and flat indices into it.
            group = cond_schedule.group_for(depth)
            mod_table = cond_group_table(cond_act, group, tables, gemm_impl=gemm_impl, narrow_mode=cond_mode)
            mods = group_mods(mod_table, group, tables)
            flat_gather = group.gather
        if side_flat is not None and depth == 1:
            # Wait for the side rows after depth 0, then rebuild the views from the joined table.
            side_join_conditioning(side_flat, pred, cond_act)
            mod_table = side_table(side_flat, tables)
            mods = split_table(mod_table, tables)
        x, cache, pred = rollout_fast_depth(model, x, cache, acts, depth, plan, mods=mods, tables=tables,
                                            use_shared_window=use_shared_window, mlp_impl=mlp_impl,
                                            use_cuda_attn=use_cuda_attn,
                                            merge_shared_window=merge_shared_window,
                                            prefix_impl=prefix_impl, packed=packed,
                                            prefix_variant=prefix_variant, gemm_impl=gemm_impl,
                                            slot_share_window=slot_share_window, slot_maps=slot_maps,
                                            lt_gelu_epilogue=lt_gelu_epilogue, attn_impl=attn_impl,
                                            lt_nocopy=lt_nocopy, d0_shortcut=d0_shortcut, kv_slots=kv_slots,
                                            mod_table=mod_table, flat_gather=flat_gather, **chunk_options,
                                            splitk_fuse=splitk_fuse, side_norm=side_norm,
                                            d2_three_part=d2_three_part, narrow_gemm=narrow_gemm,
                                            fuse_partials=fuse_partials, fuse_attn_out=fuse_attn_out,
                                            narrow_rows=narrow_rows, merged_stream=merged_stream,
                                            window_ahead=window_ahead, cond_lt=cond_lt,
                                            chunk_conditioning=chunk_conditioning, group_cond=group_cond,
                                            l2_discard=l2_discard, native_ops=native_ops)
    return pred.reshape(r, 300, 192)
