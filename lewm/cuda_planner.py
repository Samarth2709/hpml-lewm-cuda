"""Whole-search CUDA Graph planner for LeWorldModel CEM planning on CUDA (strict FP32).

Each CEM round (sample candidates, predictor rollout, goal cost, top-k elites, mean/std update) is
compiled once with torch.compile, and all 30 rounds are captured into ONE CUDA graph, so a full
search is one graph replay. The noise buffer is filled with the same seeded torch.randn calls as
model.solve(), so the random stream matches the reference exactly.
"""
import contextlib
import copy
import time
import torch
import model as M
import choice_overrides as CO
import cond_side as CS
import optimized as O
import cutlass_gemm as CG
import encoder_fast as EF
import epilogue_gemm as EG
import fast_rollout as FR
import fused_mlp as FM
import l2_discard as L2D
import l2_policy as L2P
import l2_prefetch as L2PF
import l2_resident as L2R
import lt_gemm as LT
import narrow_gemm as NG
import persistent_prefix as PP
from inductor_knobs import compile_kwargs, triton_gemm_templates

ROLLOUT_IMPLS = ('optimized', 'fast')
# One request image: 1 history frame of a 3 x 224 x 224 preprocessed image.
ENCODER_IMAGE_SHAPE = (1, 3, 224, 224)
# The keys of a request's output dict (all with the R requests in dim 0).
OUTPUT_KEYS = ('actions', 'std', 'cost')
# torch hands out CUDA streams from a round-robin pool of this many streams per priority (c10 CUDAStream.cpp).
STREAM_POOL_SIZE = 32


def encoder_input_shape(batch_size):
    """Shape of the graphed encoder's static input: R observation rows, then R goal rows (T03)."""
    return (2 * batch_size,) + ENCODER_IMAGE_SHAPE


def check_image_batch(name, images, batch_size):
    """Raise a clear ValueError unless `images` is a [batch_size, 1, 3, 224, 224] tensor."""
    expected = (batch_size,) + ENCODER_IMAGE_SHAPE
    if not isinstance(images, torch.Tensor):
        raise ValueError(f'{name} must be a tensor of shape {list(expected)}, got {type(images).__name__}')
    shape = tuple(images.shape)
    if shape != expected:
        raise ValueError(f'{name} must have shape {list(expected)} for batch_size={batch_size} '
                         f'([R, 1, 3, 224, 224]), got {list(shape)}')


def split_encoder_output(emb, batch_size):
    """(z, target) of the graphed encoder's [2R, 1, 192] output.

    z = rows 0..R-1 (the observations), target = the last frame of rows R..2R-1 (the goals).
    """
    r = batch_size
    z = emb[0:r]
    goal_emb = emb[r:2 * r]
    target = goal_emb[:, -1]
    return z, target


# --------------------------------------------------------------------------------------------------
# The steps of WholeSearchCUDAGraph.request. Plain functions of the runner, so request() keeps working on
# the light stand-in runners of the CPU tests (test_throughput.py), which only have the attributes used here.
# --------------------------------------------------------------------------------------------------

def encode_requests(runner, pixels, goal, device):
    """z [R, 1, 192] and target [R, 192] of the R requests into runner._z / runner._target (current stream).

    graph_encoder: stage the images into the encoder graph's input and replay it. Else: an eager encode.
    """
    if runner.graph_encoder:
        runner._stage_images(pixels, goal)
        runner._replay_encoder()
        return
    z = runner.model.encode({'pixels': pixels.to(device)})['emb']
    target = runner.model.encode({'pixels': goal.to(device)})['emb'][:, -1]
    runner._z.copy_(z)
    runner._target.copy_(target)


def batch_seeds(seed, batch_size):
    """Request i uses seed + i, or the explicitly supplied seed for that root."""
    try:
        values = iter(seed) if not isinstance(seed, (str, bytes)) else None
    except TypeError:  # Includes zero-dimensional torch tensors and NumPy scalars.
        values = None
    if values is None:
        seeds = [int(seed) + i for i in range(batch_size)]
    else:
        seeds = [int(value) for value in values]
    if len(seeds) != batch_size:
        raise ValueError(f'expected {batch_size} seeds, got {len(seeds)}')
    return seeds


def fill_request_noise(runner, seed, device):
    """The [rounds, R, 300, 5, 10] noise buffer: request i gets its own seeded Philox stream.

    R = 1: seed is an int or a one-element sequence. R > 1: an int gives seeds seed + 0 .. seed + R - 1, a sequence
    gives the R seeds.
    """
    seeds = batch_seeds(seed, runner.batch_size)
    if runner.batch_size == 1:
        gen = torch.Generator(device=device).manual_seed(seeds[0])
        for step in range(runner._noise.shape[0]):
            torch.randn(1, M.CANDIDATES, M.HORIZON, M.ACTION_DIM,
                        generator=gen, device=device, out=runner._noise[step])
        return
    gens = [torch.Generator(device=device).manual_seed(s) for s in seeds]
    for step in range(runner._noise.shape[0]):
        for i, gen in enumerate(gens):
            torch.randn(M.CANDIDATES, M.HORIZON, M.ACTION_DIM,
                        generator=gen, device=device, out=runner._noise[step, i])


def launch_request(runner, pixels, goal, seed):
    """Build on first use, then encode, fill the noise and replay the search graph on the CURRENT stream.

    Nothing here waits for the GPU (except the host-to-device image copies), so the plan is only ready once the
    current stream has finished; read_outputs reads it.
    """
    device = next(runner.model.parameters()).device
    if runner._graph is None:
        runner._build(device)
    if runner.l2_persist:
        L2P.apply_mode(True, device)  # no-op unless another config reset the persisting limit
    budget_mb = getattr(runner, 'l2_persist0', 0)  # getattr: CPU test stand-ins lack these
    window_mb = getattr(runner, 'l2_persist0_window', 0)  # window packing budget in MiB (0 = none)
    order = getattr(runner, 'l2_persist0_order', L2R.DEFAULT_DEPTH0_ORDER)  # packing order (part of the L2 mode)
    if budget_mb > 0:
        L2P.apply_mode(False, device, budget_mb, window_mb, order)  # same, for a depth-0 budget
    encode_requests(runner, pixels, goal, device)
    fill_request_noise(runner, seed, device)
    runner._graph.replay()


def read_outputs(runner):
    """The plan of the last launch as CPU tensors: 'actions' [R, 5, 10], 'std' [R, 5, 10], 'cost' [R].

    The .cpu() copies run on the current stream and wait for it.
    """
    return {
        'actions': runner._out_mean.cpu().clone(),
        'std': runner._out_std.cpu().clone(),
        'cost': runner._out_cost.cpu().clone(),
    }


class WholeSearchCUDAGraph:
    """Strict-FP32 CEM planner: all 30 rounds for R >= 1 requests captured in one CUDA graph.

    Every option defaults to the original behavior, and __init__ rejects unsupported combinations.
    Codes in parentheses refer to the step table in docs/optimization-history.md.

    Search and model
      layout               search-tree layout: 'independent', or a shared-prefix tree such as 'late'
      use_shared_window    compute the window step once for sibling candidates in a tree layout
      rollout_impl         'optimized' (optimized.rollout) or 'fast' (fast_rollout.py, needed by most options)
      batch_size           R requests per replay; request i uses seed + i
      compile_mode         torch.compile mode of the round

    Conditioning
      hoist_conditioning   adaLN conditioning once per unique action block, one GEMM per round (I01)
      flat_mod_gather      window steps gather their modulation rows with one index_select (I21)
      overlap_conditioning timestep 1-4 conditioning on a second stream while depth 0 runs (I13)
      cond_lt              action-encoder Linears go through lt_gemm (I33)
      cond_per_depth       adaLN table built per group of depths (I50)
      cond_side            timestep 1-4 adaLN rows on a side stream inside the compiled round (I53)
      chunk_conditioning   each root group makes its own conditioning rows (T21)

    Encoder
      graph_encoder        observation and goal images encoded as one CUDA-graphed batch of 2R (I02, T03)
      encoder_fast         tuned encoder plan, checked against model.encode before use (I30)

    Tree rollout
      merge_shared_window  parent and child rows of the shared-window step in one GEMM per layer (I04)
      slot_share_window    window slot 0 computed once per ancestor (I10)
      d0_shortcut          depth 0 computes only K/V: with one key the attention output is v (I20)
      kv_slots             prefix K/V cache as one slot buffer per layer (I22)
      d2_three_part        depth-2 attention reads the K/V of positions 0 and 1 in place (I25)
      side_norm            per-side LayerNorm before the merged GEMMs (I24)
      merged_stream        one merged residual stream through the depth-4 step (I32)
      window_ahead         depth-3 window slots 0 and 1 batched into depths 1 and 2 (I38)
      wide_chunk_roots, wide_chunk_min_depth
                           run depths >= min_depth in groups of g roots so intermediates stay in L2 (T02)
      chunk_roots_by_depth one group size per depth, e.g. ((2, 16), (4, 4)) (T28)
      prefix_impl, persist_variant
                           'persistent': depths 0-2 as one cooperative CUDA kernel (I07)

    Kernels
      mlp_impl             predictor MLP: 'native', 'fused_triton' (I03) or 'fused_narrow' (I05)
      triton_templates     let max-autotune also try Inductor's Triton GEMM templates (I06)
      use_cuda_attn        Triton short-attention kernel for 1-3 keys, cuda_attention.py (I09)
      attn_impl            'triton_split': split-K/V Triton attention, no concat in front (I16)
      gemm_impl            'cublaslt': a tuned cuBLASLt algorithm per predictor GEMM shape (I08)
      lt_nocopy            row-strided GEMM inputs, no torch.cat in front of the GEMM (I17)
      lt_gelu_epilogue     bias + exact GELU as a GEMM epilogue, used only if it passes an exactness check (I14, T10)
      lt_search            'exhaustive' or 'exhaustive_wide' cuBLASLt search (I18, I19)
      lt_tune_mode         'burst' or 'sustained' (timed at the power cap) GEMM tuning (T07)
      gemm_backends        ('cublaslt', 'cutlass') also times CUTLASS SIMT kernels (T09)
      splitk_fuse          K-slice partial products summed in the consumer kernel (I23, I26)
      narrow_gemm          'simt': hand-written FP32 kernels for narrow GEMMs where they are faster (I27)
      narrow_rows          largest M for the SIMT kernels: 64, 192, 420 or 480 (I30, I31, I33)
      fuse_partials        sum the K-slice partials inside each side's residual kernel (I28)
      fuse_attn_out        narrow attention fused into the to_out kernel (I29)
      narrow_async, narrow_stages6, narrow_cold0, narrow_async_prefer, narrow_wide192
                           extra SIMT kernel variants and tuning rules (I35, I36, I37, I59)
      narrow_bn_gelu, action_fuse
                           fused epilogue kernels for pred_proj and the action encoder (I40)
      choice_overrides     file of tuned decisions to replace; 'env' reads $LEWM_CHOICE_OVERRIDES (I42)

    L2 cache and streams
      l2_persist           persisting-L2 window over all packed predictor weights (I12)
      l2_persist0          persisting-L2 budget in MiB for the weights depth 0 reads first (I45)
      l2_persist0_window   pack more than the budget; the hit ratio is then limit / window (I46)
      l2_persist0_max_r    apply the budget only when R <= this value (T24)
      l2_persist0_order    depth-0 packing order: 'program' or 'value' (I48)
      l2_prefetch          'cond': prefetch the depth-0 weights on a side stream (I34)
      l2_discard           'd4' or 'all': drop dead intermediates from L2 without a write-back (T26)
      private_streams      own workspaces and capture stream, so graphs can replay concurrently (T06)
    """

    def __init__(self, model, layout='independent', use_cuda_attn=False, batch_size=1,
                 compile_mode='max-autotune-no-cudagraphs', use_shared_window=True,
                 graph_encoder=False, hoist_conditioning=False, mlp_impl='native', rollout_impl='optimized',
                 merge_shared_window=False, triton_templates=False, prefix_impl='native',
                 persist_variant='default', gemm_impl='torch', slot_share_window=False, l2_persist=False,
                 overlap_conditioning=False, lt_gelu_epilogue=False, attn_impl='native', lt_nocopy=False,
                 wide_chunk_roots=0, wide_chunk_min_depth=3, private_streams=False, lt_tune_mode='burst',
                 gemm_backends=LT.DEFAULT_GEMM_BACKENDS, lt_search='heuristic', d0_shortcut=False,
                 flat_mod_gather=False, kv_slots=False, splitk_fuse='off', side_norm=False, d2_three_part=False,
                 narrow_gemm='off', fuse_partials=False, fuse_attn_out=False, narrow_rows=NG.MAX_ROWS,
                 encoder_fast=False, merged_stream=False, cond_lt=False, l2_prefetch='off', narrow_async=False,
                 narrow_stages6=False, narrow_cold0=False, narrow_async_prefer=None, window_ahead=False,
                 chunk_conditioning=False, narrow_bn_gelu=False, action_fuse=False, choice_overrides=None,
                 l2_persist0=0, l2_persist0_window=0, l2_persist0_max_r=0, l2_discard=None,
                 chunk_roots_by_depth=None, l2_persist0_order=L2R.DEFAULT_DEPTH0_ORDER, cond_per_depth=False,
                 cond_side='off', narrow_wide192=False):
        if rollout_impl not in ROLLOUT_IMPLS:
            raise ValueError(f'rollout_impl must be one of {ROLLOUT_IMPLS}, got {rollout_impl!r}')
        FM.check_mlp_impl(mlp_impl)
        PP.check_prefix_impl(prefix_impl)
        # Reject unsupported option combinations early. Each check raises a ValueError that names the conflict.
        # The persistent prefix kernel reads the hoisted modulation rows of each depth.
        if prefix_impl != 'native' and not hoist_conditioning:
            raise ValueError(f'prefix_impl={prefix_impl!r} needs hoist_conditioning=True')
        # A variant name or 'env'; the environment variable is only read in _build.
        PP.check_variant_option(persist_variant)
        if persist_variant != PP.DEFAULT_VARIANT and prefix_impl != 'persistent':
            raise ValueError(f"persist_variant={persist_variant!r} needs prefix_impl='persistent', "
                             f'got {prefix_impl!r}')
        FR.check_gemm_options(gemm_impl, hoist_conditioning, mlp_impl, prefix_impl)
        FR.check_slot_options(slot_share_window, hoist_conditioning)
        FR.check_overlap_options(overlap_conditioning, hoist_conditioning, prefix_impl)
        FR.check_gelu_options(lt_gelu_epilogue, gemm_impl)
        FR.check_attn_options(attn_impl, use_cuda_attn)
        FR.check_nocopy_options(lt_nocopy, gemm_impl)
        # Root-group chunking: g must divide R when R > g.
        FR.check_chunk_options(wide_chunk_roots, wide_chunk_min_depth, hoist_conditioning, mlp_impl, prefix_impl,
                               slot_share_window, overlap_conditioning)
        FR.chunk_group_count(batch_size, wide_chunk_roots)
        check_private_stream_options(private_streams, l2_persist, overlap_conditioning)
        check_l2_persist0_options(l2_persist0, l2_persist, private_streams, l2_persist0_window, l2_persist0_max_r,
                                  l2_persist0_order)
        check_lt_tune_mode_options(lt_tune_mode, gemm_impl)
        gemm_backends = check_gemm_backend_options(gemm_backends, gemm_impl)
        FR.check_search_options(lt_search, gemm_impl, lt_gelu_epilogue)
        # The exhaustive search times kernels like 'burst', so it needs lt_tune_mode='burst'.
        check_search_tune_options(lt_search, lt_tune_mode, gemm_backends)
        FR.check_prefix_cache_options(d0_shortcut, kv_slots, attn_impl, prefix_impl)
        FR.check_flat_options(flat_mod_gather, hoist_conditioning, overlap_conditioning)
        FR.check_splitk_options(splitk_fuse, gemm_impl, lt_nocopy)
        FR.check_side_norm_options(side_norm, merge_shared_window, attn_impl, lt_nocopy, lt_gelu_epilogue)
        FR.check_three_part_options(d2_three_part, kv_slots)
        FR.check_narrow_options(narrow_gemm, gemm_impl, lt_nocopy, splitk_fuse, lt_gelu_epilogue)
        if narrow_gemm != 'off' and overlap_conditioning:
            raise ValueError('narrow_gemm does not combine with overlap_conditioning=True')
        FR.check_fuse_partials_options(fuse_partials, merge_shared_window, attn_impl, splitk_fuse, narrow_gemm)
        FR.check_fuse_attn_out_options(fuse_attn_out, narrow_gemm, attn_impl, kv_slots)
        FR.check_narrow_rows_options(narrow_rows, narrow_gemm)
        FR.check_narrow_async_options(narrow_async, narrow_gemm)
        FR.check_narrow_stages6_options(narrow_stages6, narrow_async)
        FR.check_narrow_cold0_options(narrow_cold0, narrow_async)
        FR.check_narrow_async_prefer_options(narrow_async_prefer, narrow_async, narrow_cold0)
        FR.check_narrow_wide192_options(narrow_wide192, narrow_gemm, narrow_rows, narrow_cold0)
        FR.check_narrow_bn_gelu_options(narrow_bn_gelu, narrow_gemm)
        FR.check_action_fuse_options(action_fuse, narrow_gemm, hoist_conditioning, cond_lt, overlap_conditioning)
        FR.check_merged_stream_options(merged_stream, merge_shared_window, attn_impl, fuse_partials, flat_mod_gather)
        FR.check_cond_lt_options(cond_lt, gemm_impl, hoist_conditioning, overlap_conditioning)
        FR.check_cond_per_depth_options(cond_per_depth, hoist_conditioning, flat_mod_gather, overlap_conditioning,
                                        wide_chunk_roots, window_ahead)
        FR.check_cond_side_options(cond_side, hoist_conditioning, flat_mod_gather, overlap_conditioning, cond_per_depth,
                                   wide_chunk_roots, window_ahead, narrow_rows)
        check_cond_side_planner_options(cond_side, private_streams, l2_prefetch, gemm_backends)
        FR.check_window_ahead_options(window_ahead, hoist_conditioning, d0_shortcut, kv_slots, d2_three_part,
                                      attn_impl, prefix_impl, slot_share_window, fuse_attn_out, lt_gelu_epilogue)
        if window_ahead and layout == 'independent':
            raise ValueError("window_ahead needs a tree layout, got layout 'independent'")
        if window_ahead and overlap_conditioning:
            raise ValueError('window_ahead does not combine with overlap_conditioning=True')
        # Each per-depth group size g < R must divide R. Checked before chunk_conditioning so a conflict
        # between the two reports this option.
        FR.check_chunk_roots_by_depth(chunk_roots_by_depth, wide_chunk_roots, hoist_conditioning, mlp_impl,
                                      prefix_impl, overlap_conditioning, chunk_conditioning)
        if chunk_roots_by_depth is not None:
            FR.depth_chunk_roots(chunk_roots_by_depth, batch_size, M.HORIZON)
        FR.check_depth_chunk_cond_options(chunk_roots_by_depth, cond_per_depth, cond_side)
        FR.check_chunk_conditioning_options(chunk_conditioning, wide_chunk_roots, hoist_conditioning,
                                            overlap_conditioning)
        FR.check_l2_discard_options(l2_discard, merged_stream, window_ahead)
        L2PF.check_mode(l2_prefetch)
        if l2_prefetch != 'off' and overlap_conditioning:
            raise ValueError('l2_prefetch does not combine with overlap_conditioning=True')
        if encoder_fast and not graph_encoder:
            raise ValueError('encoder_fast=True needs graph_encoder=True')
        CO.check_option(choice_overrides)
        if choice_overrides is not None and gemm_impl != 'cublaslt':
            raise ValueError(f"choice_overrides needs gemm_impl='cublaslt', got {gemm_impl!r}")
        if (splitk_fuse != 'off' or side_norm) and overlap_conditioning:
            raise ValueError('splitk_fuse / side_norm do not combine with overlap_conditioning=True')
        if d2_three_part and overlap_conditioning:
            raise ValueError('d2_three_part does not combine with overlap_conditioning=True')
        # Without a shared-window step merge_shared_window would silently do nothing.
        if merge_shared_window and not use_shared_window:
            raise ValueError('merge_shared_window needs use_shared_window=True')
        if merge_shared_window and layout == 'independent':
            raise ValueError("merge_shared_window needs a tree layout, got layout 'independent'")
        self.model = model
        self.layout = layout
        self.use_cuda_attn = use_cuda_attn
        self.batch_size = batch_size
        self.compile_mode = compile_mode
        self.use_shared_window = use_shared_window
        self.graph_encoder = graph_encoder
        self.hoist_conditioning = hoist_conditioning
        self.mlp_impl = mlp_impl
        self.merge_shared_window = merge_shared_window
        self.triton_templates = triton_templates
        self.prefix_impl = prefix_impl
        self.persist_variant = persist_variant
        self.resolved_persist_variant = None  # set by _build
        self.gemm_impl = gemm_impl
        self.lt_report = None  # gemm_impl 'cublaslt': summary of the tuning report, set by _build
        self.slot_share_window = slot_share_window
        self.l2_persist = l2_persist
        self.l2_buffer = None  # l2_persist: the packed weight buffer, set by _build
        self.l2_layout = None
        self.l2_window = None  # l2_persist: dict(ptr, num_bytes, hit_ratio, buffer_bytes)
        self.l2_report = None  # l2_persist: summary of the L2 setup, set by _build
        # The depth-0 budget applies only when R <= l2_persist0_max_r (0 = every R). Above it there is no budget.
        self.l2_persist0_option = l2_persist0  # the config's budget in MiB, whatever R
        self.l2_persist0_max_r = l2_persist0_max_r
        budget_mb = L2P.budget_at(l2_persist0, l2_persist0_max_r, batch_size)
        window_mb = 0
        order = L2R.DEFAULT_DEPTH0_ORDER
        if budget_mb > 0:
            window_mb = l2_persist0_window
            order = l2_persist0_order
        self.l2_persist0 = budget_mb  # persisting budget in MiB (0 = off)
        self.l2_persist0_window = window_mb  # MiB packed into the window (0 = the budget)
        # 'program' or 'value'; the default when the runner has no budget
        self.l2_persist0_order = order
        self.l2_depth0 = None  # report of l2_resident.pack_depth0
        self.overlap_conditioning = overlap_conditioning
        self.split_round = None  # overlap_conditioning: the SplitRound, set by _build
        self.lt_gelu_epilogue = lt_gelu_epilogue
        self.attn_impl = attn_impl
        self.lt_nocopy = lt_nocopy
        self.wide_chunk_roots = wide_chunk_roots
        self.wide_chunk_min_depth = wide_chunk_min_depth
        self.private_streams = private_streams
        self.lt_workspace = None  # private_streams: the runner's own cuBLASLt workspace, set by _build
        self._capture_stream = None  # private_streams: the stream of both captures (set by _build, or beforehand)
        self.lt_tune_mode = lt_tune_mode
        self.gemm_backends = gemm_backends
        self.effective_gemm_backends = None  # set by resolve_gemm_backends
        self.cutlass_workspace = None  # private_streams: the runner's own CUTLASS split-K workspace
        self.lt_search = lt_search
        self.d0_shortcut = d0_shortcut
        self.flat_mod_gather = flat_mod_gather
        self.kv_slots = kv_slots
        self.splitk_fuse = splitk_fuse
        self.side_norm = side_norm
        self.d2_three_part = d2_three_part
        self.narrow_gemm = narrow_gemm
        self.fuse_partials = fuse_partials
        self.fuse_attn_out = fuse_attn_out
        self.narrow_rows = narrow_rows
        self.narrow_async = narrow_async
        self.narrow_stages6 = narrow_stages6
        self.narrow_cold0 = narrow_cold0
        self.narrow_async_prefer = narrow_async_prefer
        self.narrow_wide192 = narrow_wide192
        self.narrow_bn_gelu = narrow_bn_gelu
        self.action_fuse = action_fuse
        self.merged_stream = merged_stream
        self.cond_lt = cond_lt
        self.window_ahead = window_ahead
        self.chunk_conditioning = chunk_conditioning
        self.chunk_roots_by_depth = chunk_roots_by_depth  # None, or (depth, g) pairs
        self.l2_discard = l2_discard  # None, 'd4' or 'all'
        self.cond_per_depth = cond_per_depth
        self.cond_report = None  # cond_per_depth: schedule summary, set by _build
        self.cond_side = cond_side
        self.cond_side_report = None  # cond_side: row split and stream priorities, set by _build
        self.l2_prefetch = l2_prefetch
        self.prefetch_round = None  # l2_prefetch: the PrefetchRound, set by _build
        self.prefetch_report = None  # l2_prefetch: summary of the prefetch plan, set by _build
        self.encoder_fast = encoder_fast
        self.encoder_report = None  # encoder_fast: summary of the encoder plan, set by _build_encoder
        self.choice_overrides = choice_overrides
        self.override_report = None  # what the override file changed, set by _tune_gemms
        self._override_undo = []     # replaced decisions, restored after the build
        self.narrow_sites = None     # shapes the last narrow recording reached
        # optimized.rollout supports none of these options, so any of them switches to the fast rollout.
        uses_fast_option = hoist_conditioning or mlp_impl != 'native' or merge_shared_window or slot_share_window
        uses_fast_option = uses_fast_option or overlap_conditioning or wide_chunk_roots > 0
        uses_fast_option = uses_fast_option or attn_impl != 'native' or lt_nocopy
        uses_fast_option = uses_fast_option or d0_shortcut or flat_mod_gather or kv_slots
        uses_fast_option = uses_fast_option or splitk_fuse != 'off' or side_norm or d2_three_part
        uses_fast_option = uses_fast_option or narrow_gemm != 'off' or fuse_partials or fuse_attn_out
        uses_fast_option = uses_fast_option or narrow_rows != NG.MAX_ROWS or merged_stream or cond_lt
        uses_fast_option = uses_fast_option or window_ahead or chunk_conditioning
        uses_fast_option = uses_fast_option or chunk_roots_by_depth is not None
        uses_fast_option = uses_fast_option or narrow_bn_gelu or action_fuse or l2_discard is not None
        uses_fast_option = uses_fast_option or cond_per_depth or cond_side != 'off'
        if uses_fast_option or prefix_impl != 'native' or gemm_impl != 'torch':
            self.rollout_impl = 'fast'
        else:
            self.rollout_impl = rollout_impl
        self._compiled_round = None
        self._graph = None
        self._z = None
        self._target = None
        self._noise = None
        self._out_mean = None
        self._out_std = None
        self._out_cost = None
        self._enc_in = None
        self._compiled_encode = None
        self._enc_graph = None
        self.build_ms = None

    def resolve_persist_variant(self):
        """persist_variant -> a name in persistent_prefix.VARIANT_NAMES ('env' reads the environment)."""
        self.resolved_persist_variant = PP.resolve_variant(self.persist_variant)
        return self.resolved_persist_variant

    def _build(self, device):
        """Tune, compile, warm up and capture the graphs with this runner's tuning modes active.

        The kernel choices are read at trace time, so the captured graph keeps them. Decisions replaced by
        choice_overrides are restored afterwards, so a runner built later in the process never sees them.
        """
        try:
            self._build_in_modes(device)
        finally:
            CO.restore(self._override_undo)
            self._override_undo = []

    def _build_in_modes(self, device):
        """_build_runner inside this runner's tune mode, backend set, search mode and narrow / epilogue modes."""
        backends = self.resolve_gemm_backends()
        with LT.using_tune_mode(self.lt_tune_mode), LT.using_gemm_backends(backends), LT.search_mode(self.lt_search):
            with NG.async_mode(self.narrow_async):
                with NG.stages6_mode(self.narrow_stages6):
                    with NG.cold0_mode(self.narrow_cold0):
                        with NG.prefer_mode(self.narrow_async_prefer):
                            with EG.bn_gelu_mode(self.narrow_bn_gelu):
                                with EG.action_mode(self.action_fuse):
                                    with NG.w192_mode(self.narrow_wide192):
                                        self._build_runner(device)

    def resolve_gemm_backends(self):
        """The GEMM backends this runner really uses: gemm_backends without 'cutlass' if that extension
        is unavailable."""
        if self.effective_gemm_backends is None:
            self.effective_gemm_backends = LT.resolve_gemm_backends(self.gemm_backends)
        return self.effective_gemm_backends

    def _build_runner(self, device):
        t0 = time.perf_counter()
        prefix_variant = self.resolve_persist_variant()  # before compiling: a bad name fails fast
        if self.l2_persist and self.l2_buffer is None:
            # A private copy: packing re-points the parameters, and the other runners keep the originals.
            with torch.inference_mode(False):
                self.model = copy.deepcopy(self.model)
        if self.l2_persist0 > 0 and self.l2_buffer is None:
            # Same for the depth-0 budget, packed before the tables, the tuning and the trace see the weights.
            with torch.inference_mode(False):
                self.model = copy.deepcopy(self.model)
            self._pack_depth0_l2()
        r = self.batch_size
        rollout_plan = O.tree_plan(self.layout, str(device), batch_size=r)
        materialize_plan = rollout_plan if self.layout != 'independent' else None
        batch_idx = torch.arange(r, device=device).unsqueeze(1).expand(-1, M.ELITES)
        use_fast = self.rollout_impl == 'fast'
        tables = None
        if use_fast and self.hoist_conditioning:
            # Built eagerly here so torch.compile closes over plain tensors (like rollout_plan).
            tables = FR.get_conditioning_tables(self.model, rollout_plan)
        if self.l2_persist and self.l2_buffer is None:
            self._pack_l2(tables)
        packed = None
        if use_fast and self.prefix_impl != 'native':
            # Packed once per model and built eagerly here, so torch.compile closes over plain tensors.
            packed = PP.get_packed_weights(self.model, device)
            if self.prefix_impl == 'persistent':
                PP.load_extension()  # JIT-build the CUDA kernel now, not during the first compiled round
        slot_maps = None
        if use_fast and self.slot_share_window:
            # Built eagerly here so torch.compile closes over plain tensors (like tables).
            slot_maps = FR.get_slot_share_maps(rollout_plan)
        chunk_plan = None
        chunk_tables = None
        group_count = FR.chunk_group_count(r, self.wide_chunk_roots)
        if use_fast and group_count > 1:
            # The plan and tables of one group of g roots, built eagerly for torch.compile.
            chunk_plan = FR.get_chunk_plan(rollout_plan, self.wide_chunk_roots)
            chunk_tables = FR.get_conditioning_tables(self.model, chunk_plan)
        chunk_slot_maps = None
        if chunk_plan is not None and self.slot_share_window:
            # Slot maps of the g-root plan, built eagerly.
            chunk_slot_maps = FR.get_slot_share_maps(chunk_plan)
        flat_gather = None
        if use_fast and self.flat_mod_gather:
            # Built eagerly here so torch.compile closes over plain tensors (like tables).
            flat_gather = FR.get_flat_gather(rollout_plan)
        chunk_flat_gathers = None
        if chunk_plan is not None and flat_gather is not None:
            # Each group's rows of the flat gather indices (views), built eagerly.
            chunk_flat_gathers = FR.get_group_flat_gathers(flat_gather, group_count)
        depth_chunk_parts = None
        if use_fast and self.chunk_roots_by_depth is not None:
            # The g-root pieces of every per-depth group size, built eagerly.
            depth_roots = FR.depth_chunk_roots(self.chunk_roots_by_depth, r, len(rollout_plan.counts))
            depth_chunk_parts = FR.get_depth_chunk_parts(self.model, rollout_plan, depth_roots,
                                                         self.slot_share_window, flat_gather)
        cond_schedule = None
        if use_fast and self.cond_per_depth:
            # Conditioning groups and their remapped indices, built eagerly.
            cond_schedule = FR.get_cond_schedule(rollout_plan)
            self.cond_report = cond_schedule.summary()
            print(f"[cond_per_depth] {self.cond_report['gemms_per_round']} adaLN GEMMs per round, "
                  f"{self.cond_report['total_rows']} rows: {self.cond_report['groups']}", flush=True)
        if use_fast and self.cond_side != 'off':
            # Check the row split and create the side stream, events and workspace before anything uses them.
            self.cond_side_report = self._prepare_cond_side(device, rollout_plan, tables)
        if use_fast and self.gemm_impl == 'cublaslt':
            # Eager, before torch.compile traces lt_gemm.linear: the chosen algorithms are fixed from here on.
            self.lt_report = self._tune_gemms(device, rollout_plan, tables)
        if use_fast and self.l2_discard is not None:
            # The op's token must exist before torch.compile traces the round (dynamo lifts it as a graph input).
            # Build the kernel now, not during the first compiled round.
            L2D.prepare(device)
            if torch.device(device).type == 'cuda':
                L2D.load_extension()

        def cem_round(z_in, target_in, mean_in, std_in, eps_in):
            candidates = eps_in * std_in.unsqueeze(1) + mean_in.unsqueeze(1)
            # Match `candidates[:, 0] = mean` functionally (clean for Inductor + CUDA graphs).
            candidates = torch.cat((mean_in.unsqueeze(1), candidates[:, 1:]), dim=1)
            if materialize_plan is not None:
                candidates = materialize_plan.materialize(candidates)
            if use_fast:
                pred = FR.rollout_fast(self.model, z_in, candidates, layout=self.layout, plan=rollout_plan,
                                       use_shared_window=self.use_shared_window,
                                       hoist_conditioning=self.hoist_conditioning, mlp_impl=self.mlp_impl,
                                       use_cuda_attn=self.use_cuda_attn, tables=tables,
                                       merge_shared_window=self.merge_shared_window,
                                       prefix_impl=self.prefix_impl, packed=packed,
                                       prefix_variant=prefix_variant, gemm_impl=self.gemm_impl,
                                       slot_share_window=self.slot_share_window, slot_maps=slot_maps,
                                       lt_gelu_epilogue=self.lt_gelu_epilogue, attn_impl=self.attn_impl,
                                       lt_nocopy=self.lt_nocopy, d0_shortcut=self.d0_shortcut,
                                       flat_mod_gather=self.flat_mod_gather, kv_slots=self.kv_slots,
                                       flat_gather=flat_gather, wide_chunk_roots=self.wide_chunk_roots,
                                       wide_chunk_min_depth=self.wide_chunk_min_depth,
                                       chunk_plan=chunk_plan, chunk_tables=chunk_tables,
                                       chunk_slot_maps=chunk_slot_maps, chunk_flat_gathers=chunk_flat_gathers,
                                       splitk_fuse=self.splitk_fuse, side_norm=self.side_norm,
                                       d2_three_part=self.d2_three_part, narrow_gemm=self.narrow_gemm,
                                       fuse_partials=self.fuse_partials, fuse_attn_out=self.fuse_attn_out,
                                       narrow_rows=self.narrow_rows, merged_stream=self.merged_stream,
                                       cond_lt=self.cond_lt, window_ahead=self.window_ahead,
                                       chunk_conditioning=self.chunk_conditioning, l2_discard=self.l2_discard,
                                       chunk_roots_by_depth=self.chunk_roots_by_depth,
                                       depth_chunk_parts=depth_chunk_parts,
                                       cond_per_depth=self.cond_per_depth, cond_schedule=cond_schedule,
                                       cond_side=self.cond_side)
            else:
                pred = O.rollout(self.model, z_in, candidates, layout=self.layout,
                                 raw_ops=True, use_cuda_attn=self.use_cuda_attn, plan=rollout_plan,
                                 use_shared_window=self.use_shared_window)
            costs = (pred - target_in[:, None]).square().sum(-1)
            vals, idx = torch.topk(costs, k=M.ELITES, dim=1, largest=False)
            elites = candidates[batch_idx, idx]
            return elites.mean(dim=1), elites.std(dim=1), vals

        # A templated runner compiles with its own options (compile_kwargs), so it never reuses a
        # compile made without templates.
        compile_args = compile_kwargs(self.compile_mode, self.triton_templates)
        if use_fast and self.overlap_conditioning:
            # Four compiled parts and an eager driver with the cem_round signature, so the warm-up and
            # _record_rounds call it like the fused round.
            depth_options = dict(use_shared_window=self.use_shared_window, mlp_impl=self.mlp_impl,
                                 use_cuda_attn=self.use_cuda_attn, merge_shared_window=self.merge_shared_window,
                                 gemm_impl=self.gemm_impl, slot_share_window=self.slot_share_window,
                                 slot_maps=slot_maps, lt_gelu_epilogue=self.lt_gelu_epilogue,
                                 attn_impl=self.attn_impl, lt_nocopy=self.lt_nocopy,
                                 d0_shortcut=self.d0_shortcut, kv_slots=self.kv_slots)
            split = SplitRound(self.model, rollout_plan, materialize_plan, tables, r, depth_options)
            split.compile(compile_args)
            split.side_stream = torch.cuda.Stream(device=device)
            self.split_round = split
            self._compiled_round = split
        else:
            self._compiled_round = torch.compile(cem_round, dynamic=False, **compile_args)
        if self.l2_prefetch != 'off':
            self._wrap_prefetch(device)  # after the tuning and the l2_persist packing: the weights do not move

        self._z = torch.zeros(r, 1, 192, device=device, dtype=torch.float32)
        self._target = torch.zeros(r, 192, device=device, dtype=torch.float32)
        self._noise = torch.zeros(M.ROUNDS, r, M.CANDIDATES, M.HORIZON, M.ACTION_DIM,
                                  device=device, dtype=torch.float32)
        self._init_mean = torch.zeros(r, M.HORIZON, M.ACTION_DIM, device=device, dtype=torch.float32)
        self._init_std = torch.ones_like(self._init_mean)
        self._out_mean = torch.empty_like(self._init_mean)
        self._out_std = torch.empty_like(self._init_std)
        self._out_cost = torch.empty(r, device=device, dtype=torch.float32)

        if self.l2_persist:
            self._enable_l2(device)  # after the cuBLASLt tuning, before the warm-up and the capture
        if self.l2_persist0 > 0:
            self._enable_depth0_l2(device)  # same place

        # private_streams: the runner's own capture stream (None means torch's shared capture stream).
        if self.private_streams and self._capture_stream is None:
            self._capture_stream = torch.cuda.Stream(device=device)

        # With private_streams the warm-up and the capture use the runner's own cuBLASLt workspace.
        with self._gemm_workspace(device):
            # Warm up Inductor compilation on a side stream (PyTorch recommended CUDA-graph capture pattern).
            # These rounds also run every distinct MLP row count, so the fused_triton autotuning ends here.
            # torch.compile compiles at the first call, so the Triton template context wraps only these calls.
            s = torch.cuda.Stream(device=device)
            s.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(s):
                if self.l2_window is not None:
                    L2P.set_stream_window(self.l2_window)
                with triton_gemm_templates(self.triton_templates):
                    mean, std = self._init_mean, self._init_std
                    for _ in range(3):
                        mean, std, _ = self._compiled_round(self._z, self._target, mean, std, self._noise[0])
                if self.l2_window is not None:
                    L2P.clear_stream_window()
            torch.cuda.current_stream(device).wait_stream(s)
            torch.cuda.synchronize(device)

            # With cond_side the search graph is captured on a highest-priority stream.
            capture_priority = self._capture_priority()
            if self.l2_window is None:
                self._graph = torch.cuda.CUDAGraph()
                capture_stream = self._capture_stream
                if capture_priority is not None and capture_stream is None:
                    capture_stream = torch.cuda.Stream(device=device, priority=capture_priority)
                with torch.cuda.graph(self._graph, stream=capture_stream):
                    self._record_rounds()
            else:
                # Private capture stream with the window, then the window on every kernel node (l2_policy.py).
                if capture_priority is None:
                    self._graph, nodes = L2P.capture(device, self.l2_window, self._record_rounds)
                else:
                    self._graph, nodes = L2P.capture(device, self.l2_window, self._record_rounds,
                                                     priority=capture_priority)
                self.l2_report['graph_kernel_nodes'] = nodes
            torch.cuda.synchronize(device)
        if self.graph_encoder:
            self._build_encoder(device)
        self.build_ms = (time.perf_counter() - t0) * 1e3

    def _record_rounds(self):
        """The work captured into the search graph: all 30 compiled rounds and the output copies."""
        mean, std = self._init_mean, self._init_std
        vals = None
        for step in range(M.ROUNDS):
            mean, std, vals = self._compiled_round(self._z, self._target, mean, std, self._noise[step])
        self._out_mean.copy_(mean)
        self._out_std.copy_(std)
        self._out_cost.copy_(vals.mean(dim=1))

    def _prepare_cond_side(self, device, plan, tables):
        """Check that the plan and the tables split the adaLN rows at the same place (timestep 0 on the main
        stream, the rest on the side stream), create the side stream state on CUDA and return a report."""
        main_rows = FR.cond_side_split(plan)
        if main_rows != FR.side_main_rows(tables):
            raise RuntimeError(f'cond_side: the schedule splits at row {main_rows}, the tables at '
                               f'{FR.side_main_rows(tables)}')
        total_rows = sum(tables.unique_counts)
        chunks = CS.chunk_count(self.cond_side, tables.num_layers)
        report = dict(mode=self.cond_side, main_rows=main_rows, side_rows=total_rows - main_rows,
                      side_gemms=chunks, side_gemm_columns=int(tables.weight.shape[0]) // chunks,
                      groups=[list(group) for group in FR.cond_side_groups(len(plan.counts))])
        device = torch.device(device)
        if device.type == 'cuda':
            state = CS.ensure_state(device, use_lt=self.gemm_impl == 'cublaslt')
            lowest, highest = CS.priority_range()
            report['priority_range'] = [lowest, highest]
            report['side_stream_priority'] = int(state.stream.priority)
            report['capture_stream_priority'] = highest
        print(f"[cond_side] {self.cond_side}: {main_rows} timestep-0 rows on the main stream, "
              f"{report['side_rows']} rows on a side stream as {chunks} GEMM(s) of "
              f"{report['side_gemm_columns']} columns", flush=True)
        return report

    def _capture_priority(self):
        """Highest stream priority when cond_side is on, else None."""
        if self.cond_side == 'off':
            return None
        _, highest = CS.priority_range()
        return highest

    def _gemm_workspace(self, device):
        """Context that points lt_gemm at the runner's own workspace (private_streams only).

        A no-op without private_streams or with gemm_impl='torch'.
        """
        if not self.private_streams or self.gemm_impl != 'cublaslt':
            return contextlib.nullcontext()
        if self.lt_workspace is None:
            self.lt_workspace = LT.new_workspace(device)
        if 'cutlass' not in self.resolve_gemm_backends():
            return LT.private_workspace(device, self.lt_workspace)
        # CUTLASS split-K kernels need their own semaphore workspace too.
        if self.cutlass_workspace is None:
            self.cutlass_workspace = CG.new_workspace(device)
        return LT.private_workspace(device, self.lt_workspace, cutlass_workspace=self.cutlass_workspace)

    def _wrap_prefetch(self, device):
        """Wrap the compiled round in l2_prefetch.PrefetchRound (fork, prefetch, round, join). On CPU it just
        calls the round."""
        device = torch.device(device)
        plan = None
        side = None
        if device.type == 'cuda':
            L2PF.load_extension()  # JIT-build the kernel now, not during the warm-up
            hint = L2PF.mode_hint(self.l2_prefetch)
            plan = L2PF.build_plan(self.model, device, d0_shortcut=self.d0_shortcut, hint=hint)
            side = torch.cuda.Stream(device=device)
            self.prefetch_report = plan.summary()
            report = self.prefetch_report
            print(f"[l2_prefetch] {self.l2_prefetch}: {report['tensors']} depth-0 tensors, "
                  f"{report['range_bytes'] / 1e6:.1f} MB, hint {report['hint']}, step {report['step']} B, "
                  f"{report['blocks']} x {report['threads']} threads on a side stream", flush=True)
        self.prefetch_round = L2PF.PrefetchRound(self._compiled_round, plan, side)
        self._compiled_round = self.prefetch_round

    def _pack_l2(self, tables):
        """Repoint the predictor weights (and the hoisted adaLN table) to views of one contiguous buffer."""
        with torch.inference_mode(False):
            buffer, layout = L2R.pack_predictor_weights(self.model, tables=tables)
        self.l2_buffer = buffer
        self.l2_layout = layout

    def _enable_l2(self, device):
        """Set the persisting-L2 limit to the device maximum and a window over the packed buffer."""
        l2_info = L2P.info(device)
        limit = L2P.enable_persisting(device)
        self.l2_window = L2P.window_for(self.l2_buffer, l2_info, limit)
        self.l2_report = dict(
            l2_info=l2_info,
            persisting_limit_bytes=limit,
            window=dict(self.l2_window),
            layout=L2R.layout_summary(self.l2_buffer, self.l2_layout),
            order=list(L2R.DEFAULT_ORDER),
            note='window on the warm-up stream, the private capture stream and every captured kernel node',
        )
        window = self.l2_window
        print(f"[l2] L2 {l2_info['l2_cache_bytes']} B, persisting limit {limit} B "
              f"(max {l2_info['max_persisting_l2_bytes']} B), window {window['num_bytes']} B of "
              f"{window['buffer_bytes']} B, hit ratio {window['hit_ratio']:.3f}", flush=True)

    def _pack_depth0_l2(self):
        """Pack the depth-0 Linears that fit in the budget into one contiguous buffer, in l2_persist0_order.

        self.model must be the runner's private copy, because its parameters become views of the buffer.
        """
        with torch.inference_mode(False):
            buffer, layout, report = L2R.pack_depth0(self.model, self.depth0_window_mb(), self.l2_persist0_order)
        self.l2_buffer = buffer
        self.l2_layout = layout
        self.l2_depth0 = report

    def depth0_window_mb(self):
        """MiB the depth-0 packing (and so the window) may use: l2_persist0_window, else l2_persist0."""
        if self.l2_persist0_window > 0:
            return self.l2_persist0_window
        return self.l2_persist0

    def _enable_depth0_l2(self, device):
        """Set the persisting-L2 limit to the budget and a window from layer 0's K/V rows to the end of the buffer.

        The limit is read back from the device, since a budget above the maximum is clamped. The hit ratio is
        1.0 when the window fits in the limit, else limit / window bytes.
        """
        L2P.apply_mode(False, device, self.l2_persist0, self.l2_persist0_window, self.l2_persist0_order)
        l2_info = L2P.info(device)
        limit = int(l2_info['persisting_l2_limit_bytes'])
        maximum = int(l2_info['max_persisting_l2_bytes'])
        requested = self.l2_persist0 * L2P.MIB
        start = self.l2_depth0['window_start_bytes']
        window = L2P.window_for(self.l2_buffer, l2_info, limit, start_bytes=start)
        window['hit_ratio'] = L2P.hit_ratio_within(limit, window['num_bytes'])
        persisting_bytes = window['num_bytes'] * window['hit_ratio']
        self.l2_window = window
        self.l2_report = dict(
            l2_info=l2_info,
            budget_mb=self.l2_persist0,
            window_mb=self.depth0_window_mb(),
            order=self.l2_persist0_order,
            requested_limit_bytes=requested,
            max_persisting_l2_bytes=maximum,
            clamped=requested > maximum,
            persisting_limit_bytes=limit,
            window=dict(window),
            window_persisting_bytes=persisting_bytes,
            depth0=dict(self.l2_depth0),
            note='I45: window on the warm-up stream, the private capture stream and every captured kernel node',
        )
        clamp_note = ''
        if requested > maximum:
            clamp_note = f' (asked {requested} B, clamped to the device max {maximum} B)'
        print(f"[l2_persist0] budget {self.l2_persist0} MiB ({self.l2_persist0_order} order): persisting limit "
              f"{limit} B{clamp_note}, window {window['num_bytes']} B from byte {start} of a "
              f"{window['buffer_bytes']} B buffer, hit ratio "
              f"{window['hit_ratio']:.6f} ({persisting_bytes:.0f} B persisting), {self.l2_depth0['items']} of "
              f"{self.l2_depth0['total_items']} depth-0 Linears (next: {self.l2_depth0['next_item']})", flush=True)

    def release_l2(self):
        """Undo the depth-0 L2 budget: reset persisting lines and restore the previous limit.

        Only acts if the device is still in this runner's budget mode. Returns True if it changed something.
        """
        if self.l2_persist0 <= 0 or self.l2_buffer is None:
            return False
        device = self.l2_buffer.device
        if device.type != 'cuda':
            return False
        mode = L2P.budget_mode(self.l2_persist0, self.l2_persist0_window, self.l2_persist0_order)
        if L2P.current_mode(device) != mode:
            return False
        L2P.restore_normal_limit(device)
        return True

    def _tune_gemms(self, device, plan, tables):
        """Record the GEMM shapes of one eager rollout, then tune a cuBLASLt algorithm per shape (I08).

        The rollout runs with the same options as the compiled round, so the recorded shapes match the
        GEMMs that will be traced. Returns lt_gemm.summarize_report of the tuning report.
        """
        LT.check_strict_fp32()
        r = self.batch_size
        z = torch.zeros(r, 1, 192, device=device, dtype=torch.float32)
        actions = torch.zeros(r, M.CANDIDATES, M.HORIZON, M.ACTION_DIM, device=device, dtype=torch.float32)
        with torch.inference_mode():
            with LT.recording() as shapes:
                FR.rollout_fast(self.model, z, actions, layout=self.layout, plan=plan,
                                use_shared_window=self.use_shared_window, hoist_conditioning=True,
                                mlp_impl=self.mlp_impl, use_cuda_attn=self.use_cuda_attn, tables=tables,
                                merge_shared_window=self.merge_shared_window, gemm_impl='cublaslt',
                                slot_share_window=self.slot_share_window,
                                overlap_conditioning=self.overlap_conditioning,
                                lt_gelu_epilogue=self.lt_gelu_epilogue, attn_impl=self.attn_impl,
                                lt_nocopy=self.lt_nocopy, d0_shortcut=self.d0_shortcut,
                                flat_mod_gather=self.flat_mod_gather, kv_slots=self.kv_slots,
                                wide_chunk_roots=self.wide_chunk_roots,
                                wide_chunk_min_depth=self.wide_chunk_min_depth, cond_lt=self.cond_lt,
                                window_ahead=self.window_ahead,
                                # window_ahead needs d2_three_part; it does not change GEMM shapes otherwise.
                                d2_three_part=self.window_ahead,
                                chunk_conditioning=self.chunk_conditioning,
                                chunk_roots_by_depth=self.chunk_roots_by_depth,
                                cond_per_depth=self.cond_per_depth,
                                cond_side=self.cond_side)
        gelu_samples = None
        if self.lt_gelu_epilogue:
            gelu_samples = self._gelu_samples(device, plan, tables)
        report = LT.tune_shapes(shapes, device=device, gelu_samples=gelu_samples, tune_mode=self.lt_tune_mode,
                                gemm_backends=self.resolve_gemm_backends(), search=self.lt_search)
        summary = LT.summarize_report(report)
        # Record why CUTLASS was dropped, if it was.
        summary['requested_gemm_backends'] = list(self.gemm_backends)
        summary['cutlass_unavailable'] = None
        if 'cutlass' in self.gemm_backends and 'cutlass' not in self.resolve_gemm_backends():
            summary['cutlass_unavailable'] = CG.unavailable_reason()
        weighted = summary['weighted']
        timing = f"{summary.get('tune_mode', LT.DEFAULT_TUNE_MODE)} timing"
        if self.lt_search != 'heuristic':
            timing += f', {self.lt_search} search'
        print(f"[lt_gemm] tuned {summary['shapes']} GEMM shapes ({timing}) in "
              f"{summary['tune_seconds']:.1f} s; "
              f"per round: F.linear {weighted['default_us']:.1f} us -> chosen {weighted['chosen_us']:.1f} us; "
              f"report {summary['path']}", flush=True)
        if 'cutlass' in self.resolve_gemm_backends():
            counts = summary['backend_counts']
            print(f"[lt_gemm] backends {'+'.join(summary['gemm_backends'])}: {counts['cutlass']} shapes chose CUTLASS, "
                  f"{counts['cublaslt']} cuBLASLt, {counts['torch']} F.linear", flush=True)
            gelu_counts = summary.get('gelu_backend_counts')
            if gelu_counts is not None:
                print(f"[lt_gemm] GELU shapes: {gelu_counts['cutlass']} chose a CUTLASS exact-GELU kernel, "
                      f"{gelu_counts['cublaslt']} a cuBLASLt GELU epilogue, {gelu_counts['torch']} the bias GEMM + "
                      f"separate GELU", flush=True)
        if self.splitk_fuse == 'lt':
            summary['partials'] = self._tune_partials(device, shapes)
        if self.narrow_gemm == 'simt':
            summary['narrow'] = self._tune_narrow(device, plan, tables)
        if self.choice_overrides is not None:
            summary['overrides'] = self._apply_overrides(device)
        return summary

    def _apply_overrides(self, device):
        """Replace the tuned decisions named in the override file ('env' reads $LEWM_CHOICE_OVERRIDES).

        Invalid or unknown entries are skipped with a warning. The replaced decisions go to self._override_undo.
        """
        path = CO.resolve_path(self.choice_overrides)
        entries, problems = CO.load_overrides(path)
        baseline = None
        max_rows = NG.MAX_ROWS
        if self.narrow_gemm == 'simt':
            mode = FR.step_gemm_impl('cublaslt', self.lt_nocopy, self.splitk_fuse, self.narrow_gemm,
                                     self.narrow_rows)
            baseline = FR.narrow_baseline(mode)
            max_rows = FR.narrow_max_rows(mode)
        report, undo = CO.apply_overrides(entries, device, baseline=baseline, max_rows=max_rows,
                                          narrow_sites=self.narrow_sites)
        self._override_undo.extend(undo)
        report['option'] = self.choice_overrides
        report['path'] = path
        report['file_warnings'] = problems
        self.override_report = report
        print(f"[overrides] {len(report['applied'])} applied, {len(report['ignored'])} ignored "
              f"(file {path})", flush=True)
        return report

    def _tune_narrow(self, device, plan, tables):
        """Record the narrow GEMM sites of one eager rollout, then tune a SIMT kernel per shape (I27).

        Runs after the lt_gemm and partials choices exist. The same rollout also records the fused
        attention + to_out sites and the fused-epilogue sites when those options are on.
        """
        r = self.batch_size
        z = torch.zeros(r, 1, 192, device=device, dtype=torch.float32)
        actions = torch.zeros(r, M.CANDIDATES, M.HORIZON, M.ACTION_DIM, device=device, dtype=torch.float32)
        use_epilogue = self.narrow_bn_gelu or self.action_fuse
        epilogue_recording = contextlib.nullcontext([])
        if use_epilogue:
            epilogue_recording = EG.recording()
        with torch.inference_mode():
            with NG.recording() as sites, epilogue_recording as epilogue_sites:
                with NG.attn_recording() as attn_sites:
                    FR.rollout_fast(self.model, z, actions, layout=self.layout, plan=plan,
                                    use_shared_window=self.use_shared_window, hoist_conditioning=True,
                                    mlp_impl=self.mlp_impl, use_cuda_attn=self.use_cuda_attn, tables=tables,
                                    merge_shared_window=self.merge_shared_window, gemm_impl='cublaslt',
                                    slot_share_window=self.slot_share_window, attn_impl=self.attn_impl,
                                    lt_nocopy=self.lt_nocopy, d0_shortcut=self.d0_shortcut,
                                    flat_mod_gather=self.flat_mod_gather, kv_slots=self.kv_slots,
                                    splitk_fuse=self.splitk_fuse, side_norm=self.side_norm,
                                    d2_three_part=self.d2_three_part, narrow_gemm=self.narrow_gemm,
                                    fuse_partials=self.fuse_partials, fuse_attn_out=self.fuse_attn_out,
                                    narrow_rows=self.narrow_rows, merged_stream=self.merged_stream,
                                    cond_lt=self.cond_lt, wide_chunk_roots=self.wide_chunk_roots,
                                    wide_chunk_min_depth=self.wide_chunk_min_depth, window_ahead=self.window_ahead,
                                    chunk_conditioning=self.chunk_conditioning,
                                    chunk_roots_by_depth=self.chunk_roots_by_depth,
                                    cond_per_depth=self.cond_per_depth, cond_side=self.cond_side)
        # Every reached shape, tuned or not, so overrides can target untuned sites.
        self.narrow_sites = CO.recorded_shapes(sites)
        mode = FR.step_gemm_impl('cublaslt', self.lt_nocopy, self.splitk_fuse, self.narrow_gemm, self.narrow_rows)
        baseline = FR.narrow_baseline(mode)
        report = NG.tune_narrow(sites, device=device, baseline=baseline, max_rows=self.narrow_rows)
        summary = NG.summarize_narrow(report)
        weighted = summary['weighted']
        print(f"[narrow_gemm] {len(summary['shapes'])} narrow shapes ({baseline}) in {summary['tune_seconds']:.1f} s; "
              f"per round: existing {weighted['current_us']:.1f} us -> chosen {weighted['chosen_us']:.1f} us "
              f"({weighted['chosen_calls']} calls narrow); report {summary['path']}", flush=True)
        if summary.get('narrow_async'):
            async_weighted = summary['async']['weighted']
            print(f"[narrow_gemm] async (cp.async) variants: per round {async_weighted['current_us']:.1f} us (sync "
                  f"decisions) -> {async_weighted['chosen_us']:.1f} us ({async_weighted['chosen_calls']} calls "
                  f"switched to an async variant)", flush=True)
        if summary.get('narrow_cold0'):
            cold_weighted = summary['cold0']['weighted']
            print(f"[narrow_gemm] cold depth-0 tuning: per round {cold_weighted['current_us']:.1f} us (async "
                  f"decisions, cold L2) -> {cold_weighted['chosen_us']:.1f} us ({cold_weighted['chosen_calls']} "
                  f"depth-0 calls switched)", flush=True)
        if summary.get('narrow_async_prefer') is not None:
            prefer = summary['prefer']
            prefer_weighted = prefer['weighted']
            print(f"[narrow_gemm] async prefer (tolerance {prefer['tolerance']:g}): per round "
                  f"{prefer_weighted['current_us']:.1f} us (async decisions) -> {prefer_weighted['chosen_us']:.1f} us "
                  f"warm ({prefer_weighted['chosen_calls']} calls switched to an async variant)", flush=True)
        if summary.get('narrow_wide192'):
            w192 = summary['w192']
            w192_weighted = w192['weighted']
            print(f"[narrow_gemm] w192 (192 x 64 tile): {len(w192['shapes'])} sites, per round "
                  f"{w192_weighted['current_us']:.1f} us (current decisions) -> {w192_weighted['chosen_us']:.1f} us "
                  f"({w192_weighted['chosen_calls']} calls switched to a w192 variant)", flush=True)
        if self.fuse_attn_out:
            summary['attn_out'] = self._tune_attn_out(device, attn_sites, baseline)
        if use_epilogue:
            summary['epilogue'] = self._tune_epilogue(device, epilogue_sites, baseline, FR.narrow_max_rows(mode))
        return summary

    def _tune_epilogue(self, device, epilogue_sites, baseline, max_rows):
        """Tune the fused epilogue kernels per recorded site, after tune_narrow (I40)."""
        report = EG.tune_epilogue(epilogue_sites, device=device, baseline=baseline, max_rows=max_rows)
        summary = EG.summarize_epilogue(report)
        weighted = summary['all_weighted']
        print(f"[epilogue_gemm] {len(summary['sites'])} sites ({baseline}) in {summary['tune_seconds']:.1f} s; per "
              f"round: existing {weighted['current_us']:.1f} us -> chosen {weighted['chosen_us']:.1f} us "
              f"({weighted['chosen_calls']} calls fused, {summary['kernels_removed']} kernels removed); report "
              f"{summary['path']}", flush=True)
        return summary

    def _tune_attn_out(self, device, attn_sites, baseline):
        """Tune the fused attention + to_out kernel per recorded site, after tune_narrow (I29)."""
        report = NG.tune_attn_out(attn_sites, device=device, baseline=baseline)
        summary = NG.summarize_attn_out(report)
        weighted = summary['weighted']
        print(f"[narrow_gemm] attention + to_out: {len(summary['sites'])} sites ({baseline}) in "
              f"{summary['tune_seconds']:.1f} s; per round: existing {weighted['current_us']:.1f} us -> chosen "
              f"{weighted['chosen_us']:.1f} us ({weighted['chosen_calls']} calls fused); report {summary['path']}",
              flush=True)
        return summary

    def _tune_partials(self, device, shapes):
        """Tune strided-batched K-slice partials for the split-K shapes (I26).

        A shape keeps them only if they beat its tuned split-K GEMM + reduce.
        """
        partial_shapes = FR.skl_shapes(shapes)
        report = LT.tune_partials(partial_shapes, device=device, search=self.lt_search)
        summary = LT.summarize_partials(report)
        weighted = summary['weighted']
        print(f"[lt_gemm] partials: {len(summary['shapes'])} shapes in {summary['tune_seconds']:.1f} s; per round: "
              f"existing {weighted['current_us']:.1f} us -> chosen {weighted['chosen_us']:.1f} us "
              f"({weighted['chosen_calls']} calls batched); report {summary['path']}", flush=True)
        return summary

    def _gelu_samples(self, device, plan, tables, scene=12, seed=0):
        """Real MLP up-projection inputs for lt_gemm's GELU exactness check.

        Runs one eager rollout from a real scene with N(0, 1) actions, like the first CEM round.
        Returns {GemmShape: (x, weight, bias)} for the first call of each shape.
        """
        r = self.batch_size
        with torch.inference_mode():
            pixels, _ = M.image_pair(scene)
            z = self.model.encode({'pixels': pixels.to(device)})['emb']
            z = z.expand(r, 1, z.shape[-1]).contiguous()
            gen = torch.Generator(device=device).manual_seed(seed)
            samples = torch.randn(r, M.CANDIDATES, M.HORIZON, M.ACTION_DIM, generator=gen, device=device)
            if self.layout != 'independent':
                samples = plan.materialize(samples)
            with LT.recording():
                with LT.gelu_sampling() as gelu_inputs:
                    FR.rollout_fast(self.model, z, samples, layout=self.layout, plan=plan,
                                    use_shared_window=self.use_shared_window, hoist_conditioning=True,
                                    mlp_impl=self.mlp_impl, use_cuda_attn=self.use_cuda_attn, tables=tables,
                                    merge_shared_window=self.merge_shared_window, gemm_impl='cublaslt',
                                    slot_share_window=self.slot_share_window,
                                    overlap_conditioning=self.overlap_conditioning, lt_gelu_epilogue=True,
                                    attn_impl=self.attn_impl, lt_nocopy=self.lt_nocopy,
                                    d0_shortcut=self.d0_shortcut, flat_mod_gather=self.flat_mod_gather,
                                    kv_slots=self.kv_slots, wide_chunk_roots=self.wide_chunk_roots,
                                    wide_chunk_min_depth=self.wide_chunk_min_depth,
                                    chunk_roots_by_depth=self.chunk_roots_by_depth,
                                    cond_per_depth=self.cond_per_depth, cond_side=self.cond_side)
        return gelu_inputs

    def _build_encoder(self, device):
        """Capture the encoder: R observations and R goals as one compiled batch of 2R in its own CUDA graph.

        The static input is [2R, 1, 3, 224, 224] (observations first, then goals). The graph writes z and
        the goal target straight into the search graph's _z and _target.
        """
        r = self.batch_size
        self._enc_in = torch.zeros(encoder_input_shape(r), device=device, dtype=torch.float32)

        if self.encoder_fast:
            plan = self._plan_encoder(device)

            def encode_both(pixels):
                return EF.encode(self.model, pixels, plan)
        else:

            def encode_both(pixels):
                return self.model.encode({'pixels': pixels})['emb']

        compile_args = compile_kwargs(self.compile_mode, self.triton_templates)
        self._compiled_encode = torch.compile(encode_both, dynamic=False, **compile_args)

        # Same workspace and capture stream as the search graph.
        with self._gemm_workspace(device):
            s = torch.cuda.Stream(device=device)
            s.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(s):
                with triton_gemm_templates(self.triton_templates):
                    for _ in range(3):
                        self._compiled_encode(self._enc_in)
            torch.cuda.current_stream(device).wait_stream(s)
            torch.cuda.synchronize(device)

            self._enc_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._enc_graph, stream=self._capture_stream):
                emb = self._compiled_encode(self._enc_in)
                z, target = split_encoder_output(emb, r)
                self._z.copy_(z)
                self._target.copy_(target)
            torch.cuda.synchronize(device)

    def _plan_encoder(self, device):
        """Choose the fastest exact encoder plan at this runner's batch size and keep its report."""
        use_lt = self.gemm_impl == 'cublaslt'
        plan, report = EF.choose_plan(self.model, device, use_lt=use_lt, search=self.lt_search,
                                      batch_size=self.batch_size)
        self.encoder_report = report
        if isinstance(self.lt_report, dict):
            self.lt_report['encoder_fast'] = report
        return plan

    def _stage_images(self, pixels, goal):
        """Host-to-device copies of the R observation and R goal CPU images into the encoder graph's input.

        pixels and goal are [R, 1, 3, 224, 224]: rows 0..R-1 of the static input get pixels, rows R..2R-1 goal.
        """
        r = self.batch_size
        check_image_batch('pixels', pixels, r)
        check_image_batch('goal', goal, r)
        self._enc_in[0:r].copy_(pixels)
        self._enc_in[r:2 * r].copy_(goal)

    def _replay_encoder(self):
        self._enc_graph.replay()

    @torch.inference_mode()
    def encode_only(self, pixels, goal):
        """(z [R, 1, 192], target [R, 192]) from the graphed encoder alone (graph_encoder runners).

        pixels and goal are [R, 1, 3, 224, 224] CPU images (R = batch_size). Used by benchmark checks.
        """
        if not self.graph_encoder:
            raise ValueError('encode_only needs a runner built with graph_encoder=True')
        device = next(self.model.parameters()).device
        if self._graph is None:
            self._build(device)
        self._stage_images(pixels, goal)
        self._replay_encoder()
        return self._z.clone(), self._target.clone()

    @torch.inference_mode()
    def request(self, pixels, goal, seed):
        """Single-request (R=1) or multi-request (R=batch_size, seed=int or sequence of R ints) solve.

        = launch() + outputs(): build on first use, encode, fill the noise, replay, copy the plan to the CPU.
        """
        launch_request(self, pixels, goal, seed)
        return read_outputs(self)

    def ensure_built(self):
        """Build (tune, compile, capture) on first use. Returns the model's device."""
        device = next(self.model.parameters()).device
        if self._graph is None:
            self._build(device)
        return device

    @torch.inference_mode()
    def launch(self, pixels, goal, seed):
        """Encode, fill the noise and replay the search graph on the CURRENT stream, without waiting.

        A driver can launch several runners on different streams before it waits. The plan stays in the
        static output buffers until outputs() or the next launch.
        """
        launch_request(self, pixels, goal, seed)

    @torch.inference_mode()
    def outputs(self):
        """The plan of the last launch as a request() dict of CPU tensors."""
        return read_outputs(self)


class SplitRound:
    """One CEM round as four parts, so the conditioning of timesteps >= 1 can overlap depth 0 (I13).

    start(mean, std, eps) -> (candidates, mods0)       sample the candidates + the timestep-0 rows mods[0]
    cond_rest(candidates) -> [mods[1], ..., mods[4]]   conditioning rows of the later timesteps
    depth0(z, candidates, mods0) -> (x, cache, pred)   depth 0 of the rollout (reads mods[0] only)
    finish(x, cache, candidates, mods0, rest, target) -> (mean, std, vals)
                                                       depths 1-4, goal cost, top-k elites, mean / std

    Calling the object runs one round and has the signature of cuda_planner's cem_round. With side_stream
    set (CUDA), cond_rest runs on side_stream while depth0 runs on the current (main) stream; the main
    stream waits for side_stream before depth 1, the first depth that reads rows of timesteps >= 1.
    Without side_stream (CPU tests) the parts run one after the other.
    compile() swaps in torch.compile'd parts. The driver itself stays eager: Inductor emits single-stream
    code, and the whole-search CUDA graph capture records the fork / join of the two streams.
    stream_log counts the driver's side-stream calls (and those made while the side stream was capturing).
    """

    def __init__(self, model, plan, materialize_plan, tables, batch_size, depth_options):
        self.model = model
        self.plan = plan
        self.materialize_plan = materialize_plan
        self.tables = tables
        self.batch_size = batch_size
        # rollout_fast_depth keyword arguments (mods / tables are added per call).
        self.depth_options = depth_options
        self.gemm_impl = depth_options.get('gemm_impl', 'torch')
        device = plan.representatives[0].device
        self.batch_idx = torch.arange(batch_size, device=device).unsqueeze(1).expand(-1, M.ELITES)
        self.side_stream = None
        # The parts the driver calls; compile() replaces them.
        self.start = self.sample_and_first_conditioning
        self.cond_rest = self.rest_conditioning
        self.depth0 = self.first_depth
        self.finish = self.later_depths_and_refit
        self.stream_log = dict(side_calls=0, captured_side_calls=0, main_stream_id=None, side_stream_id=None)

    def actions_of(self, candidates):
        return candidates.reshape(self.batch_size * M.CANDIDATES, M.HORIZON, M.ACTION_DIM)

    def sample_and_first_conditioning(self, mean, std, eps):
        candidates = eps * std.unsqueeze(1) + mean.unsqueeze(1)
        # Same as cem_round: `candidates[:, 0] = mean` written functionally.
        candidates = torch.cat((mean.unsqueeze(1), candidates[:, 1:]), dim=1)
        if self.materialize_plan is not None:
            candidates = self.materialize_plan.materialize(candidates)
        acts = self.actions_of(candidates)
        mods0 = FR.first_conditioning(self.model, acts, self.plan, self.tables, self.gemm_impl)
        return candidates, mods0

    def rest_conditioning(self, candidates):
        acts = self.actions_of(candidates)
        return FR.rest_conditioning(self.model, acts, self.plan, self.tables)

    def first_depth(self, z, candidates, mods0):
        acts = self.actions_of(candidates)
        x = O.rollout_start(z, self.plan)
        # Depth 0 only reads mods[0], so a one-entry list is enough.
        return FR.rollout_fast_depth(self.model, x, None, acts, 0, self.plan, mods=[mods0], tables=self.tables,
                                     **self.depth_options)

    def later_depths_and_refit(self, x, cache, candidates, mods0, rest, target):
        acts = self.actions_of(candidates)
        mods = [mods0]
        for rows in rest:
            mods.append(rows)
        pred = None
        for depth in range(1, len(self.plan.counts)):
            x, cache, pred = FR.rollout_fast_depth(self.model, x, cache, acts, depth, self.plan, mods=mods,
                                                   tables=self.tables, **self.depth_options)
        pred = pred.reshape(self.batch_size, M.CANDIDATES, -1)
        costs = (pred - target[:, None]).square().sum(-1)
        vals, idx = torch.topk(costs, k=M.ELITES, dim=1, largest=False)
        elites = candidates[self.batch_idx, idx]
        return elites.mean(dim=1), elites.std(dim=1), vals

    def compile(self, compile_args):
        """Compile each part on its own (same options as the fused round)."""
        self.start = torch.compile(self.sample_and_first_conditioning, dynamic=False, **compile_args)
        self.cond_rest = torch.compile(self.rest_conditioning, dynamic=False, **compile_args)
        self.depth0 = torch.compile(self.first_depth, dynamic=False, **compile_args)
        self.finish = torch.compile(self.later_depths_and_refit, dynamic=False, **compile_args)

    def __call__(self, z, target, mean, std, eps):
        candidates, mods0 = self.start(mean, std, eps)
        if self.side_stream is None:
            rest = self.cond_rest(candidates)
            x, cache, _ = self.depth0(z, candidates, mods0)
        else:
            main = torch.cuda.current_stream(candidates.device)
            # Fork: the side stream starts once the candidates exist.
            self.side_stream.wait_stream(main)
            with torch.cuda.stream(self.side_stream):
                side_capturing = torch.cuda.is_current_stream_capturing()
                rest = self.cond_rest(candidates)
            self.note_side_call(main, side_capturing)
            x, cache, _ = self.depth0(z, candidates, mods0)
            # Join: depth 1 is the first depth that reads the rows made on the side stream.
            main.wait_stream(self.side_stream)
        return self.finish(x, cache, candidates, mods0, rest, target)

    def note_side_call(self, main, side_capturing):
        log = self.stream_log
        log['side_calls'] += 1
        if side_capturing:
            log['captured_side_calls'] += 1
        log['main_stream_id'] = main.stream_id
        log['side_stream_id'] = self.side_stream.stream_id


# --------------------------------------------------------------------------------------------------
# Concurrent stream parts (T06)
# --------------------------------------------------------------------------------------------------

def check_private_stream_options(private_streams, l2_persist, overlap_conditioning):
    """private_streams does not combine with l2_persist or overlap_conditioning (their streams are shared)."""
    if not private_streams:
        return
    if l2_persist:
        raise ValueError('private_streams does not support l2_persist (the L2 capture stream is not private)')
    if overlap_conditioning:
        raise ValueError('private_streams does not support overlap_conditioning (the I13 side stream is not '
                         'private)')


def check_cond_side_planner_options(cond_side, private_streams, l2_prefetch, gemm_backends):
    """cond_side does not combine with private_streams, l2_prefetch or a CUTLASS backend.

    The side stream restores the default cuBLASLt workspace, l2_prefetch has its own fork/join driver, and
    a CUTLASS split-K workspace would be shared by both streams.
    """
    if cond_side == 'off':
        return
    if private_streams:
        raise ValueError(f'cond_side={cond_side!r} does not combine with private_streams=True')
    if l2_prefetch != 'off':
        raise ValueError(f'cond_side={cond_side!r} does not combine with l2_prefetch={l2_prefetch!r}')
    if 'cutlass' in tuple(gemm_backends):
        raise ValueError(f'cond_side={cond_side!r} does not combine with a CUTLASS GEMM backend')


def check_l2_persist0_options(l2_persist0, l2_persist, private_streams, l2_persist0_window=0, l2_persist0_max_r=0,
                              l2_persist0_order=L2R.DEFAULT_DEPTH0_ORDER):
    """Validate the depth-0 L2 budget options (checked on the config values, whatever the batch size).

    l2_persist0, l2_persist0_window and l2_persist0_max_r are ints >= 0. A nonzero window or max_r, or the
    'value' order, needs a budget. A budget does not combine with l2_persist or private_streams.
    """
    L2P.check_budget(l2_persist0)
    L2P.check_window(l2_persist0_window, l2_persist0)
    L2P.check_max_r(l2_persist0_max_r, l2_persist0)
    L2R.check_depth0_order(l2_persist0_order)
    if l2_persist0_order != L2R.DEFAULT_DEPTH0_ORDER and l2_persist0 == 0:
        raise ValueError(f'l2_persist0_order={l2_persist0_order!r} needs l2_persist0 > 0')
    if l2_persist0 == 0:
        return
    if l2_persist:
        raise ValueError('l2_persist0 does not combine with l2_persist=True (I12 already persists every weight)')
    if private_streams:
        raise ValueError('private_streams does not support l2_persist0 (the L2 capture stream is not private)')


def check_gemm_backend_options(gemm_backends, gemm_impl):
    """Validate gemm_backends; any set but the default needs gemm_impl='cublaslt'. Returns the ordered set."""
    backends = LT.check_gemm_backends(gemm_backends)
    if backends != LT.DEFAULT_GEMM_BACKENDS and gemm_impl != 'cublaslt':
        raise ValueError(f"gemm_backends={backends} needs gemm_impl='cublaslt', got {gemm_impl!r}")
    return backends


def check_lt_tune_mode_options(lt_tune_mode, gemm_impl):
    """lt_tune_mode must be a known tune mode, and any mode but 'burst' needs gemm_impl='cublaslt'."""
    LT.check_tune_mode(lt_tune_mode)
    if lt_tune_mode != LT.DEFAULT_TUNE_MODE and gemm_impl != 'cublaslt':
        raise ValueError(f"lt_tune_mode={lt_tune_mode!r} needs gemm_impl='cublaslt', got {gemm_impl!r}")


def check_search_tune_options(lt_search, lt_tune_mode, gemm_backends):
    """An exhaustive lt_search needs lt_tune_mode='burst', since it times candidates with short burst runs."""
    LT.check_search_setting(lt_search, lt_tune_mode, LT.check_gemm_backends(gemm_backends))


def check_parts(parts, batch_size):
    """Raise a clear ValueError unless `parts` is an int >= 1 and the batch size R is a multiple of it."""
    if isinstance(parts, bool) or not isinstance(parts, int) or parts < 1:
        raise ValueError(f'parts must be an int >= 1, got {parts!r}')
    if batch_size < 1 or batch_size % parts != 0:
        raise ValueError(f'batch_size R={batch_size} must be a multiple of parts={parts} '
                         f'(each of the {parts} parts serves R / {parts} requests)')


def part_ranges(batch_size, parts):
    """[(start, stop)] per part: part k serves the global roots k * (R / parts) .. (k + 1) * (R / parts) - 1."""
    check_parts(parts, batch_size)
    size = batch_size // parts
    ranges = []
    for k in range(parts):
        start = k * size
        ranges.append((start, start + size))
    return ranges


def request_seeds(seed, batch_size):
    """The R per-request seeds of a batched request (the rule of fill_request_noise, over the GLOBAL roots).

    An int seed gives seed + 0 .. seed + R - 1; a sequence must hold exactly R seeds.
    """
    if isinstance(seed, int):
        seeds = []
        for i in range(batch_size):
            seeds.append(seed + i)
        return seeds
    seeds = []
    for value in seed:
        seeds.append(int(value))
    if len(seeds) != batch_size:
        raise ValueError(f'expected {batch_size} seeds (one per request), got {len(seeds)}')
    return seeds


def check_batch_rows(name, images, batch_size):
    """Raise a clear ValueError unless `images` is a tensor with batch_size rows in dim 0."""
    if not isinstance(images, torch.Tensor):
        raise ValueError(f'{name} must be a tensor with {batch_size} requests in dim 0, got {type(images).__name__}')
    if images.dim() == 0 or images.shape[0] != batch_size:
        raise ValueError(f'{name} must have {batch_size} requests in dim 0, got shape {list(images.shape)}')


def concat_outputs(part_outputs):
    """One request() dict from the parts' dicts: every key concatenated in part order (= global root order)."""
    result = {}
    for key in OUTPUT_KEYS:
        tensors = []
        for out in part_outputs:
            tensors.append(out[key])
        result[key] = torch.cat(tensors, dim=0)
    return result


def new_distinct_streams(count, device, avoid=()):
    """`count` CUDA streams whose raw handles differ from each other and from the streams in `avoid`.

    torch.cuda.Stream() hands out the next stream of a round-robin pool (STREAM_POOL_SIZE per priority), so two
    streams made far apart can be the same CUDA stream. Streams made one after the other are distinct; the check
    guards against anything else taking streams from the pool in between.
    """
    taken = set()
    for stream in avoid:
        taken.add(stream.cuda_stream)
    streams = []
    tries = 0
    while len(streams) < count:
        tries += 1
        if tries > 2 * STREAM_POOL_SIZE:
            raise RuntimeError(f'could not get {count} distinct CUDA streams from the stream pool')
        stream = torch.cuda.Stream(device=device)
        if stream.cuda_stream in taken:
            continue
        taken.add(stream.cuda_stream)
        streams.append(stream)
    return streams


class ConcurrentRunner:
    """R requests served as `parts` independent runners of R / parts requests, replayed on separate streams (T06).

    Each part is a WholeSearchCUDAGraph with private_streams=True and its own CUDA stream, so one part's
    memory-bound kernels can overlap another part's GEMMs. Root i of part k is global root k * (R / parts) + i
    and gets that root's seed, so the plans match a single R runner up to FP32 rounding from the different
    GEMM row counts. Without CUDA the parts run one after another.
    """

    def __init__(self, model, parts=2, batch_size=2, **runner_options):
        check_parts(parts, batch_size)
        if 'private_streams' in runner_options:
            raise ValueError('ConcurrentRunner sets private_streams=True on its parts itself')
        self.model = model
        self.parts = parts
        self.batch_size = batch_size
        self.part_size = batch_size // parts
        self.ranges = part_ranges(batch_size, parts)
        self.runner_options = dict(runner_options)
        self.runners = []
        for _ in range(parts):
            self.runners.append(self._new_part())
        self.streams = None  # one CUDA stream per part, made by ensure_built on CUDA
        self.built = False
        self.build_ms = None

    def _new_part(self):
        return WholeSearchCUDAGraph(self.model, batch_size=self.part_size, private_streams=True,
                                    **self.runner_options)

    def ensure_built(self):
        """Make the streams and build every part on first use, before any part is launched. Returns the device."""
        device = torch.device(next(self.model.parameters()).device)
        if self.built:
            return device
        start = time.perf_counter()
        if device.type == 'cuda':
            main = torch.cuda.current_stream(device)
            # Part streams and capture streams in one go, so no two of them are the same pool stream.
            streams = new_distinct_streams(2 * self.parts, device, avoid=[main])
            self.streams = streams[:self.parts]
            for k in range(self.parts):
                self.runners[k]._capture_stream = streams[self.parts + k]
        for runner in self.runners:
            runner.ensure_built()
        self.built = True
        self.build_ms = (time.perf_counter() - start) * 1e3
        return device

    @torch.inference_mode()
    def request(self, pixels, goal, seed):
        """R requests: pixels and goal [R, 1, 3, 224, 224] CPU images, seed an int or R ints.

        Returns the request() dict of a single R runner: 'actions' [R, 5, 10], 'std' [R, 5, 10], 'cost' [R].
        """
        check_batch_rows('pixels', pixels, self.batch_size)
        check_batch_rows('goal', goal, self.batch_size)
        seeds = request_seeds(seed, self.batch_size)
        device = self.ensure_built()
        self.launch_parts(pixels, goal, seeds, device)
        part_outputs = []
        for runner in self.runners:
            part_outputs.append(runner.outputs())
        return concat_outputs(part_outputs)

    def launch_parts(self, pixels, goal, seeds, device):
        """Launch every part on its own stream, then make the current stream wait for all part streams.

        seeds: the R global seeds. Without streams (no CUDA) every part is launched on the current stream.
        """
        main = None
        if self.streams is not None:
            main = torch.cuda.current_stream(device)
        for k in range(self.parts):
            start, stop = self.ranges[k]
            part_pixels = pixels[start:stop]
            part_goal = goal[start:stop]
            part_seeds = seeds[start:stop]
            runner = self.runners[k]
            if self.streams is None:
                runner.launch(part_pixels, part_goal, part_seeds)
                continue
            stream = self.streams[k]
            stream.wait_stream(main)
            with torch.cuda.stream(stream):
                runner.launch(part_pixels, part_goal, part_seeds)
        if self.streams is not None:
            for stream in self.streams:
                main.wait_stream(stream)
