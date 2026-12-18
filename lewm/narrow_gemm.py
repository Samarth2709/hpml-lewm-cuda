"""Custom FP32 SIMT GEMM kernels for the narrow predictor GEMMs (I27), and the tuner that picks one per shape.

The predictor GEMMs of a CEM round have few rows (M = 30 to 480) and N, K in {192, 1024, 2048, 3072}. At this size
cuBLAS is limited by per-kernel latency, not bandwidth. csrc/narrow_gemm.cu gives each CTA all M rows (or one row
block) of a BN-column tile, stages K chunks of x and w in shared memory with float4 loads, and gives every thread
TM x TN outputs. Every product is an FP32 FMA summed in k-ascending order (no tensor cores, no TF32, no atomics), so
every variant of the direct kernel returns the same bits.

Custom ops (torch.compile and CUDA graph safe, each with a register_fake):
  narrow_linear             y = epilogue(x @ w^T + bias); epilogue none, bias, or bias + exact erf GELU
  narrow_linear_partials    K-slice partials [S, M, N]; the consumer kernel adds them and the bias in a fixed order
  *_blocked, *_wide, *_async, *_deep, *_w192
                            the same kernel with row blocks for M > 64 (I30a), BM = 128 tiles (I31), cp.async
                            pipelines with 3 to 6 stages (I35, I36), and a 192 x 64 tile for M = 180 (I59)
  narrow_attn_out_partials  single-query attention over at most 3 keys fused into the to_out partials (I29). With
                            K = 16 heads x 64 and S = 16, slice h is head h, so each CTA computes that head's
                            attention straight into its shared-memory x tile.
x may be row-strided (inner dimension contiguous, row stride a multiple of 4 floats, 16-byte aligned); otherwise it is
copied first. w is the [N, K] row-major weight.

Variant tables (same order as in the .cu file): VARIANTS, WIDE_VARIANTS, ASYNC_VARIANTS, DEEP_VARIANTS and
W192_VARIANTS. A decision stores an index into their concatenation, FULL_INDEX_VARIANTS.

Tuning runs eagerly, before graph capture. recording() collects the GEMM sites of one round. tune_narrow checks every
candidate against F.linear (+ F.gelu) on two random problems, times the correct ones in a CUDA graph, and picks a
narrow kernel only when it beats the site's existing cuBLASLt path by lt_gemm.MIN_GAIN. tune_attn_out does the same
for the fused attention sites. Runner options turn on extra tuning steps through context managers: async_mode
(narrow_async), stages6_mode (narrow_stages6), cold0_mode (narrow_cold0: tune depth-0 sites on a cold L2),
prefer_mode (narrow_async_prefer) and w192_mode (narrow_wide192). choice_key adds one element per active option, so
configs never read each other's decisions.
"""
import collections
import contextlib
import datetime
import json
import os
from pathlib import Path
import time
from typing import Optional

import torch
import torch.nn.functional as F

import cuda_attention2 as CA2
import lt_gemm as LT
import persistent_prefix as PP

SOURCE = Path(__file__).resolve().parent / 'csrc' / 'narrow_gemm.cu'
EXTENSION_NAME = 'lewm_narrow_gemm'
CUDA_FLAGS = ('-O3', '-arch=sm_89', '-lineinfo')
FORBIDDEN_FLAGS = PP.FORBIDDEN_FLAGS + LT.FORBIDDEN_FLAGS

MAX_ROWS = 64
WIDE_MAX_ROWS = 192          # I30a: largest M tuned with row blocks (narrow_rows=192)
WIDER_MAX_ROWS = 480         # I31: every form and the wide variants up to this M (narrow_rows=480)
MAX_BLOCKED_ROWS = 1024      # csrc MAX_BLOCKED_ROWS: largest M of the row-blocked ops
P4_MAX_ROWS = 420            # I33: narrow_rows=420: the I30a rule plus partials sites with M in P4_ROWS
P4_ROWS = (420,)             # I33: rows of the depth-4 merged step (P*2 + N = 120 + 300)
P4_PREFERRED_SPLITS = 8      # I33: S of the cuBLASLt partials at M = 420
NARROW_ROWS_OPTIONS = (MAX_ROWS, WIDE_MAX_ROWS, WIDER_MAX_ROWS)   # narrow_gemm_bench --max-rows values
ROLLOUT_ROWS_OPTIONS = NARROW_ROWS_OPTIONS + (P4_MAX_ROWS,)       # fast_rollout narrow_rows values
# (name, BM, BN, BK, TM, TN) in the order of the variant table in csrc/narrow_gemm.cu.
Variant = collections.namedtuple('Variant', ['name', 'bm', 'bn', 'bk', 'tm', 'tn'])
VARIANTS = (
    Variant('m32_n16_k64_t128', 32, 16, 64, 2, 2),
    Variant('m32_n32_k32_t128', 32, 32, 32, 2, 4),
    Variant('m32_n32_k64_t128', 32, 32, 64, 2, 4),
    Variant('m32_n64_k32_t128', 32, 64, 32, 4, 4),
    Variant('m32_n64_k32_t256', 32, 64, 32, 2, 4),
    Variant('m32_n128_k16_t256', 32, 128, 16, 4, 4),
    Variant('m64_n16_k64_t128', 64, 16, 64, 4, 2),
    Variant('m64_n32_k32_t128', 64, 32, 32, 4, 4),
    Variant('m64_n32_k32_t256', 64, 32, 32, 2, 4),
    Variant('m64_n64_k32_t256', 64, 64, 32, 4, 4),
    Variant('m64_n64_k16_t128', 64, 64, 16, 4, 8),
    Variant('m64_n128_k16_t256', 64, 128, 16, 4, 8),
)
VARIANT_NAMES = tuple(variant.name for variant in VARIANTS)
# I31: BM = 128 variants, run only through the row-blocked wide ops.
WIDE_VARIANTS = (
    Variant('m128_n64_k16_t256', 128, 64, 16, 8, 4),
    Variant('m128_n32_k32_t256', 128, 32, 32, 8, 2),
    Variant('m128_n128_k16_t256', 128, 128, 16, 8, 8),
    Variant('m128_n64_k16_t128', 128, 64, 16, 8, 8),
)
WIDE_VARIANT_NAMES = tuple(variant.name for variant in WIDE_VARIANTS)
# Decision index space: VARIANTS, then the wide table.
ALL_VARIANTS = VARIANTS + WIDE_VARIANTS
ALL_VARIANT_NAMES = VARIANT_NAMES + WIDE_VARIANT_NAMES
# I35: cp.async pipelined variants: a VARIANTS tile with STAGES chunks in flight. Name = twin + '_s<STAGES>'.
AsyncVariant = collections.namedtuple('AsyncVariant', ['name', 'bm', 'bn', 'bk', 'tm', 'tn', 'stages'])
ASYNC_STAGES = (3, 4)
ASYNC_VARIANTS = (
    AsyncVariant('m32_n16_k64_t128_s3', 32, 16, 64, 2, 2, 3),
    AsyncVariant('m32_n16_k64_t128_s4', 32, 16, 64, 2, 2, 4),
    AsyncVariant('m32_n32_k32_t128_s3', 32, 32, 32, 2, 4, 3),
    AsyncVariant('m32_n32_k32_t128_s4', 32, 32, 32, 2, 4, 4),
    AsyncVariant('m32_n32_k64_t128_s3', 32, 32, 64, 2, 4, 3),
    AsyncVariant('m32_n32_k64_t128_s4', 32, 32, 64, 2, 4, 4),
    AsyncVariant('m32_n64_k32_t128_s3', 32, 64, 32, 4, 4, 3),
    AsyncVariant('m32_n64_k32_t128_s4', 32, 64, 32, 4, 4, 4),
    AsyncVariant('m64_n32_k32_t128_s3', 64, 32, 32, 4, 4, 3),
    AsyncVariant('m64_n32_k32_t128_s4', 64, 32, 32, 4, 4, 4),
    AsyncVariant('m64_n64_k32_t256_s3', 64, 64, 32, 4, 4, 3),
    AsyncVariant('m64_n64_k32_t256_s4', 64, 64, 32, 4, 4, 4),
    AsyncVariant('m64_n64_k16_t128_s3', 64, 64, 16, 4, 8, 3),
    AsyncVariant('m64_n64_k16_t128_s4', 64, 64, 16, 4, 8, 4),
)
ASYNC_VARIANT_NAMES = tuple(variant.name for variant in ASYNC_VARIANTS)
# Decision index space: ALL_VARIANTS, then the async table.
CHOICE_VARIANTS = ALL_VARIANTS + ASYNC_VARIANTS
CHOICE_VARIANT_NAMES = ALL_VARIANT_NAMES + ASYNC_VARIANT_NAMES
ASYNC_KEY = 'as'                # I35: last key element under async_mode(True)
# I36: the async kernel with 5 or 6 stages, for the tiles picked at M = 30 / 60. Name = twin + '_s<STAGES>'.
DEEP_STAGES = (5, 6)
DEEP_VARIANTS = (
    AsyncVariant('m32_n16_k64_t128_s5', 32, 16, 64, 2, 2, 5),
    AsyncVariant('m32_n16_k64_t128_s6', 32, 16, 64, 2, 2, 6),
    AsyncVariant('m32_n32_k32_t128_s5', 32, 32, 32, 2, 4, 5),
    AsyncVariant('m32_n32_k32_t128_s6', 32, 32, 32, 2, 4, 6),
    AsyncVariant('m32_n64_k32_t128_s5', 32, 64, 32, 4, 4, 5),
    AsyncVariant('m32_n64_k32_t128_s6', 32, 64, 32, 4, 4, 6),
    AsyncVariant('m64_n64_k32_t256_s5', 64, 64, 32, 4, 4, 5),
)
DEEP_VARIANT_NAMES = tuple(variant.name for variant in DEEP_VARIANTS)
# Decision index space: CHOICE_VARIANTS, then the deep table.
INDEX_VARIANTS = CHOICE_VARIANTS + DEEP_VARIANTS
INDEX_VARIANT_NAMES = CHOICE_VARIANT_NAMES + DEEP_VARIANT_NAMES
# I59: BM = 192, BN = 64, 8 x 8 outputs per thread (192 threads). stages 0 = register-staged kernel,
# 3 / 4 = cp.async kernel. Name = 'm192_n64_k<BK>_t192' (+ '_s<STAGES>').
W192_VARIANTS = (
    AsyncVariant('m192_n64_k8_t192', 192, 64, 8, 8, 8, 0),
    AsyncVariant('m192_n64_k16_t192', 192, 64, 16, 8, 8, 0),
    AsyncVariant('m192_n64_k8_t192_s3', 192, 64, 8, 8, 8, 3),
    AsyncVariant('m192_n64_k8_t192_s4', 192, 64, 8, 8, 8, 4),
    AsyncVariant('m192_n64_k16_t192_s3', 192, 64, 16, 8, 8, 3),
    AsyncVariant('m192_n64_k16_t192_s4', 192, 64, 16, 8, 8, 4),
)
W192_VARIANT_NAMES = tuple(variant.name for variant in W192_VARIANTS)
# Decision index space: INDEX_VARIANTS, then the w192 table.
FULL_INDEX_VARIANTS = INDEX_VARIANTS + W192_VARIANTS
FULL_INDEX_VARIANT_NAMES = INDEX_VARIANT_NAMES + W192_VARIANT_NAMES
W192_MIN_ROWS = 128             # I59: a w192 site has more rows than this
W192_MAX_ROWS = 192             # and at most this many (csrc W192_ROWS: one row block)
W192_KEY = 'w192'               # I59: last key element of a w192 site under w192_mode(True)
STAGES6_KEY = 's6'              # I36: async key element under stages6_mode(True)
COLD0_KEY = 'c0'                # I36: last async key element of a depth-0 site under cold0_mode(True)
PREFER_KEY = 'asf'              # I37: async key element under prefer_mode, followed by the tolerance
PREFER_MAX_TOLERANCE = 1.0      # I37: largest narrow_async_prefer tolerance (async kernel up to 2x slower warm)
FLUSH_BYTES = 64 * 1024 * 1024  # I36: flush_l2 writes this much (the L4 L2 is 48 MB)
STATIC_SMEM_LIMIT = 48 * 1024   # csrc STATIC_SMEM_LIMIT
ASYNC_SMEM_LIMIT = 99 * 1024    # csrc ASYNC_SMEM_LIMIT (dynamic shared memory per CTA on sm_89)
SMEM_PAD = 4  # floats of padding per shared-memory row (csrc SMEM_PAD)

EPILOGUE_NONE = 0
EPILOGUE_BIAS = 1
EPILOGUE_GELU = 2   # bias + exact erf GELU

PARTIAL_SPLITS = (4, 8, 16)
BASELINES = ('rows', 'skl')

# Tuning: each correct candidate is timed with REPEATS graph replays; the FINALISTS fastest and the existing path
# are re-timed with FINAL_REPEATS replays (lt_gemm.time_in_graph, median per call).
REPEATS = 30
WARMUPS = 5
FINAL_REPEATS = 100
FINAL_WARMUPS = 10
FINALISTS = 3

# A decision: variant index in FULL_INDEX_VARIANTS and splits (0 = direct kernel with its bias / GELU epilogue,
# S > 0 = K-slice partials).
NarrowChoice = collections.namedtuple('NarrowChoice', ['variant', 'splits'])

# I29: the fused attention + to_out partials (csrc ATTN_* constants). K = 16 heads x 64 = 1024, S = 16 slices.
ATTN_HEADS = 16
ATTN_HEAD_DIM = 64
ATTN_DEPTH = ATTN_HEADS * ATTN_HEAD_DIM
ATTN_MAX_KEYS = 3
# The key list of one single-query attention: parts a and b (read at row a_rows[m], or m without a_rows), then part c
# (read at row m). Unused parts are None; part c is always there.
AttnKeys = collections.namedtuple('AttnKeys', ['ka', 'va', 'kb', 'vb', 'a_rows', 'kc', 'vc'])
# A fused site: rows M, to_out's N, keys per part, rows of the gathered parts (= M without parts a / b), whether the
# parts are read through a row map, whether to_out has a bias.
AttnSite = collections.namedtuple('AttnSite', ['m', 'n', 'pa', 'pb', 'pc', 'a_count', 'has_rows', 'has_bias'])

_EXTENSION = None
_CHOICES = {}      # choice_key -> dict(variant=name or None, splits, chosen, entry)
_RECORDING = None  # a list of (GemmShape, partials_ok) while `recording()` is active, else None
_ATTN_CHOICES = {}       # attn_choice_key -> dict(variant=name or None, chosen, entry)
_ATTN_RECORDING = None   # a list of AttnSite while `attn_recording()` is active, else None
_ASYNC = False           # I35: True inside async_mode(True)
_STAGES6 = False         # I36: True inside stages6_mode(True)
_COLD0 = False           # I36: True inside cold0_mode(True)
_PREFER = None           # I37: tolerance inside prefer_mode(tolerance), else None
_SITE_DEPTH = None       # I36: tree depth of the sites being dispatched or recorded
_W192 = False            # I59: True inside w192_mode(True)


# --------------------------------------------------------------------------------------------------
# Variants and shapes
# --------------------------------------------------------------------------------------------------

def variant_index(name):
    """The index of a variant name in FULL_INDEX_VARIANTS."""
    if name not in FULL_INDEX_VARIANT_NAMES:
        raise ValueError(f'narrow_gemm: unknown variant {name!r}; known: {FULL_INDEX_VARIANT_NAMES}')
    return FULL_INDEX_VARIANT_NAMES.index(name)


def variant_by_name(name):
    return FULL_INDEX_VARIANTS[variant_index(name)]


def variant_name(index):
    """The name of a decision's variant index (FULL_INDEX_VARIANTS)."""
    return FULL_INDEX_VARIANT_NAMES[index]


def is_wide_variant(index):
    """I31: True for an index of the wide table (it runs through the wide row-blocked ops)."""
    if index < len(VARIANTS):
        return False
    return index < len(ALL_VARIANTS)


def is_async_variant(index):
    """I35: True for an index of the async table (it runs through the async row-blocked ops)."""
    if index < len(ALL_VARIANTS):
        return False
    return index < len(CHOICE_VARIANTS)


def is_deep_variant(index):
    """I36: True for an index of the deep table (it runs through the deep row-blocked ops)."""
    if index < len(CHOICE_VARIANTS):
        return False
    return index < len(INDEX_VARIANTS)


def is_w192_variant(index):
    """I59: True for an index of the w192 table (it runs through the w192 op)."""
    return index >= len(INDEX_VARIANTS)


def w192_table_index(index):
    """I59: the index inside W192_VARIANTS of a FULL_INDEX_VARIANTS index."""
    if not is_w192_variant(index):
        raise ValueError(f'narrow_gemm: {index} is not a w192 variant index')
    return index - len(INDEX_VARIANTS)


def is_w192_name(name):
    """I59: True for the name of a w192 variant."""
    return name in W192_VARIANT_NAMES


def w192_variant_smem_bytes(variant):
    """I59: shared memory of a w192 variant: two static buffers (stages 0, as variant_smem_bytes) or STAGES dynamic
    buffers (as async_variant_smem_bytes) of x [BM, BK + pad] and w [BN, BK + pad] floats."""
    if variant.stages == 0:
        return variant_smem_bytes(variant)
    return async_variant_smem_bytes(variant)


def deep_table_index(index):
    """I36: the index inside DEEP_VARIANTS of an INDEX_VARIANTS index."""
    if not is_deep_variant(index):
        raise ValueError(f'narrow_gemm: {index} is not a deep variant index')
    return index - len(CHOICE_VARIANTS)


def is_pipelined(variant):
    """I35 / I36: True for a variant of the async or the deep table (it has a sync twin)."""
    return variant.name in ASYNC_VARIANT_NAMES or variant.name in DEEP_VARIANT_NAMES


def async_table_index(index):
    """I35: the index inside ASYNC_VARIANTS of a CHOICE_VARIANTS index."""
    if not is_async_variant(index):
        raise ValueError(f'narrow_gemm: {index} is not an async variant index')
    return index - len(ALL_VARIANTS)


def same_tile(a, b):
    """True when two variants have the same (BM, BN, BK, TM, TN)."""
    return (a.bm, a.bn, a.bk, a.tm, a.tn) == (b.bm, b.bn, b.bk, b.tm, b.tn)


def async_twin(variant):
    """I35: the VARIANTS entry with the same tile as an async or deep `variant` (its bitwise twin)."""
    twins = []
    for old in VARIANTS:
        if same_tile(old, variant):
            twins.append(old)
    if len(twins) != 1:
        raise ValueError(f'narrow_gemm: async variant {variant.name} has {len(twins)} twins in VARIANTS')
    return twins[0]


def async_variant_smem_bytes(variant):
    """I35: dynamic shared memory of an async variant: STAGES buffers of x [BM, BK + pad] and w [BN, BK + pad]."""
    return variant.stages * (variant.bm + variant.bn) * (variant.bk + SMEM_PAD) * 4


def wide_table_index(index):
    """I31: the index inside WIDE_VARIANTS of an ALL_VARIANTS index."""
    if not is_wide_variant(index):
        raise ValueError(f'narrow_gemm: {index} is not a wide variant index')
    return index - len(VARIANTS)


def variant_threads(variant):
    return (variant.bm // variant.tm) * (variant.bn // variant.tn)


def variant_smem_bytes(variant):
    """Static shared memory of a variant: two buffers of x [BM, BK + pad] and w [BN, BK + pad] floats."""
    return 2 * (variant.bm + variant.bn) * (variant.bk + SMEM_PAD) * 4


def attn_variant_smem_bytes(variant):
    """I29: static shared memory of a variant's fused kernel: the attention tile [BM, 64 + pad] and two buffers of
    w [BN, BK + pad] floats."""
    tile = variant.bm * (ATTN_HEAD_DIM + SMEM_PAD)
    buffers = 2 * variant.bn * (variant.bk + SMEM_PAD)
    return (tile + buffers) * 4


def eligible(shape, max_rows=MAX_ROWS):
    """True for a GEMM the narrow kernel can run: 1 <= M <= max_rows, K a multiple of 16 (so every BM has a
    variant whose BK divides K), and a bias if the shape has GELU.
    """
    shape = LT.GemmShape(*shape)
    if shape.m < 1 or shape.m > max_rows:
        return False
    if shape.k < 16 or shape.k % 16 != 0:
        return False
    if shape.gelu and not shape.has_bias:
        return False
    return True


def is_wide(shape):
    """I30a: True for a shape with more than MAX_ROWS rows (it runs with row blocks)."""
    shape = LT.GemmShape(*shape)
    return shape.m > MAX_ROWS


def wider_tuning(shape, max_rows):
    """I31: True when a wide shape (M > MAX_ROWS) is tuned with every form and every ALL_VARIANTS entry
    (max_rows = WIDER_MAX_ROWS, i.e. narrow_rows=480).
    """
    shape = LT.GemmShape(*shape)
    if not is_wide(shape):
        return False
    return max_rows >= WIDER_MAX_ROWS


def p4_tuning(shape, max_rows):
    """I33: True for a shape above WIDE_MAX_ROWS under max_rows = P4_MAX_ROWS (narrow_rows=420)."""
    shape = LT.GemmShape(*shape)
    if max_rows != P4_MAX_ROWS:
        return False
    return shape.m > WIDE_MAX_ROWS


def p4_site_ok(shape, partials_ok):
    """I33: True for the only sites above WIDE_MAX_ROWS that the p4 rule tunes: K-slice partials sites (to_out
    and the MLP down-projection) with M in P4_ROWS. False for the QKV, the MLP up-projection and other M.
    """
    shape = LT.GemmShape(*shape)
    if shape.gelu:
        return False
    if not partials_ok:
        return False
    return shape.m in P4_ROWS


def wide_site_ok(shape, partials_ok, max_rows=WIDE_MAX_ROWS):
    """True when a site may be tuned. M <= MAX_ROWS: always. Wide sites (M > MAX_ROWS): only K-slice partials
    or bias + GELU sites under narrow_rows=192, every site under narrow_rows=480, only p4_site_ok under narrow_rows=420.
    """
    shape = LT.GemmShape(*shape)
    if not is_wide(shape):
        return True
    if p4_tuning(shape, max_rows):
        return p4_site_ok(shape, partials_ok)
    if wider_tuning(shape, max_rows):
        return True
    if shape.gelu:
        return True
    return bool(partials_ok)


def variant_fits(variant, shape, splits):
    """True when `variant` can run `shape` with K split into `splits` slices (1 = the whole K).
    M <= MAX_ROWS needs BM >= M (one row block); a wide shape runs with row blocks of any BM.
    """
    shape = LT.GemmShape(*shape)
    if not is_wide(shape) and variant.bm < shape.m:
        return False
    if shape.k % splits != 0:
        return False
    slice_depth = shape.k // splits
    return slice_depth % variant.bk == 0


def epilogue_of(has_bias, gelu):
    if gelu:
        if not has_bias:
            raise ValueError('narrow_gemm: the GELU epilogue needs a bias')
        return EPILOGUE_GELU
    if has_bias:
        return EPILOGUE_BIAS
    return EPILOGUE_NONE


def wider_candidate_list(shape, partials_ok):
    """I31: candidates of a wide shape under wider_tuning: every ALL_VARIANTS entry as the direct
    kernel, then (partials sites without GELU) every (variant, S) whose BK divides K / S.
    """
    shape = LT.GemmShape(*shape)
    rows = []
    for variant in ALL_VARIANTS:
        if variant_fits(variant, shape, 1):
            rows.append((variant.name, 0))
    if partials_ok and not shape.gelu:
        for splits in PARTIAL_SPLITS:
            for variant in ALL_VARIANTS:
                if variant_fits(variant, shape, splits):
                    rows.append((variant.name, splits))
    return rows


def p4_candidate_list(shape, partials_ok):
    """I33: candidates of a p4 site: the K-slice partials form only, every fitting (variant, S) of
    VARIANTS for S in PARTIAL_SPLITS. Empty when p4_site_ok is False.
    """
    shape = LT.GemmShape(*shape)
    rows = []
    if not p4_site_ok(shape, partials_ok):
        return rows
    for splits in PARTIAL_SPLITS:
        for variant in VARIANTS:
            if variant_fits(variant, shape, splits):
                rows.append((variant.name, splits))
    return rows


def candidate_list(shape, partials_ok, max_rows=WIDE_MAX_ROWS):
    """[(variant name, splits)] of one shape: every fitting variant as the direct kernel (splits 0),
    then, at partials sites without GELU, every fitting (variant, S) for S in PARTIAL_SPLITS.
    A wide plain shape tries only the partials form. wider_tuning and p4_tuning shapes use their own lists.
    """
    shape = LT.GemmShape(*shape)
    if p4_tuning(shape, max_rows):
        return p4_candidate_list(shape, partials_ok)
    if wider_tuning(shape, max_rows):
        return wider_candidate_list(shape, partials_ok)
    direct_ok = True
    if is_wide(shape) and not shape.gelu:
        direct_ok = False
    rows = []
    for variant in VARIANTS:
        if direct_ok and variant_fits(variant, shape, 1):
            rows.append((variant.name, 0))
    if partials_ok and not shape.gelu:
        for splits in PARTIAL_SPLITS:
            for variant in VARIANTS:
                if variant_fits(variant, shape, splits):
                    rows.append((variant.name, splits))
    return rows


# --------------------------------------------------------------------------------------------------
# Extension (lazy JIT build, like persistent_prefix.py)
# --------------------------------------------------------------------------------------------------

def check_build_flags(flags):
    for flag in flags:
        if flag in FORBIDDEN_FLAGS:
            raise ValueError(f'narrow_gemm: {flag} breaks strict FP32')


def build_directory():
    """Build directory in ~/.cache (not the repository), one per torch version."""
    version = torch.__version__.replace('+', '_')
    return os.path.join(os.path.expanduser('~'), '.cache', 'lewm_narrow_gemm', f'torch-{version}')


def load_extension():
    """Build (first call only, about a minute) and load the CUDA extension."""
    global _EXTENSION
    if _EXTENSION is not None:
        return _EXTENSION
    if not torch.cuda.is_available():
        raise RuntimeError('lewm::narrow_linear needs CUDA')
    check_build_flags(CUDA_FLAGS)
    PP.prepare_build_environment()  # CUDA_HOME and ninja, like the persistent prefix kernel
    from torch.utils import cpp_extension
    # cpp_extension reads CUDA_HOME once, when it is first imported (possibly before this call).
    if cpp_extension.CUDA_HOME is None and os.path.isdir(PP.DEFAULT_CUDA_HOME):
        cpp_extension.CUDA_HOME = PP.DEFAULT_CUDA_HOME
    directory = build_directory()
    os.makedirs(directory, exist_ok=True)
    extension = cpp_extension.load(name=EXTENSION_NAME, sources=[str(SOURCE)],
                                   extra_cuda_cflags=list(CUDA_FLAGS), build_directory=directory,
                                   verbose=True)
    check_extension(extension)
    check_attn_extension(extension)
    check_wide_extension(extension)
    check_async_extension(extension)
    check_deep_extension(extension)
    check_w192_extension(extension)
    _EXTENSION = extension
    return _EXTENSION


def check_extension(extension):
    """The built extension must have the same variants (names, order and tile sizes) as VARIANTS."""
    names = tuple(extension.variant_names)
    if names != VARIANT_NAMES:
        raise RuntimeError(f'narrow_gemm: the extension has variants {names}, narrow_gemm.VARIANTS has '
                           f'{VARIANT_NAMES}')
    for variant, sizes in zip(VARIANTS, extension.variant_shapes):
        want = [variant.bm, variant.bn, variant.bk, variant.tm, variant.tn, variant_threads(variant),
                variant_smem_bytes(variant)]
        if list(sizes) != want:
            raise RuntimeError(f'narrow_gemm: variant {variant.name} has sizes {list(sizes)} in the extension, '
                               f'expected {want}')
    if int(extension.max_rows) != MAX_ROWS:
        raise RuntimeError(f'narrow_gemm: the extension has max_rows {extension.max_rows}, expected {MAX_ROWS}')
    blocked = getattr(extension, 'max_blocked_rows', None)
    if blocked is not None and int(blocked) != MAX_BLOCKED_ROWS:
        raise RuntimeError(f'narrow_gemm: the extension has max_blocked_rows {blocked}, expected {MAX_BLOCKED_ROWS}')


def check_wide_extension(extension):
    """The extension's wide table must match WIDE_VARIANTS (names, order, tiles, shared memory)."""
    names = getattr(extension, 'wide_variant_names', None)
    if names is None:
        raise RuntimeError('narrow_gemm: the extension has no wide variant table (rebuild it)')
    names = tuple(names)
    if names != WIDE_VARIANT_NAMES:
        raise RuntimeError(f'narrow_gemm: the extension has wide variants {names}, narrow_gemm.WIDE_VARIANTS has '
                           f'{WIDE_VARIANT_NAMES}')
    for variant, sizes in zip(WIDE_VARIANTS, extension.wide_variant_shapes):
        want = [variant.bm, variant.bn, variant.bk, variant.tm, variant.tn, variant_threads(variant),
                variant_smem_bytes(variant)]
        if list(sizes) != want:
            raise RuntimeError(f'narrow_gemm: wide variant {variant.name} has sizes {list(sizes)} in the extension, '
                               f'expected {want}')


def check_async_extension(extension):
    """The extension's async table must match ASYNC_VARIANTS (names, order, tiles, STAGES,
    shared memory).
    """
    names = getattr(extension, 'async_variant_names', None)
    if names is None:
        raise RuntimeError('narrow_gemm: the extension has no async variant table (rebuild it)')
    names = tuple(names)
    if names != ASYNC_VARIANT_NAMES:
        raise RuntimeError(f'narrow_gemm: the extension has async variants {names}, narrow_gemm.ASYNC_VARIANTS has '
                           f'{ASYNC_VARIANT_NAMES}')
    for variant, sizes in zip(ASYNC_VARIANTS, extension.async_variant_shapes):
        want = [variant.bm, variant.bn, variant.bk, variant.tm, variant.tn, variant.stages, variant_threads(variant),
                async_variant_smem_bytes(variant)]
        if list(sizes) != want:
            raise RuntimeError(f'narrow_gemm: async variant {variant.name} has sizes {list(sizes)} in the extension, '
                               f'expected {want}')


def check_deep_extension(extension):
    """The extension's deep table must match DEEP_VARIANTS (names, order, tiles, STAGES, shared
    memory).
    """
    names = getattr(extension, 'deep_variant_names', None)
    if names is None:
        raise RuntimeError('narrow_gemm: the extension has no deep variant table (rebuild it)')
    names = tuple(names)
    if names != DEEP_VARIANT_NAMES:
        raise RuntimeError(f'narrow_gemm: the extension has deep variants {names}, narrow_gemm.DEEP_VARIANTS has '
                           f'{DEEP_VARIANT_NAMES}')
    for variant, sizes in zip(DEEP_VARIANTS, extension.deep_variant_shapes):
        want = [variant.bm, variant.bn, variant.bk, variant.tm, variant.tn, variant.stages, variant_threads(variant),
                async_variant_smem_bytes(variant)]
        if list(sizes) != want:
            raise RuntimeError(f'narrow_gemm: deep variant {variant.name} has sizes {list(sizes)} in the extension, '
                               f'expected {want}')


def check_w192_extension(extension):
    """The extension's w192 table must match W192_VARIANTS (names, order, tiles, STAGES, threads,
    shared memory) and W192_ROWS.
    """
    names = getattr(extension, 'w192_variant_names', None)
    if names is None:
        raise RuntimeError('narrow_gemm: the extension has no w192 variant table (rebuild it)')
    names = tuple(names)
    if names != W192_VARIANT_NAMES:
        raise RuntimeError(f'narrow_gemm: the extension has w192 variants {names}, narrow_gemm.W192_VARIANTS has '
                           f'{W192_VARIANT_NAMES}')
    for variant, sizes in zip(W192_VARIANTS, extension.w192_variant_shapes):
        want = [variant.bm, variant.bn, variant.bk, variant.tm, variant.tn, variant.stages, variant_threads(variant),
                w192_variant_smem_bytes(variant)]
        if list(sizes) != want:
            raise RuntimeError(f'narrow_gemm: w192 variant {variant.name} has sizes {list(sizes)} in the extension, '
                               f'expected {want}')
    rows = int(extension.w192_rows)
    if rows != W192_MAX_ROWS:
        raise RuntimeError(f'narrow_gemm: the extension has w192_rows {rows}, expected {W192_MAX_ROWS}')


def check_attn_extension(extension):
    """The fused kernel table must match VARIANTS (names, order, tiles), with the fused kernel's
    shared memory and the same attention constants.
    """
    names = tuple(extension.attn_variant_names)
    if names != VARIANT_NAMES:
        raise RuntimeError(f'narrow_gemm: the extension has fused variants {names}, expected {VARIANT_NAMES}')
    for variant, sizes in zip(VARIANTS, extension.attn_variant_shapes):
        want = [variant.bm, variant.bn, variant.bk, variant.tm, variant.tn, variant_threads(variant),
                attn_variant_smem_bytes(variant)]
        if list(sizes) != want:
            raise RuntimeError(f'narrow_gemm: fused variant {variant.name} has sizes {list(sizes)} in the extension, '
                               f'expected {want}')
    constants = (int(extension.attn_heads), int(extension.attn_head_dim), int(extension.attn_max_keys))
    if constants != (ATTN_HEADS, ATTN_HEAD_DIM, ATTN_MAX_KEYS):
        raise RuntimeError(f'narrow_gemm: the extension has attention constants {constants}, expected '
                           f'{(ATTN_HEADS, ATTN_HEAD_DIM, ATTN_MAX_KEYS)}')


def readable_input(x):
    """x itself when the kernel can read it in place (inner dimension contiguous, row stride >= K and a multiple of 4
    floats, 16-byte aligned data pointer), else a contiguous copy."""
    if LT.row_strided_ok(x) and x.data_ptr() % 16 == 0:
        return x
    return x.clone(memory_format=torch.contiguous_format)


def readable_weight(weight):
    """weight itself when it is contiguous and 16-byte aligned (also a row-slice view), else a contiguous copy."""
    if weight.is_contiguous() and weight.data_ptr() % 16 == 0:
        return weight
    return weight.clone(memory_format=torch.contiguous_format)


# --------------------------------------------------------------------------------------------------
# Custom ops
# --------------------------------------------------------------------------------------------------

@torch.library.custom_op('lewm::narrow_linear', mutates_args=())
def narrow_linear(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor], variant: int,
                  epilogue: int) -> torch.Tensor:
    """y [M, N] = epilogue(x [M, K] @ weight [N, K]^T + bias) with the narrow kernel `variant` (index in VARIANTS).

    epilogue: EPILOGUE_NONE (bias must be None), EPILOGUE_BIAS or EPILOGUE_GELU (bias + exact erf GELU).
    variant and epilogue are Python ints, so they are constants under torch.compile.
    """
    if x.device.type != 'cuda':
        raise RuntimeError(f'lewm::narrow_linear runs on CUDA only, got {x.device}')
    extension = load_extension()
    x = readable_input(x)
    weight = readable_weight(weight)
    if epilogue == EPILOGUE_NONE:
        if bias is not None:
            raise ValueError('lewm::narrow_linear: EPILOGUE_NONE takes no bias')
        bias_arg = x.new_empty(0)
    else:
        if bias is None:
            raise ValueError(f'lewm::narrow_linear: epilogue {epilogue} needs a bias')
        bias_arg = bias.contiguous()
    return extension.linear(x, weight, bias_arg, variant, epilogue)


@narrow_linear.register_fake
def _narrow_linear_fake(x, weight, bias, variant, epilogue):
    return x.new_empty((x.shape[0], weight.shape[0]))


@torch.library.custom_op('lewm::narrow_linear_partials', mutates_args=())
def narrow_linear_partials(x: torch.Tensor, weight: torch.Tensor, splits: int, variant: int) -> torch.Tensor:
    """out [S, M, N]: out[s] = x[:, s*k:(s+1)*k] @ weight[:, s*k:(s+1)*k]^T, k = K / S, no bias (S = splits)."""
    if x.device.type != 'cuda':
        raise RuntimeError(f'lewm::narrow_linear_partials runs on CUDA only, got {x.device}')
    extension = load_extension()
    x = readable_input(x)
    weight = readable_weight(weight)
    return extension.partials(x, weight, splits, variant)


@narrow_linear_partials.register_fake
def _narrow_linear_partials_fake(x, weight, splits, variant):
    return x.new_empty((splits, x.shape[0], weight.shape[0]))


def bias_argument(x, bias, epilogue, op_name):
    """The bias tensor the extension takes: an empty tensor for EPILOGUE_NONE (bias must be None), else bias."""
    if epilogue == EPILOGUE_NONE:
        if bias is not None:
            raise ValueError(f'{op_name}: EPILOGUE_NONE takes no bias')
        return x.new_empty(0)
    if bias is None:
        raise ValueError(f'{op_name}: epilogue {epilogue} needs a bias')
    return bias.contiguous()


@torch.library.custom_op('lewm::narrow_linear_blocked', mutates_args=())
def narrow_linear_blocked(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor], variant: int,
                          epilogue: int) -> torch.Tensor:
    """I30a: narrow_linear with ceil(M / BM) row blocks (1 <= M <= MAX_BLOCKED_ROWS, any BM)."""
    if x.device.type != 'cuda':
        raise RuntimeError(f'lewm::narrow_linear_blocked runs on CUDA only, got {x.device}')
    extension = load_extension()
    x = readable_input(x)
    weight = readable_weight(weight)
    bias_arg = bias_argument(x, bias, epilogue, 'lewm::narrow_linear_blocked')
    return extension.linear_blocked(x, weight, bias_arg, variant, epilogue)


@narrow_linear_blocked.register_fake
def _narrow_linear_blocked_fake(x, weight, bias, variant, epilogue):
    return x.new_empty((x.shape[0], weight.shape[0]))


@torch.library.custom_op('lewm::narrow_linear_partials_blocked', mutates_args=())
def narrow_linear_partials_blocked(x: torch.Tensor, weight: torch.Tensor, splits: int, variant: int) -> torch.Tensor:
    """I30a: narrow_linear_partials with ceil(M / BM) row blocks (1 <= M <= MAX_BLOCKED_ROWS, any BM)."""
    if x.device.type != 'cuda':
        raise RuntimeError(f'lewm::narrow_linear_partials_blocked runs on CUDA only, got {x.device}')
    extension = load_extension()
    x = readable_input(x)
    weight = readable_weight(weight)
    return extension.partials_blocked(x, weight, splits, variant)


@narrow_linear_partials_blocked.register_fake
def _narrow_linear_partials_blocked_fake(x, weight, splits, variant):
    return x.new_empty((splits, x.shape[0], weight.shape[0]))


@torch.library.custom_op('lewm::narrow_linear_wide', mutates_args=())
def narrow_linear_wide(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor], variant: int,
                       epilogue: int) -> torch.Tensor:
    """I31: narrow_linear_blocked with the wide variant `variant` (index in WIDE_VARIANTS), M <= MAX_BLOCKED_ROWS."""
    if x.device.type != 'cuda':
        raise RuntimeError(f'lewm::narrow_linear_wide runs on CUDA only, got {x.device}')
    extension = load_extension()
    x = readable_input(x)
    weight = readable_weight(weight)
    bias_arg = bias_argument(x, bias, epilogue, 'lewm::narrow_linear_wide')
    return extension.linear_wide(x, weight, bias_arg, variant, epilogue)


@narrow_linear_wide.register_fake
def _narrow_linear_wide_fake(x, weight, bias, variant, epilogue):
    return x.new_empty((x.shape[0], weight.shape[0]))


@torch.library.custom_op('lewm::narrow_linear_partials_wide', mutates_args=())
def narrow_linear_partials_wide(x: torch.Tensor, weight: torch.Tensor, splits: int, variant: int) -> torch.Tensor:
    """I31: narrow_linear_partials_blocked with the wide variant `variant` (index in WIDE_VARIANTS)."""
    if x.device.type != 'cuda':
        raise RuntimeError(f'lewm::narrow_linear_partials_wide runs on CUDA only, got {x.device}')
    extension = load_extension()
    x = readable_input(x)
    weight = readable_weight(weight)
    return extension.partials_wide(x, weight, splits, variant)


@narrow_linear_partials_wide.register_fake
def _narrow_linear_partials_wide_fake(x, weight, splits, variant):
    return x.new_empty((splits, x.shape[0], weight.shape[0]))


@torch.library.custom_op('lewm::narrow_linear_async', mutates_args=())
def narrow_linear_async(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor], variant: int,
                        epilogue: int) -> torch.Tensor:
    """I35: narrow_linear_blocked with the async variant `variant` (index in ASYNC_VARIANTS), M <= MAX_BLOCKED_ROWS."""
    if x.device.type != 'cuda':
        raise RuntimeError(f'lewm::narrow_linear_async runs on CUDA only, got {x.device}')
    extension = load_extension()
    x = readable_input(x)
    weight = readable_weight(weight)
    bias_arg = bias_argument(x, bias, epilogue, 'lewm::narrow_linear_async')
    return extension.linear_async(x, weight, bias_arg, variant, epilogue)


@narrow_linear_async.register_fake
def _narrow_linear_async_fake(x, weight, bias, variant, epilogue):
    return x.new_empty((x.shape[0], weight.shape[0]))


@torch.library.custom_op('lewm::narrow_linear_partials_async', mutates_args=())
def narrow_linear_partials_async(x: torch.Tensor, weight: torch.Tensor, splits: int, variant: int) -> torch.Tensor:
    """I35: narrow_linear_partials_blocked with the async variant `variant` (index in ASYNC_VARIANTS)."""
    if x.device.type != 'cuda':
        raise RuntimeError(f'lewm::narrow_linear_partials_async runs on CUDA only, got {x.device}')
    extension = load_extension()
    x = readable_input(x)
    weight = readable_weight(weight)
    return extension.partials_async(x, weight, splits, variant)


@narrow_linear_partials_async.register_fake
def _narrow_linear_partials_async_fake(x, weight, splits, variant):
    return x.new_empty((splits, x.shape[0], weight.shape[0]))


@torch.library.custom_op('lewm::narrow_linear_deep', mutates_args=())
def narrow_linear_deep(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor], variant: int,
                       epilogue: int) -> torch.Tensor:
    """I36: narrow_linear_async with the deep variant `variant` (index in DEEP_VARIANTS), M <= MAX_BLOCKED_ROWS."""
    if x.device.type != 'cuda':
        raise RuntimeError(f'lewm::narrow_linear_deep runs on CUDA only, got {x.device}')
    extension = load_extension()
    x = readable_input(x)
    weight = readable_weight(weight)
    bias_arg = bias_argument(x, bias, epilogue, 'lewm::narrow_linear_deep')
    return extension.linear_deep(x, weight, bias_arg, variant, epilogue)


@narrow_linear_deep.register_fake
def _narrow_linear_deep_fake(x, weight, bias, variant, epilogue):
    return x.new_empty((x.shape[0], weight.shape[0]))


@torch.library.custom_op('lewm::narrow_linear_partials_deep', mutates_args=())
def narrow_linear_partials_deep(x: torch.Tensor, weight: torch.Tensor, splits: int, variant: int) -> torch.Tensor:
    """I36: narrow_linear_partials_async with the deep variant `variant` (index in DEEP_VARIANTS)."""
    if x.device.type != 'cuda':
        raise RuntimeError(f'lewm::narrow_linear_partials_deep runs on CUDA only, got {x.device}')
    extension = load_extension()
    x = readable_input(x)
    weight = readable_weight(weight)
    return extension.partials_deep(x, weight, splits, variant)


@narrow_linear_partials_deep.register_fake
def _narrow_linear_partials_deep_fake(x, weight, splits, variant):
    return x.new_empty((splits, x.shape[0], weight.shape[0]))


@torch.library.custom_op('lewm::narrow_linear_w192', mutates_args=())
def narrow_linear_w192(x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor], variant: int,
                       epilogue: int) -> torch.Tensor:
    """I59: the direct kernel with w192 variant `variant` (index in W192_VARIANTS). One row block
    covers M <= 192.
    """
    if x.device.type != 'cuda':
        raise RuntimeError(f'lewm::narrow_linear_w192 runs on CUDA only, got {x.device}')
    extension = load_extension()
    x = readable_input(x)
    weight = readable_weight(weight)
    bias_arg = bias_argument(x, bias, epilogue, 'lewm::narrow_linear_w192')
    return extension.linear_w192(x, weight, bias_arg, variant, epilogue)


@narrow_linear_w192.register_fake
def _narrow_linear_w192_fake(x, weight, bias, variant, epilogue):
    return x.new_empty((x.shape[0], weight.shape[0]))


def run_linear(x, weight, bias, variant, epilogue):
    """The direct narrow kernel on [M, K] rows. Picks the op from the variant index: narrow_linear for
    M <= MAX_ROWS, else the row-blocked op of the variant's table (plain, wide, async, deep or w192).
    """
    if is_w192_variant(variant):
        return narrow_linear_w192(x, weight, bias, w192_table_index(variant), epilogue)
    if is_deep_variant(variant):
        return narrow_linear_deep(x, weight, bias, deep_table_index(variant), epilogue)
    if is_async_variant(variant):
        return narrow_linear_async(x, weight, bias, async_table_index(variant), epilogue)
    if is_wide_variant(variant):
        return narrow_linear_wide(x, weight, bias, wide_table_index(variant), epilogue)
    if x.shape[0] > MAX_ROWS:
        return narrow_linear_blocked(x, weight, bias, variant, epilogue)
    return narrow_linear(x, weight, bias, variant, epilogue)


def run_partials(x, weight, splits, variant):
    """The K-slice partials on [M, K] rows. Picks the op like run_linear (the w192 table has no partials
    form).
    """
    if is_w192_variant(variant):
        raise ValueError(f'narrow_gemm: the w192 variant {variant_name(variant)} has no K-slice partials form')
    if is_deep_variant(variant):
        return narrow_linear_partials_deep(x, weight, splits, deep_table_index(variant))
    if is_async_variant(variant):
        return narrow_linear_partials_async(x, weight, splits, async_table_index(variant))
    if is_wide_variant(variant):
        return narrow_linear_partials_wide(x, weight, splits, wide_table_index(variant))
    if x.shape[0] > MAX_ROWS:
        return narrow_linear_partials_blocked(x, weight, splits, variant)
    return narrow_linear_partials(x, weight, splits, variant)


def sum_partials(partials, bias):
    """partials[0] + partials[1] + ... (fixed order) + bias: the same sum as fast_rollout.sum_partials."""
    return LT.sum_partials(partials, bias)


# --------------------------------------------------------------------------------------------------
# I29: the single-query short attention fused into the to_out partials
# --------------------------------------------------------------------------------------------------

def split_keys(ka, va, a_rows, kb, vb):
    """AttnKeys of cuda_attention2.attend_split(q, ka, va, a_rows, kb, vb, ...): its gathered part a is part a here
    and its part b (read at row m) is part c."""
    return AttnKeys(ka, va, None, None, a_rows, kb, vb)


def split3_keys(ka, va, kb, vb, a_rows, kc, vc):
    """AttnKeys of cuda_attention2.attend_split3(q, ka, va, kb, vb, a_rows, kc, vc, ...) (the same parts)."""
    return AttnKeys(ka, va, kb, vb, a_rows, kc, vc)


def check_keys(keys):
    """The part rules shared with attend_split / attend_split3: part c is always there, k and v come in pairs, part b
    needs part a, and a row map needs part a."""
    if keys.kc is None or keys.vc is None:
        raise ValueError('narrow_gemm: the attention needs part c (kc, vc)')
    if (keys.ka is None) != (keys.va is None) or (keys.kb is None) != (keys.vb is None):
        raise ValueError('narrow_gemm: every key part needs both k and v')
    if keys.kb is not None and keys.ka is None:
        raise ValueError('narrow_gemm: part b needs part a')
    if keys.a_rows is not None and keys.ka is None:
        raise ValueError('narrow_gemm: a_rows needs part a')


def key_counts(keys):
    """(Pa, Pb, Pc): keys per part (0 for a missing part)."""
    counts = []
    for part in (keys.ka, keys.kb, keys.kc):
        if part is None:
            counts.append(0)
        else:
            counts.append(int(part.shape[2]))
    return tuple(counts)


def attend_keys(q, keys):
    """The unfused attention of q over `keys` (no mask): cuda_attention2.attend_split3 when part b is there, else
    attend_split. Returns [M, H, 1, 64] (the Triton kernel on CUDA, the PyTorch reference on CPU)."""
    check_keys(keys)
    if keys.kb is not None:
        return CA2.attend_split3(q, keys.ka, keys.va, keys.kb, keys.vb, keys.a_rows, keys.kc, keys.vc, False)
    return CA2.attend_split(q, keys.ka, keys.va, keys.a_rows, keys.kc, keys.vc, False)


def reference_attention(q, keys):
    """attend_keys with the plain PyTorch reference (gather + cat + explicit attention). Returns [M, H, 1, 64]."""
    check_keys(keys)
    if keys.kb is not None:
        return CA2.reference_split3(q, keys.ka, keys.va, keys.kb, keys.vb, keys.a_rows, keys.kc, keys.vc, False)
    return CA2.reference_split(q, keys.ka, keys.va, keys.a_rows, keys.kc, keys.vc, False)


def key_parts(keys):
    """(k parts, v parts, gathered flags) of the present parts in key order: a and b gathered (1), c not (0)."""
    check_keys(keys)
    k_parts = []
    v_parts = []
    gathered = []
    for k, v, flag in ((keys.ka, keys.va, 1), (keys.kb, keys.vb, 1), (keys.kc, keys.vc, 0)):
        if k is None:
            continue
        k_parts.append(k)
        v_parts.append(v)
        gathered.append(flag)
    return k_parts, v_parts, gathered


def readable_heads(t):
    """t itself when the fused kernel can read it with float4 loads (contiguous head dimension, 16-byte aligned, strides
    of dims 0-2 multiples of 4 floats; strides of size-1 dims do not matter), else a contiguous copy."""
    ok = t.stride(-1) == 1 and t.data_ptr() % 16 == 0
    for dim in range(t.dim() - 1):
        if t.shape[dim] > 1 and t.stride(dim) % 4 != 0:
            ok = False
    if ok:
        return t
    return t.clone(memory_format=torch.contiguous_format)


def heads_view(rows):
    """[R, P, 1024] rows -> the [R, 16, P, 64] heads view (no copy), as optimized.heads does."""
    return rows.unflatten(-1, (ATTN_HEADS, ATTN_HEAD_DIM)).transpose(1, 2)


@torch.library.custom_op('lewm::narrow_attn_out_partials', mutates_args=())
def narrow_attn_out_partials(q: torch.Tensor, ka: Optional[torch.Tensor], va: Optional[torch.Tensor],
                             kb: Optional[torch.Tensor], vb: Optional[torch.Tensor], a_rows: Optional[torch.Tensor],
                             kc: torch.Tensor, vc: torch.Tensor, weight: torch.Tensor, variant: int) -> torch.Tensor:
    """out [16, M, N]: out[h] = attention of head h (q [M, 16, 1, 64] over AttnKeys(ka, va, kb, vb, a_rows, kc, vc))
    @ weight[:, h*64:(h+1)*64]^T, no bias. weight: to_out's [N, 1024]. variant: index in VARIANTS (BM >= M)."""
    if q.device.type != 'cuda':
        raise RuntimeError(f'lewm::narrow_attn_out_partials runs on CUDA only, got {q.device}')
    extension = load_extension()
    keys = AttnKeys(ka, va, kb, vb, a_rows, kc, vc)
    k_parts, v_parts, gathered = key_parts(keys)
    readable_k = []
    readable_v = []
    for k, v in zip(k_parts, v_parts):
        readable_k.append(readable_heads(k))
        readable_v.append(readable_heads(v))
    q = readable_heads(q)
    if a_rows is None:
        row_map = torch.empty(0, dtype=torch.int64, device=q.device)
    else:
        row_map = a_rows.contiguous()
    weight = readable_weight(weight)
    return extension.attn_out_partials(q, readable_k, readable_v, gathered, row_map, weight, variant)


@narrow_attn_out_partials.register_fake
def _narrow_attn_out_partials_fake(q, ka, va, kb, vb, a_rows, kc, vc, weight, variant):
    return q.new_empty((ATTN_HEADS, q.shape[0], weight.shape[0]))


def attn_out_partials(q, keys, weight, variant):
    """narrow_attn_out_partials with the parts of an AttnKeys."""
    return narrow_attn_out_partials(q, keys.ka, keys.va, keys.kb, keys.vb, keys.a_rows, keys.kc, keys.vc, weight,
                                    variant)


def attn_site(q, keys, weight, bias):
    """The AttnSite of a fused call site, or None when the fused kernel cannot run it (not one query per row of 16
    heads x 64, M > MAX_ROWS, weight not [N, 1024], more than 3 keys)."""
    if q.dim() != 4 or tuple(q.shape[1:]) != (ATTN_HEADS, 1, ATTN_HEAD_DIM):
        return None
    rows = int(q.shape[0])
    if rows < 1 or rows > MAX_ROWS:
        return None
    if weight.dim() != 2 or weight.shape[1] != ATTN_DEPTH:
        return None
    check_keys(keys)
    pa, pb, pc = key_counts(keys)
    if pc < 1 or pa + pb + pc > ATTN_MAX_KEYS:
        return None
    a_count = rows
    if keys.ka is not None:
        a_count = int(keys.ka.shape[0])
    return AttnSite(rows, int(weight.shape[0]), pa, pb, pc, a_count, keys.a_rows is not None, bias is not None)


def attn_site_label(site):
    """A short name of an AttnSite, e.g. 'M60_N192_a2_b0_c1_rows30'."""
    site = AttnSite(*site)
    label = f'M{site.m}_N{site.n}_a{site.pa}_b{site.pb}_c{site.pc}'
    if site.has_rows:
        label += f'_rows{site.a_count}'
    if not site.has_bias:
        label += '_nobias'
    return label


# --------------------------------------------------------------------------------------------------
# Site recording and the choice table
# --------------------------------------------------------------------------------------------------

class RecordedSites(list):
    """The list recording() yields: (GemmShape, partials_ok) items, with the tree depth of each item in
    `depths` (None outside fast_rollout.rollout_fast_depth).
    """

    def __init__(self):
        super().__init__()
        self.depths = []


@contextlib.contextmanager
def recording():
    """Record (GemmShape, partials_ok) and the tree depth of every narrow site fast_rollout reaches in the
    block, instead of running the kernel choice.
    """
    global _RECORDING
    if _RECORDING is not None:
        raise RuntimeError('narrow_gemm.recording() is already active')
    sites = RecordedSites()
    _RECORDING = sites
    try:
        yield sites
    finally:
        _RECORDING = None
        set_site_depth(None)


def is_recording():
    return _RECORDING is not None


def record(shape, partials_ok):
    if _RECORDING is None:
        raise RuntimeError('narrow_gemm.record needs an active recording()')
    _RECORDING.append((LT.GemmShape(*shape), bool(partials_ok)))
    _RECORDING.depths.append(_SITE_DEPTH)


def set_site_depth(depth):
    """I36: set the tree depth of the sites dispatched or recorded from here on (None outside a depth).
    Called by fast_rollout.rollout_fast_depth when depth_tags_wanted().
    """
    global _SITE_DEPTH
    _SITE_DEPTH = depth


def current_site_depth():
    """I36: the depth given to the last set_site_depth (None outside a depth)."""
    return _SITE_DEPTH


@contextlib.contextmanager
def site_depth_scope(depth):
    """I36: set_site_depth(depth) inside the block, restored afterwards."""
    previous = _SITE_DEPTH
    set_site_depth(depth)
    try:
        yield
    finally:
        set_site_depth(previous)


def depth_tags_wanted():
    """I36: True when fast_rollout should tag sites with their depth: while recording, or inside
    cold0_mode(True). Otherwise False, so other configs trace the round unchanged.
    """
    if _RECORDING is not None:
        return True
    return _COLD0


def check_baseline(baseline):
    if baseline not in BASELINES:
        raise ValueError(f'narrow_gemm baseline must be one of {BASELINES}, got {baseline!r}')


@contextlib.contextmanager
def async_mode(enabled):
    """I35: inside async_mode(True) decision keys get ASYNC_KEY, so the dispatch reads the async decisions.
    The runner holds it while it tunes, traces and captures. async_mode(False) restores the usual keys.
    """
    global _ASYNC
    if not isinstance(enabled, bool):
        raise ValueError(f'narrow_gemm.async_mode takes True or False, got {enabled!r}')
    previous = _ASYNC
    _ASYNC = enabled
    try:
        yield
    finally:
        _ASYNC = previous


def active_async():
    """I35: True inside async_mode(True)."""
    return _ASYNC


@contextlib.contextmanager
def stages6_mode(enabled):
    """I36: inside stages6_mode(True) async tuning also tries DEEP_VARIANTS (5 or 6 stages) and async keys
    get STAGES6_KEY.
    """
    global _STAGES6
    if not isinstance(enabled, bool):
        raise ValueError(f'narrow_gemm.stages6_mode takes True or False, got {enabled!r}')
    previous = _STAGES6
    _STAGES6 = enabled
    try:
        yield
    finally:
        _STAGES6 = previous


def active_stages6():
    """I36: True inside stages6_mode(True)."""
    return _STAGES6


@contextlib.contextmanager
def cold0_mode(enabled):
    """I36: inside cold0_mode(True) a depth-0 site reads its decision under an async key with COLD0_KEY, and
    tune_narrow also makes those decisions (cold0_autotune). The site depth is reset when the block ends.
    """
    global _COLD0
    if not isinstance(enabled, bool):
        raise ValueError(f'narrow_gemm.cold0_mode takes True or False, got {enabled!r}')
    previous = _COLD0
    _COLD0 = enabled
    try:
        yield
    finally:
        _COLD0 = previous
        set_site_depth(None)


def active_cold0():
    """I36: True inside cold0_mode(True)."""
    return _COLD0


def cold0_site_active():
    """I36: True inside cold0_mode(True) while the sites of depth 0 are dispatched (current_site_depth() == 0)."""
    if not _COLD0:
        return False
    return _SITE_DEPTH == 0


def check_prefer_tolerance(tolerance):
    """I37: a narrow_async_prefer value must be None (off) or a number (not a bool) in
    [0, PREFER_MAX_TOLERANCE].
    """
    if tolerance is None:
        return
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
        raise ValueError(f'narrow_async_prefer must be None or a tolerance number, got {tolerance!r}')
    value = float(tolerance)
    in_range = 0.0 <= value <= PREFER_MAX_TOLERANCE   # False for NaN too
    if not in_range:
        raise ValueError(f'narrow_async_prefer must be between 0 and {PREFER_MAX_TOLERANCE}, got {tolerance!r}')


@contextlib.contextmanager
def prefer_mode(tolerance):
    """I37: inside prefer_mode(tolerance) async keys get (PREFER_KEY, tolerance), and tune_narrow also
    makes those decisions (prefer_decide). prefer_mode(None) restores the usual async keys.
    """
    global _PREFER
    check_prefer_tolerance(tolerance)
    if tolerance is not None:
        tolerance = float(tolerance)
    previous = _PREFER
    _PREFER = tolerance
    try:
        yield
    finally:
        _PREFER = previous


def active_prefer():
    """I37: the tolerance inside prefer_mode(tolerance), else None."""
    return _PREFER


@contextlib.contextmanager
def w192_mode(enabled):
    """I59: inside w192_mode(True) the decision of a w192 site is kept under a key ending in W192_KEY, and
    tune_narrow also makes those decisions (tune_w192). w192_mode(False) restores the usual keys.
    """
    global _W192
    if not isinstance(enabled, bool):
        raise ValueError(f'narrow_gemm.w192_mode takes True or False, got {enabled!r}')
    previous = _W192
    _W192 = enabled
    try:
        yield
    finally:
        _W192 = previous


def active_w192():
    """I59: True inside w192_mode(True)."""
    return _W192


def w192_site(shape, max_rows):
    """I59: True for a site whose decision w192_mode keeps apart: narrow_rows=192 (max_rows = WIDE_MAX_ROWS)
    and W192_MIN_ROWS < M <= W192_MAX_ROWS (the depth-3 M = 180 sites).
    """
    shape = LT.GemmShape(*shape)
    if max_rows != WIDE_MAX_ROWS:
        return False
    if shape.m <= W192_MIN_ROWS:
        return False
    return shape.m <= W192_MAX_ROWS


def choice_key(device, shape, baseline, search=None, max_rows=MAX_ROWS, mode=None, backends=None, use_async=None,
               use_stages6=None, cold0_site=None, use_prefer=None, use_w192=None):
    """Key of _CHOICES.

    Base: (device index, M, N, K, has_bias, gelu, lt_gemm search mode, baseline, tune mode, backend tag). The existing
    cuBLASLt path depends on the last four, so each combination keeps its own decision. search / mode / backends None
    mean the active lt_gemm settings.
    Then optional elements, in this order:
      'nr4' or 'p4'            wider_tuning (narrow_rows=480) or p4_tuning (narrow_rows=420) shapes
      ASYNC_KEY                use_async (default: active_async()); the next three apply only to async keys
      STAGES6_KEY              use_stages6 (default: active_stages6())
      (PREFER_KEY, tolerance)  use_prefer (default: inside prefer_mode); False gives the plain async key
      COLD0_KEY                cold0_site (default: cold0_site_active())
      W192_KEY                 use_w192 (default: active_w192()) and w192_site(shape, max_rows)
    A config without these options gets the base key, so its decisions are unchanged.
    """
    shape = LT.GemmShape(*shape)
    search = LT.resolve_search(search)
    mode = LT.resolve_tune_mode(mode)
    backends = LT.resolve_gemm_backends_arg(backends)
    if use_async is None:
        use_async = active_async()
    key = (LT.device_index(device), int(shape.m), int(shape.n), int(shape.k), bool(shape.has_bias),
           bool(shape.gelu), search, baseline, mode, LT.gemm_backends_tag(backends))
    if wider_tuning(shape, max_rows):
        key = key + ('nr4',)
    elif p4_tuning(shape, max_rows):
        key = key + ('p4',)
    if use_async:
        key = key + (ASYNC_KEY,)
        if use_stages6 is None:
            use_stages6 = active_stages6()
        if use_stages6:
            key = key + (STAGES6_KEY,)
        if use_prefer is None:
            use_prefer = active_prefer() is not None
        if use_prefer:
            tolerance = active_prefer()
            if tolerance is None:
                raise ValueError('narrow_gemm.choice_key: use_prefer=True needs an active prefer_mode(tolerance)')
            key = key + (PREFER_KEY, tolerance)
        if cold0_site is None:
            cold0_site = cold0_site_active()
        if cold0_site:
            key = key + (COLD0_KEY,)
    if use_w192 is None:
        use_w192 = active_w192()
    if use_w192 and w192_site(shape, max_rows):
        key = key + (W192_KEY,)
    return key


def choice_for(device, shape, baseline, max_rows=MAX_ROWS):
    """NarrowChoice(variant index, splits) of `shape` when a narrow kernel was chosen, else None.
    max_rows is the dispatching mode's narrow_max_rows. A depth-0 site under cold0_mode without a cold decision falls
    back to its warm (async) decision.
    """
    key = choice_key(device, shape, baseline, max_rows=max_rows)
    choice = _CHOICES.get(key)
    if choice is None and key[-1] == COLD0_KEY:
        warm_key = key[:-1]
        choice = _CHOICES.get(warm_key)
    if choice is None:
        return None
    if not choice['chosen']:
        return None
    return NarrowChoice(variant_index(choice['variant']), int(choice['splits']))


def set_choice(device, shape, baseline, variant, splits=0, chosen=True, max_rows=MAX_ROWS):
    """Force a decision under the active modes (tests). variant: a name in CHOICE_VARIANT_NAMES."""
    check_baseline(baseline)
    variant_index(variant)
    key = choice_key(device, shape, baseline, max_rows=max_rows)
    _CHOICES[key] = dict(variant=variant, splits=int(splits), chosen=bool(chosen))


def clear_choices():
    """Forget every narrow decision (and every I29 fused-attention decision)."""
    _CHOICES.clear()
    _ATTN_CHOICES.clear()


@contextlib.contextmanager
def attn_recording():
    """I29: record the AttnSite of every fused attention + to_out site that fast_rollout reaches inside the block."""
    global _ATTN_RECORDING
    if _ATTN_RECORDING is not None:
        raise RuntimeError('narrow_gemm.attn_recording() is already active')
    sites = []
    _ATTN_RECORDING = sites
    try:
        yield sites
    finally:
        _ATTN_RECORDING = None


def is_attn_recording():
    return _ATTN_RECORDING is not None


def record_attn(site):
    if _ATTN_RECORDING is None:
        raise RuntimeError('narrow_gemm.record_attn needs an active attn_recording()')
    _ATTN_RECORDING.append(AttnSite(*site))


def attn_choice_key(device, site, baseline, search=None, mode=None, backends=None):
    """Key of _ATTN_CHOICES: (device index, AttnSite fields, lt_gemm search mode, baseline, tune mode,
    backend tag), plus ASYNC_KEY, STAGES6_KEY and (PREFER_KEY, tolerance) when those modes are active, because the
    to_out GEMM of the existing path depends on them. Never COLD0_KEY: these sites are tuned against warm decisions.
    """
    site = AttnSite(*site)
    search = LT.resolve_search(search)
    mode = LT.resolve_tune_mode(mode)
    backends = LT.resolve_gemm_backends_arg(backends)
    key = (LT.device_index(device),) + tuple(site) + (search, baseline, mode, LT.gemm_backends_tag(backends))
    if active_async():
        key = key + (ASYNC_KEY,)
        if active_stages6():
            key = key + (STAGES6_KEY,)
        tolerance = active_prefer()
        if tolerance is not None:
            key = key + (PREFER_KEY, tolerance)
    return key


def attn_choice_for(device, site, baseline):
    """The variant index of the fused kernel chosen for `site` (active search mode), or None."""
    choice = _ATTN_CHOICES.get(attn_choice_key(device, site, baseline))
    if choice is None:
        return None
    if not choice['chosen']:
        return None
    return variant_index(choice['variant'])


def set_attn_choice(device, site, baseline, variant, chosen=True):
    """Force a fused-attention decision under the active modes (tests). variant: a name in
    VARIANT_NAMES.
    """
    check_baseline(baseline)
    variant_index(variant)
    _ATTN_CHOICES[attn_choice_key(device, site, baseline)] = dict(variant=variant, chosen=bool(chosen))


# --------------------------------------------------------------------------------------------------
# Tuning (eager, outside CUDA graph capture)
# --------------------------------------------------------------------------------------------------

def check_problem(shape, device, seed):
    """(x, w, bias, reference, tolerance) of a random problem: reference = F.linear (+ F.gelu for a GELU shape),
    tolerance = lt_gemm.TOLERANCE * max(1, max |reference|)."""
    shape = LT.GemmShape(*shape)
    x, w, bias = LT.random_problem(shape, device, seed)
    reference = F.linear(x, w, bias)
    if shape.gelu:
        reference = F.gelu(reference)
    tolerance = LT.TOLERANCE * max(1.0, float(reference.abs().max()))
    return x, w, bias, reference, tolerance


def run_candidate(x, w, bias, gelu, name, splits):
    """The full result of a candidate: the direct kernel, or the S partials summed + bias (fixed order)."""
    index = variant_index(name)
    if splits > 0:
        partials = run_partials(x, w, splits, index)
        return sum_partials(partials, bias)
    epilogue = epilogue_of(bias is not None, gelu)
    return run_linear(x, w, bias, index, epilogue)


def candidate_error(problem, gelu, name, splits):
    """max |candidate - reference| on `problem` (inf when the kernel fails or gives NaN)."""
    x, w, bias, reference, _ = problem
    try:
        out = run_candidate(x, w, bias, gelu, name, splits)
        torch.cuda.synchronize()
    except RuntimeError:
        return float('inf')
    diff = float((out - reference).abs().max())
    if diff != diff:
        return float('inf')
    return diff


def timed_call(x, w, bias, gelu, name, splits):
    """The call that is timed: the direct kernel, or the partials kernel alone. The sum of the partials +
    bias is pointwise work that Inductor fuses into the consumer kernel, so it is not timed here.
    """
    index = variant_index(name)
    if splits > 0:
        return lambda: run_partials(x, w, splits, index)
    epilogue = epilogue_of(bias is not None, gelu)
    return lambda: run_linear(x, w, bias, index, epilogue)


def lt_linear_call(shape, w, bias, baseline, device):
    """(label, call(x)) of the existing cuBLASLt path of a plain shape: I26's batched partials when
    baseline 'skl' chose them, else lt_gemm's row-strided linear (label 'F.linear' or 'cutlass' for those choices).
    """
    shape = LT.GemmShape(*shape)
    if baseline == 'skl' and shape.has_bias:
        partials = LT.partials_choice(device, shape.m, shape.n, shape.k)
        if partials is not None:
            splits, index = partials
            return f'lt_partials S={splits}', (lambda x: LT.lt_linear_partials(x, w, splits, index))
    lt_index = LT.choice_for(device, LT.GemmShape(shape.m, shape.n, shape.k, shape.has_bias))
    label = 'lt'
    if lt_index is None or lt_index == LT.TORCH_DEFAULT:
        label = 'F.linear'
    elif LT.is_cutlass_index(lt_index):
        label = 'cutlass'
    return label, (lambda x: LT.linear(x, w, bias, row_strided=True))


def lt_path(shape, x, w, bias, baseline, device):
    """(label, call) of lt_linear_call on the input x."""
    label, call = lt_linear_call(shape, w, bias, baseline, device)
    return label, (lambda: call(x))


def plain_linear_call(shape, w, bias, baseline, device, max_rows=MAX_ROWS):
    """(label, call(x)) of what a plain site runs now: the chosen narrow kernel (a partials choice
    runs the partials alone), else lt_linear_call.
    """
    shape = LT.GemmShape(*shape)
    choice = choice_for(device, shape, baseline, max_rows)
    if choice is None:
        return lt_linear_call(shape, w, bias, baseline, device)
    name = variant_name(choice.variant)
    if choice.splits > 0:
        label = f'narrow {name} S={choice.splits}'
        return label, (lambda x: run_partials(x, w, choice.splits, choice.variant))
    epilogue = epilogue_of(bias is not None, False)
    return f'narrow {name}', (lambda x: run_linear(x, w, bias, choice.variant, epilogue))


def plain_path(shape, x, w, bias, baseline, device, max_rows=MAX_ROWS):
    """(label, call) of plain_linear_call on the input x."""
    label, call = plain_linear_call(shape, w, bias, baseline, device, max_rows)
    return label, (lambda: call(x))


def existing_path(shape, x, w, bias, baseline, device, max_rows=MAX_ROWS):
    """(label, call) of what a site runs when no narrow kernel is chosen: lt_path for a plain shape; for a
    GELU shape, the decision of its bias-only twin + a separate GELU kernel.
    """
    shape = LT.GemmShape(*shape)
    if not shape.gelu:
        return lt_path(shape, x, w, bias, baseline, device)
    label, call = plain_path(LT.bias_twin(shape), x, w, bias, baseline, device, max_rows)
    return label + ' + GELU', (lambda: F.gelu(call()))


def choose(current_us, rows, min_gain=LT.MIN_GAIN):
    """(best row or None, chosen): the finalist with the smallest final_us, chosen when it beats current_us by
    min_gain. rows: candidate dicts; only rows with a final_us count."""
    best = None
    for row in rows:
        final_us = row.get('final_us')
        if final_us is None:
            continue
        if best is None or final_us < best['final_us']:
            best = row
    if best is None:
        return None, False
    chosen = best['final_us'] < current_us * (1.0 - min_gain)
    return best, chosen


def finalist_rows(rows, count):
    """The `count` correct candidates with the smallest first_us (in that order)."""
    timed = []
    for row in rows:
        if row.get('ok') and row.get('first_us') is not None:
            timed.append(row)
    timed.sort(key=lambda row: row['first_us'])
    return timed[:count]


def shape_label(shape):
    shape = LT.GemmShape(*shape)
    return LT.shape_name(shape._asdict())


def narrow_autotune(shape, partials_ok=False, device=None, baseline='rows', repeats=REPEATS, warmups=WARMUPS,
                    final_repeats=FINAL_REPEATS, final_warmups=FINAL_WARMUPS, finalists=FINALISTS,
                    min_gain=LT.MIN_GAIN, seed=0, max_rows=MAX_ROWS):
    """Tune one shape (eager): narrow kernel vs the existing path. Returns a JSON-ready entry and stores
    the decision.

    1. Time existing_path (GELU shapes: also cuBLASLt + separate GELU, lt_gelu_us). Its lt_gemm decisions must exist.
    2. Check every candidate_list entry against F.linear (+ F.gelu) on two random problems (lt_gemm.TOLERANCE rule) and
       time the correct ones with `repeats` replays.
    3. Re-time the `finalists` fastest with final_repeats replays; `choose` keeps one only if it wins by min_gain.
    p4 shapes go to p4_autotune instead.
    """
    LT.check_strict_fp32()
    shape = LT.GemmShape(*shape)
    check_baseline(baseline)
    if not eligible(shape, max_rows) or not wide_site_ok(shape, partials_ok, max_rows):
        raise ValueError(f'narrow_gemm: {shape} is not a narrow GEMM (max_rows {max_rows})')
    if p4_tuning(shape, max_rows):
        return p4_autotune(shape, partials_ok, device=device, baseline=baseline, repeats=repeats, warmups=warmups,
                           final_repeats=final_repeats, final_warmups=final_warmups, min_gain=min_gain, seed=seed)
    start = time.perf_counter()
    index = LT.device_index(device)
    device = torch.device(f'cuda:{index}')
    search = LT.active_search()
    load_extension()
    problem = check_problem(shape, device, seed)
    second = check_problem(shape, device, seed + 1)
    x, w, bias, _, tolerance = problem

    # 1. The path the site takes today.
    current_label, current_call = existing_path(shape, x, w, bias, baseline, device, max_rows)
    current_us = LT.time_in_graph(current_call, final_repeats, final_warmups)
    lt_gelu_us = None
    if shape.gelu:
        _, lt_call = lt_path(LT.bias_twin(shape), x, w, bias, baseline, device)
        lt_gelu_us = LT.time_in_graph(lambda: F.gelu(lt_call()), final_repeats, final_warmups)

    # 2. Every candidate: two numerical checks, then a first timing.
    rows = []
    for name, splits in candidate_list(shape, partials_ok, max_rows):
        row = dict(variant=name, splits=splits)
        first_error = candidate_error(problem, shape.gelu, name, splits)
        second_error = candidate_error(second, shape.gelu, name, splits)
        row['max_diff'] = max(first_error, second_error)
        row['ok'] = first_error <= problem[4] and second_error <= second[4]
        if row['ok']:
            try:
                row['first_us'] = LT.time_in_graph(timed_call(x, w, bias, shape.gelu, name, splits), repeats,
                                                   warmups)
            except RuntimeError as error:
                row['ok'] = False
                row['error'] = str(error).splitlines()[0]
        if row['max_diff'] == float('inf'):
            row['max_diff'] = None  # JSON has no infinity
        rows.append(row)

    # 3. Finalists and the decision.
    for row in finalist_rows(rows, finalists):
        call = timed_call(x, w, bias, shape.gelu, row['variant'], row['splits'])
        row['final_us'] = LT.time_in_graph(call, final_repeats, final_warmups)
    torch.cuda.empty_cache()  # the timing graphs' private memory pools
    best, chosen = choose(current_us, rows, min_gain)

    best_variant = None
    best_splits = None
    best_us = None
    speedup = None
    if best is not None:
        best_variant = best['variant']
        best_splits = best['splits']
        best_us = best['final_us']
        speedup = current_us / best_us
    ok_count = 0
    for row in rows:
        if row['ok']:
            ok_count += 1
    entry = dict(m=shape.m, n=shape.n, k=shape.k, has_bias=shape.has_bias, gelu=shape.gelu, partials_ok=partials_ok,
                 baseline=baseline, search=search, tune_mode=LT.active_tune_mode(),
                 gemm_backends=list(LT.active_gemm_backends()), current_label=current_label, current_us=current_us,
                 lt_gelu_us=lt_gelu_us, candidate_count=len(rows), ok_count=ok_count, best_variant=best_variant,
                 best_splits=best_splits, best_us=best_us, chosen=chosen, speedup=speedup, min_gain=min_gain,
                 tolerance=tolerance, repeats=repeats, final_repeats=final_repeats, finalists=finalists,
                 candidates=rows)
    entry['seconds'] = time.perf_counter() - start
    key = choice_key(device, shape, baseline, search, max_rows)
    _CHOICES[key] = dict(variant=best_variant, splits=best_splits or 0, chosen=chosen, entry=entry)

    decision = 'NARROW' if chosen else 'keep'
    best_text = 'none'
    if best is not None:
        best_text = f'{best_us:.2f} us ({best_variant}'
        if best_splits:
            best_text += f' S={best_splits}'
        best_text += ')'
    print(f'[narrow_gemm] {shape_label(shape)} ({baseline}, {search}, {entry["seconds"]:.1f} s): current '
          f'{current_us:.2f} us [{current_label}], best narrow {best_text}, {ok_count}/{len(rows)} correct '
          f'-> {decision}', flush=True)
    return entry


def p4_existing_path(shape, x, w, bias, baseline, device):
    """I33: (label, call) of a p4 site's existing path, including the sum of its partials: I26's
    cuBLASLt partials + sum_partials where baseline 'skl' chose them, else lt_gemm's row-strided linear.
    """
    shape = LT.GemmShape(*shape)
    if baseline == 'skl':
        partials = LT.partials_choice(device, shape.m, shape.n, shape.k)
        if partials is not None:
            splits, index = partials

            def lt_partials_and_sum():
                out = LT.lt_linear_partials(x, w, splits, index)
                return sum_partials(out, bias)

            return f'lt_partials S={splits} + sum', lt_partials_and_sum
    return lt_path(shape, x, w, bias, 'rows', device)


def p4_timed_call(x, w, bias, name, splits):
    """I33: the timed call of a p4 candidate: the partials kernel and the sum of its S partials + bias.
    A larger S makes the consumer read more partials, so the sum is part of the cost.
    """
    index = variant_index(name)

    def partials_and_sum():
        out = run_partials(x, w, splits, index)
        return sum_partials(out, bias)

    return partials_and_sum


def p4_finalists(rows):
    """I33: the fastest correct candidate (by first_us) of each S, in PARTIAL_SPLITS order."""
    best = {}
    for row in rows:
        if not row.get('ok'):
            continue
        if row.get('first_us') is None:
            continue
        splits = row['splits']
        if splits not in best or row['first_us'] < best[splits]['first_us']:
            best[splits] = row
    finalists = []
    for splits in PARTIAL_SPLITS:
        if splits in best:
            finalists.append(best[splits])
    return finalists


def choose_p4(current_us, finalists, min_gain=LT.MIN_GAIN):
    """I33: (best finalist or None, chosen). A finalist with more slices than P4_PREFERRED_SPLITS must also
    beat the P4_PREFERRED_SPLITS finalist by min_gain. The result is chosen when it beats current_us by min_gain.
    """
    best, _ = choose(current_us, finalists, min_gain)
    if best is None:
        return None, False
    preferred = None
    for row in finalists:
        if row['splits'] == P4_PREFERRED_SPLITS and row.get('final_us') is not None:
            preferred = row
    if preferred is not None and best['splits'] > P4_PREFERRED_SPLITS:
        clearly_faster = best['final_us'] < preferred['final_us'] * (1.0 - min_gain)
        if not clearly_faster:
            best = preferred
    chosen = best['final_us'] < current_us * (1.0 - min_gain)
    return best, chosen


def p4_autotune(shape, partials_ok, device=None, baseline='rows', repeats=REPEATS, warmups=WARMUPS,
                final_repeats=FINAL_REPEATS, final_warmups=FINAL_WARMUPS, min_gain=LT.MIN_GAIN, seed=0):
    """I33: tune one p4 site (eager): narrow partials vs the existing path, both timed with the sum of
    their partials. Returns a JSON-ready entry and stores the decision under the 'p4' key.

    1. Time p4_existing_path.
    2. Check every p4_candidate_list entry against F.linear on two random problems; time the correct ones with
       p4_timed_call.
    3. Re-time the fastest candidate of each S; choose_p4 decides.
    """
    LT.check_strict_fp32()
    shape = LT.GemmShape(*shape)
    check_baseline(baseline)
    if not p4_site_ok(shape, partials_ok):
        raise ValueError(f'narrow_gemm: {shape} is not a p4 site (only partials sites with M in {P4_ROWS})')
    start = time.perf_counter()
    index = LT.device_index(device)
    device = torch.device(f'cuda:{index}')
    search = LT.active_search()
    load_extension()
    problem = check_problem(shape, device, seed)
    second = check_problem(shape, device, seed + 1)
    x, w, bias, _, tolerance = problem

    # 1. The path the site takes today, with the sum of its partials.
    current_label, current_call = p4_existing_path(shape, x, w, bias, baseline, device)
    current_us = LT.time_in_graph(current_call, final_repeats, final_warmups)

    # 2. Every candidate: two numerical checks, then a first timing (partials + sum).
    rows = []
    for name, splits in p4_candidate_list(shape, partials_ok):
        row = dict(variant=name, splits=splits)
        first_error = candidate_error(problem, False, name, splits)
        second_error = candidate_error(second, False, name, splits)
        row['max_diff'] = max(first_error, second_error)
        row['ok'] = first_error <= problem[4] and second_error <= second[4]
        if row['ok']:
            try:
                row['first_us'] = LT.time_in_graph(p4_timed_call(x, w, bias, name, splits), repeats, warmups)
            except RuntimeError as error:
                row['ok'] = False
                row['error'] = str(error).splitlines()[0]
        if row['max_diff'] == float('inf'):
            row['max_diff'] = None  # JSON has no infinity
        rows.append(row)

    # 3. The fastest of each S re-timed, then the decision.
    finalists = p4_finalists(rows)
    per_splits = []
    for row in finalists:
        call = p4_timed_call(x, w, bias, row['variant'], row['splits'])
        row['final_us'] = LT.time_in_graph(call, final_repeats, final_warmups)
        per_splits.append(dict(splits=row['splits'], variant=row['variant'], first_us=row['first_us'],
                               final_us=row['final_us']))
    torch.cuda.empty_cache()  # the timing graphs' private memory pools
    best, chosen = choose_p4(current_us, finalists, min_gain)

    best_variant = None
    best_splits = None
    best_us = None
    speedup = None
    if best is not None:
        best_variant = best['variant']
        best_splits = best['splits']
        best_us = best['final_us']
        speedup = current_us / best_us
    ok_count = 0
    for row in rows:
        if row['ok']:
            ok_count += 1
    entry = dict(m=shape.m, n=shape.n, k=shape.k, has_bias=shape.has_bias, gelu=shape.gelu, partials_ok=partials_ok,
                 baseline=baseline, search=search, current_label=current_label, current_us=current_us,
                 lt_gelu_us=None, candidate_count=len(rows), ok_count=ok_count, best_variant=best_variant,
                 best_splits=best_splits, best_us=best_us, chosen=chosen, speedup=speedup, min_gain=min_gain,
                 tolerance=tolerance, repeats=repeats, final_repeats=final_repeats, finalists=len(finalists),
                 candidates=rows, timing='partials + sum', per_splits=per_splits,
                 preferred_splits=P4_PREFERRED_SPLITS)
    entry['seconds'] = time.perf_counter() - start
    key = choice_key(device, shape, baseline, search, P4_MAX_ROWS)
    _CHOICES[key] = dict(variant=best_variant, splits=best_splits or 0, chosen=chosen, entry=entry)

    decision = 'NARROW' if chosen else 'keep'
    per_text = []
    for item in per_splits:
        per_text.append(f"S={item['splits']} {item['final_us']:.2f}")
    best_text = 'none'
    if best is not None:
        best_text = f'{best_us:.2f} us ({best_variant} S={best_splits})'
    print(f'[narrow_gemm] p4 {shape_label(shape)} ({baseline}, {search}, {entry["seconds"]:.1f} s, timed with the '
          f'sum): current {current_us:.2f} us [{current_label}], per S: {", ".join(per_text)}; best {best_text}, '
          f'{ok_count}/{len(rows)} correct -> {decision}', flush=True)
    return entry


# --------------------------------------------------------------------------------------------------
# I35: the async (cp.async pipelined) variants vs a site's sync decision (eager, outside capture)
# --------------------------------------------------------------------------------------------------

def async_candidate_list(shape, partials_ok, max_rows=WIDE_MAX_ROWS, stages6=None):
    """I35: [(async variant name, splits)] of one site: for every candidate_list entry, each async
    variant with that tile (all STAGES; with stages6 also the deep variants). Empty for a p4 site.
    """
    shape = LT.GemmShape(*shape)
    if stages6 is None:
        stages6 = active_stages6()
    table = ASYNC_VARIANTS
    if stages6:
        table = ASYNC_VARIANTS + DEEP_VARIANTS
    rows = []
    if p4_tuning(shape, max_rows):
        return rows
    for name, splits in candidate_list(shape, partials_ok, max_rows):
        for variant in table:
            if async_twin(variant).name == name:
                rows.append((variant.name, splits))
    return rows


def twin_outputs(x, w, bias, gelu, name, splits):
    """I35: (async output, twin output) of async candidate `name` and its twin on the same input: raw
    partials [S, M, N] for the partials form, else the direct kernel's [M, N].
    """
    index = variant_index(name)
    twin_index = variant_index(async_twin(variant_by_name(name)).name)
    if splits > 0:
        out = run_partials(x, w, splits, index)
        twin = run_partials(x, w, splits, twin_index)
        return out, twin
    epilogue = epilogue_of(bias is not None, gelu)
    out = run_linear(x, w, bias, index, epilogue)
    twin = run_linear(x, w, bias, twin_index, epilogue)
    return out, twin


def twin_bitwise(problem, gelu, name, splits):
    """I35: True when the async candidate gives bitwise its twin's output on `problem` (False when a kernel fails)."""
    x, w, bias = problem[:3]
    try:
        out, twin = twin_outputs(x, w, bias, gelu, name, splits)
        torch.cuda.synchronize()
    except RuntimeError:
        return False
    return bool(torch.equal(out, twin))


def sync_decision_path(shape, x, w, bias, baseline, device, max_rows=MAX_ROWS):
    """I35: (label, call) of what a site runs without narrow_async: its sync narrow kernel when
    chosen (partials timed alone), else existing_path. Looked up with async_mode(False).
    """
    shape = LT.GemmShape(*shape)
    with async_mode(False):
        choice = choice_for(device, shape, baseline, max_rows)
        if choice is None:
            return existing_path(shape, x, w, bias, baseline, device, max_rows)
    name = variant_name(choice.variant)
    label = f'narrow {name}'
    if choice.splits > 0:
        label += f' S={choice.splits}'
    return label, timed_call(x, w, bias, shape.gelu, name, choice.splits)


def sync_decision_us(sync):
    """I35: tuned time of a sync decision: the narrow kernel's when chosen, else the existing
    path's.
    """
    entry = sync['entry']
    if sync['chosen']:
        return entry['best_us']
    return entry['current_us']


def async_autotune(shape, partials_ok=False, device=None, baseline='rows', repeats=REPEATS, warmups=WARMUPS,
                   final_repeats=FINAL_REPEATS, final_warmups=FINAL_WARMUPS, finalists=FINALISTS,
                   min_gain=LT.MIN_GAIN, seed=0, max_rows=MAX_ROWS):
    """I35: tune one site's async variants against its sync decision (eager). Returns a JSON-ready entry
    and stores the decision under the 'as' key. The sync decision must exist first (tune_narrow does that).

    1. Time the sync decision (sync_decision_path).
    2. Check every async_candidate_list entry against F.linear (+ F.gelu) on two random problems and bitwise against its
       twin; time the correct ones.
    3. Re-time the finalists; `choose` decides. Otherwise the 'as' key keeps the sync decision.
    """
    LT.check_strict_fp32()
    shape = LT.GemmShape(*shape)
    check_baseline(baseline)
    start = time.perf_counter()
    index = LT.device_index(device)
    device = torch.device(f'cuda:{index}')
    search = LT.active_search()
    sync = _CHOICES.get(choice_key(device, shape, baseline, search, max_rows, use_async=False))
    if sync is None or sync.get('entry') is None:
        raise RuntimeError(f'narrow_gemm: {shape} has no tuned sync decision (run narrow_autotune first)')
    async_key = choice_key(device, shape, baseline, search, max_rows, use_async=True)
    sync_variant = None
    sync_splits = None
    if sync['chosen']:
        sync_variant = sync['variant']
        sync_splits = sync['splits']
    entry = dict(m=shape.m, n=shape.n, k=shape.k, has_bias=shape.has_bias, gelu=shape.gelu, partials_ok=partials_ok,
                 baseline=baseline, search=search, sync_variant=sync_variant, sync_splits=sync_splits,
                 sync_chosen=bool(sync['chosen']), min_gain=min_gain, repeats=repeats, final_repeats=final_repeats,
                 finalists=finalists)
    candidates = async_candidate_list(shape, partials_ok, max_rows)

    if not candidates:
        # Nothing to add (a p4 site): the async decision is the sync decision.
        entry.update(current_label='sync decision (no async candidate)', current_us=sync_decision_us(sync),
                     lt_gelu_us=None, candidate_count=0, ok_count=0, best_variant=None, best_splits=None,
                     best_us=None, chosen=False, speedup=None, tolerance=None, candidates=[])
        entry['seconds'] = time.perf_counter() - start
        _CHOICES[async_key] = dict(variant=sync['variant'], splits=sync['splits'], chosen=sync['chosen'],
                                   entry=entry)
        print(f'[narrow_gemm] async {shape_label(shape)} ({baseline}, {search}): no async candidate -> keep the sync '
              f'decision', flush=True)
        return entry

    load_extension()
    problem = check_problem(shape, device, seed)
    second = check_problem(shape, device, seed + 1)
    x, w, bias, _, tolerance = problem

    # 1. The current choice: the sync decision.
    current_label, current_call = sync_decision_path(shape, x, w, bias, baseline, device, max_rows)
    current_us = LT.time_in_graph(current_call, final_repeats, final_warmups)

    # 2. Every async candidate: two numerical checks, bitwise vs its twin, then a first timing.
    rows = []
    for name, splits in candidates:
        twin = async_twin(variant_by_name(name)).name
        row = dict(variant=name, splits=splits, twin=twin)
        first_error = candidate_error(problem, shape.gelu, name, splits)
        second_error = candidate_error(second, shape.gelu, name, splits)
        row['max_diff'] = max(first_error, second_error)
        row['ok'] = first_error <= problem[4] and second_error <= second[4]
        if row['ok']:
            bitwise = twin_bitwise(problem, shape.gelu, name, splits)
            if bitwise:
                bitwise = twin_bitwise(second, shape.gelu, name, splits)
            row['twin_bitwise'] = bitwise
            if not bitwise:
                row['ok'] = False
        if row['ok']:
            try:
                row['first_us'] = LT.time_in_graph(timed_call(x, w, bias, shape.gelu, name, splits), repeats,
                                                   warmups)
            except RuntimeError as error:
                row['ok'] = False
                row['error'] = str(error).splitlines()[0]
        if row['max_diff'] == float('inf'):
            row['max_diff'] = None  # JSON has no infinity
        rows.append(row)

    # 3. Finalists and the decision (vs the current choice).
    for row in finalist_rows(rows, finalists):
        call = timed_call(x, w, bias, shape.gelu, row['variant'], row['splits'])
        row['final_us'] = LT.time_in_graph(call, final_repeats, final_warmups)
    torch.cuda.empty_cache()  # the timing graphs' private memory pools
    best, chosen = choose(current_us, rows, min_gain)

    best_variant = None
    best_splits = None
    best_us = None
    speedup = None
    if best is not None:
        best_variant = best['variant']
        best_splits = best['splits']
        best_us = best['final_us']
        speedup = current_us / best_us
    ok_count = 0
    for row in rows:
        if row['ok']:
            ok_count += 1
    entry.update(current_label=current_label, current_us=current_us, lt_gelu_us=None, candidate_count=len(rows),
                 ok_count=ok_count, best_variant=best_variant, best_splits=best_splits, best_us=best_us,
                 chosen=chosen, speedup=speedup, tolerance=tolerance, candidates=rows)
    entry['seconds'] = time.perf_counter() - start
    if chosen:
        _CHOICES[async_key] = dict(variant=best_variant, splits=best_splits, chosen=True, entry=entry)
    else:
        _CHOICES[async_key] = dict(variant=sync['variant'], splits=sync['splits'], chosen=sync['chosen'],
                                   entry=entry)

    decision = 'ASYNC' if chosen else 'keep sync'
    best_text = 'none'
    if best is not None:
        best_text = f'{best_us:.2f} us ({best_variant}'
        if best_splits:
            best_text += f' S={best_splits}'
        best_text += ')'
    print(f'[narrow_gemm] async {shape_label(shape)} ({baseline}, {search}, {entry["seconds"]:.1f} s): current '
          f'{current_us:.2f} us [{current_label}], best async {best_text}, {ok_count}/{len(rows)} correct and '
          f'bitwise -> {decision}', flush=True)
    return entry


def async_variant_rows(table=ASYNC_VARIANTS):
    """I35: the async (or deep) table as report rows (tile, STAGES, threads, shared memory, twin)."""
    rows = []
    for variant in table:
        rows.append(dict(variant._asdict(), threads=variant_threads(variant),
                         smem_bytes=async_variant_smem_bytes(variant), twin=async_twin(variant).name))
    return rows


# --------------------------------------------------------------------------------------------------
# I36: cold-L2 tuning of the depth-0 sites (eager, outside capture)
# --------------------------------------------------------------------------------------------------

def new_flush_buffer(device):
    """I36: a FLUSH_BYTES float32 scratch buffer on `device` (flush_l2 writes it)."""
    return torch.empty(FLUSH_BYTES // 4, device=device, dtype=torch.float32)


def flush_l2(buffer):
    """I36: evict the L2 by writing the whole scratch buffer (larger than the L2)."""
    buffer.fill_(1.0)


def cold_call(call, buffer):
    """I36: a call that runs flush_l2(buffer) and then call(), so call() starts on a cold L2."""

    def flushed():
        flush_l2(buffer)
        return call()

    return flushed


def flush_us(buffer, repeats=FINAL_REPEATS, warmups=FINAL_WARMUPS):
    """I36: microseconds of flush_l2 alone (CUDA graph median per call)."""
    return LT.time_in_graph(lambda: flush_l2(buffer), repeats, warmups)


def cold_time_in_graph(call, buffer, flush_time, repeats, warmups):
    """I36: microseconds of call() on a cold L2: (flush_l2 + call()) in one CUDA graph minus
    flush_time. All candidates of a site share the buffer and flush_time, so the comparison is fair.
    """
    pair_us = LT.time_in_graph(cold_call(call, buffer), repeats, warmups)
    return pair_us - flush_time


def depth0_site_counts(sites, max_rows=MAX_ROWS):
    """I36: site_counts of the sites recorded at depth 0. As in site_counts, every GELU shape's
    plain twin is included, since a GELU site without a decision runs its twin's decision + GELU.
    """
    depths = getattr(sites, 'depths', None)
    if depths is None or len(depths) != len(sites):
        raise ValueError('narrow_gemm: the depth-0 sites need the site depths of a recording() list')
    depth0 = []
    for site, depth in zip(sites, depths):
        if depth == 0:
            depth0.append(site)
    return site_counts(depth0, max_rows)


def cold0_candidate_list(shape, partials_ok, max_rows=WIDE_MAX_ROWS):
    """I36: [(variant name, splits)] tried on a cold L2 for a depth-0 site: candidate_list, then
    async_candidate_list. Empty for a p4 site.
    """
    shape = LT.GemmShape(*shape)
    if p4_tuning(shape, max_rows):
        return []
    rows = list(candidate_list(shape, partials_ok, max_rows))
    rows.extend(async_candidate_list(shape, partials_ok, max_rows))
    return rows


def warm_decision_path(shape, x, w, bias, baseline, device, max_rows=MAX_ROWS):
    """I36: (label, call) of what a depth-0 site runs without cold0: its warm (async) decision when
    a narrow kernel was chosen (partials timed alone), else existing_path.
    """
    shape = LT.GemmShape(*shape)
    with site_depth_scope(None):
        choice = choice_for(device, shape, baseline, max_rows)
        if choice is None:
            return existing_path(shape, x, w, bias, baseline, device, max_rows)
    name = variant_name(choice.variant)
    label = f'narrow {name}'
    if choice.splits > 0:
        label += f' S={choice.splits}'
    return label, timed_call(x, w, bias, shape.gelu, name, choice.splits)


def cold_existing_path(shape, x, w, bias, baseline, device, max_rows=MAX_ROWS):
    """I36: existing_path as the depth-0 dispatch runs it under cold0_mode: cuBLASLt for a plain
    site; for a GELU site, its twin's depth-0 decision + GELU.
    """
    with site_depth_scope(0):
        return existing_path(shape, x, w, bias, baseline, device, max_rows)


def pipelined_bitwise(problem, gelu, name, splits):
    """I36: True for a sync candidate; for an async or deep candidate, twin_bitwise on
    `problem`.
    """
    if not is_pipelined(variant_by_name(name)):
        return True
    return twin_bitwise(problem, gelu, name, splits)


def cold0_autotune(shape, partials_ok=False, device=None, baseline='rows', repeats=REPEATS, warmups=WARMUPS,
                   final_repeats=FINAL_REPEATS, final_warmups=FINAL_WARMUPS, finalists=FINALISTS,
                   min_gain=LT.MIN_GAIN, seed=0, max_rows=MAX_ROWS, buffer=None):
    """I36: tune one depth-0 site on a cold L2 (eager). Returns a JSON-ready entry and stores the
    decision under the 'c0' key. The warm decision (async_autotune) must exist first.

    1. Time the flush alone, the warm decision and the cold existing path, both cold and warm.
    2. Check every cold0_candidate_list entry against F.linear (+ F.gelu) on two random problems (async and deep ones
       also bitwise against their twin); time the correct ones cold.
    3. Re-time the finalists cold. The fastest of them (the existing path included) replaces the warm decision only if
       it wins by min_gain. Otherwise the 'c0' key keeps a copy of the warm decision.
    buffer: the flush scratch buffer (new_flush_buffer when None).
    """
    LT.check_strict_fp32()
    shape = LT.GemmShape(*shape)
    check_baseline(baseline)
    start = time.perf_counter()
    index = LT.device_index(device)
    device = torch.device(f'cuda:{index}')
    search = LT.active_search()
    warm_key = choice_key(device, shape, baseline, search, max_rows, use_async=True, cold0_site=False)
    warm = _CHOICES.get(warm_key)
    if warm is None:
        raise RuntimeError(f'narrow_gemm: {shape} has no warm async decision (run async_autotune first)')
    cold_key = choice_key(device, shape, baseline, search, max_rows, use_async=True, cold0_site=True)
    load_extension()
    if buffer is None:
        buffer = new_flush_buffer(device)
    problem = check_problem(shape, device, seed)
    second = check_problem(shape, device, seed + 1)
    x, w, bias, _, tolerance = problem

    # 1. The flush alone, the warm decision and the existing path (cold and warm).
    flush_time = flush_us(buffer, final_repeats, final_warmups)
    current_label, current_call = warm_decision_path(shape, x, w, bias, baseline, device, max_rows)
    current_us = cold_time_in_graph(current_call, buffer, flush_time, final_repeats, final_warmups)
    current_warm_us = LT.time_in_graph(current_call, final_repeats, final_warmups)
    existing_label, existing_call = cold_existing_path(shape, x, w, bias, baseline, device, max_rows)
    existing_us = cold_time_in_graph(existing_call, buffer, flush_time, final_repeats, final_warmups)
    existing_row = dict(variant=None, splits=0, label=existing_label, ok=True, final_us=existing_us)

    # 2. Every candidate: two numerical checks (and bitwise vs the twin), then a first cold timing.
    rows = []
    for name, splits in cold0_candidate_list(shape, partials_ok, max_rows):
        row = dict(variant=name, splits=splits)
        variant = variant_by_name(name)
        if is_pipelined(variant):
            row['twin'] = async_twin(variant).name
        first_error = candidate_error(problem, shape.gelu, name, splits)
        second_error = candidate_error(second, shape.gelu, name, splits)
        row['max_diff'] = max(first_error, second_error)
        row['ok'] = first_error <= problem[4] and second_error <= second[4]
        if row['ok'] and is_pipelined(variant):
            bitwise = pipelined_bitwise(problem, shape.gelu, name, splits)
            if bitwise:
                bitwise = pipelined_bitwise(second, shape.gelu, name, splits)
            row['twin_bitwise'] = bitwise
            if not bitwise:
                row['ok'] = False
        if row['ok']:
            call = timed_call(x, w, bias, shape.gelu, name, splits)
            try:
                row['first_us'] = cold_time_in_graph(call, buffer, flush_time, repeats, warmups)
            except RuntimeError as error:
                row['ok'] = False
                row['error'] = str(error).splitlines()[0]
        if row['max_diff'] == float('inf'):
            row['max_diff'] = None  # JSON has no infinity
        rows.append(row)

    # 3. Finalists (cold), then the decision vs the warm decision (the existing path is a finalist too).
    for row in finalist_rows(rows, finalists):
        call = timed_call(x, w, bias, shape.gelu, row['variant'], row['splits'])
        row['final_us'] = cold_time_in_graph(call, buffer, flush_time, final_repeats, final_warmups)
    best, chosen = choose(current_us, rows + [existing_row], min_gain)

    best_variant = None
    best_splits = None
    best_label = None
    best_us = None
    best_warm_us = None
    speedup = None
    if best is not None:
        best_variant = best['variant']
        best_splits = best['splits']
        best_us = best['final_us']
        speedup = current_us / best_us
        if best_variant is None:
            best_label = existing_label
            best_warm_us = LT.time_in_graph(existing_call, final_repeats, final_warmups)
        else:
            best_label = f'narrow {best_variant}'
            if best_splits:
                best_label += f' S={best_splits}'
            best_call = timed_call(x, w, bias, shape.gelu, best_variant, best_splits)
            best_warm_us = LT.time_in_graph(best_call, final_repeats, final_warmups)
    torch.cuda.empty_cache()  # the timing graphs' private memory pools
    ok_count = 0
    for row in rows:
        if row['ok']:
            ok_count += 1
    warm_variant = None
    warm_splits = None
    if warm['chosen']:
        warm_variant = warm['variant']
        warm_splits = warm['splits']
    entry = dict(m=shape.m, n=shape.n, k=shape.k, has_bias=shape.has_bias, gelu=shape.gelu, partials_ok=partials_ok,
                 baseline=baseline, search=search, stages6=active_stages6(), timing='cold L2 (flush - flush alone)',
                 flush_bytes=FLUSH_BYTES, flush_us=flush_time, warm_variant=warm_variant, warm_splits=warm_splits,
                 warm_chosen=bool(warm['chosen']), current_label=current_label, current_us=current_us,
                 current_warm_us=current_warm_us, existing_label=existing_label, existing_us=existing_us,
                 lt_gelu_us=None, candidate_count=len(rows), ok_count=ok_count, best_variant=best_variant,
                 best_splits=best_splits, best_label=best_label, best_us=best_us, best_warm_us=best_warm_us,
                 chosen=chosen, speedup=speedup, min_gain=min_gain, tolerance=tolerance, repeats=repeats,
                 final_repeats=final_repeats, finalists=finalists, candidates=rows)
    entry['seconds'] = time.perf_counter() - start
    if chosen and best_variant is not None:
        _CHOICES[cold_key] = dict(variant=best_variant, splits=best_splits, chosen=True, entry=entry)
    elif chosen:
        # The existing path (cuBLASLt) wins on a cold L2: no narrow kernel at depth 0.
        _CHOICES[cold_key] = dict(variant=None, splits=0, chosen=False, entry=entry)
    else:
        _CHOICES[cold_key] = dict(variant=warm['variant'], splits=warm['splits'], chosen=warm['chosen'], entry=entry)

    decision = 'COLD' if chosen else 'keep warm'
    best_text = 'none'
    if best is not None:
        best_text = f'{best_us:.2f} us ({best_label}; warm {best_warm_us:.2f} us)'
    print(f'[narrow_gemm] cold0 {shape_label(shape)} ({baseline}, {search}, {entry["seconds"]:.1f} s, flush '
          f'{flush_time:.1f} us): current {current_us:.2f} us cold / {current_warm_us:.2f} us warm [{current_label}], '
          f'existing {existing_us:.2f} us cold [{existing_label}], best cold {best_text}, {ok_count}/{len(rows)} '
          f'correct -> {decision}', flush=True)
    return entry


# --------------------------------------------------------------------------------------------------
# I37: prefer the cp.async twin at SIMT sites (a decision rule on the warm tuner timings; no new timing)
# --------------------------------------------------------------------------------------------------

def warm_rows(entry):
    """I37: [(final_us, variant name, splits)] of the re-timed candidates (finalists) of a tuner entry.
    Empty for None.
    """
    rows = []
    if entry is None:
        return rows
    for row in entry.get('candidates', []):
        if not row.get('ok'):
            continue
        final_us = row.get('final_us')
        if final_us is None:
            continue
        rows.append((final_us, row['variant'], row['splits']))
    return rows


def prefer_pick(sync_entry, async_entry, tolerance):
    """I37: the decision rule for one site. Returns (picked, best_simt_us).

    best_simt_us is the smallest final_us over the sync and async finalists. picked is the fastest async finalist,
    as (final_us, variant, splits), when its time is <= best_simt_us x (1 + tolerance); ties go to fewer stages, then to
    candidate order. Returns (None, None) without an async finalist, (None, best_simt_us) when it is too slow.
    """
    async_rows = []
    for row in warm_rows(async_entry):
        if is_pipelined(variant_by_name(row[1])):
            async_rows.append(row)
    if not async_rows:
        return None, None
    best_simt_us = None
    for row in warm_rows(sync_entry) + async_rows:
        if best_simt_us is None or row[0] < best_simt_us:
            best_simt_us = row[0]
    best = None
    best_stages = None
    for row in async_rows:
        stages = variant_by_name(row[1]).stages
        if best is None:
            better = True
        elif row[0] < best[0]:
            better = True
        elif row[0] == best[0] and stages < best_stages:
            better = True
        else:
            better = False
        if better:
            best = row
            best_stages = stages
    limit = best_simt_us * (1.0 + tolerance)
    if best[0] > limit:
        return None, best_simt_us
    return best, best_simt_us


def decision_label(choice):
    """I37: 'narrow <variant>' (+ ' S=<splits>') of a chosen _CHOICES decision."""
    label = f"narrow {choice['variant']}"
    if choice['splits']:
        label += f" S={choice['splits']}"
    return label


def prefer_decide(shape, partials_ok=False, device=None, baseline='rows', max_rows=MAX_ROWS):
    """I37: the preferred decision of one site under prefer_mode(tolerance). No timing: it reads the
    site's sync and async tuner entries, which must exist first. Returns a JSON-ready entry and stores the decision.

    When the async decision runs a SIMT kernel, prefer_pick may replace it with an async variant. A site that kept the
    cuBLASLt path stays on it. entry['chosen'] is True when the result differs from the async decision.
    """
    tolerance = active_prefer()
    if tolerance is None:
        raise RuntimeError('narrow_gemm.prefer_decide needs an active prefer_mode(tolerance)')
    shape = LT.GemmShape(*shape)
    check_baseline(baseline)
    index = LT.device_index(device)
    device = torch.device(f'cuda:{index}')
    search = LT.active_search()
    sync = _CHOICES.get(choice_key(device, shape, baseline, search, max_rows, use_async=False))
    current = _CHOICES.get(choice_key(device, shape, baseline, search, max_rows, use_async=True, use_prefer=False))
    if sync is None or current is None or current.get('entry') is None:
        raise RuntimeError(f'narrow_gemm: {shape} has no tuned async decision (run async_autotune first)')
    prefer_key = choice_key(device, shape, baseline, search, max_rows, use_async=True, use_prefer=True)
    async_entry = current['entry']

    # The current choice: the async decision and its tuned time.
    current_us = async_entry['current_us']
    if async_entry['chosen']:
        current_us = async_entry['best_us']
    current_label = async_entry['current_label']
    current_variant = None
    current_splits = None
    if current['chosen']:
        current_label = decision_label(current)
        current_variant = current['variant']
        current_splits = current['splits']

    # The rule (SIMT sites only).
    picked = None
    best_simt_us = None
    if current['chosen']:
        picked, best_simt_us = prefer_pick(sync.get('entry'), async_entry, tolerance)
    decision = dict(variant=current['variant'], splits=current['splits'], chosen=current['chosen'])
    best_variant = None
    best_splits = None
    best_us = None
    switched = False
    if picked is not None:
        best_us, best_variant, best_splits = picked
        decision = dict(variant=best_variant, splits=best_splits, chosen=True)
        same_variant = best_variant == current_variant
        same_splits = best_splits == current_splits
        switched = not (same_variant and same_splits)

    entry = dict(m=shape.m, n=shape.n, k=shape.k, has_bias=shape.has_bias, gelu=shape.gelu, partials_ok=partials_ok,
                 baseline=baseline, search=search, prefer_tolerance=tolerance, current_label=current_label,
                 current_us=current_us, current_variant=current_variant, current_splits=current_splits,
                 best_simt_us=best_simt_us, best_variant=best_variant, best_splits=best_splits, best_us=best_us,
                 chosen=switched)
    _CHOICES[prefer_key] = dict(decision, entry=entry)

    if not current['chosen']:
        text = 'existing path, keep'
    elif picked is None:
        text = 'no async twin within the tolerance, keep'
    elif switched:
        text = f'-> PREFER {decision_label(decision)} {best_us:.2f} us'
    else:
        text = 'already the preferred async variant, keep'
    best_text = 'none'
    if best_simt_us is not None:
        best_text = f'{best_simt_us:.2f} us'
    print(f'[narrow_gemm] prefer {shape_label(shape)} ({baseline}, {search}, tolerance {tolerance:g}): current '
          f'{current_us:.2f} us [{current_label}], best SIMT {best_text}: {text}', flush=True)
    return entry


def tune_prefer(work, device, baseline, max_rows):
    """I37: prefer_decide for every site of `work` ([((GemmShape, partials_ok), calls)]). Returns the
    report rows.
    """
    rows = []
    for (shape, partials_ok), calls in work:
        entry = prefer_decide(shape, partials_ok, device=device, baseline=baseline, max_rows=max_rows)
        row = dict(entry)
        row['calls'] = calls
        rows.append(row)
    return rows


def site_counts(sites, max_rows=MAX_ROWS):
    """Recorded sites -> (plain, gelu, skipped).

    plain / gelu: {(GemmShape, partials_ok): calls} of the eligible sites in first-seen order. Every GELU shape's plain
    twin is added to `plain` (0 calls if never recorded), since a GELU site's fallback uses the twin's decision.
    Wide GELU sites fall back to cuBLASLt + GELU, so they get no twin. skipped: {GemmShape: calls} of sites that
    keep their path. max_rows decides which wide sites are kept (wide_site_ok).
    """
    plain = {}
    gelu = {}
    skipped = {}
    for shape, partials_ok in sites:
        shape = LT.GemmShape(*shape)
        if not eligible(shape, max_rows) or not wide_site_ok(shape, partials_ok, max_rows):
            skipped[shape] = skipped.get(shape, 0) + 1
            continue
        key = (shape, bool(partials_ok))
        if shape.gelu:
            gelu[key] = gelu.get(key, 0) + 1
        else:
            plain[key] = plain.get(key, 0) + 1
    plain_shapes = []
    for shape, _ in plain:
        plain_shapes.append(shape)
    for shape, _ in gelu:
        if is_wide(shape):
            continue
        twin = LT.bias_twin(shape)
        if twin not in plain_shapes:
            plain[(twin, False)] = 0
            plain_shapes.append(twin)
    return plain, gelu, skipped


def narrow_weighted(rows):
    """Per-round totals of report rows (each with 'calls'): the existing paths, the chosen mix and the calls that run
    the narrow kernel."""
    current_total = 0.0
    chosen_total = 0.0
    chosen_calls = 0
    for row in rows:
        calls = row['calls']
        current_total += calls * row['current_us']
        if row.get('chosen'):
            chosen_total += calls * row['best_us']
            chosen_calls += calls
        else:
            chosen_total += calls * row['current_us']
    speedup = None
    if chosen_total > 0:
        speedup = current_total / chosen_total
    return dict(current_us=current_total, chosen_us=chosen_total, chosen_calls=chosen_calls, speedup=speedup)


def tune_narrow(sites, device=None, baseline='rows', report_path=None, max_rows=MAX_ROWS, **options):
    """Tune every eligible recorded site (plain shapes first, then GELU shapes). Eager only. A shape decided
    earlier in this process under the same key reuses its entry. options go to narrow_autotune. Writes a JSON report
    (default $LEWM_LT_REPORT_DIR/narrow_tune_<stamp>_<pid>.json) and returns it.

    The sync decisions are always made first, with the usual keys. Then, depending on the active modes:
      async_mode    async_autotune per site under 'as' keys (stages6_mode adds the deep variants)
      prefer_mode   prefer_decide per site
      cold0_mode    cold0_autotune per depth-0 site (`sites` must be a recording() list)
      w192_mode     tune_w192 per w192 site
    Each step adds its fields to the report.
    """
    LT.check_strict_fp32()
    check_baseline(baseline)
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('narrow_gemm.tune_narrow must run outside CUDA graph capture')
    start = time.perf_counter()
    search = LT.active_search()
    index = LT.device_index(device)
    use_async = active_async()
    use_prefer = use_async and active_prefer() is not None
    if use_prefer and active_cold0():
        raise RuntimeError('narrow_gemm: prefer_mode does not combine with cold0_mode(True)')
    use_w192 = active_w192()
    if use_w192 and active_cold0():
        raise RuntimeError('narrow_gemm: w192_mode does not combine with cold0_mode(True)')
    plain, gelu, skipped = site_counts(sites, max_rows)
    work = list(plain.items()) + list(gelu.items())
    rows = []
    # The sync decisions (the usual keys, also when narrow_async or narrow_wide192 is on).
    with async_mode(False), w192_mode(False):
        for (shape, partials_ok), calls in work:
            known = _CHOICES.get(choice_key(device, shape, baseline, search, max_rows))
            if known is not None and known.get('entry') is not None:
                entry = known['entry']
            else:
                entry = narrow_autotune(shape, partials_ok, device=device, baseline=baseline, max_rows=max_rows,
                                        **options)
            row = dict(entry)
            row['calls'] = calls
            rows.append(row)
    # I35: the async decisions (vs the sync decisions above). I37: always with the plain async keys.
    async_rows = []
    if use_async:
        with prefer_mode(None), w192_mode(False):
            for (shape, partials_ok), calls in work:
                known = _CHOICES.get(choice_key(device, shape, baseline, search, max_rows, use_async=True))
                if known is not None and known.get('entry') is not None:
                    entry = known['entry']
                else:
                    entry = async_autotune(shape, partials_ok, device=device, baseline=baseline, max_rows=max_rows,
                                           **options)
                row = dict(entry)
                row['calls'] = calls
                async_rows.append(row)
    # I37: the preferred decisions (a rule on the sync and async entries above; no timing).
    prefer_rows = []
    if use_prefer:
        with w192_mode(False):
            prefer_rows = tune_prefer(work, device, baseline, max_rows)
    # I36: the depth-0 sites on a cold L2 (vs the async decisions above).
    use_cold0 = use_async and active_cold0()
    cold_rows = []
    if use_cold0:
        with w192_mode(False):
            cold_rows = tune_cold0(sites, device, baseline, search, max_rows, **options)
    # I59: the w192 decisions (vs the decisions above, under the 'w192' keys).
    w192_rows = []
    if use_w192:
        w192_rows = tune_w192(sites, device, baseline, search, max_rows, **options)
    skipped_rows = []
    for shape, calls in skipped.items():
        skipped_rows.append(dict(shape._asdict(), calls=calls))
    variants = []
    for variant in VARIANTS:
        variants.append(dict(variant._asdict(), threads=variant_threads(variant),
                             smem_bytes=variant_smem_bytes(variant)))
    if max_rows >= WIDER_MAX_ROWS:
        for variant in WIDE_VARIANTS:
            variants.append(dict(variant._asdict(), threads=variant_threads(variant),
                                 smem_bytes=variant_smem_bytes(variant), wide=True))
    report = dict(
        date_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(index),
        allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
        compute='FP32 FMA (CUDA cores)',
        cuda_flags=list(CUDA_FLAGS),
        baseline=baseline,
        search=search,
        tune_mode=LT.active_tune_mode(),
        gemm_backends=list(LT.active_gemm_backends()),
        max_rows=max_rows,
        tolerance=LT.TOLERANCE,
        min_gain=options.get('min_gain', LT.MIN_GAIN),
        graph_calls=LT.GRAPH_CALLS,
        variants=variants,
        partial_splits=list(PARTIAL_SPLITS),
        tune_seconds=time.perf_counter() - start,
        shapes=rows,
        skipped=skipped_rows,
        weighted=narrow_weighted(rows),
        narrow_async=use_async,
    )
    if use_async:
        report['async_variants'] = async_variant_rows()
        report['async_shapes'] = async_rows
        report['async_weighted'] = narrow_weighted(async_rows)
    if use_async and active_stages6():
        report['narrow_stages6'] = True
        report['deep_variants'] = async_variant_rows(DEEP_VARIANTS)
    if use_cold0:
        report['narrow_cold0'] = True
        report['cold0_shapes'] = cold_rows
        report['cold0_weighted'] = narrow_weighted(cold_rows)
    if use_prefer:
        report['narrow_async_prefer'] = active_prefer()
        report['prefer_shapes'] = prefer_rows
        report['prefer_weighted'] = narrow_weighted(prefer_rows)
    if use_w192:
        report['narrow_wide192'] = True
        report['w192_variants'] = w192_variant_rows()
        report['w192_shapes'] = w192_rows
        report['w192_weighted'] = narrow_weighted(timed_rows(w192_rows))
    if report_path is None:
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        report_path = os.path.join(LT.report_directory(), f'narrow_tune_{stamp}_{os.getpid()}.json')
    report['path'] = str(report_path)
    directory = os.path.dirname(str(report_path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(report_path, 'w') as handle:
        json.dump(report, handle, indent=2)
        handle.write('\n')
    return report


def tune_cold0(sites, device, baseline, search, max_rows, **options):
    """I36: cold0_autotune for every depth-0 site, sharing one flush buffer. Returns the report rows."""
    plain, gelu, _ = depth0_site_counts(sites, max_rows)
    work = list(plain.items()) + list(gelu.items())
    index = LT.device_index(device)
    buffer = None
    rows = []
    for (shape, partials_ok), calls in work:
        key = choice_key(device, shape, baseline, search, max_rows, use_async=True, cold0_site=True)
        known = _CHOICES.get(key)
        if known is not None and known.get('entry') is not None:
            entry = known['entry']
        else:
            if buffer is None:
                buffer = new_flush_buffer(torch.device(f'cuda:{index}'))
            entry = cold0_autotune(shape, partials_ok, device=device, baseline=baseline, max_rows=max_rows,
                                   buffer=buffer, **options)
        row = dict(entry)
        row['calls'] = calls
        rows.append(row)
    del buffer
    torch.cuda.empty_cache()
    return rows


def summarize_narrow(report):
    """Small JSON-ready summary of a tune_narrow report (for the runner's lt_report and the benchmark JSON)."""
    shapes = {}
    for row in report['shapes']:
        item = dict(calls=row['calls'], chosen=row['chosen'], variant=row.get('best_variant'),
                    splits=row.get('best_splits'), current=row.get('current_label'),
                    current_us=round(row['current_us'], 3))
        best_us = row.get('best_us')
        if best_us is not None:
            best_us = round(best_us, 3)
        item['best_us'] = best_us
        lt_gelu_us = row.get('lt_gelu_us')
        if lt_gelu_us is not None:
            item['lt_gelu_us'] = round(lt_gelu_us, 3)
        if row.get('per_splits') is not None:
            # I33: a p4 site (timed with the sum): the final time of the fastest candidate of each S.
            item['timing'] = row.get('timing')
            per_splits = {}
            for part in row['per_splits']:
                per_splits[str(part['splits'])] = round(part['final_us'], 3)
            item['per_splits'] = per_splits
        shapes[LT.shape_name(row)] = item
    summary = dict(path=report.get('path'), baseline=report.get('baseline'), search=report.get('search'),
                   max_rows=report.get('max_rows', MAX_ROWS), min_gain=report.get('min_gain'),
                   weighted=report['weighted'], tune_seconds=report.get('tune_seconds'),
                   skipped=len(report.get('skipped', [])), shapes=shapes)
    if report.get('narrow_async'):
        summary['narrow_async'] = True
        summary['async'] = summarize_async(report)
    if report.get('narrow_stages6'):
        summary['narrow_stages6'] = True
    if report.get('narrow_cold0'):
        summary['narrow_cold0'] = True
        summary['cold0'] = summarize_cold0(report)
    if report.get('narrow_async_prefer') is not None:
        summary['narrow_async_prefer'] = report['narrow_async_prefer']
        summary['prefer'] = summarize_prefer(report)
    if report.get('narrow_wide192'):
        summary['narrow_wide192'] = True
        summary['w192'] = summarize_w192(report)
    return summary


def summarize_async(report):
    """I35: JSON summary of the async part of a report: per site the sync decision and time, the best
    async candidate and whether it was chosen, and per-round totals.
    """
    shapes = {}
    for row in report.get('async_shapes', []):
        item = dict(calls=row['calls'], chosen=row['chosen'], variant=row.get('best_variant'),
                    splits=row.get('best_splits'), sync_variant=row.get('sync_variant'),
                    sync_splits=row.get('sync_splits'), current=row.get('current_label'),
                    current_us=round(row['current_us'], 3))
        best_us = row.get('best_us')
        if best_us is not None:
            best_us = round(best_us, 3)
        item['best_us'] = best_us
        shapes[LT.shape_name(row)] = item
    return dict(weighted=report.get('async_weighted'), shapes=shapes)


def summarize_cold0(report):
    """I36: JSON summary of the cold0 part of a report: per depth-0 site the warm decision and the best
    cold candidate (cold and warm times) and whether it was chosen, and per-round totals.
    """
    shapes = {}
    for row in report.get('cold0_shapes', []):
        item = dict(calls=row['calls'], chosen=row['chosen'], variant=row.get('best_variant'),
                    splits=row.get('best_splits'), best=row.get('best_label'), warm_variant=row.get('warm_variant'),
                    warm_splits=row.get('warm_splits'), current=row.get('current_label'))
        for name in ('current_us', 'current_warm_us', 'best_us', 'best_warm_us', 'existing_us', 'flush_us'):
            value = row.get(name)
            if value is not None:
                value = round(value, 3)
            item[name] = value
        shapes[LT.shape_name(row)] = item
    return dict(weighted=report.get('cold0_weighted'), shapes=shapes)


def summarize_prefer(report):
    """I37: JSON summary of the prefer part of a report: per site the async decision and time, the best
    SIMT time and the picked async variant, and per-round totals.
    """
    shapes = {}
    for row in report.get('prefer_shapes', []):
        item = dict(calls=row['calls'], chosen=row['chosen'], variant=row.get('best_variant'),
                    splits=row.get('best_splits'), current=row.get('current_label'))
        for name in ('current_us', 'best_simt_us', 'best_us'):
            value = row.get(name)
            if value is not None:
                value = round(value, 3)
            item[name] = value
        shapes[LT.shape_name(row)] = item
    return dict(tolerance=report.get('narrow_async_prefer'), weighted=report.get('prefer_weighted'), shapes=shapes)


# --------------------------------------------------------------------------------------------------
# I59: the w192 variants vs a w192 site's current decision (eager, outside capture)
# --------------------------------------------------------------------------------------------------

def w192_candidate_list(shape, partials_ok, max_rows=WIDE_MAX_ROWS):
    """I59: [(w192 variant name, 0)] of one site: the direct kernel of every W192_VARIANTS entry
    whose BK divides K. Empty for partials sites (N = 192 gives only 3 CTAs with a 64-column tile) and non-w192 sites.
    """
    shape = LT.GemmShape(*shape)
    rows = []
    if not w192_site(shape, max_rows):
        return rows
    if not eligible(shape, max_rows):
        return rows
    if partials_ok:
        return rows
    for variant in W192_VARIANTS:
        if variant_fits(variant, shape, 1):
            rows.append((variant.name, 0))
    return rows


def w192_site_counts(sites, max_rows):
    """I59: {(GemmShape, partials_ok): calls} of the recorded w192 sites. Unlike site_counts this
    keeps the depth-3 QKV, which the narrow_rows=192 rule skips.
    """
    counts = {}
    for shape, partials_ok in sites:
        shape = LT.GemmShape(*shape)
        if not w192_site(shape, max_rows):
            continue
        if not eligible(shape, max_rows):
            continue
        key = (shape, bool(partials_ok))
        counts[key] = counts.get(key, 0) + 1
    return counts


def w192_reference(shape):
    """I59: the first VARIANTS entry that fits `shape`. Its direct kernel is the bitwise reference for
    the w192 candidates: every direct kernel sums k ascending with one fmaf per product and shares the epilogue.
    """
    shape = LT.GemmShape(*shape)
    for variant in VARIANTS:
        if variant_fits(variant, shape, 1):
            return variant.name
    raise ValueError(f'narrow_gemm: no direct narrow kernel fits {shape}')


def w192_bitwise(problem, gelu, name):
    """I59: True when w192 candidate `name` returns exactly the bits of w192_reference on `problem`."""
    x, w, bias = problem[:3]
    shape = LT.GemmShape(x.shape[0], w.shape[0], w.shape[1], bias is not None, gelu)
    reference = w192_reference(shape)
    epilogue = epilogue_of(bias is not None, gelu)
    try:
        out = run_linear(x, w, bias, variant_index(name), epilogue)
        want = run_linear(x, w, bias, variant_index(reference), epilogue)
        torch.cuda.synchronize()
    except RuntimeError:
        return False
    return bool(torch.equal(out, want))


def w192_current_path(shape, x, w, bias, baseline, device, max_rows, current):
    """I59: (label, call) of what a w192 site runs without w192_mode: the chosen narrow kernel of
    `current` (partials timed alone), else existing_path.
    """
    shape = LT.GemmShape(*shape)
    if current is not None and current['chosen']:
        name = current['variant']
        splits = current['splits']
        label = f'narrow {name}'
        if splits:
            label += f' S={splits}'
        return label, timed_call(x, w, bias, shape.gelu, name, splits)
    with w192_mode(False):
        return existing_path(shape, x, w, bias, baseline, device, max_rows)


def w192_copy(current, entry):
    """I59: the w192 key's value that keeps the site's current decision (`current` may be None)."""
    if current is None:
        return dict(variant=None, splits=0, chosen=False, entry=entry)
    return dict(variant=current['variant'], splits=current['splits'], chosen=current['chosen'], entry=entry)


def tuned_decision_us(decision):
    """I59: tuned time of a _CHOICES value (chosen kernel or existing path), or None without a
    tuner entry.
    """
    if decision is None or decision.get('entry') is None:
        return None
    entry = decision['entry']
    if entry.get('chosen'):
        return entry.get('best_us')
    return entry.get('current_us')


def w192_autotune(shape, partials_ok=False, device=None, baseline='rows', repeats=REPEATS, warmups=WARMUPS,
                  final_repeats=FINAL_REPEATS, final_warmups=FINAL_WARMUPS, finalists=FINALISTS, min_gain=LT.MIN_GAIN,
                  seed=0, max_rows=WIDE_MAX_ROWS):
    """I59: tune one w192 site's w192 variants against its current decision (eager). Returns a JSON-ready
    entry and stores the decision under the 'w192' key.

    1. Time the current decision (what the config without narrow_wide192 runs).
    2. Check every w192_candidate_list entry against F.linear (+ F.gelu) on two random problems and bitwise against
       w192_reference; time the correct ones.
    3. Re-time the finalists; `choose` decides. Otherwise the 'w192' key keeps a copy of the current decision.
    Returns None, and stores nothing, for a site with no candidate and no current decision.
    """
    LT.check_strict_fp32()
    shape = LT.GemmShape(*shape)
    check_baseline(baseline)
    if not w192_site(shape, max_rows):
        raise ValueError(f'narrow_gemm: {shape} is not a w192 site (max_rows {max_rows})')
    start = time.perf_counter()
    index = LT.device_index(device)
    device = torch.device(f'cuda:{index}')
    search = LT.active_search()
    current = _CHOICES.get(choice_key(device, shape, baseline, search, max_rows, use_w192=False))
    w192_key = choice_key(device, shape, baseline, search, max_rows, use_w192=True)
    current_variant = None
    current_splits = None
    current_chosen = False
    if current is not None and current['chosen']:
        current_variant = current['variant']
        current_splits = current['splits']
        current_chosen = True
    entry = dict(m=shape.m, n=shape.n, k=shape.k, has_bias=shape.has_bias, gelu=shape.gelu, partials_ok=partials_ok,
                 baseline=baseline, search=search, current_variant=current_variant, current_splits=current_splits,
                 current_chosen=current_chosen, current_tuned=current is not None, min_gain=min_gain,
                 repeats=repeats, final_repeats=final_repeats, finalists=finalists)
    candidates = w192_candidate_list(shape, partials_ok, max_rows)

    if not candidates:
        if current is None:
            print(f'[narrow_gemm] w192 {shape_label(shape)} ({baseline}, {search}): no w192 candidate and no current '
                  f'decision -> nothing to keep', flush=True)
            return None
        # Nothing to add (a K-slice partials site): the w192 decision is the current decision.
        entry.update(current_label='current decision (no w192 candidate)', current_us=tuned_decision_us(current),
                     lt_gelu_us=None, candidate_count=0, ok_count=0, best_variant=None, best_splits=None,
                     best_us=None, chosen=False, speedup=None, tolerance=None, reference=None, candidates=[])
        entry['seconds'] = time.perf_counter() - start
        _CHOICES[w192_key] = w192_copy(current, entry)
        print(f'[narrow_gemm] w192 {shape_label(shape)} ({baseline}, {search}): no w192 candidate -> keep the current '
              f'decision', flush=True)
        return entry

    load_extension()
    problem = check_problem(shape, device, seed)
    second = check_problem(shape, device, seed + 1)
    x, w, bias, _, tolerance = problem
    reference = w192_reference(shape)

    # 1. The current decision.
    current_label, current_call = w192_current_path(shape, x, w, bias, baseline, device, max_rows, current)
    current_us = LT.time_in_graph(current_call, final_repeats, final_warmups)

    # 2. Every w192 candidate: two numerical checks, bitwise vs the reference kernel, then a first timing.
    rows = []
    for name, splits in candidates:
        row = dict(variant=name, splits=splits, reference=reference)
        first_error = candidate_error(problem, shape.gelu, name, splits)
        second_error = candidate_error(second, shape.gelu, name, splits)
        row['max_diff'] = max(first_error, second_error)
        row['ok'] = first_error <= problem[4] and second_error <= second[4]
        if row['ok']:
            bitwise = w192_bitwise(problem, shape.gelu, name)
            if bitwise:
                bitwise = w192_bitwise(second, shape.gelu, name)
            row['reference_bitwise'] = bitwise
            if not bitwise:
                row['ok'] = False
        if row['ok']:
            try:
                row['first_us'] = LT.time_in_graph(timed_call(x, w, bias, shape.gelu, name, splits), repeats,
                                                   warmups)
            except RuntimeError as error:
                row['ok'] = False
                row['error'] = str(error).splitlines()[0]
        if row['max_diff'] == float('inf'):
            row['max_diff'] = None  # JSON has no infinity
        rows.append(row)

    # 3. Finalists and the decision (vs the current decision).
    for row in finalist_rows(rows, finalists):
        call = timed_call(x, w, bias, shape.gelu, row['variant'], row['splits'])
        row['final_us'] = LT.time_in_graph(call, final_repeats, final_warmups)
    torch.cuda.empty_cache()  # the timing graphs' private memory pools
    best, chosen = choose(current_us, rows, min_gain)

    best_variant = None
    best_us = None
    speedup = None
    if best is not None:
        best_variant = best['variant']
        best_us = best['final_us']
        speedup = current_us / best_us
    ok_count = 0
    for row in rows:
        if row['ok']:
            ok_count += 1
    entry.update(current_label=current_label, current_us=current_us, lt_gelu_us=None, candidate_count=len(rows),
                 ok_count=ok_count, best_variant=best_variant, best_splits=0, best_us=best_us, chosen=chosen,
                 speedup=speedup, tolerance=tolerance, reference=reference, candidates=rows)
    entry['seconds'] = time.perf_counter() - start
    if chosen:
        _CHOICES[w192_key] = dict(variant=best_variant, splits=0, chosen=True, entry=entry)
    else:
        _CHOICES[w192_key] = w192_copy(current, entry)

    decision = 'W192' if chosen else 'keep'
    best_text = 'none'
    if best is not None:
        best_text = f'{best_us:.2f} us ({best_variant})'
    print(f'[narrow_gemm] w192 {shape_label(shape)} ({baseline}, {search}, {entry["seconds"]:.1f} s): current '
          f'{current_us:.2f} us [{current_label}], best w192 {best_text}, {ok_count}/{len(rows)} correct and bitwise '
          f'-> {decision}', flush=True)
    return entry


def tune_w192(sites, device, baseline, search, max_rows, **options):
    """I59: w192_autotune for every recorded w192 site. Returns the report rows (sites with neither a
    candidate nor a current decision have no row).
    """
    rows = []
    for (shape, partials_ok), calls in w192_site_counts(sites, max_rows).items():
        key = choice_key(device, shape, baseline, search, max_rows, use_w192=True)
        known = _CHOICES.get(key)
        if known is not None and known.get('entry') is not None:
            entry = known['entry']
        else:
            entry = w192_autotune(shape, partials_ok, device=device, baseline=baseline, max_rows=max_rows, **options)
        if entry is None:
            continue
        row = dict(entry)
        row['calls'] = calls
        rows.append(row)
    return rows


def timed_rows(rows):
    """I59: the report rows that have a current time (a copied decision without a tuner entry has none)."""
    kept = []
    for row in rows:
        if row.get('current_us') is not None:
            kept.append(row)
    return kept


def w192_variant_rows():
    """I59: the w192 table as report rows (tile, STAGES, threads, shared memory)."""
    rows = []
    for variant in W192_VARIANTS:
        rows.append(dict(variant._asdict(), threads=variant_threads(variant),
                         smem_bytes=w192_variant_smem_bytes(variant)))
    return rows


def summarize_w192(report):
    """I59: JSON summary of the w192 part of a report: per site the current decision and time, the best
    w192 candidate and whether it was chosen, and per-round totals.
    """
    shapes = {}
    for row in report.get('w192_shapes', []):
        item = dict(calls=row['calls'], chosen=row['chosen'], variant=row.get('best_variant'),
                    current_variant=row.get('current_variant'), current_splits=row.get('current_splits'),
                    current=row.get('current_label'), candidates=row.get('candidate_count'))
        for name in ('current_us', 'best_us'):
            value = row.get(name)
            if value is not None:
                value = round(value, 3)
            item[name] = value
        shapes[LT.shape_name(row)] = item
    return dict(weighted=report.get('w192_weighted'), shapes=shapes)


# --------------------------------------------------------------------------------------------------
# I29 tuning: the fused attention + to_out partials vs the site's existing path (eager, outside capture)
# --------------------------------------------------------------------------------------------------

def attn_eligible(site):
    """True for an AttnSite the fused kernel can run: 1 <= M <= MAX_ROWS, 1 to 3 keys with part c, part b only with
    part a, a row map only with part a, K = 1024 (implied)."""
    site = AttnSite(*site)
    if site.m < 1 or site.m > MAX_ROWS:
        return False
    if site.pc < 1 or site.pa + site.pb + site.pc > ATTN_MAX_KEYS:
        return False
    if site.pb > 0 and site.pa == 0:
        return False
    if site.has_rows and site.pa == 0:
        return False
    if not site.has_rows and site.pa > 0 and site.a_count != site.m:
        return False
    return site.n >= 1


def attn_candidate_list(site):
    """Variant names that can run `site`: BM >= M (every BK divides the 64-wide slice)."""
    site = AttnSite(*site)
    names = []
    for variant in VARIANTS:
        if variant.bm >= site.m and ATTN_HEAD_DIM % variant.bk == 0:
            names.append(variant.name)
    return names


def attn_problem(site, device, seed):
    """(q, keys, weight, bias) of a random problem with the call-site layout: q and part c are views of a
    to_qkv-like output [M, Pc, 3*1024], parts a / b are K|V slot buffers [a_count, P, 2*1024] with a random row map, and
    weight [N, 1024] is scaled so outputs are about 1.
    """
    site = AttnSite(*site)
    gen = torch.Generator(device=device).manual_seed(seed)
    own = torch.randn(site.m, site.pc, 3 * ATTN_DEPTH, device=device, generator=gen)
    q = heads_view(own[:, -1:, :ATTN_DEPTH])
    kc = heads_view(own[:, :, ATTN_DEPTH:2 * ATTN_DEPTH])
    vc = heads_view(own[:, :, 2 * ATTN_DEPTH:])
    ka = None
    va = None
    kb = None
    vb = None
    if site.pa > 0:
        slots = torch.randn(site.a_count, site.pa, 2 * ATTN_DEPTH, device=device, generator=gen)
        ka = heads_view(slots[..., :ATTN_DEPTH])
        va = heads_view(slots[..., ATTN_DEPTH:])
    if site.pb > 0:
        slots = torch.randn(site.a_count, site.pb, 2 * ATTN_DEPTH, device=device, generator=gen)
        kb = heads_view(slots[..., :ATTN_DEPTH])
        vb = heads_view(slots[..., ATTN_DEPTH:])
    a_rows = None
    if site.has_rows:
        a_rows = torch.randint(0, site.a_count, (site.m,), device=device, generator=gen)
    weight = torch.randn(site.n, ATTN_DEPTH, device=device, generator=gen) * (ATTN_DEPTH ** -0.5)
    bias = None
    if site.has_bias:
        bias = torch.randn(site.n, device=device, generator=gen)
    return q, AttnKeys(ka, va, kb, vb, a_rows, kc, vc), weight, bias


def attention_rows(value, rows):
    """[M, H, 1, 64] attention output -> the [M, 1024] to_out input (head h in columns h*64 .. h*64 + 63)."""
    return value.transpose(1, 2).reshape(rows, ATTN_DEPTH)


def check_attn_problem(site, device, seed):
    """(q, keys, weight, bias, reference, tolerance): reference = the PyTorch reference attention + F.linear,
    tolerance = lt_gemm.TOLERANCE * max(1, max |reference|)."""
    site = AttnSite(*site)
    q, keys, weight, bias = attn_problem(site, device, seed)
    value = reference_attention(q, keys)
    reference = F.linear(attention_rows(value, site.m), weight, bias)
    tolerance = LT.TOLERANCE * max(1.0, float(reference.abs().max()))
    return q, keys, weight, bias, reference, tolerance


def total_output(out, bias):
    """The [M, N] result of a to_out call: K-slice partials [S, M, N] are summed + bias (fixed order); a 2-D output
    already has its bias."""
    if out.dim() == 3:
        return sum_partials(out, bias)
    return out


def run_attn_candidate(problem, name):
    """The full result of the fused kernel `name`: its 16 partials summed + bias."""
    q, keys, weight, bias = problem[:4]
    partials = attn_out_partials(q, keys, weight, variant_index(name))
    return sum_partials(partials, bias)


def attn_candidate_error(problem, name):
    """max |fused - reference| on `problem` (inf when the kernel fails or gives NaN)."""
    reference = problem[4]
    try:
        out = run_attn_candidate(problem, name)
        torch.cuda.synchronize()
    except RuntimeError:
        return float('inf')
    diff = float((out - reference).abs().max())
    if diff != diff:
        return float('inf')
    return diff


def attn_timed_call(problem, name):
    """The timed call of a fused candidate: the kernel alone (the partials sum + bias fuses into the consumer)."""
    q, keys, weight, _ = problem[:4]
    index = variant_index(name)
    return lambda: attn_out_partials(q, keys, weight, index)


def unfused_attn_path(site, q, keys, weight, bias, baseline, device):
    """(label, call) of what the site runs without the fused kernel: the split attention kernel and
    the to_out GEMM's current path. A partials result is not summed (the sum fuses into the consumer).
    """
    site = AttnSite(*site)
    shape = LT.GemmShape(site.m, site.n, ATTN_DEPTH, site.has_bias, False)
    label, linear = plain_linear_call(shape, weight, bias, baseline, device)

    def call():
        value = attend_keys(q, keys)
        return linear(attention_rows(value, site.m))

    return 'attention + ' + label, call


def attn_out_autotune(site, device=None, baseline='rows', repeats=REPEATS, warmups=WARMUPS,
                      final_repeats=FINAL_REPEATS, final_warmups=FINAL_WARMUPS, finalists=FINALISTS,
                      min_gain=LT.MIN_GAIN, seed=0):
    """Tune one fused attention site (eager): fused kernel vs the existing path. Returns a JSON-ready
    entry and stores the decision.

    1. Time the existing path (attention kernel + to_out GEMM) and the attention kernel alone. The to_out decisions must
       exist first (tune_narrow).
    2. Check every fitting variant against the reference on two random problems and record the difference to the
       unfused result; time the correct ones.
    3. Re-time the finalists; `choose` decides.
    """
    LT.check_strict_fp32()
    site = AttnSite(*site)
    check_baseline(baseline)
    if not attn_eligible(site):
        raise ValueError(f'narrow_gemm: {site} is not a fused attention site')
    start = time.perf_counter()
    index = LT.device_index(device)
    device = torch.device(f'cuda:{index}')
    search = LT.active_search()
    load_extension()
    problem = check_attn_problem(site, device, seed)
    second = check_attn_problem(site, device, seed + 1)
    q, keys, weight, bias, _, tolerance = problem

    # 1. The path the site takes today.
    current_label, current_call = unfused_attn_path(site, q, keys, weight, bias, baseline, device)
    current_us = LT.time_in_graph(current_call, final_repeats, final_warmups)
    attention_us = LT.time_in_graph(lambda: attend_keys(q, keys), final_repeats, final_warmups)
    unfused = total_output(current_call(), bias)

    # 2. Every candidate: two numerical checks, the difference to the unfused result, then a first timing.
    rows = []
    for name in attn_candidate_list(site):
        row = dict(variant=name, splits=ATTN_HEADS)
        first_error = attn_candidate_error(problem, name)
        second_error = attn_candidate_error(second, name)
        row['max_diff'] = max(first_error, second_error)
        row['ok'] = first_error <= problem[5] and second_error <= second[5]
        if row['ok']:
            fused = run_attn_candidate(problem, name)
            row['unfused_diff'] = float((fused - unfused).abs().max())
            row['unfused_bitwise'] = bool(torch.equal(fused, unfused))
            try:
                row['first_us'] = LT.time_in_graph(attn_timed_call(problem, name), repeats, warmups)
            except RuntimeError as error:
                row['ok'] = False
                row['error'] = str(error).splitlines()[0]
        if row['max_diff'] == float('inf'):
            row['max_diff'] = None  # JSON has no infinity
        rows.append(row)

    # 3. Finalists and the decision.
    for row in finalist_rows(rows, finalists):
        row['final_us'] = LT.time_in_graph(attn_timed_call(problem, row['variant']), final_repeats, final_warmups)
    torch.cuda.empty_cache()  # the timing graphs' private memory pools
    best, chosen = choose(current_us, rows, min_gain)

    best_variant = None
    best_us = None
    speedup = None
    if best is not None:
        best_variant = best['variant']
        best_us = best['final_us']
        speedup = current_us / best_us
    ok_count = 0
    for row in rows:
        if row['ok']:
            ok_count += 1
    entry = dict(site._asdict(), label=attn_site_label(site), baseline=baseline, search=search,
                 current_label=current_label, current_us=current_us, attention_us=attention_us,
                 candidate_count=len(rows), ok_count=ok_count, best_variant=best_variant, best_us=best_us,
                 chosen=chosen, speedup=speedup, min_gain=min_gain, tolerance=tolerance, repeats=repeats,
                 final_repeats=final_repeats, finalists=finalists, candidates=rows)
    entry['seconds'] = time.perf_counter() - start
    _ATTN_CHOICES[attn_choice_key(device, site, baseline, search)] = dict(variant=best_variant, chosen=chosen,
                                                                          entry=entry)

    decision = 'FUSED' if chosen else 'keep'
    best_text = 'none'
    if best is not None:
        best_text = f'{best_us:.2f} us ({best_variant})'
    print(f'[narrow_gemm] attention + to_out {attn_site_label(site)} ({baseline}, {search}, '
          f'{entry["seconds"]:.1f} s): current {current_us:.2f} us [{current_label}; attention alone '
          f'{attention_us:.2f} us], best fused {best_text}, {ok_count}/{len(rows)} correct -> {decision}', flush=True)
    return entry


def attn_site_counts(sites):
    """Recorded AttnSites -> {AttnSite: calls} in first-seen order (only eligible sites)."""
    counts = {}
    for site in sites:
        site = AttnSite(*site)
        if not attn_eligible(site):
            continue
        counts[site] = counts.get(site, 0) + 1
    return counts


def tune_attn_out(sites, device=None, baseline='rows', report_path=None, **options):
    """attn_out_autotune for every recorded fused site (after tune_narrow); a site decided earlier in this process with
    the same key reuses its entry. Eager only. options go to attn_out_autotune. Writes a JSON report (default:
    $LEWM_LT_REPORT_DIR/attn_out_tune_<stamp>_<pid>.json) and returns it."""
    LT.check_strict_fp32()
    check_baseline(baseline)
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError('narrow_gemm.tune_attn_out must run outside CUDA graph capture')
    start = time.perf_counter()
    search = LT.active_search()
    index = LT.device_index(device)
    rows = []
    for site, calls in attn_site_counts(sites).items():
        known = _ATTN_CHOICES.get(attn_choice_key(device, site, baseline, search))
        if known is not None and known.get('entry') is not None:
            entry = known['entry']
        else:
            entry = attn_out_autotune(site, device=device, baseline=baseline, **options)
        row = dict(entry)
        row['calls'] = calls
        rows.append(row)
    report = dict(
        date_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        torch=torch.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(index),
        allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
        compute='FP32 FMA (CUDA cores); IEEE expf and division',
        cuda_flags=list(CUDA_FLAGS),
        baseline=baseline,
        search=search,
        tune_mode=LT.active_tune_mode(),
        gemm_backends=list(LT.active_gemm_backends()),
        tolerance=LT.TOLERANCE,
        min_gain=options.get('min_gain', LT.MIN_GAIN),
        graph_calls=LT.GRAPH_CALLS,
        tune_seconds=time.perf_counter() - start,
        sites=rows,
        weighted=narrow_weighted(rows),
    )
    if report_path is None:
        stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        report_path = os.path.join(LT.report_directory(), f'attn_out_tune_{stamp}_{os.getpid()}.json')
    report['path'] = str(report_path)
    directory = os.path.dirname(str(report_path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(report_path, 'w') as handle:
        json.dump(report, handle, indent=2)
        handle.write('\n')
    return report


def summarize_attn_out(report):
    """Small JSON-ready summary of a tune_attn_out report (for the runner's lt_report and the benchmark JSON)."""
    sites = {}
    for row in report['sites']:
        item = dict(calls=row['calls'], chosen=row['chosen'], variant=row.get('best_variant'),
                    current=row.get('current_label'), current_us=round(row['current_us'], 3))
        for name in ('attention_us', 'best_us'):
            value = row.get(name)
            if value is not None:
                value = round(value, 3)
            item[name] = value
        sites[row['label']] = item
    return dict(path=report.get('path'), baseline=report.get('baseline'), search=report.get('search'),
                min_gain=report.get('min_gain'), weighted=report['weighted'], tune_seconds=report.get('tune_seconds'),
                sites=sites)
