"""Benchmark LeWorldModel planning requests on one device.

A request encodes the current and goal images, runs the CEM search (30 rounds, 300 candidate plans, horizon 5)
and returns the plan. Each configuration's first (cold) request is timed separately. Warm requests are timed
in a new shuffled order every repeat, so clock and thermal drift affect all configurations alike. The script
also reports each plan's difference from its reference and can measure energy and batched throughput.

Example:
    python benchmark.py --device cuda --configs baseline_compiled fp32_best_latency --scenes 12 20 --repeats 10
"""
import os
for flag in ('PYTORCH_MPS_FAST_MATH', 'TORCHINDUCTOR_USE_FAST_MATH', 'PYTORCH_ENABLE_MPS_FALLBACK'):
    os.environ.setdefault(flag, '0')  # strict FP32: no fast-math, no silent CPU fallback

import argparse
import datetime
import json
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import time
import traceback

import torch
import l2_policy as L2P
import model as M
import optimized as O
import persistent_prefix as PP
import precision_track as PT
import stats as S
from cuda_planner import ConcurrentRunner, WholeSearchCUDAGraph, batch_seeds, check_image_batch
from inductor_knobs import compile_kwargs, triton_gemm_templates


class CompiledGraphBaseline:
    """Strict-FP32 compiled baseline on CUDA.

    The unmodified baseline_rollout and goal-distance cost, compiled with torch.compile(max-autotune-no-cudagraphs)
    and replayed as one CUDA graph per CEM round on static buffers. triton_templates=True also lets max-autotune
    try Inductor's Triton GEMM templates (I06, inductor_knobs.py).
    """

    def __init__(self, model, triton_templates=False):
        self.model = model
        self.triton_templates = triton_templates
        self._compiled = None
        self._graph = None
        self._z = None
        self._target = None
        self._actions = None
        self._out = None
        self.build_ms = None

    def _build(self, z, target, actions):
        device = z.device
        t0 = time.perf_counter()

        def cost_fn(z_in, target_in, acts_in):
            pred = M.baseline_rollout(self.model, z_in, acts_in)
            return (pred - target_in[:, None]).square().sum(-1)

        compile_args = compile_kwargs('max-autotune-no-cudagraphs', self.triton_templates)
        self._compiled = torch.compile(cost_fn, dynamic=False, **compile_args)
        self._z = z.clone()
        self._target = target.clone()
        self._actions = actions.clone()
        # torch.compile compiles at the first call, so the template context wraps the warm-up calls.
        # The templated runner compiles with its own options (compile_kwargs), so it never reuses a
        # compile made without templates.
        with triton_gemm_templates(self.triton_templates):
            for _ in range(3):
                self._compiled(self._z, self._target, self._actions)
        torch.cuda.synchronize(device)
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph):
            self._out = self._compiled(self._z, self._target, self._actions)
        torch.cuda.synchronize(device)
        self.build_ms = (time.perf_counter() - t0) * 1e3

    @torch.inference_mode()
    def request(self, pixels, goal, seed):
        device = next(self.model.parameters()).device
        z = self.model.encode({'pixels': pixels.to(device)})['emb']
        target = self.model.encode({'pixels': goal.to(device)})['emb'][:, -1]

        def cost(candidates):
            if self._graph is None:
                self._build(z, target, candidates)
            self._z.copy_(z)
            self._target.copy_(target)
            self._actions.copy_(candidates)
            self._graph.replay()
            return self._out

        return M.solve(cost, seed, device, plan=None)


def solve_batched(cost, seeds, device, plan=None):
    """M.solve for R = len(seeds) independent requests at once: one CEM state (mean, std) per root.

    Request i has its own generator seeded with seeds[i] and draws one [300, 5, 10] noise block per round:
    the same Philox numbers as M.solve's [1, 300, 5, 10] draw, so root i follows the single-request search
    of seed seeds[i] (as WholeSearchCUDAGraph does for R > 1). cost(candidates [R, 300, 5, 10]) -> [R, 300].
    plan (a TreePlan, like M.solve's): rewrite the sampled candidates of every root into the shared-prefix tree
    before the cost and the elites, as WholeSearchCUDAGraph's round does (CPU twins of tree configs; default None).
    """
    r = len(seeds)
    gens = []
    for seed in seeds:
        gens.append(torch.Generator(device=device).manual_seed(int(seed)))
    mean = torch.zeros(r, M.HORIZON, M.ACTION_DIM, device=device)
    std = torch.ones_like(mean)
    batch = torch.arange(r, device=device).unsqueeze(1).expand(-1, M.ELITES)
    noise = torch.empty(r, M.CANDIDATES, M.HORIZON, M.ACTION_DIM, device=device)
    vals = None
    for _ in range(M.ROUNDS):
        for i, gen in enumerate(gens):
            torch.randn(M.CANDIDATES, M.HORIZON, M.ACTION_DIM, generator=gen, device=device, out=noise[i])
        candidates = noise * std.unsqueeze(1) + mean.unsqueeze(1)
        candidates[:, 0] = mean
        if plan is not None:
            candidates = plan.materialize(candidates)
        vals, idx = torch.topk(cost(candidates), k=M.ELITES, dim=1, largest=False)
        elites = candidates[batch, idx]
        mean, std = elites.mean(dim=1), elites.std(dim=1)
    return {'actions': mean.cpu().clone(), 'std': std.cpu().clone(), 'cost': vals.mean(dim=1).cpu().clone()}


@torch.inference_mode()
def baseline_batched_request(model, pixels, goal, seeds):
    """Portable (eager, no compile / graphs) twin of BatchedCompiledGraphBaseline.request (CPU tests).

    pixels / goal: [R, 1, 3, 224, 224]; seeds: R ints.
    """
    device = next(model.parameters()).device
    z = model.encode({'pixels': pixels.to(device)})['emb']
    target = model.encode({'pixels': goal.to(device)})['emb'][:, -1]

    def cost(candidates):
        pred = M.baseline_rollout(model, z, candidates)
        return (pred - target[:, None]).square().sum(-1)

    return solve_batched(cost, seeds, device)


class BatchedCompiledGraphBaseline(CompiledGraphBaseline):
    """baseline_compiled for R requests served together (batch sweep only; config baseline_compiled_batched).

    The unmodified M.baseline_rollout over R roots x 300 candidates per round, compiled with
    torch.compile(max-autotune-no-cudagraphs) and replayed as one per-round CUDA graph on static buffers
    (CompiledGraphBaseline._build), with the R CEM searches vectorized over roots (solve_batched: request
    i uses seed + i, so root 0 follows the single-request search of `seed`).
    """

    def __init__(self, model, batch_size=1):
        super().__init__(model)
        self.batch_size = batch_size

    @torch.inference_mode()
    def request(self, pixels, goal, seed):
        device = next(self.model.parameters()).device
        z = self.model.encode({'pixels': pixels.to(device)})['emb']
        target = self.model.encode({'pixels': goal.to(device)})['emb'][:, -1]
        if z.shape[0] != self.batch_size:
            raise ValueError(f'expected {self.batch_size} requests, got {z.shape[0]}')
        seeds = batch_seeds(seed, self.batch_size)

        def cost(candidates):
            if self._graph is None:
                self._build(z, target, candidates)
            self._z.copy_(z)
            self._target.copy_(target)
            self._actions.copy_(candidates)
            self._graph.replay()
            return self._out

        return solve_batched(cost, seeds, device)


# Configuration names. Each name is its parent's name plus one suffix per change, so a name lists every change in it.
# The configurations used in the report:
#   baseline                   released rollout with the CEM search, eager PyTorch
#   baseline_compiled          baseline + torch.compile + one CUDA graph per CEM round
#   baseline_compiled_batched  baseline_compiled for R requests at once (throughput reference, batch sweep only)
#   optimized_cuda             same search as the baseline, whole request in one CUDA graph
#   optimized_tree_cuda        shared-prefix tree + shared sliding window, whole request in one CUDA graph (I00)
#   fp32_best_latency          final single-request configuration (I45), see CONFIG_ALIASES
#   fp32_best_throughput       final batched configuration (T29), see CONFIG_ALIASES
# Main suffixes: cond = conditioning once per action block (I01), enc = graphed image encoder (I02), merge = parent
# and child GEMMs merged (I04), lt = tuned cuBLASLt GEMMs (I08), tattn2 = split-K/V Triton attention (I16), nocopy = no
# input copies (I17), p27 = 27 MiB of depth-0 weights pinned in L2 (I45), cd4g2 = last depth in groups of 2 (T29).
# docs/optimization-history.md lists every step. Steps' extra options are registered in RUNNER_OPTIONS below.
CONFIGS = {
    'baseline': ('portable', M.baseline_rollout, None, True),
    'baseline_compiled': ('cuda_compiled_baseline', None, None, True),
    'baseline_compiled_tt': ('cuda_compiled_baseline', None, None, True),
    'optimized': ('portable', O.rollout, None, True),
    'optimized_tree': ('portable', lambda m, z, a: O.rollout(m, z, a, 'late'), 'late', True),
    'optimized_cuda': ('cuda_whole_graph', 'independent', False, True),
    'optimized_cuda_triton': ('cuda_whole_graph', 'independent', True, True),
    'optimized_tree_noshared_cuda': ('cuda_whole_graph', 'late', False, False),
    'optimized_tree_cuda': ('cuda_whole_graph', 'late', False, True),
    'optimized_tree_cuda_triton': ('cuda_whole_graph', 'late', True, True),
    'optimized_tree_cuda_condhoist': ('cuda_whole_graph', 'late', False, True),
    'optimized_tree_cuda_encgraph': ('cuda_whole_graph', 'late', False, True),
    'optimized_tree_cuda_fusedmlp': ('cuda_whole_graph', 'late', False, True),
    'optimized_tree_cuda_cond_mlp': ('cuda_whole_graph', 'late', False, True),
    'optimized_tree_cuda_all3': ('cuda_whole_graph', 'late', False, True),
    'optimized_tree_cuda_cond_enc': ('cuda_whole_graph', 'late', False, True),
    'optimized_tree_cuda_cond_merge': ('cuda_whole_graph', 'late', False, True),
    'optimized_tree_cuda_cond_enc_merge': ('cuda_whole_graph', 'late', False, True),
    'optimized_tree_cuda_cond_mlpnarrow': ('cuda_whole_graph', 'late', False, True),
    'optimized_tree_cuda_cond_tt': ('cuda_whole_graph', 'late', False, True),
    'optimized_tree_cuda_cond_persist': ('cuda_whole_graph', 'late', False, True),
    'optimized_tree_cuda_cond_enc_merge_persist': ('cuda_whole_graph', 'late', False, True),
    'optimized_tree_cuda_cond_enc_merge_persist_best': ('cuda_whole_graph', 'late', False, True),
    'optimized_tree_cuda_cond_enc_merge_lt': ('cuda_whole_graph', 'late', False, True),
    'optimized_tree_cuda_cond_enc_merge_tattn': ('cuda_whole_graph', 'late', True, True),
    'optimized_tree_cuda_cond_enc_merge_slot': ('cuda_whole_graph', 'late', False, True),
    'optimized_tree3_cuda_cond_enc_merge': ('cuda_whole_graph', 'late3', False, True),
    'optimized_tree_cuda_cond_enc_merge_lt_tattn': ('cuda_whole_graph', 'late', True, True),
    'optimized_tree_cuda_cond_enc_merge_lt_slot': ('cuda_whole_graph', 'late', False, True),
    'optimized_tree3_cuda_cond_enc_merge_lt': ('cuda_whole_graph', 'late3', False, True),
    'optimized_tree_cuda_cond_enc_merge_lt_l2': ('cuda_whole_graph', 'late', False, True),
    'optimized_tree_cuda_cond_enc_merge_l2': ('cuda_whole_graph', 'late', False, True),
    'optimized_tree3_cuda_cond_enc_merge_lt_l2': ('cuda_whole_graph', 'late3', False, True),
    'optimized_tree_cuda_cond_enc_merge_lt_ovl': ('cuda_whole_graph', 'late', False, True),
    'optimized_tree_cuda_cond_merge_lt': ('cuda_whole_graph', 'late', False, True),
    'optimized_tree_cuda_cond_enc_merge_lt_gelu': ('cuda_whole_graph', 'late', False, True),
    'optimized_tree_cuda_cond_enc_merge_lt_tattn2': ('cuda_whole_graph', 'late', False, True),
    'optimized_tree_cuda_cond_enc_merge_lt_nocopy': ('cuda_whole_graph', 'late', False, True),
    'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy': ('cuda_whole_graph', 'late', False, True),
    'optimized_tree_cuda_cond_enc_merge_lt_x': ('cuda_whole_graph', 'late', False, True),
    'optimized_tree_cuda_cond_enc_merge_lt_tattn2_x': ('cuda_whole_graph', 'late', False, True),
    'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_x': ('cuda_whole_graph', 'late', False, True),
    'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_x2': ('cuda_whole_graph', 'late', False, True),
}

# T02: run the wide tree depths in groups of root requests (batched serving).
# name -> (wide_chunk_roots, wide_chunk_min_depth). The options are added to RUNNER_OPTIONS below.
T02_CHUNK_CONFIGS = {
    'optimized_tree_cuda_cond_merge_lt_wc1': (1, 3),
    'optimized_tree_cuda_cond_merge_lt_wc2': (2, 3),
    'optimized_tree_cuda_cond_merge_lt_wc4': (4, 3),
    'optimized_tree_cuda_cond_merge_lt_wc2d4': (2, 4),
}
for _name in T02_CHUNK_CONFIGS:
    CONFIGS[_name] = ('cuda_whole_graph', 'late', False, True)

# T04: other T02 group sizes, optionally with the graphed encoder or the CUDA attention kernel.
# name -> (graph_encoder, use_cuda_attn, wide_chunk_roots, wide_chunk_min_depth).
T04_CONFIGS = {
    'optimized_tree_cuda_cond_merge_lt_wc8': (False, False, 8, 3),
    'optimized_tree_cuda_cond_merge_lt_wc4d4': (False, False, 4, 4),
    'optimized_tree_cuda_cond_merge_lt_wc8d4': (False, False, 8, 4),
    'optimized_tree_cuda_cond_enc_merge_lt_wc2': (True, False, 2, 3),
    'optimized_tree_cuda_cond_enc_merge_lt_wc4': (True, False, 4, 3),
    'optimized_tree_cuda_cond_enc_merge_lt_wc8': (True, False, 8, 3),
    'optimized_tree_cuda_cond_enc_merge_lt_wc4d4': (True, False, 4, 4),
    'optimized_tree_cuda_cond_enc_merge_lt_wc4_tattn': (True, True, 4, 3),
    'optimized_tree_cuda_cond_enc_merge_lt_wc8_tattn': (True, True, 8, 3),
}
for _name, (_encoder, _cuda_attn, _roots, _min_depth) in T04_CONFIGS.items():
    CONFIGS[_name] = ('cuda_whole_graph', 'late', _cuda_attn, True)

# T05: the I16 + I17 config in the batched setting, with or without the graphed encoder and T02 groups.
# name -> (graph_encoder, wide_chunk_roots, wide_chunk_min_depth); wide_chunk_roots=0 means no groups.
L11_BEST_CONFIG = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy'
T05_CONFIGS = {
    'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy': (False, 0, 3),
    'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4': (False, 4, 3),
    'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_wc4': (True, 4, 3),
    'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_wc8': (True, 8, 3),
}
for _name in T05_CONFIGS:
    CONFIGS[_name] = ('cuda_whole_graph', 'late', False, True)

# T06: serve R requests as `parts` CUDA graphs on separate streams (cuda_planner.ConcurrentRunner).
# name -> (base config, parts). R must be a multiple of parts.
T06_CONFIGS = {
    'optimized_tree_cuda_cond_merge_lt_dual': ('optimized_tree_cuda_cond_merge_lt', 2),
    'optimized_tree_cuda_cond_merge_lt_wc4_dual': ('optimized_tree_cuda_cond_merge_lt_wc4', 2),
    'optimized_tree_cuda_cond_merge_lt_wc2_dual': ('optimized_tree_cuda_cond_merge_lt_wc2', 2),
    'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_wc4_dual': (
        'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_wc4', 2),
}
for _name, (_base, _parts) in T06_CONFIGS.items():
    CONFIGS[_name] = CONFIGS[_base]

# T07: choose cuBLASLt algorithms timed under sustained load (lt_tune_mode='sustained'). name -> base config.
T07_CONFIGS = {
    'optimized_tree_cuda_cond_merge_lt_pw': 'optimized_tree_cuda_cond_merge_lt',
    'optimized_tree_cuda_cond_merge_lt_wc4_pw': 'optimized_tree_cuda_cond_merge_lt_wc4',
    'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_wc4_pw': (
        'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_wc4'),
}
for _name, _base in T07_CONFIGS.items():
    CONFIGS[_name] = CONFIGS[_base]

# T09: tune CUTLASS FP32 SIMT GEMMs next to cuBLASLt (gemm_backends). name -> base config.
CUTLASS_BACKENDS = ('cublaslt', 'cutlass')
T09_CONFIGS = {
    'optimized_tree_cuda_cond_merge_lt_cut': 'optimized_tree_cuda_cond_merge_lt',
    'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_cut': 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy',
    'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4_cut': 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4',
    'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_cut': 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy',
}
for _name, _base in T09_CONFIGS.items():
    CONFIGS[_name] = CONFIGS[_base]

# T10: T09 plus the CUTLASS exact-GELU epilogue (lt_gelu_epilogue). name -> base config.
T10_CONFIGS = {
    'optimized_tree_cuda_cond_merge_lt_cutgelu': 'optimized_tree_cuda_cond_merge_lt',
    'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4_cutgelu': (
        'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4'),
    'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_cutgelu': (
        'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy'),
}
for _name, _base in T10_CONFIGS.items():
    CONFIGS[_name] = CONFIGS[_base]

# T11: compute the shared depth-3 window slot once (I10, slot_share_window). name -> base config.
T11_CONFIGS = {
    'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4_slot': 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4',
    'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_slot': 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy',
}
for _name, _base in T11_CONFIGS.items():
    CONFIGS[_name] = CONFIGS[_base]

# I20-I22: depth-0 shortcut (_d0), flat modulation gather (_gath), K/V slots (_kv), or all three (_all3).
L14_BEST = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_x'
L14_SUFFIX_OPTIONS = {
    '_d0': dict(d0_shortcut=True),
    '_gath': dict(flat_mod_gather=True),
    '_kv': dict(kv_slots=True),
    '_all3': dict(d0_shortcut=True, flat_mod_gather=True, kv_slots=True),
}
L14_CONFIGS = []
for _suffix in L14_SUFFIX_OPTIONS:
    L14_CONFIGS.append(L14_BEST + _suffix)
    CONFIGS[L14_BEST + _suffix] = CONFIGS[L14_BEST]

# T12: the I18 exhaustive cuBLASLt search (and I20-I22) in the batched setting, with T02 groups of 4 from depth 3.
# name -> (base config, keep graph_encoder).
T12_CHUNK_ROOTS = 4
T12_CHUNK_MIN_DEPTH = 3
T12_CONFIGS = {
    'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_x_wc4': (L14_BEST, False),
    'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_x_wc4': (L14_BEST, True),
    'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_x_all3_wc4': (L14_BEST + '_all3', False),
    'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_x_all3_wc4': (L14_BEST + '_all3', True),
}
for _name, (_base, _encoder) in T12_CONFIGS.items():
    CONFIGS[_name] = CONFIGS[_base]

# T13: stack slot sharing (T11), CUTLASS (T09) and I20-I22 on the batched best.
# name -> (base config, extra options).
T13_CONFIGS = {
    'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4_cut_slot': (
        'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4_cut', dict(slot_share_window=True)),
    'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4_cutgelu_slot': (
        'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4_cutgelu', dict(slot_share_window=True)),
    'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_x_wc4_slot': (
        'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_x_wc4', dict(slot_share_window=True)),
    'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_all3_wc4_cut_slot': (
        'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_wc4_cut',
        dict(L14_SUFFIX_OPTIONS['_all3'], slot_share_window=True)),
    'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_wc4_cut_slot': (
        'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_wc4',
        dict(gemm_backends=CUTLASS_BACKENDS, slot_share_window=True)),
}
for _name, (_base, _extra) in T13_CONFIGS.items():
    CONFIGS[_name] = CONFIGS[_base]

# T14: one config for latency and throughput: T13's best plus the graphed encoder.
# name -> (base config, extra options).
T14_CONFIGS = {
    'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot': (
        'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_all3_wc4_cut_slot', dict(graph_encoder=True)),
}
for _name, (_base, _extra) in T14_CONFIGS.items():
    CONFIGS[_name] = CONFIGS[_base]

# T15: other T02 group sizes for T13's best (wide_chunk_roots=0 turns groups off).
T15_BASE = 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_all3_wc4_cut_slot'
T15_CONFIGS = {
    'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_all3_wc2_cut_slot': (
        T15_BASE, dict(wide_chunk_roots=2, wide_chunk_min_depth=3)),
    'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_all3_wc8_cut_slot': (
        T15_BASE, dict(wide_chunk_roots=8, wide_chunk_min_depth=3)),
    'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_all3_wc4d4_cut_slot': (
        T15_BASE, dict(wide_chunk_roots=4, wide_chunk_min_depth=4)),
    'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_all3_cut_slot': (
        T15_BASE, dict(wide_chunk_roots=0, wide_chunk_min_depth=3)),
}
for _name, (_base, _extra) in T15_CONFIGS.items():
    CONFIGS[_name] = CONFIGS[_base]
# I23: split-K partials as batched GEMMs with a fused sum (_skf; _skfn: narrow GEMMs only).
# I24: per-side LayerNorm (_ln2).
L15_BEST = L14_BEST + '_all3'
L15_SUFFIX_OPTIONS = {
    '_skf': dict(splitk_fuse='all'),
    '_skfn': dict(splitk_fuse='narrow'),
    '_ln2': dict(side_norm=True),
    '_skf_ln2': dict(splitk_fuse='all', side_norm=True),
}
L15_CONFIGS = []
for _suffix in L15_SUFFIX_OPTIONS:
    L15_CONFIGS.append(L15_BEST + _suffix)
    CONFIGS[L15_BEST + _suffix] = CONFIGS[L15_BEST]

# I25: three-part depth-2 attention that reads K/V in place (_d2a), alone and with I24.
L16_BEST = L15_BEST
L16_SUFFIX_OPTIONS = {
    '_d2a': dict(d2_three_part=True),
    '_ln2_d2a': dict(side_norm=True, d2_three_part=True),
}
L16_CONFIGS = []
for _suffix in L16_SUFFIX_OPTIONS:
    L16_CONFIGS.append(L16_BEST + _suffix)
    CONFIGS[L16_BEST + _suffix] = CONFIGS[L16_BEST]

# I26: tuned cuBLASLt strided-batched split-K partials (_skl).
L18_BEST = L16_BEST
L18_SUFFIX_OPTIONS = {
    '_skl': dict(splitk_fuse='lt'),
}
L18_CONFIGS = []
for _suffix in L18_SUFFIX_OPTIONS:
    L18_CONFIGS.append(L18_BEST + _suffix)
    CONFIGS[L18_BEST + _suffix] = CONFIGS[L18_BEST]

# I27: narrow strict-FP32 SIMT GEMM kernels (_sn), alone and with I26.
L19_BEST = L18_BEST
L19_SUFFIX_OPTIONS = {
    '_sn': dict(narrow_gemm='simt'),
    '_skl_sn': dict(splitk_fuse='lt', narrow_gemm='simt'),
}
L19_CONFIGS = []
for _suffix in L19_SUFFIX_OPTIONS:
    L19_CONFIGS.append(L19_BEST + _suffix)
    CONFIGS[L19_BEST + _suffix] = CONFIGS[L19_BEST]

# I28: fused partial sums (_fp), alone and with I24 + I25, on the I26 + I27 config.
L20_BEST = L19_BEST + '_skl_sn'
L20_SUFFIX_OPTIONS = {
    '_fp': dict(fuse_partials=True),
    '_fp_ln2_d2a': dict(fuse_partials=True, side_norm=True, d2_three_part=True),
    '_ln2_d2a': dict(side_norm=True, d2_three_part=True),
}
L20_CONFIGS = []
for _suffix in L20_SUFFIX_OPTIONS:
    L20_CONFIGS.append(L20_BEST + _suffix)
    CONFIGS[L20_BEST + _suffix] = CONFIGS[L20_BEST]

# I29: attention fused into the narrow to_out partials (_ao), alone and with I28.
L21_BEST = L20_BEST
L21_SUFFIX_OPTIONS = {
    '_ao': dict(fuse_attn_out=True),
    '_fp_ao': dict(fuse_partials=True, fuse_attn_out=True),
}
L21_CONFIGS = []
for _suffix in L21_SUFFIX_OPTIONS:
    L21_CONFIGS.append(L21_BEST + _suffix)
    CONFIGS[L21_BEST + _suffix] = CONFIGS[L21_BEST]

# I29 again, on the I28 config (_fp_ln2_d2a).
L21_NEW_BEST = L20_BEST + '_fp_ln2_d2a'
L21_NEW_SUFFIX_OPTIONS = {
    '_ao': dict(fuse_attn_out=True),
}
L21_NEW_CONFIGS = []
for _suffix in L21_NEW_SUFFIX_OPTIONS:
    L21_NEW_CONFIGS.append(L21_NEW_BEST + _suffix)
    CONFIGS[L21_NEW_BEST + _suffix] = CONFIGS[L21_NEW_BEST]

# I30: row-blocked narrow kernels for the M = 180 GEMMs (_nr) and a tuned encoder Linear (_ef).
L22_BEST = L21_NEW_BEST
L22_SUFFIX_OPTIONS = {
    '_nr': dict(narrow_rows=192),
    '_ef': dict(encoder_fast=True),
    '_nr_ef': dict(narrow_rows=192, encoder_fast=True),
}
L22_CONFIGS = []
for _suffix in L22_SUFFIX_OPTIONS:
    L22_CONFIGS.append(L22_BEST + _suffix)
    CONFIGS[L22_BEST + _suffix] = CONFIGS[L22_BEST]

# I31: narrow SIMT kernels for every GEMM with M <= 480 (_nr4). L23_NEW_BEST is the I30 config.
L23_BEST = L22_BEST
L23_NEW_BEST = L22_BEST + '_nr_ef'
L23_SUFFIX_OPTIONS = {
    '_nr4': dict(narrow_rows=480),
    '_nr4_ef': dict(narrow_rows=480, encoder_fast=True),
}
L23_CONFIGS = []
for _suffix in L23_SUFFIX_OPTIONS:
    L23_CONFIGS.append(L23_BEST + _suffix)
    CONFIGS[L23_BEST + _suffix] = CONFIGS[L23_BEST]

# I32: one merged residual stream through the depth-4 step (_ms), on the I30 config.
L24_BEST = L23_NEW_BEST
L24_SUFFIX_OPTIONS = {
    '_ms': dict(merged_stream=True),
}
L24_CONFIGS = []
for _suffix in L24_SUFFIX_OPTIONS:
    L24_CONFIGS.append(L24_BEST + _suffix)
    CONFIGS[L24_BEST + _suffix] = CONFIGS[L24_BEST]

# I33: narrower M = 420 SIMT partials (_p4) and tuned conditioning GEMMs (_cg), on the I32 config.
L25_BEST = L24_BEST + '_ms'
L25_SUFFIX_OPTIONS = {
    '_p4': dict(narrow_rows=420),
    '_cg': dict(cond_lt=True),
    '_p4_cg': dict(narrow_rows=420, cond_lt=True),
}
L25_CONFIGS = []
for _suffix in L25_SUFFIX_OPTIONS:
    L25_CONFIGS.append(L25_BEST + _suffix)
    CONFIGS[L25_BEST + _suffix] = CONFIGS[L25_BEST]

# T16: the latency steps I26, I27 and I28 on the T14 config.
# name -> (base config, extra options, dropped options). Dropped options go back to their defaults.
T16_BASE = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot'
T16_CONFIGS = {
    T16_BASE + '_skl': (T16_BASE, dict(L18_SUFFIX_OPTIONS['_skl']), ()),
    T16_BASE + '_skl_sn': (T16_BASE, dict(L19_SUFFIX_OPTIONS['_skl_sn']), ()),
    'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_slot_skl_sn': (
        T16_BASE, dict(L19_SUFFIX_OPTIONS['_skl_sn']), ('gemm_backends',)),
    T16_BASE + '_skl_sn_fp': (T16_BASE, dict(L19_SUFFIX_OPTIONS['_skl_sn'], **L20_SUFFIX_OPTIONS['_fp']), ()),
}
for _name, (_base, _extra, _dropped) in T16_CONFIGS.items():
    CONFIGS[_name] = CONFIGS[_base]

# T17: the accepted latency steps I24, I25, I28, I30 and I32 on the T16 config.
# The _nocut and _nowc variants also drop CUTLASS or the T02 groups.
T17_LATENCY_BEST = L25_BEST
T17_EXTRA_OPTIONS = dict(L20_SUFFIX_OPTIONS['_fp_ln2_d2a'])
T17_EXTRA_OPTIONS.update(L22_SUFFIX_OPTIONS['_nr_ef'])
T17_EXTRA_OPTIONS.update(L24_SUFFIX_OPTIONS['_ms'])
T17_BASE = T16_BASE + '_skl_sn'
T17_BEST = T17_BASE + '_t17'
T17_CONFIGS = {
    T17_BEST: (T17_BASE, dict(T17_EXTRA_OPTIONS), ()),
    T17_BEST + '_nocut': (T17_BASE, dict(T17_EXTRA_OPTIONS), ('gemm_backends',)),
    T17_BEST + '_nowc': (T17_BASE, dict(T17_EXTRA_OPTIONS), ('wide_chunk_roots', 'wide_chunk_min_depth')),
}
for _name, (_base, _extra, _dropped) in T17_CONFIGS.items():
    CONFIGS[_name] = CONFIGS[_base]
# I34: prefetch the depth-0 weights into L2 on a side stream (_pf).
L26_BEST = L25_BEST
L26_SUFFIX_OPTIONS = {
    '_pf': dict(l2_prefetch='cond'),
}
L26_CONFIGS = []
for _suffix in L26_SUFFIX_OPTIONS:
    L26_CONFIGS.append(L26_BEST + _suffix)
    CONFIGS[L26_BEST + _suffix] = CONFIGS[L26_BEST]

# I35: cp.async pipelined variants of the SIMT kernels (_as).
L27_BEST = L26_BEST
L27_SUFFIX_OPTIONS = {
    '_as': dict(narrow_async=True),
}
L27_CONFIGS = []
for _suffix in L27_SUFFIX_OPTIONS:
    L27_CONFIGS.append(L27_BEST + _suffix)
    CONFIGS[L27_BEST + _suffix] = CONFIGS[L27_BEST]

# I36: cold-L2 tuning of the depth-0 sites (_c0) and deeper cp.async pipelines (_s6), on the I35 config.
L28_BEST = L27_BEST + '_as'
L28_SUFFIX_OPTIONS = {
    '_c0': dict(narrow_cold0=True),
    '_s6': dict(narrow_stages6=True),
    '_c0_s6': dict(narrow_cold0=True, narrow_stages6=True),
}
L28_CONFIGS = []
for _suffix in L28_SUFFIX_OPTIONS:
    L28_CONFIGS.append(L28_BEST + _suffix)
    CONFIGS[L28_BEST + _suffix] = CONFIGS[L28_BEST]

# I37: prefer the cp.async variant when it is within a tolerance of the fastest (_asf: 10%, _asf0: 0%).
L29_BEST = L28_BEST
L29_SUFFIX_OPTIONS = {
    '_asf': dict(narrow_async_prefer=0.10),
    '_asf0': dict(narrow_async_prefer=0.0),
}
L29_CONFIGS = []
for _suffix in L29_SUFFIX_OPTIONS:
    L29_CONFIGS.append(L29_BEST + _suffix)
    CONFIGS[L29_BEST + _suffix] = CONFIGS[L29_BEST]

# I38: compute depth-3 window slots early, inside depths 1 and 2 (_wa).
L30_BEST = L29_BEST
L30_SUFFIX_OPTIONS = {
    '_wa': dict(window_ahead=True),
}
L30_CONFIGS = []
for _suffix in L30_SUFFIX_OPTIONS:
    L30_CONFIGS.append(L30_BEST + _suffix)
    CONFIGS[L30_BEST + _suffix] = CONFIGS[L30_BEST]

# I40: fused Linear + BatchNorm + GELU in pred_proj (_bg) and a fused action encoder (_ae).
L32_BEST = L30_BEST
L32_SUFFIX_OPTIONS = {
    '_bg': dict(narrow_bn_gelu=True),
    '_ae': dict(action_fuse=True),
    '_bg_ae': dict(narrow_bn_gelu=True, action_fuse=True),
}
L32_CONFIGS = []
for _suffix in L32_SUFFIX_OPTIONS:
    L32_CONFIGS.append(L32_BEST + _suffix)
    CONFIGS[L32_BEST + _suffix] = CONFIGS[L32_BEST]

# I41: T09's CUTLASS SIMT candidates together with the exhaustive cuBLASLt search (_cut).
L34_BEST = L32_BEST
L34_SUFFIX_OPTIONS = {
    '_cut': dict(gemm_backends=CUTLASS_BACKENDS),
}
L34_CONFIGS = []
for _suffix in L34_SUFFIX_OPTIONS:
    L34_CONFIGS.append(L34_BEST + _suffix)
    CONFIGS[L34_BEST + _suffix] = CONFIGS[L34_BEST]

# I42: kernel-choice overrides written by the in-context round tuner (round_tuner.py).
# '_rt' reads the override file path from $LEWM_CHOICE_OVERRIDES.
L35_BEST = L34_BEST
L35_SUFFIX_OPTIONS = {
    '_rt': dict(choice_overrides='env'),
}
L35_CONFIGS = []
for _suffix in L35_SUFFIX_OPTIONS:
    L35_CONFIGS.append(L35_BEST + _suffix)
    CONFIGS[L35_BEST + _suffix] = CONFIGS[L35_BEST]

# I42: the same overrides from the copy in lewm/assets (_rt1), so no environment variable is needed.
RT1_BEST = L35_BEST
RT1_OVERRIDES_PATH = str(Path(__file__).resolve().parent / 'assets' / 'choice_overrides_rt1.json')
RT1_SUFFIX_OPTIONS = {
    '_rt1': dict(choice_overrides=RT1_OVERRIDES_PATH),
}
RT1_CONFIGS = []
for _suffix in RT1_SUFFIX_OPTIONS:
    RT1_CONFIGS.append(RT1_BEST + _suffix)
    CONFIGS[RT1_BEST + _suffix] = CONFIGS[RT1_BEST]

# I43: a second round-tuner pass on the _rt1 config (_rt2, file from $LEWM_CHOICE_OVERRIDES).
I43_BEST = RT1_BEST + '_rt1'
I43_SUFFIX_OPTIONS = {
    '_rt2': dict(choice_overrides='env'),
}
I43_CONFIGS = []
for _suffix in I43_SUFFIX_OPTIONS:
    I43_CONFIGS.append(I43_BEST + _suffix)
    CONFIGS[I43_BEST + _suffix] = CONFIGS[I43_BEST]

# I45: pin 9, 18 or 27 MiB of depth-0 weights in L2 (l2_persist0). '_p27' is fp32_best_latency.
L39_BEST = I43_BEST
L39_SUFFIX_OPTIONS = {
    '_p9': dict(l2_persist0=9),
    '_p18': dict(l2_persist0=18),
    '_p27': dict(l2_persist0=27),
}
L39_CONFIGS = []
for _suffix in L39_SUFFIX_OPTIONS:
    L39_CONFIGS.append(L39_BEST + _suffix)
    CONFIGS[L39_BEST + _suffix] = CONFIGS[L39_BEST]

# I46: larger L2 budgets (30 MiB, and 33 MiB = the L4 maximum) and a 27 MiB budget with a 33 MiB window.
L40_BEST = L39_BEST
L40_SUFFIX_OPTIONS = {
    '_p30': dict(l2_persist0=30),
    '_p33': dict(l2_persist0=33),
    '_p27h': dict(l2_persist0=27, l2_persist0_window=33),
}
L40_CONFIGS = []
for _suffix in L40_SUFFIX_OPTIONS:
    L40_CONFIGS.append(L40_BEST + _suffix)
    CONFIGS[L40_BEST + _suffix] = CONFIGS[L40_BEST]

# I47: run the round tuner again on the _p27 config (_rt3, file from $LEWM_CHOICE_OVERRIDES).
I47_BEST = L39_BEST + '_p27'
I47_SUFFIX_OPTIONS = {
    '_rt3': dict(choice_overrides='env'),
}
I47_CONFIGS = []
for _suffix in I47_SUFFIX_OPTIONS:
    I47_CONFIGS.append(I47_BEST + _suffix)
    CONFIGS[I47_BEST + _suffix] = CONFIGS[I47_BEST]

# I48: fill the 27 MiB L2 window by measured value per MiB instead of program order (_pv).
I48_BEST = I47_BEST
I48_SUFFIX_OPTIONS = {
    '_pv': dict(l2_persist0_order='value'),
}
I48_CONFIGS = []
for _suffix in I48_SUFFIX_OPTIONS:
    I48_CONFIGS.append(I48_BEST + _suffix)
    CONFIGS[I48_BEST + _suffix] = CONFIGS[I48_BEST]

# I49: 21 and 24 MiB budgets (on _rt1), and _p27 with the I40 fused action encoder (_ae).
I49_BUDGET_BEST = L39_BEST   # ..._rt1 (base of the _pNN configs)
I49_BUDGET_SUFFIX_OPTIONS = {
    '_p21': dict(l2_persist0=21),
    '_p24': dict(l2_persist0=24),
}
I49_BEST = I48_BEST          # ..._rt1_p27 (the best)
I49_SUFFIX_OPTIONS = {
    '_ae': dict(L32_SUFFIX_OPTIONS['_ae']),
}
I49_CONFIGS = []
for _suffix in I49_BUDGET_SUFFIX_OPTIONS:
    I49_CONFIGS.append(I49_BUDGET_BEST + _suffix)
    CONFIGS[I49_BUDGET_BEST + _suffix] = CONFIGS[I49_BUDGET_BEST]
for _suffix in I49_SUFFIX_OPTIONS:
    I49_CONFIGS.append(I49_BEST + _suffix)
    CONFIGS[I49_BEST + _suffix] = CONFIGS[I49_BEST]

# I50: build the adaLN conditioning table per group of depths (_cd), also with 30 and 33 MiB budgets.
I50_BEST = I49_BEST            # ..._rt1_p27 (the best)
I50_SUFFIX_OPTIONS = {
    '_cd': dict(cond_per_depth=True),
}
I50_BUDGET_BEST = L39_BEST     # ..._rt1 (base of the _pNN configs)
I50_BUDGET_SUFFIX_OPTIONS = {
    '_p30_cd': dict(l2_persist0=30, cond_per_depth=True),
    '_p33_cd': dict(l2_persist0=33, cond_per_depth=True),
}
I50_CONFIGS = []
for _suffix in I50_SUFFIX_OPTIONS:
    I50_CONFIGS.append(I50_BEST + _suffix)
    CONFIGS[I50_BEST + _suffix] = CONFIGS[I50_BEST]
for _suffix in I50_BUDGET_SUFFIX_OPTIONS:
    I50_CONFIGS.append(I50_BUDGET_BEST + _suffix)
    CONFIGS[I50_BUDGET_BEST + _suffix] = CONFIGS[I50_BUDGET_BEST]

# I53: build the conditioning rows of timesteps 1-4 on a side stream while depth 0 runs
# (_cs: one GEMM, _cs6: one GEMM per layer).
I53_BEST = I50_BEST            # ..._rt1_p27 (the best)
I53_SUFFIX_OPTIONS = {
    '_cs': dict(cond_side='one'),
    '_cs6': dict(cond_side='layers'),
}
I53_CONFIGS = []
for _suffix in I53_SUFFIX_OPTIONS:
    I53_CONFIGS.append(I53_BEST + _suffix)
    CONFIGS[I53_BEST + _suffix] = CONFIGS[I53_BEST]

# I55: I10 slot sharing again, on the _p27 config (_slot). On CPU the plan matches within rounding, not bitwise.
I55_BEST = I53_BEST            # ..._rt1_p27 (the best)
I55_SUFFIX_OPTIONS = {
    '_slot': dict(slot_share_window=True),
}
I55_CONFIGS = []
for _suffix in I55_SUFFIX_OPTIONS:
    I55_CONFIGS.append(I55_BEST + _suffix)
    CONFIGS[I55_BEST + _suffix] = CONFIGS[I55_BEST]

# I59: a 192 x 64 SIMT tile for GEMMs with 128 < M <= 192, one thread block per SM (_w192).
I59_BEST = I55_BEST            # ..._rt1_p27 (the best)
I59_SUFFIX_OPTIONS = {
    '_w192': dict(narrow_wide192=True),
}
I59_CONFIGS = []
for _suffix in I59_SUFFIX_OPTIONS:
    I59_CONFIGS.append(I59_BEST + _suffix)
    CONFIGS[I59_BEST + _suffix] = CONFIGS[I59_BEST]

# I60: a new override file (_rt4), alone and with the I48 value-ordered window (_rt4_pv).
I60_BEST = I59_BEST            # ..._rt1_p27 (the best)
RT4_OVERRIDES_PATH = str(Path(__file__).resolve().parent / 'assets' / 'choice_overrides_rt4.json')
I60_SUFFIX_OPTIONS = {
    '_rt4': dict(choice_overrides=RT4_OVERRIDES_PATH),
    '_rt4_pv': dict(choice_overrides=RT4_OVERRIDES_PATH, l2_persist0_order='value'),
}
I60_CONFIGS = []
for _suffix in I60_SUFFIX_OPTIONS:
    I60_CONFIGS.append(I60_BEST + _suffix)
    CONFIGS[I60_BEST + _suffix] = CONFIGS[I60_BEST]

# T19: the latency steps I35 (_as) and I38 (_wa) on the T17 and T16 configs.
# I38 replaces the depth-3 window step, so '_as_wa' drops slot sharing (fast_rollout.check_window_ahead_options).
T19_LATENCY_BEST = T17_BEST
T19_THROUGHPUT_BEST = T17_BASE
T19_AS_OPTIONS = dict(L27_SUFFIX_OPTIONS['_as'])
T19_WA_OPTIONS = dict(L30_SUFFIX_OPTIONS['_wa'])
T19_CONFIGS = {
    T19_LATENCY_BEST + '_as': (T19_LATENCY_BEST, dict(T19_AS_OPTIONS), ()),
    T19_THROUGHPUT_BEST + '_as': (T19_THROUGHPUT_BEST, dict(T19_AS_OPTIONS), ()),
    T19_LATENCY_BEST + '_as_wa': (T19_LATENCY_BEST, dict(T19_AS_OPTIONS, **T19_WA_OPTIONS), ('slot_share_window',)),
}
for _name, (_base, _extra, _dropped) in T19_CONFIGS.items():
    CONFIGS[_name] = CONFIGS[_base]

# T20: other T02 group sizes for T19 at large R: groups of 2 or 8 from depth 3, or 4 or 8 from depth 2.
T20_BASE = T19_LATENCY_BEST + '_as_wa'
T20_CONFIGS = {
    T20_BASE + '_wc2': (T20_BASE, dict(wide_chunk_roots=2, wide_chunk_min_depth=3), ()),
    T20_BASE + '_wc8': (T20_BASE, dict(wide_chunk_roots=8, wide_chunk_min_depth=3), ()),
    T20_BASE + '_wc4d2': (T20_BASE, dict(wide_chunk_roots=4, wide_chunk_min_depth=2), ()),
    T20_BASE + '_wc8d2': (T20_BASE, dict(wide_chunk_roots=8, wide_chunk_min_depth=2), ()),
}
for _name, (_base, _extra, _dropped) in T20_CONFIGS.items():
    CONFIGS[_name] = CONFIGS[_base]

# T21: make each root group's conditioning rows right before it needs them (chunk_conditioning).
# Some bases are T20 configs, so T20_CONFIGS is registered first.
T21_CONFIGS = {
    T20_BASE + '_cc': (T20_BASE, dict(chunk_conditioning=True), ()),
    T20_BASE + '_wc2_cc': (T20_BASE + '_wc2', dict(chunk_conditioning=True), ()),
    T20_BASE + '_wc8_cc': (T20_BASE + '_wc8', dict(chunk_conditioning=True), ()),
}
for _name, (_base, _extra, _dropped) in T21_CONFIGS.items():
    CONFIGS[_name] = CONFIGS[_base]

# T23: the I45 L2 budget (l2_persist0) on the T19 config.
T23_BASE = T20_BASE
T23_CONFIGS = {
    T23_BASE + '_p27': (T23_BASE, dict(L39_SUFFIX_OPTIONS['_p27']), ()),
    T23_BASE + '_p18': (T23_BASE, dict(L39_SUFFIX_OPTIONS['_p18']), ()),
    T23_BASE + '_p9': (T23_BASE, dict(L39_SUFFIX_OPTIONS['_p9']), ()),
}
for _name, (_base, _extra, _dropped) in T23_CONFIGS.items():
    CONFIGS[_name] = CONFIGS[_base]

# T24: use the L2 budget only up to a batch size (l2_persist0_max_r), because it slows large batches.
# '_p27r1': 27 MiB at R = 1 only. '_p18r4': 18 MiB for R <= 4.
T24_BASE = T23_BASE
T24_CONFIGS = {
    T24_BASE + '_p27r1': (T24_BASE, dict(L39_SUFFIX_OPTIONS['_p27'], l2_persist0_max_r=1), ()),
    T24_BASE + '_p18r4': (T24_BASE, dict(L39_SUFFIX_OPTIONS['_p18'], l2_persist0_max_r=4), ()),
}
for _name, (_base, _extra, _dropped) in T24_CONFIGS.items():
    CONFIGS[_name] = CONFIGS[_base]

# T26: drop dead intermediates from L2 without writing them back to DRAM (l2_discard: 'd4' = depth 4, 'all').
T26_BASE = T24_BASE + '_p27r1'
T26_CONFIGS = {
    T26_BASE + '_dc4': (T26_BASE, dict(l2_discard='d4'), ()),
    T26_BASE + '_dca': (T26_BASE, dict(l2_discard='all'), ()),
}
for _name, (_base, _extra, _dropped) in T26_CONFIGS.items():
    CONFIGS[_name] = CONFIGS[_base]

# T27: start the T02 groups at depth 4 instead of 3 (_cd4), with groups of 4 or 8 roots.
T27_BASE = T24_BASE + '_p27r1'
T27_CONFIGS = {
    T27_BASE + '_cd4': (T27_BASE, dict(wide_chunk_min_depth=4), ()),
    T27_BASE + '_cd4g8': (T27_BASE, dict(wide_chunk_min_depth=4, wide_chunk_roots=8), ()),
}
for _name, (_base, _extra, _dropped) in T27_CONFIGS.items():
    CONFIGS[_name] = CONFIGS[_base]

# T28: a separate root-group size per depth (chunk_roots_by_depth), replacing the two T02 options.
T28_BASE = T27_BASE + '_cd4'
T28_DROPPED = ('wide_chunk_roots', 'wide_chunk_min_depth')
T28_CONFIGS = {
    T28_BASE + '_d2g8': (T28_BASE, dict(chunk_roots_by_depth=((2, 8), (4, 4))), T28_DROPPED),
    T28_BASE + '_d2g16': (T28_BASE, dict(chunk_roots_by_depth=((2, 16), (4, 4))), T28_DROPPED),
    T28_BASE + '_d3g16': (T28_BASE, dict(chunk_roots_by_depth=((3, 16), (4, 4))), T28_DROPPED),
}
for _name, (_base, _extra, _dropped) in T28_CONFIGS.items():
    CONFIGS[_name] = CONFIGS[_base]

# T29: depth 4 in groups of 2 roots (_cd4g2, fp32_best_throughput), or depth 1 in groups of 16 (_d1g16).
T29_BASE = T27_BASE + '_cd4'
T29_CONFIGS = {
    T27_BASE + '_cd4g2': (T29_BASE, dict(wide_chunk_roots=2, wide_chunk_min_depth=4), ()),
    T29_BASE + '_d1g16': (T29_BASE, dict(chunk_roots_by_depth=((1, 16), (4, 4))), T28_DROPPED),
}
for _name, (_base, _extra, _dropped) in T29_CONFIGS.items():
    CONFIGS[_name] = CONFIGS[_base]

# T30: the I48 value-ordered L2 window on T27's _cd4 (_pv). It only takes effect at R = 1.
T30_BASE = T27_BASE + '_cd4'
T30_CONFIGS = {
    T30_BASE + '_pv': (T30_BASE, dict(I48_SUFFIX_OPTIONS['_pv']), ()),
}
for _name, (_base, _extra, _dropped) in T30_CONFIGS.items():
    CONFIGS[_name] = CONFIGS[_base]

# T31: depth 4 one root at a time (_cd4g1).
T31_BASE = T27_BASE + '_cd4'
T31_CONFIGS = {
    T27_BASE + '_cd4g1': (T31_BASE, dict(wide_chunk_roots=1, wide_chunk_min_depth=4), ()),
}
for _name, (_base, _extra, _dropped) in T31_CONFIGS.items():
    CONFIGS[_name] = CONFIGS[_base]

# I15: tree-shape sweep, one config per layout. These layouts change which plans are searched.
I15_LAYOUTS = ('l50b3', 'l60', 'l30x75', 'mix3')


def i15_config_name(layout):
    return f'optimized_{layout}_cuda_cond_enc_merge_lt'


I15_CONFIGS = []
for _layout in I15_LAYOUTS:
    I15_CONFIGS.append(i15_config_name(_layout))
    CONFIGS[i15_config_name(_layout)] = ('cuda_whole_graph', _layout, False, True)

# Extra keyword arguments per config, passed to WholeSearchCUDAGraph (cuda_whole_graph) or
# CompiledGraphBaseline (cuda_compiled_baseline).
RUNNER_OPTIONS = {
    'baseline_compiled_tt': dict(triton_templates=True),
    'optimized_tree_cuda_condhoist': dict(hoist_conditioning=True),
    'optimized_tree_cuda_encgraph': dict(graph_encoder=True),
    'optimized_tree_cuda_fusedmlp': dict(mlp_impl='fused_triton'),
    'optimized_tree_cuda_cond_mlp': dict(hoist_conditioning=True, mlp_impl='fused_triton'),
    'optimized_tree_cuda_all3': dict(hoist_conditioning=True, graph_encoder=True, mlp_impl='fused_triton'),
    'optimized_tree_cuda_cond_enc': dict(hoist_conditioning=True, graph_encoder=True),
    'optimized_tree_cuda_cond_merge': dict(hoist_conditioning=True, merge_shared_window=True),
    'optimized_tree_cuda_cond_enc_merge': dict(hoist_conditioning=True, graph_encoder=True, merge_shared_window=True),
    'optimized_tree_cuda_cond_mlpnarrow': dict(hoist_conditioning=True, mlp_impl='fused_narrow'),
    'optimized_tree_cuda_cond_tt': dict(hoist_conditioning=True, triton_templates=True),
    'optimized_tree_cuda_cond_persist': dict(hoist_conditioning=True, prefix_impl='persistent'),
    'optimized_tree_cuda_cond_enc_merge_persist': dict(hoist_conditioning=True, graph_encoder=True,
                                                       merge_shared_window=True, prefix_impl='persistent'),
    'optimized_tree_cuda_cond_enc_merge_persist_best': dict(hoist_conditioning=True, graph_encoder=True,
                                                            merge_shared_window=True, prefix_impl='persistent',
                                                            persist_variant='env'),
    'optimized_tree_cuda_cond_enc_merge_lt': dict(hoist_conditioning=True, graph_encoder=True,
                                                  merge_shared_window=True, gemm_impl='cublaslt'),
    'optimized_tree_cuda_cond_enc_merge_tattn': dict(hoist_conditioning=True, graph_encoder=True,
                                                     merge_shared_window=True),
    'optimized_tree_cuda_cond_enc_merge_slot': dict(hoist_conditioning=True, graph_encoder=True,
                                                    merge_shared_window=True, slot_share_window=True),
    'optimized_tree3_cuda_cond_enc_merge': dict(hoist_conditioning=True, graph_encoder=True,
                                                merge_shared_window=True),
    # I09 (_tattn), I10 (_slot) and I11 (tree3) on the I08 config. use_cuda_attn and the layout are in CONFIGS.
    'optimized_tree_cuda_cond_enc_merge_lt_tattn': dict(hoist_conditioning=True, graph_encoder=True,
                                                        merge_shared_window=True, gemm_impl='cublaslt'),
    'optimized_tree_cuda_cond_enc_merge_lt_slot': dict(hoist_conditioning=True, graph_encoder=True,
                                                       merge_shared_window=True, gemm_impl='cublaslt',
                                                       slot_share_window=True),
    'optimized_tree3_cuda_cond_enc_merge_lt': dict(hoist_conditioning=True, graph_encoder=True,
                                                   merge_shared_window=True, gemm_impl='cublaslt'),
    # I12: keep the predictor weights in L2 (l2_persist).
    'optimized_tree_cuda_cond_enc_merge_lt_l2': dict(hoist_conditioning=True, graph_encoder=True,
                                                     merge_shared_window=True, gemm_impl='cublaslt',
                                                     l2_persist=True),
    'optimized_tree_cuda_cond_enc_merge_l2': dict(hoist_conditioning=True, graph_encoder=True,
                                                  merge_shared_window=True, l2_persist=True),
    # I11 + I12: the 'late3' tree with l2_persist (the layout is in CONFIGS).
    'optimized_tree3_cuda_cond_enc_merge_lt_l2': dict(hoist_conditioning=True, graph_encoder=True,
                                                      merge_shared_window=True, gemm_impl='cublaslt',
                                                      l2_persist=True),
    # I13: make the later conditioning rows on a second stream.
    'optimized_tree_cuda_cond_enc_merge_lt_ovl': dict(hoist_conditioning=True, graph_encoder=True,
                                                      merge_shared_window=True, gemm_impl='cublaslt',
                                                      overlap_conditioning=True),
    # The I08 config without the graphed encoder, for batch sizes R > 1.
    'optimized_tree_cuda_cond_merge_lt': dict(hoist_conditioning=True, merge_shared_window=True,
                                              gemm_impl='cublaslt'),
    # I14: cuBLASLt bias + GELU epilogue on the FeedForward up-projection.
    'optimized_tree_cuda_cond_enc_merge_lt_gelu': dict(hoist_conditioning=True, graph_encoder=True,
                                                       merge_shared_window=True, gemm_impl='cublaslt',
                                                       lt_gelu_epilogue=True),
    # I16: split-K/V Triton attention (_tattn2). I17: no-copy cuBLASLt inputs (_nocopy).
    'optimized_tree_cuda_cond_enc_merge_lt_tattn2': dict(hoist_conditioning=True, graph_encoder=True,
                                                         merge_shared_window=True, gemm_impl='cublaslt',
                                                         attn_impl='triton_split'),
    'optimized_tree_cuda_cond_enc_merge_lt_nocopy': dict(hoist_conditioning=True, graph_encoder=True,
                                                         merge_shared_window=True, gemm_impl='cublaslt',
                                                         lt_nocopy=True),
    'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy': dict(hoist_conditioning=True, graph_encoder=True,
                                                                merge_shared_window=True, gemm_impl='cublaslt',
                                                                attn_impl='triton_split', lt_nocopy=True),
    # I18: exhaustive cuBLASLt search (_x).
    'optimized_tree_cuda_cond_enc_merge_lt_x': dict(hoist_conditioning=True, graph_encoder=True,
                                                    merge_shared_window=True, gemm_impl='cublaslt',
                                                    lt_search='exhaustive'),
    'optimized_tree_cuda_cond_enc_merge_lt_tattn2_x': dict(hoist_conditioning=True, graph_encoder=True,
                                                           merge_shared_window=True, gemm_impl='cublaslt',
                                                           attn_impl='triton_split', lt_search='exhaustive'),
    # I18 on the I16 + I17 config.
    'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_x': dict(hoist_conditioning=True, graph_encoder=True,
                                                                  merge_shared_window=True, gemm_impl='cublaslt',
                                                                  attn_impl='triton_split', lt_nocopy=True,
                                                                  lt_search='exhaustive'),
    # I19: a wider exhaustive search for the narrow GEMM shapes (_x2).
    'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_x2': dict(hoist_conditioning=True, graph_encoder=True,
                                                                   merge_shared_window=True, gemm_impl='cublaslt',
                                                                   attn_impl='triton_split', lt_nocopy=True,
                                                                   lt_search='exhaustive_wide'),
}
# Suffix configs (I20-I60): the base config's options plus the suffix's options.
for _suffix, _extra in L14_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[L14_BEST + _suffix] = dict(RUNNER_OPTIONS[L14_BEST], **_extra)
for _suffix, _extra in L15_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[L15_BEST + _suffix] = dict(RUNNER_OPTIONS[L15_BEST], **_extra)
for _suffix, _extra in L16_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[L16_BEST + _suffix] = dict(RUNNER_OPTIONS[L16_BEST], **_extra)
for _suffix, _extra in L18_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[L18_BEST + _suffix] = dict(RUNNER_OPTIONS[L18_BEST], **_extra)
for _suffix, _extra in L19_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[L19_BEST + _suffix] = dict(RUNNER_OPTIONS[L19_BEST], **_extra)
for _suffix, _extra in L20_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[L20_BEST + _suffix] = dict(RUNNER_OPTIONS[L20_BEST], **_extra)
for _suffix, _extra in L21_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[L21_BEST + _suffix] = dict(RUNNER_OPTIONS[L21_BEST], **_extra)
for _suffix, _extra in L21_NEW_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[L21_NEW_BEST + _suffix] = dict(RUNNER_OPTIONS[L21_NEW_BEST], **_extra)
for _suffix, _extra in L22_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[L22_BEST + _suffix] = dict(RUNNER_OPTIONS[L22_BEST], **_extra)
for _suffix, _extra in L23_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[L23_BEST + _suffix] = dict(RUNNER_OPTIONS[L23_BEST], **_extra)
for _suffix, _extra in L24_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[L24_BEST + _suffix] = dict(RUNNER_OPTIONS[L24_BEST], **_extra)
for _suffix, _extra in L25_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[L25_BEST + _suffix] = dict(RUNNER_OPTIONS[L25_BEST], **_extra)
for _suffix, _extra in L26_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[L26_BEST + _suffix] = dict(RUNNER_OPTIONS[L26_BEST], **_extra)
for _suffix, _extra in L27_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[L27_BEST + _suffix] = dict(RUNNER_OPTIONS[L27_BEST], **_extra)
for _suffix, _extra in L28_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[L28_BEST + _suffix] = dict(RUNNER_OPTIONS[L28_BEST], **_extra)
for _suffix, _extra in L29_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[L29_BEST + _suffix] = dict(RUNNER_OPTIONS[L29_BEST], **_extra)
for _suffix, _extra in L30_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[L30_BEST + _suffix] = dict(RUNNER_OPTIONS[L30_BEST], **_extra)
for _suffix, _extra in L32_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[L32_BEST + _suffix] = dict(RUNNER_OPTIONS[L32_BEST], **_extra)
for _suffix, _extra in L34_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[L34_BEST + _suffix] = dict(RUNNER_OPTIONS[L34_BEST], **_extra)
for _suffix, _extra in L35_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[L35_BEST + _suffix] = dict(RUNNER_OPTIONS[L35_BEST], **_extra)
for _suffix, _extra in RT1_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[RT1_BEST + _suffix] = dict(RUNNER_OPTIONS[RT1_BEST], **_extra)
for _suffix, _extra in I43_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[I43_BEST + _suffix] = dict(RUNNER_OPTIONS[I43_BEST], **_extra)
for _suffix, _extra in L39_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[L39_BEST + _suffix] = dict(RUNNER_OPTIONS[L39_BEST], **_extra)
for _suffix, _extra in L40_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[L40_BEST + _suffix] = dict(RUNNER_OPTIONS[L40_BEST], **_extra)
for _suffix, _extra in I47_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[I47_BEST + _suffix] = dict(RUNNER_OPTIONS[I47_BEST], **_extra)
for _suffix, _extra in I48_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[I48_BEST + _suffix] = dict(RUNNER_OPTIONS[I48_BEST], **_extra)
for _suffix, _extra in I49_BUDGET_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[I49_BUDGET_BEST + _suffix] = dict(RUNNER_OPTIONS[I49_BUDGET_BEST], **_extra)
for _suffix, _extra in I49_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[I49_BEST + _suffix] = dict(RUNNER_OPTIONS[I49_BEST], **_extra)
for _suffix, _extra in I50_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[I50_BEST + _suffix] = dict(RUNNER_OPTIONS[I50_BEST], **_extra)
for _suffix, _extra in I50_BUDGET_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[I50_BUDGET_BEST + _suffix] = dict(RUNNER_OPTIONS[I50_BUDGET_BEST], **_extra)
for _suffix, _extra in I53_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[I53_BEST + _suffix] = dict(RUNNER_OPTIONS[I53_BEST], **_extra)
for _suffix, _extra in I55_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[I55_BEST + _suffix] = dict(RUNNER_OPTIONS[I55_BEST], **_extra)
for _suffix, _extra in I59_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[I59_BEST + _suffix] = dict(RUNNER_OPTIONS[I59_BEST], **_extra)
for _suffix, _extra in I60_SUFFIX_OPTIONS.items():
    RUNNER_OPTIONS[I60_BEST + _suffix] = dict(RUNNER_OPTIONS[I60_BEST], **_extra)
# The I20-I22 config (_all3) for batch sizes R > 1. It drops the graphed encoder (batch size 1 only) and uses
# the heuristic cuBLASLt search, because an exhaustive search of every batched GEMM shape would take hours.
FINAL_BEST = L16_BEST
BATCH_BEST_CONFIG = 'optimized_tree_cuda_cond_merge_lt_tattn2_nocopy_all3_b'
CONFIGS[BATCH_BEST_CONFIG] = CONFIGS[FINAL_BEST]
_batch_best_options = dict(RUNNER_OPTIONS[FINAL_BEST])
_batch_best_options.pop('graph_encoder')
_batch_best_options['lt_search'] = 'heuristic'
RUNNER_OPTIONS[BATCH_BEST_CONFIG] = _batch_best_options
# I15: the I08 config's options on each tree layout (the layout is in CONFIGS).
for _layout in I15_LAYOUTS:
    RUNNER_OPTIONS[i15_config_name(_layout)] = dict(hoist_conditioning=True, graph_encoder=True,
                                                    merge_shared_window=True, gemm_impl='cublaslt')
# T02: optimized_tree_cuda_cond_merge_lt's options plus root groups.
for _name, (_roots, _min_depth) in T02_CHUNK_CONFIGS.items():
    RUNNER_OPTIONS[_name] = dict(hoist_conditioning=True, merge_shared_window=True, gemm_impl='cublaslt',
                                 wide_chunk_roots=_roots, wide_chunk_min_depth=_min_depth)
# T04: the same, plus the graphed encoder for the "enc" configs.
for _name, (_encoder, _cuda_attn, _roots, _min_depth) in T04_CONFIGS.items():
    _options = dict(hoist_conditioning=True, merge_shared_window=True, gemm_impl='cublaslt',
                    wide_chunk_roots=_roots, wide_chunk_min_depth=_min_depth)
    if _encoder:
        _options['graph_encoder'] = True
    RUNNER_OPTIONS[_name] = _options
# T05: the I16 + I17 config's options (graph_encoder only for "enc" names) plus root groups.
for _name, (_encoder, _roots, _min_depth) in T05_CONFIGS.items():
    _options = dict(RUNNER_OPTIONS[L11_BEST_CONFIG])
    if not _encoder:
        del _options['graph_encoder']
    if _roots > 0:
        _options['wide_chunk_roots'] = _roots
        _options['wide_chunk_min_depth'] = _min_depth
    RUNNER_OPTIONS[_name] = _options
# T06: each part uses the base config's options. The number of parts stays in T06_CONFIGS.
for _name, (_base, _parts) in T06_CONFIGS.items():
    RUNNER_OPTIONS[_name] = dict(RUNNER_OPTIONS[_base])
# T07: the base config's options, with cuBLASLt algorithms timed under sustained load.
for _name, _base in T07_CONFIGS.items():
    _options = dict(RUNNER_OPTIONS[_base])
    _options['lt_tune_mode'] = 'sustained'
    RUNNER_OPTIONS[_name] = _options
# T09: the base config's options, with CUTLASS SIMT candidates tuned next to cuBLASLt's.
for _name, _base in T09_CONFIGS.items():
    _options = dict(RUNNER_OPTIONS[_base])
    _options['gemm_backends'] = CUTLASS_BACKENDS
    RUNNER_OPTIONS[_name] = _options
# T10: the base config's options, with CUTLASS candidates and the exact-GELU epilogue.
for _name, _base in T10_CONFIGS.items():
    _options = dict(RUNNER_OPTIONS[_base])
    _options['gemm_backends'] = CUTLASS_BACKENDS
    _options['lt_gelu_epilogue'] = True
    RUNNER_OPTIONS[_name] = _options
# T11: the base config's options, with depth-3 slot sharing (I10).
for _name, _base in T11_CONFIGS.items():
    _options = dict(RUNNER_OPTIONS[_base])
    _options['slot_share_window'] = True
    RUNNER_OPTIONS[_name] = _options
# T12: the base config's options (graph_encoder only if kept) plus T02 groups.
for _name, (_base, _encoder) in T12_CONFIGS.items():
    _options = dict(RUNNER_OPTIONS[_base])
    if not _encoder:
        del _options['graph_encoder']
    _options['wide_chunk_roots'] = T12_CHUNK_ROOTS
    _options['wide_chunk_min_depth'] = T12_CHUNK_MIN_DEPTH
    RUNNER_OPTIONS[_name] = _options
# T13: the base config's options plus the extra options.
for _name, (_base, _extra) in T13_CONFIGS.items():
    _options = dict(RUNNER_OPTIONS[_base])
    _options.update(_extra)
    RUNNER_OPTIONS[_name] = _options
# T14: the same rule. Its base is a T13 config, so this runs after T13.
for _name, (_base, _extra) in T14_CONFIGS.items():
    _options = dict(RUNNER_OPTIONS[_base])
    _options.update(_extra)
    RUNNER_OPTIONS[_name] = _options
# T15: the T13 base's options with other group sizes.
for _name, (_base, _extra) in T15_CONFIGS.items():
    _options = dict(RUNNER_OPTIONS[_base])
    _options.update(_extra)
    RUNNER_OPTIONS[_name] = _options
# T16: the base config's options, minus the dropped options, plus the extra options.
for _name, (_base, _extra, _dropped) in T16_CONFIGS.items():
    _options = dict(RUNNER_OPTIONS[_base])
    for _key in _dropped:
        del _options[_key]
    _options.update(_extra)
    RUNNER_OPTIONS[_name] = _options
# T17: the same rule. Its base is a T16 config, so this runs after T16.
for _name, (_base, _extra, _dropped) in T17_CONFIGS.items():
    _options = dict(RUNNER_OPTIONS[_base])
    for _key in _dropped:
        del _options[_key]
    _options.update(_extra)
    RUNNER_OPTIONS[_name] = _options
# T19: the same rule, after T17.
for _name, (_base, _extra, _dropped) in T19_CONFIGS.items():
    _options = dict(RUNNER_OPTIONS[_base])
    for _key in _dropped:
        del _options[_key]
    _options.update(_extra)
    RUNNER_OPTIONS[_name] = _options
# T20-T31: the same rule. The tables are listed in order, so every base is registered before it is used.
for _table in (T20_CONFIGS, T21_CONFIGS, T23_CONFIGS, T24_CONFIGS, T26_CONFIGS, T27_CONFIGS, T28_CONFIGS,
               T29_CONFIGS, T30_CONFIGS, T31_CONFIGS):
    for _name, (_base, _extra, _dropped) in _table.items():
        _options = dict(RUNNER_OPTIONS[_base])
        for _key in _dropped:
            del _options[_key]
        _options.update(_extra)
        RUNNER_OPTIONS[_name] = _options
# Configs that only the batch sweep (--batch-configs) knows; they are not in CONFIGS.
BATCHED_BASELINE = 'baseline_compiled_batched'
PRECISION_SERVING_POLICY = 'fast_search_bf16_safe'
PRECISION_SERVING_SERIAL = PRECISION_SERVING_POLICY + '_serial'
PRECISION_SERVING_BATCHED = PRECISION_SERVING_POLICY + '_batched'
PRECISION_SERVING_STREAMS = PRECISION_SERVING_POLICY + '_streams'
HOIST_SERVING_POLICY = 'optimized_tree_bf16_safe_hoist_merge'
HOIST_SERVING_SERIAL = HOIST_SERVING_POLICY + '_serial'
HOIST_SERVING_STREAMS = HOIST_SERVING_POLICY + '_streams'
PRECISION_STREAM_CONTROLS = {PRECISION_SERVING_STREAMS: PRECISION_SERVING_SERIAL, HOIST_SERVING_STREAMS: HOIST_SERVING_SERIAL}
PRECISION_SERVING_PARENTS = {
    PRECISION_SERVING_SERIAL: PRECISION_SERVING_POLICY, PRECISION_SERVING_BATCHED: PRECISION_SERVING_POLICY,
    PRECISION_SERVING_STREAMS: PRECISION_SERVING_POLICY, HOIST_SERVING_SERIAL: HOIST_SERVING_POLICY,
    HOIST_SERVING_STREAMS: HOIST_SERVING_POLICY,
}
BATCH_ONLY_CONFIGS = (BATCHED_BASELINE, *PRECISION_SERVING_PARENTS)
DEFAULT_CONFIGS = ['baseline', 'optimized', 'optimized_tree']
DEFAULT_CUDA_CONFIGS = [
    'baseline',
    'baseline_compiled',
    'optimized',
    'optimized_tree',
    'optimized_cuda',
    'optimized_cuda_triton',
    'optimized_tree_noshared_cuda',
    'optimized_tree_cuda',
    'optimized_tree_cuda_triton',
]

_RUNNER_CACHE = {}


def sync(device):
    if device != 'cpu':
        getattr(torch, device.split(':')[0]).synchronize()


def config_layout(name):
    """Tree layout of a config ('late', 'independent', ...), or None when it has none."""
    kind = CONFIGS[name][0]
    if kind == 'portable':
        return CONFIGS[name][2]
    if kind == 'cuda_whole_graph':
        return CONFIGS[name][1]
    return None


def uses_graph_encoder(name):
    options = RUNNER_OPTIONS.get(name, {})
    return bool(options.get('graph_encoder', False))


def uses_triton_templates(name):
    options = RUNNER_OPTIONS.get(name, {})
    return bool(options.get('triton_templates', False))


def persist_variant_record(configs):
    """{config: resolved persistent-kernel variant} for every config with prefix_impl='persistent'.

    The value is the error message when the variant cannot be resolved (e.g. persist_variant='env'
    without $LEWM_PERSIST_VARIANT); that config itself fails when its runner is built.
    """
    record = {}
    for name in configs:
        options = RUNNER_OPTIONS.get(name, {})
        if options.get('prefix_impl') != 'persistent':
            continue
        option = options.get('persist_variant', PP.DEFAULT_VARIANT)
        try:
            record[name] = PP.resolve_variant(option)
        except ValueError as error:
            record[name] = f'error: {error}'
    return record


def lt_gemm_record(model, configs):
    """{config: runner.lt_report} for the built batch-1 runners of configs with gemm_impl='cublaslt' (I08)."""
    record = {}
    for name in configs:
        options = RUNNER_OPTIONS.get(name, {})
        if options.get('gemm_impl') != 'cublaslt':
            continue
        runner = _RUNNER_CACHE.get((id(model), name, 1))
        if runner is not None:
            record[name] = runner.lt_report
    return record


def l2_record(model, configs):
    """{config: runner.l2_report} for the built batch-1 runners that keep weights in L2 (I12) or use an
    L2 budget at R = 1 (I45)."""
    record = {}
    for name in configs:
        uses_l2 = L2P.config_uses_l2(name, RUNNER_OPTIONS)
        uses_budget = L2P.config_budget_at(name, RUNNER_OPTIONS, 1) > 0
        if not uses_l2 and not uses_budget:
            continue
        runner = _RUNNER_CACHE.get((id(model), name, 1))
        if runner is not None:
            record[name] = runner.l2_report
    return record


def prefetch_record(model, configs):
    """{config: runner.prefetch_report} for the built batch-1 runners of configs with l2_prefetch (I34)."""
    record = {}
    for name in configs:
        options = RUNNER_OPTIONS.get(name, {})
        if options.get('l2_prefetch', 'off') == 'off':
            continue
        runner = _RUNNER_CACHE.get((id(model), name, 1))
        if runner is not None:
            record[name] = runner.prefetch_report
    return record


def apply_l2_policy(name, device, batch_size=None):
    """Set the device-wide persisting-L2 limit for config `name` (I12, I45). A no-op when it is already set.

    batch_size is the R of the next request. A config with l2_persist0_max_r (T24) gets its budget only for
    R <= that limit, so it needs R (None raises). For other configs R has no effect.
    """
    return L2P.apply_for_config(name, RUNNER_OPTIONS, device, batch_size)


def concurrent_parts(name):
    """T06: the number of concurrent stream parts of config `name` (0: not a T06 config)."""
    if name in T06_CONFIGS:
        return T06_CONFIGS[name][1]
    return 0


def check_concurrent_batch(name, batch_size):
    """T06: raise a clear ValueError unless batch_size is a multiple of the config's parts (so never R = 1)."""
    parts = concurrent_parts(name)
    if batch_size % parts == 0:
        return
    base = T06_CONFIGS[name][0]
    raise ValueError(f'{name} serves R requests as {parts} concurrent parts of R / {parts} requests, so R must be a '
                     f'multiple of {parts}; got R={batch_size} (the single-request plan of this config is {base})')


def get_runner(model, name, batch_size=1):
    kind, arg1, arg2, use_shared = CONFIGS[name]
    device = str(next(model.parameters()).device)
    key = (id(model), name, batch_size)
    if key in _RUNNER_CACHE:
        return _RUNNER_CACHE[key]
    if kind == 'cuda_compiled_baseline':
        if not device.startswith('cuda') or batch_size != 1:
            raise ValueError(f'{name} requires --device cuda and batch_size=1')
        options = RUNNER_OPTIONS.get(name, {})
        runner = CompiledGraphBaseline(model, **options)
    elif kind == 'cuda_whole_graph' and concurrent_parts(name) > 0:
        # T06: parts concurrent WholeSearchCUDAGraph runners of batch_size / parts requests each.
        if not device.startswith('cuda'):
            raise ValueError(f'{name} requires --device cuda')
        check_concurrent_batch(name, batch_size)
        options = RUNNER_OPTIONS.get(name, {})
        runner = ConcurrentRunner(model, parts=concurrent_parts(name), batch_size=batch_size, layout=arg1,
                                  use_cuda_attn=arg2, use_shared_window=use_shared, **options)
    elif kind == 'cuda_whole_graph':
        if not device.startswith('cuda'):
            raise ValueError(f'{name} requires --device cuda')
        options = RUNNER_OPTIONS.get(name, {})
        runner = WholeSearchCUDAGraph(model, layout=arg1, use_cuda_attn=arg2,
                                      batch_size=batch_size, use_shared_window=use_shared, **options)
    else:
        raise ValueError(f'Not a cached CUDA runner: {name}')
    _RUNNER_CACHE[key] = runner
    return runner


def drop_runner(model, name, batch_size):
    """Remove one cached runner (config `name` at `batch_size`) so its GPU memory can be freed.

    Returns True when such a runner was cached. The caller still drops its own references and then calls
    gc.collect() and torch.cuda.empty_cache().
    """
    key = (id(model), name, batch_size)
    if key not in _RUNNER_CACHE:
        return False
    release_runner_l2(_RUNNER_CACHE[key])
    del _RUNNER_CACHE[key]
    return True


def release_runner_l2(runner):
    """I45: give the device's persisting L2 back when a runner with an L2 budget is dropped."""
    budget = getattr(runner, 'l2_persist0', 0)
    if isinstance(budget, int) and budget > 0:
        runner.release_l2()


def drop_model_runners(model):
    """Remove every cached runner of `model` (all configs and batch sizes). Returns how many were removed."""
    keys = []
    for key in _RUNNER_CACHE:
        if key[0] == id(model):
            keys.append(key)
    for key in keys:
        release_runner_l2(_RUNNER_CACHE[key])
        del _RUNNER_CACHE[key]
    return len(keys)


for _pname, _pspec in PT.PRECISION_CONFIGS.items():
    CONFIGS[_pname] = ('precision_track', _pspec, _pspec.get('layout'), True)

BF16_ENCODER_GRAPH = HOIST_SERVING_POLICY + '_encoder_graph'
BF16_XPU_GRAPH = HOIST_SERVING_POLICY + '_xpu_graph'
BF16_XPU_FUSED = BF16_XPU_GRAPH + '_fused'
for _name in (BF16_ENCODER_GRAPH, BF16_XPU_GRAPH, BF16_XPU_FUSED):
    CONFIGS[_name] = ('bf16_replay', PT.PRECISION_CONFIGS[HOIST_SERVING_POLICY], 'late', True)

# Readable aliases for the final strict-FP32 configs and the reduced-precision configs.
CONFIG_ALIASES = {
    'fp32_best_latency': L39_BEST + '_p27',  # I45
    'fp32_best_throughput': 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1_cd4g2',
    'i46_p30': L40_BEST + '_p30',
    'i46_p33': L40_BEST + '_p33',
    'tf32_best': 'optimized_tree_tf32',
    'bf16_best': 'optimized_tree_bf16',
    'fp16_best': 'optimized_tree_fp16',
    'bf16_safe': 'optimized_tree_bf16_safe',
    'fp16_safe': 'optimized_tree_fp16_safe',
}


def resolve_config(name):
    return CONFIG_ALIASES.get(name, name)


def get_precision_runner(model, name):
    """The canonical R1 graph for a fixed-round precision policy, shared with its serial serving control."""
    key = (id(model), name, 1)
    if key not in _RUNNER_CACHE:
        spec = CONFIGS[name][1]
        if name in (BF16_ENCODER_GRAPH, BF16_XPU_GRAPH, BF16_XPU_FUSED):
            from bf16_replay import ReplayPlanner, XPUReplaySearch
            device = next(model.parameters()).device.type
            if device == 'cuda' and name == BF16_ENCODER_GRAPH:
                search = get_precision_runner(model, HOIST_SERVING_POLICY)
            elif device == 'xpu':
                search = (None if name == BF16_ENCODER_GRAPH else
                          XPUReplaySearch(model, spec, fused=name == BF16_XPU_FUSED))
            else:
                raise ValueError(f'{name} does not support {device}')
            _RUNNER_CACHE[key] = ReplayPlanner(model, spec, search)
            return _RUNNER_CACHE[key]
        _RUNNER_CACHE[key] = PT.CompiledPrecisionCUDARunner(
            model, precision=spec['precision'], layout=spec.get('layout'),
            use_baseline_rollout=spec.get('use_baseline_rollout', False),
            max_rounds=spec.get('max_rounds', M.ROUNDS), keep_head_fp32=spec.get('keep_head_fp32', False),
            hoist_merge=spec.get('hoist_merge', False))
    return _RUNNER_CACHE[key]


def run(model, pair, seed, name):
    name = resolve_config(name)
    kind, arg1, arg2, _ = CONFIGS[name]
    device = str(next(model.parameters()).device)
    apply_l2_policy(name, device, 1)  # a single request: R = 1
    if kind in ('cuda_compiled_baseline', 'cuda_whole_graph'):
        return get_runner(model, name, batch_size=1).request(*pair, seed)
    if kind == 'bf16_replay':
        return get_precision_runner(model, name).request(*pair, seed)
    if kind == 'precision_track':
        spec = arg1
        can_cuda_graph = (
            device.startswith('cuda')
            and spec.get('min_rounds', M.ROUNDS) == spec.get('max_rounds', M.ROUNDS)
            and spec.get('prescore_rescore_k', 0) == 0
        )
        if can_cuda_graph:
            return get_precision_runner(model, name).request(*pair, seed)
        return PT.request_precision(model, *pair, seed, **spec)
    plan = O.tree_plan(arg2, device) if arg2 else None
    return M.request(model, *pair, seed, arg1, plan)


def max_diff(a, b):
    return {k: float((a[k] - b[k]).abs().max()) for k in a}


def tree_layouts(configs):
    """The tree layouts of `configs` in first-seen order ('independent' and configs without a layout are skipped)."""
    layouts = []
    for name in configs:
        layout = config_layout(name)
        if layout is None or layout == 'independent':
            continue
        if layout not in layouts:
            layouts.append(layout)
    return layouts


def tree_independent_checks(model, pair, seed, outputs, configs, device):
    """Plan differences of every tree config vs the tree-independent reference of its OWN layout.

    The reference runs the same CEM search (the same tree-materialized candidates) with the independent
    rollout: M.request(model, *pair, seed, O.rollout, O.tree_plan(layout, device)). Keys:
    `{name}_vs_tree_independent_max_abs` for every tree config but the portable optimized_tree, plus
    `tree_shared_equals_independent` / `tree_shared_vs_independent_max_abs` for optimized_tree ('late').
    """
    checks = {}
    for layout in tree_layouts(configs):
        plan = O.tree_plan(layout, device)
        tree_independent = M.request(model, *pair, seed, O.rollout, plan)
        if layout == 'late' and 'optimized_tree' in outputs:
            checks['tree_shared_equals_independent'] = all(
                torch.equal(tree_independent[k], outputs['optimized_tree'][k]) for k in tree_independent)
            checks['tree_shared_vs_independent_max_abs'] = max_diff(tree_independent, outputs['optimized_tree'])
        for name in configs:
            if config_layout(name) != layout or name == 'optimized_tree':
                continue
            checks[f'{name}_vs_tree_independent_max_abs'] = max_diff(tree_independent, outputs[name])
    return checks


def reference_checks(outputs, late_configs):
    """Plan differences of the late-layout configs vs the two CUDA tree references.

    `{name}_vs_optimized_tree_cuda_max_abs` when optimized_tree_cuda is in `outputs`, and
    `{name}_vs_optimized_tree_cuda_condhoist_max_abs` when optimized_tree_cuda_condhoist is.
    The portable optimized_tree and the references themselves are skipped.
    """
    checks = {}
    if 'optimized_tree_cuda' in outputs:
        reference = outputs['optimized_tree_cuda']
        for name in late_configs:
            if name in ('optimized_tree', 'optimized_tree_cuda'):
                continue
            checks[f'{name}_vs_optimized_tree_cuda_max_abs'] = max_diff(reference, outputs[name])
    if 'optimized_tree_cuda_condhoist' in outputs:
        reference = outputs['optimized_tree_cuda_condhoist']
        for name in late_configs:
            if name in ('optimized_tree', 'optimized_tree_cuda', 'optimized_tree_cuda_condhoist'):
                continue
            checks[f'{name}_vs_optimized_tree_cuda_condhoist_max_abs'] = max_diff(reference, outputs[name])
    return checks


@torch.inference_mode()
def eager_encode(model, pair):
    """Eager per-image (z, target), as model.request computes them."""
    device = next(model.parameters()).device
    pixels, goal = pair
    z = model.encode({'pixels': pixels.to(device)})['emb']
    target = model.encode({'pixels': goal.to(device)})['emb'][:, -1]
    return z, target


def encode_check(model, pair, name, eager):
    """Max abs difference of a graph_encoder runner's (z, target) vs the eager per-image encode."""
    eager_z, eager_target = eager
    z, target = get_runner(model, name).encode_only(*pair)
    return {'z': float((z - eager_z).abs().max()), 'target': float((target - eager_target).abs().max())}


def _run_cmd(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def gpu_snapshot():
    if shutil.which('nvidia-smi') is None:
        return None
    fields = 'name,driver_version,temperature.gpu,clocks.sm,clocks.mem,power.draw,power.limit,utilization.gpu'
    out = _run_cmd(['nvidia-smi', f'--query-gpu={fields}', '--format=csv'])
    return {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
            'csv': out.splitlines() if out else None}


def environment_record(device):
    repo = Path(__file__).resolve().parents[1]
    rec = dict(
        utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        device=device,
        torch=torch.__version__,
        platform=platform.platform(),
        python=platform.python_version(),
        git_commit=_run_cmd(['git', '-C', str(repo), 'rev-parse', 'HEAD']),
        git_dirty=bool(_run_cmd(['git', '-C', str(repo), 'status', '--porcelain'])),
        strict_fp32=dict(
            cuda_matmul_allow_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
            cudnn_allow_tf32=bool(torch.backends.cudnn.allow_tf32),
            cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
        ),
    )
    if device.startswith('cuda') and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(device)
        rec['cuda'] = dict(
            version=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            name=props.name,
            capability=list(torch.cuda.get_device_capability(device)),
            sm_count=props.multi_processor_count,
            total_memory_bytes=props.total_memory,
        )
        rec['gpu_before'] = gpu_snapshot()
    return rec


def git_revision_short():
    repo = Path(__file__).resolve().parents[1]
    return _run_cmd(['git', '-C', str(repo), 'rev-parse', '--short', 'HEAD'])


def speedups_vs(ref, samples, configs, resamples):
    """Paired bootstrap speedup of every config against reference config `ref`."""
    out = {}
    for name in configs:
        out[name] = S.bootstrap_speedup_ci(samples[ref], samples[name], resamples=resamples)
    return out


def pooled_record(scene_records, configs, references, resamples):
    """Pool all scenes: concatenate each config's samples scene by scene (same order for every config),
    so repeat i of scene s stays paired across configs, then summarize and compute paired speedups."""
    pooled = {name: [] for name in configs}
    for record in scene_records.values():
        for name in configs:
            pooled[name].extend(record['samples_ms'][name])
    summary = {}
    for name in configs:
        summary[name] = S.summarize_timings(pooled[name], resamples=resamples)
    rec = dict(
        scenes=list(scene_records),
        n_per_config=len(pooled[configs[0]]),
        median_ms={name: summary[name]['median_ms'] for name in configs},
        summary=summary,
        speedups_vs_baseline={},
        speedups_vs_baseline_compiled={},
        speedups_vs_reference={},
    )
    if 'baseline' in pooled:
        rec['speedups_vs_baseline'] = speedups_vs('baseline', pooled, configs, resamples)
    if 'baseline_compiled' in pooled:
        rec['speedups_vs_baseline_compiled'] = speedups_vs('baseline_compiled', pooled, configs, resamples)
    for ref in references:
        rec['speedups_vs_reference'][ref] = speedups_vs(ref, pooled, configs, resamples)
    return rec


def print_pooled(pooled, configs, references):
    print(f"\nPooled over scenes {pooled['scenes']} (n={pooled['n_per_config']} per config)")
    ref_cols = ''.join(f' vs {ref} |' for ref in references)
    print(f'| Config | Median ms (95% CI) | vs baseline | vs compiled |{ref_cols}')
    print('|---|---:|---:|---:|' + '---:|' * len(references))
    for name in configs:
        s = pooled['summary'][name]
        ci = s['median_ci_ms']
        cells = []
        for table in [pooled['speedups_vs_baseline'], pooled['speedups_vs_baseline_compiled']]:
            cells.append(f"{table[name]['ratio']:.2f}x" if name in table else '—')
        for ref in references:
            cells.append(f"{pooled['speedups_vs_reference'][ref][name]['ratio']:.2f}x")
        print(f"| {name} | {s['median_ms']:.1f} [{ci[0]:.1f}, {ci[1]:.1f}] | " + ' | '.join(cells) + ' |')


def measure_energy(model, pair, seed, configs, device, idle_s=30.0, window_s=60.0, settle_s=5.0, warmups=3):
    """Separate energy stage (CUDA only): nvidia-smi GPU board power sampled at 100 ms."""
    if not device.startswith('cuda') or shutil.which('nvidia-smi') is None:
        return {'skipped': True, 'reason': 'CUDA and nvidia-smi required'}
    log_path = Path('/tmp') / f'lewm_energy_{os.getpid()}.csv'
    cmd = ['nvidia-smi', '--query-gpu=timestamp,power.draw,utilization.gpu,temperature.gpu,clocks.sm',
           '--format=csv,noheader,nounits', '-lms', '100']
    proc = subprocess.Popen(cmd, stdout=open(log_path, 'w'), stderr=subprocess.DEVNULL)
    periods = []
    try:
        for name in configs:
            run(model, pair, seed, name)
        sync(device)
        t0 = time.monotonic()
        time.sleep(idle_s)
        t1 = time.monotonic()
        periods.append(('idle', t0, t1, 0))
        for name in configs:
            for _ in range(warmups):
                run(model, pair, seed, name)
            sync(device)
            w0 = time.monotonic()
            count = 0
            while time.monotonic() - w0 < window_s:
                run(model, pair, seed, name)
                count += 1
            sync(device)
            w1 = time.monotonic()
            periods.append((name, w0, w1, count))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    rows = []
    for line in log_path.read_text().splitlines():
        parts = [x.strip() for x in line.split(',')]
        if len(parts) >= 5:
            try:
                rows.append((float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))
            except ValueError:
                pass
    try:
        log_path.unlink()
    except OSError:
        pass
    t_start, t_end, n_rows = periods[0][1], periods[-1][2], len(rows)
    if n_rows < 2:
        return {'skipped': True, 'reason': 'insufficient nvidia-smi samples'}
    times = [t_start + (t_end - t_start) * i / (n_rows - 1) for i in range(n_rows)]

    def window_stats(a, b):
        sel = [r for t, r in zip(times, rows) if a + settle_s <= t <= b]
        if not sel:
            sel = [r for t, r in zip(times, rows) if a <= t <= b]
        powers = [r[0] for r in sel]
        return dict(samples=len(sel), mean_power_w=sum(powers) / len(powers),
                    mean_util_pct=sum(r[1] for r in sel) / len(sel),
                    mean_temp_c=sum(r[2] for r in sel) / len(sel),
                    mean_sm_mhz=sum(r[3] for r in sel) / len(sel))

    idle_st = window_stats(periods[0][1], periods[0][2])
    out = {'idle': idle_st, 'variants': {}, 'settings': dict(idle_s=idle_s, window_s=window_s, settle_s=settle_s)}
    for name, w0, w1, count in periods[1:]:
        st = window_stats(w0, w1)
        dur = w1 - w0
        j_req = (st['mean_power_w'] * dur) / count
        j_above = ((st['mean_power_w'] - idle_st['mean_power_w']) * dur) / count
        out['variants'][name] = dict(requests=count, duration_s=dur, j_per_request=j_req,
                                     j_per_request_above_idle=j_above, **st)
    return out


def batch_sweep_configs(configs):
    """The configs the batch sweep can run: the batched baseline and cuda_whole_graph configs (order kept)."""
    kept = []
    for name in configs:
        if name in BATCH_ONLY_CONFIGS:
            kept.append(name)
        elif CONFIGS[name][0] == 'cuda_whole_graph':
            kept.append(name)
    return kept


class SerialPrecisionRequests:
    """Serve the same R roots one at a time using the original single-request graph."""

    def __init__(self, runner, batch_size, require_compile=False):
        self.runner = runner
        self.batch_size = batch_size
        self.require_compile = require_compile

    @property
    def used_compile(self):
        return self.runner.used_compile

    def request(self, pixels, goals, seed):
        check_image_batch('pixels', pixels, self.batch_size)
        check_image_batch('goals', goals, self.batch_size)
        seeds = batch_seeds(seed, self.batch_size)
        plans = [self.runner.request(pixels[i:i+1], goals[i:i+1], seed_i)
                 for i, seed_i in enumerate(seeds)]
        if self.require_compile and not self.runner.used_compile:
            raise RuntimeError('The serving comparison requires the canonical R1 round to compile')
        return {field: torch.cat([p[field] for p in plans], dim=0) for field in ('actions', 'std', 'cost')}


class ConcurrentPrecisionRequests(ConcurrentRunner):
    """Two single-root precision graphs using T06's stream ordering and deferred host reads."""

    def __init__(self, source, batch_size):
        if batch_size != 2:
            raise ValueError('Independent precision streams require exactly two requests')
        self.source = source
        super().__init__(source.model, parts=2, batch_size=2)

    def _new_part(self):
        return PT.SinglePrecisionStream(self.source)

    @property
    def used_compile(self):
        return all(runner.used_compile for runner in self.runners)

    def request(self, pixels, goals, seed):
        check_image_batch('pixels', pixels, self.batch_size)
        check_image_batch('goals', goals, self.batch_size)
        return super().request(pixels, goals, batch_seeds(seed, self.batch_size))


def get_batch_runner(model, name, batch_size):
    """Cached runner of a batch-sweep config for `batch_size` requests."""
    if name not in BATCH_ONLY_CONFIGS:
        return get_runner(model, name, batch_size=batch_size)
    key = (id(model), name, batch_size)
    if key not in _RUNNER_CACHE:
        if not str(next(model.parameters()).device).startswith('cuda'):
            raise ValueError(f'{name} requires --device cuda')
        if name == BATCHED_BASELINE:
            runner = BatchedCompiledGraphBaseline(model, batch_size=batch_size)
        elif name in PRECISION_STREAM_CONTROLS:
            serial = get_batch_runner(model, PRECISION_STREAM_CONTROLS[name], batch_size)
            runner = ConcurrentPrecisionRequests(serial.runner, batch_size)
        elif name in PRECISION_STREAM_CONTROLS.values():
            canonical = get_precision_runner(model, PRECISION_SERVING_PARENTS[name])
            runner = SerialPrecisionRequests(canonical, batch_size, require_compile=True)
        else:
            spec = PT.PRECISION_CONFIGS[PRECISION_SERVING_PARENTS[name]]
            runner = PT.CompiledPrecisionCUDARunner(model, precision=spec['precision'], layout=spec['layout'],
                                                   max_rounds=spec.get('max_rounds', M.ROUNDS),
                                                   keep_head_fp32=spec['keep_head_fp32'], hoist_merge=spec.get('hoist_merge', False),
                                                   batch_size=batch_size, require_compile=True)
        _RUNNER_CACHE[key] = runner
    return _RUNNER_CACHE[key]


def single_request_twin(name):
    """The config whose single-request plan root 0 of a batched run of `name` must reproduce."""
    if name == BATCHED_BASELINE:
        return 'baseline_compiled'
    if name in PRECISION_SERVING_PARENTS:
        return PRECISION_SERVING_PARENTS[name]
    if name in T06_CONFIGS:
        return T06_CONFIGS[name][0]  # T06: a _dual config has no R = 1 runner; its base config does
    return name


def batch_inputs(scene, seed, r):
    """Request i of a batch: scene (scene + i) % 24, seed seed + i. Returns (pairs, pixels, goals, seeds)."""
    pairs = []
    for i in range(r):
        pairs.append(M.image_pair((scene + i) % 24))
    pixels = torch.cat([pair[0] for pair in pairs], dim=0)
    goals = torch.cat([pair[1] for pair in pairs], dim=0)
    seeds = [seed + i for i in range(r)]
    return pairs, pixels, goals, seeds


def time_batch_request(runner, name, inputs, device, batch_size):
    """One timed batched request of batch_size R in ms (the L2 policy of that R is applied before the timed
    region)."""
    apply_l2_policy(name, device, batch_size)
    sync(device)
    start = time.perf_counter_ns()
    runner.request(*inputs)
    sync(device)
    return (time.perf_counter_ns() - start) / 1e6


def cold_start_batch(model, name, r, pairs, inputs, device):
    """Build + first batched request of `name`, and root 0 vs its single-request plan.

    Returns (runner, cold_start_ms, req0_max_abs_diff).
    """
    runner = get_batch_runner(model, name, r)
    apply_l2_policy(name, device, r)  # runner.request does not go through run()
    sync(device)
    t0 = time.perf_counter()
    out = runner.request(*inputs)
    sync(device)
    cold_ms = (time.perf_counter() - t0) * 1e3
    seeds = inputs[2]
    single = run(model, pairs[0], seeds[0], single_request_twin(name))
    max_err = float((out['actions'][0:1] - single['actions']).abs().max())
    return runner, cold_ms, max_err


# Dynamo keeps the compiles of one code object (e.g. WholeSearchCUDAGraph's cem_round) in one cache with a
# limit of torch._dynamo.config.recompile_limit (8) entries; every runner (config x R) adds one, and a 9th
# runner would silently run its round eagerly. The batch sweep builds many runners, so it raises the limit.
BATCH_SWEEP_RECOMPILE_LIMIT = 64


def measure_batch_sweep(model, scene, seed, configs, batch_sizes, device, repeats=20, warmups=3, resamples=10000):
    """measure_batch_sweep_points with torch._dynamo.config.recompile_limit = BATCH_SWEEP_RECOMPILE_LIMIT."""
    with torch._dynamo.config.patch(recompile_limit=BATCH_SWEEP_RECOMPILE_LIMIT):
        return measure_batch_sweep_points(model, scene, seed, configs, batch_sizes, device, repeats=repeats,
                                          warmups=warmups, resamples=resamples)


def measure_batch_sweep_points(model, scene, seed, configs, batch_sizes, device, repeats=20, warmups=3,
                               resamples=10000):
    """Multi-request throughput sweep: R independent requests served together. NOT a latency claim.

    Request i of a batch uses scene (scene + i) % 24 and seed seed + i. For every R: each config is
    cold-started (root 0 is checked against the single-request plan of seed `seed`), warmed up, and timed
    `repeats` times with the configs in a new shuffled order every repeat (as in the latency stage), so the
    samples of one repeat are paired. baseline_compiled_batched is the matched batched strong baseline:
    every config's paired speedup vs it is computed at the SAME R. A config that raises is recorded under
    `failed` and skipped for that R. graph_encoder configs run at every R (T03: one graphed encode of the
    R observation + R goal images as a batch of 2R).
    Returns dict(configs, batch_sizes, reference, results={config: {R: summary}},
    speedups_vs_baseline_compiled_batched={R: {config: ratio + CI}}, orders={R: [[config, ...], ...]},
    failed={config: {R: error}}). Each summary has median/p95 batch latency, throughput_req_s,
    ms_per_request, cold_start_ms, req0_max_abs_diff and the samples.
    """
    sweep = batch_sweep_configs(configs)
    if not device.startswith('cuda') or not sweep:
        return {'skipped': True,
                'reason': 'Requires CUDA and baseline_compiled_batched or a cuda_whole_graph config'}
    results = {}
    for name in sweep:
        results[name] = {}
    speedups = {}
    orders = {}
    failed = {}
    for r in batch_sizes:
        key = str(r)
        pairs, pixels, goals, seeds = batch_inputs(scene, seed, r)
        inputs = (pixels, goals, seeds)
        runners = {}
        active = []
        for name in sweep:
            try:
                runner, cold_ms, max_err = cold_start_batch(model, name, r, pairs, inputs, device)
            except Exception as exc:
                print(traceback.format_exc(), end='')
                print(f'[batch] {name} R={r}: FAILED {exc!r}', flush=True)
                failed.setdefault(name, {})[key] = repr(exc)
                results[name][key] = {'skipped': True, 'reason': f'failed: {exc!r}'}
                continue
            runners[name] = runner
            active.append(name)
            results[name][key] = {'cold_start_ms': cold_ms, 'req0_max_abs_diff': max_err}
        if not active:
            continue
        for name in active:
            for _ in range(warmups):
                apply_l2_policy(name, device, r)
                runners[name].request(*inputs)
        samples = {}
        for name in active:
            samples[name] = []
        rng = random.Random(2027 + scene + 1000 * r)
        orders[key] = []
        for _ in range(repeats):
            order = rng.sample(active, len(active))
            orders[key].append(order)
            for name in order:
                samples[name].append(time_batch_request(runners[name], name, inputs, device, r))
        for name in active:
            st = S.summarize_timings(samples[name], resamples=resamples)
            st['throughput_req_s'] = r / (st['median_ms'] / 1e3)
            st['ms_per_request'] = st['median_ms'] / r
            st['samples_ms'] = samples[name]
            st.update(results[name][key])  # cold_start_ms, req0_max_abs_diff
            results[name][key] = st
        speedups[key] = {}
        if BATCHED_BASELINE in samples:
            for name in active:
                speedups[key][name] = S.bootstrap_speedup_ci(samples[BATCHED_BASELINE], samples[name],
                                                             resamples=resamples)
        print_batch_point(r, active, results, speedups[key])
    return dict(configs=sweep, batch_sizes=list(batch_sizes), reference=BATCHED_BASELINE, results=results,
                speedups_vs_baseline_compiled_batched=speedups, orders=orders, failed=failed)


def print_batch_point(r, active, results, speedups):
    key = str(r)
    print(f'\n[batch] R={r} (paired, interleaved; throughput, not latency)')
    print(f'| Config | Batch median ms | p95 ms | ms/request | req/s | vs {BATCHED_BASELINE} | req0 diff |')
    print('|---|---:|---:|---:|---:|---:|---:|')
    for name in active:
        st = results[name][key]
        cell = '—'
        if name in speedups:
            ci = speedups[name]['ci']
            cell = f"{speedups[name]['ratio']:.2f}x [{ci[0]:.2f}, {ci[1]:.2f}]"
        print(f"| {name} | {st['median_ms']:.1f} | {st['p95_ms']:.1f} | {st['ms_per_request']:.1f} | "
              f"{st['throughput_req_s']:.2f} | {cell} | {st['req0_max_abs_diff']:.2e} |", flush=True)


def cold_start_one(model, pair, seed, name, device):
    """First request of one config (includes compile / CUDA-graph capture). Returns (output, ms)."""
    sync(device)
    t0 = time.perf_counter()
    output = run(model, pair, seed, name)
    sync(device)
    ms = (time.perf_counter() - t0) * 1e3
    return output, ms


def record_failed_config(failed_configs, name, scene, exc):
    """Print and record a config whose cold start raised. Call it inside the `except` block."""
    trace = traceback.format_exc()
    print(trace, end='')
    print(f'FAILED CONFIG {name} (scene {scene}): {exc!r}', flush=True)
    failed_configs[name] = {'scene': scene, 'error': repr(exc), 'traceback': trace}


def run_cold_starts(model, pair, seed, configs, device, scene, failed_configs):
    """Cold start of every config for one scene. Returns (kept_configs, cold_start_ms, outputs).

    failed_configs=None (default): an exception propagates, and kept_configs equals configs.
    failed_configs={} (--skip-failed-configs): a config that raises is recorded in failed_configs
    and left out of kept_configs, cold_start_ms and outputs. The input list is never changed.
    """
    kept_configs = []
    cold_start_ms = {}
    outputs = {}
    for name in configs:
        if failed_configs is None:
            output, ms = cold_start_one(model, pair, seed, name, device)
        else:
            try:
                output, ms = cold_start_one(model, pair, seed, name, device)
            except Exception as exc:
                record_failed_config(failed_configs, name, scene, exc)
                continue
        outputs[name] = output
        cold_start_ms[name] = ms
        kept_configs.append(name)
    return kept_configs, cold_start_ms, outputs


def drop_failed(names, failed_configs):
    """Copy of `names` without the configs listed in failed_configs (order kept)."""
    kept = []
    for name in names:
        if name not in failed_configs:
            kept.append(name)
    return kept


def print_failed_summary(failed_configs):
    names = ' '.join(failed_configs)
    print(f'FAILED CONFIGS (skipped, see failed_configs in the report): {names}')


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    default_dev = 'mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
    p.add_argument('--device', default=default_dev)
    p.add_argument('--configs', nargs='+', type=resolve_config, choices=CONFIGS, default=None,
                   help='Configurations to benchmark (default: full strict-FP32 ladder on CUDA).')
    p.add_argument('--scenes', type=int, nargs='+', default=[12])
    p.add_argument('--seed', type=int, default=47)
    p.add_argument('--repeats', type=int, default=30)
    p.add_argument('--warmups', type=int, default=3)
    p.add_argument('--bootstrap-resamples', type=int, default=10000)
    p.add_argument('--energy', action='store_true', help='Run separate CUDA board-power energy stage.')
    p.add_argument('--energy-idle', type=float, default=30.0)
    p.add_argument('--energy-window', type=float, default=60.0)
    p.add_argument('--energy-settle', type=float, default=5.0)
    p.add_argument('--batch-sizes', type=int, nargs='+', default=None,
                   help='Optional multi-request throughput sweep sizes (e.g., 1 2 4 8).')
    p.add_argument('--batch-configs', nargs='+', type=resolve_config, choices=list(CONFIGS) + list(BATCH_ONLY_CONFIGS), default=None,
                   help=f'Configs of the batch sweep: {BATCHED_BASELINE} and cuda_whole_graph configs (default: '
                        f'{BATCHED_BASELINE} + the cuda_whole_graph configs of --configs).')
    p.add_argument('--batch-repeats', type=int, default=20)
    p.add_argument('--reference', nargs='+', type=resolve_config, choices=CONFIGS, default=None,
                   help='Extra reference configs: also report paired speedups of every config vs each of these.')
    p.add_argument('--skip-failed-configs', action='store_true',
                   help='If a config fails its cold start (e.g. a Triton compile error), record it under '
                        'failed_configs in the JSON, drop it from the rest of the run and continue.')
    p.add_argument('--output', type=Path)
    return p


def main():
    args = build_parser().parse_args()

    configs = args.configs or (DEFAULT_CUDA_CONFIGS if args.device.startswith('cuda') else DEFAULT_CONFIGS)
    if args.skip_failed_configs:
        configs = list(configs)  # this list may shrink; never change the module-level default lists
    references = []
    for ref in args.reference or []:
        if ref in configs:
            references.append(ref)
        else:
            print(f'WARNING: --reference {ref} is not among the benchmarked configs; skipping it.')
    torch.set_num_threads(4 if args.device.startswith('cuda') else 2)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    model = M.load_model(args.device)
    report = dict(environment=environment_record(args.device), configs=configs,
                  seed=args.seed, repeats=args.repeats, warmups=args.warmups, scenes={})
    report['argv'] = sys.argv
    report['references'] = references
    template_configs = []
    for name in configs:
        if uses_triton_templates(name):
            template_configs.append(name)
    report['environment']['inductor_triton_templates_configs'] = template_configs
    report['environment']['persist_variants'] = persist_variant_record(configs)
    report['environment']['persist_variant_env'] = os.environ.get(PP.VARIANT_ENV)
    report['environment']['l2_policy'] = ('run() applies l2_policy.apply_for_config before every request: '
                                          'persisting-L2 limit = device max for l2_persist configs, else 0 '
                                          'plus cudaCtxResetPersistingL2Cache; I45 l2_persist0 configs: lines '
                                          'reset + limit = the budget, and back to the previous limit (lines '
                                          'reset) for the next other config; T24 l2_persist0_max_r configs: '
                                          'the budget only for R <= max_r (single requests: R = 1)')
    failed_configs = None
    if args.skip_failed_configs:
        report['requested_configs'] = list(configs)
        report['failed_configs'] = {}
        failed_configs = report['failed_configs']
    revision = git_revision_short()
    if revision:
        report['git_revision_short'] = revision

    def save_report():
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + '\n')

    for scene in args.scenes:
        pair = M.image_pair(scene)
        kept_configs, cold_start_ms, outputs = run_cold_starts(
            model, pair, args.seed, configs, args.device, scene, failed_configs)
        if len(kept_configs) < len(configs):
            # Only with --skip-failed-configs: drop the failed configs from all later work in this run.
            configs = kept_configs
            report['configs'] = configs
            references = drop_failed(references, failed_configs)
            report['references'] = references
            save_report()
            if not configs:
                print('No config is left after the cold starts; skipping checks, timing, energy and batch sweep.')
                print_failed_summary(failed_configs)
                sys.exit(1)
        report['environment']['lt_gemm'] = lt_gemm_record(model, configs)
        report['environment']['l2_persist'] = l2_record(model, configs)
        report['environment']['l2_prefetch'] = prefetch_record(model, configs)

        checks = {}
        if 'baseline' in outputs:
            for name in ('baseline_compiled', 'baseline_compiled_tt', 'optimized', 'optimized_cuda',
                         'optimized_cuda_triton'):
                if name in outputs:
                    checks[f'{name}_vs_baseline_max_abs'] = max_diff(outputs['baseline'], outputs[name])
        if 'baseline_compiled' in outputs and 'baseline_compiled_tt' in outputs:
            # Without the eager baseline, this is the only parity check of the templated baseline.
            checks['baseline_compiled_tt_vs_baseline_compiled_max_abs'] = max_diff(
                outputs['baseline_compiled'], outputs['baseline_compiled_tt'])
        # Every tree layout gets its own tree-independent reference ('late', 'late3', ...).
        checks.update(tree_independent_checks(model, pair, args.seed, outputs, configs, args.device))
        late_configs = [name for name in configs if config_layout(name) == 'late']
        if late_configs:
            checks.update(reference_checks(outputs, late_configs))
        encoder_configs = [name for name in configs if uses_graph_encoder(name)]
        if encoder_configs:
            eager = eager_encode(model, pair)  # once per scene
            for name in encoder_configs:
                checks[f'{name}_encode_max_abs'] = encode_check(model, pair, name, eager)

        for name in configs:
            for _ in range(args.warmups):
                run(model, pair, args.seed, name)

        samples, orders, rng = {name: [] for name in configs}, [], random.Random(2027 + scene)
        for _ in range(args.repeats):
            order = rng.sample(configs, len(configs))
            orders.append(order)
            for name in order:
                apply_l2_policy(name, args.device, 1)  # outside the timed region (run() then finds it set)
                sync(args.device)
                start = time.perf_counter_ns()
                run(model, pair, args.seed, name)
                sync(args.device)
                samples[name].append((time.perf_counter_ns() - start) / 1e6)

        summary = {name: S.summarize_timings(samples[name], resamples=args.bootstrap_resamples) for name in configs}
        speedups_vs_base = {}
        if 'baseline' in samples:
            for name in configs:
                speedups_vs_base[name] = S.bootstrap_speedup_ci(
                    samples['baseline'], samples[name], resamples=args.bootstrap_resamples)
        speedups_vs_compiled = {}
        if 'baseline_compiled' in samples:
            for name in configs:
                speedups_vs_compiled[name] = S.bootstrap_speedup_ci(
                    samples['baseline_compiled'], samples[name], resamples=args.bootstrap_resamples)
        speedups_vs_reference = {}
        for ref in references:
            speedups_vs_reference[ref] = speedups_vs(ref, samples, configs, args.bootstrap_resamples)

        report['scenes'][str(scene)] = dict(
            checks=checks,
            cold_start_ms=cold_start_ms,
            samples_ms=samples,
            orders=orders,
            summary=summary,
            speedups_vs_baseline=speedups_vs_base,
            speedups_vs_baseline_compiled=speedups_vs_compiled,
            speedups_vs_reference=speedups_vs_reference,
        )

        print(f'\nScene {scene}, seed {args.seed} ({args.device}, torch {torch.__version__}, n={args.repeats})')
        ref_header = ''.join(f' vs {ref} |' for ref in references)
        print(f'| Config | Median ms (95% CI) | p95 ms | IQR ms | vs baseline | vs compiled |{ref_header}')
        print('|---|---:|---:|---:|---:|---:|' + '---:|' * len(references))
        for name in configs:
            s = summary[name]
            ci = s['median_ci_ms']
            sb = f"{speedups_vs_base[name]['ratio']:.2f}x" if name in speedups_vs_base else '—'
            sc = f"{speedups_vs_compiled[name]['ratio']:.2f}x" if name in speedups_vs_compiled else '—'
            ref_cells = ''
            for ref in references:
                ref_cells += f" {speedups_vs_reference[ref][name]['ratio']:.2f}x |"
            print(f"| {name} | {s['median_ms']:.1f} [{ci[0]:.1f}, {ci[1]:.1f}] | {s['p95_ms']:.1f} | {s['iqr_ms']:.1f} | {sb} | {sc} |{ref_cells}")
        print('Cold start (ms):', {k: round(v, 1) for k, v in cold_start_ms.items()})
        print('Checks:', json.dumps(checks))
        save_report()

    if len(args.scenes) > 1:
        report['pooled'] = pooled_record(report['scenes'], configs, references, args.bootstrap_resamples)
        print_pooled(report['pooled'], configs, references)
        save_report()

    if args.energy:
        print('\nRunning separate CUDA energy stage...')
        report['energy'] = measure_energy(
            model, M.image_pair(args.scenes[0]), args.seed, configs, args.device,
            idle_s=args.energy_idle, window_s=args.energy_window, settle_s=args.energy_settle, warmups=args.warmups)
        print('Energy:', json.dumps(report['energy'], indent=2))
        save_report()

    if args.batch_sizes:
        print('\nRunning multi-request throughput sweep...')
        bconfigs = args.batch_configs
        if bconfigs is None:
            bconfigs = [BATCHED_BASELINE] + list(configs)  # the matched batched baseline by default
        if failed_configs:
            bconfigs = drop_failed(bconfigs, failed_configs)
        report['batch_sweep'] = measure_batch_sweep(
            model, args.scenes[0], args.seed, bconfigs, args.batch_sizes, args.device,
            repeats=args.batch_repeats, warmups=args.warmups, resamples=args.bootstrap_resamples)
        save_report()

    if args.device.startswith('cuda'):
        report['environment']['gpu_after'] = gpu_snapshot()

    save_report()
    if failed_configs:
        print_failed_summary(failed_configs)


if __name__ == '__main__':
    main()
