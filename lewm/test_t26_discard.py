"""T26 tests: dead intermediates dropped from L2 without a DRAM write-back (l2_discard.py, fast_rollout l2_discard).

'_dc4' = T24 + l2_discard='d4' (the depth-4 merged stream step). '_dca' = T24 + l2_discard='all' (also depths 0-3
and the conditioning). On CPU the op does nothing, so every rollout must equal the reference bitwise. The hook
l2_discard.poison_mode() fills each discarded tensor with NaN, so a bitwise result proves that no tensor is read
after its discard.
CPU: the T26 configs, the whole-line range arithmetic, the op under torch.compile, eager and compiled rollouts at
R = 2 and 8 (also poisoned), the runner build and profile_request's stages.
GPU (CUDA and LEWM_CANDIDATE_TESTS=1): the kernel leaves bytes outside the range intact, and _dc4 / _dca at R = 8
are bitwise equal to T24 (also in poison mode).

Run: cd lewm && python -m unittest test_t26_discard -v
GPU: cd lewm && LEWM_CANDIDATE_TESTS=1 python -m unittest test_t26_discard -v
"""
import evaluate as E  # first: evaluate imports the simulator adapter before torch

import contextlib
import io
import os
import random
import unittest
from unittest import mock

import torch

import benchmark as B
import cuda_planner as CP
import fast_rollout as FR
import l2_discard as L2D
import l2_policy as L2P
import lt_gemm as LT
import model as M
import narrow_gemm as NG
import optimized as O
import profile_request as P
import throughput as T
from cuda_planner import WholeSearchCUDAGraph
from test_t19_merge import Stop, fake_summary, fake_tune_report, tree_inputs

T19 = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa'
T24 = T19 + '_p27r1'
DC4 = T24 + '_dc4'
DCA = T24 + '_dca'
# config name -> (base config, extra options, dropped options)
EXPECTED_T26 = {
    DC4: (T24, dict(l2_discard='d4'), ()),
    DCA: (T24, dict(l2_discard='all'), ()),
}
MODES = {DC4: 'd4', DCA: 'all'}
CUT = ('cublaslt', 'cutlass')
# Runner options that are not rollout_fast arguments (the chunk options are passed per test).
RUNNER_ONLY = ('graph_encoder', 'gemm_backends', 'lt_search', 'lt_tune_mode', 'encoder_fast', 'narrow_async',
               'narrow_stages6', 'narrow_cold0', 'narrow_async_prefer', 'l2_prefetch', 'l2_persist0',
               'l2_persist0_max_r', 'l2_persist0_window', 'wide_chunk_roots', 'wide_chunk_min_depth')
CPU = torch.device('cpu')
G = 4
# Site name prefixes of each mode ('d4' only the merged stream step; 'all' every step and the conditioning).
D4_PREFIXES = ('d4.',)
ALL_PREFIXES = ('cond.', 'prefix0.', 'wa1.', 'wa2.', 'd3.', 'd4.')


def rollout_options(name):
    """The rollout_fast keyword arguments of a config's runner options, without the chunk options."""
    kept = dict(B.RUNNER_OPTIONS[name])
    for key in RUNNER_ONLY:
        kept.pop(key, None)
    return kept


def label_counts(labels):
    counts = {}
    for label, _ in labels:
        counts[label] = counts.get(label, 0) + 1
    return counts


def ranges_overlap(a_start, a_bytes, b_start, b_bytes):
    return a_start < b_start + b_bytes and b_start < a_start + a_bytes


def tensor_range(t):
    return t.data_ptr(), t.numel() * t.element_size()


# --------------------------------------------------------------------------------------------------
# Registry and runner options
# --------------------------------------------------------------------------------------------------

class T26ConfigTest(unittest.TestCase):
    def test_table(self):
        self.assertEqual(B.T26_BASE, T24)
        self.assertEqual(B.T26_CONFIGS, EXPECTED_T26)
        for name, (base, extra, dropped) in EXPECTED_T26.items():
            with self.subTest(name=name):
                self.assertEqual(dropped, ())
                self.assertIn(base, B.T24_CONFIGS)
                self.assertEqual(B.CONFIGS[name], B.CONFIGS[base])
                self.assertEqual(B.CONFIGS[name], ('cuda_whole_graph', 'late', False, True))
                self.assertEqual(B.RUNNER_OPTIONS[name], dict(B.RUNNER_OPTIONS[base], **extra))

    def test_options_written_out(self):
        t24 = dict(hoist_conditioning=True, merge_shared_window=True, gemm_impl='cublaslt', attn_impl='triton_split',
                   lt_nocopy=True, wide_chunk_roots=4, wide_chunk_min_depth=3, gemm_backends=CUT, graph_encoder=True,
                   d0_shortcut=True, flat_mod_gather=True, kv_slots=True, splitk_fuse='lt', narrow_gemm='simt',
                   fuse_partials=True, side_norm=True, d2_three_part=True, narrow_rows=192, encoder_fast=True,
                   merged_stream=True, narrow_async=True, window_ahead=True, l2_persist0=27, l2_persist0_max_r=1)
        self.assertEqual(B.RUNNER_OPTIONS[T24], t24)  # the base is unchanged
        self.assertEqual(B.RUNNER_OPTIONS[DC4], dict(t24, l2_discard='d4'))
        self.assertEqual(B.RUNNER_OPTIONS[DCA], dict(t24, l2_discard='all'))

    def test_only_t26_sets_l2_discard(self):
        for name, options in B.RUNNER_OPTIONS.items():
            if name in EXPECTED_T26:
                continue
            self.assertNotIn('l2_discard', options, name)

    def test_budget_is_t24s(self):
        """The R = 1 persisting budget of the base is kept (27 MiB at R = 1, none above)."""
        for name in EXPECTED_T26:
            for r in (1, 2, 8, 16, 32):
                with self.subTest(name=name, r=r):
                    self.assertEqual(L2P.config_budget_at(name, B.RUNNER_OPTIONS, r),
                                     L2P.config_budget_at(T24, B.RUNNER_OPTIONS, r))


    def test_names_are_accepted_everywhere(self):
        names = list(EXPECTED_T26)
        for name in names:
            with self.subTest(name=name):
                self.assertIn(name, B.CONFIGS)
                self.assertNotIn(name, B.DEFAULT_CUDA_CONFIGS)
                self.assertTrue(B.uses_graph_encoder(name))
                self.assertEqual(B.concurrent_parts(name), 0)
                self.assertEqual(B.config_layout(name), 'late')
                self.assertEqual(B.single_request_twin(name), name)
                self.assertEqual(B.batch_sweep_configs([name]), [name])
                self.assertEqual(T.check_layout(name), 'late')
                self.assertIn(name, T.sweep_choices())
                self.assertIn(name, E.BATCH_CHOICES)
                self.assertEqual(P.config_kind(name), 'cuda_whole_graph')
                self.assertEqual(P.stage_names_for(name), P.GRAPH_ENCODER_STAGES)
        args = T.parse_args(['--output', 'out/tp.json', '--configs'] + names + ['--reference', T24])
        self.assertEqual(args.configs, names)
        args = E.parse_args(['--device', 'cuda', '--policies', T24, '--batch-size', '8', '--batch-policies'] + names
                            + ['--output', 'unused.json'])
        self.assertEqual(args.batch_policies, names)
        args = P.build_parser().parse_args(['--output-dir', 'unused', '--configs'] + names)
        self.assertEqual(args.configs, names)

    def test_runner_constructor(self):
        for name, mode in MODES.items():
            for r in (1, 8, 32):
                with self.subTest(name=name, r=r):
                    runner = WholeSearchCUDAGraph(None, layout='late', batch_size=r, **B.RUNNER_OPTIONS[name])
                    self.assertEqual(runner.l2_discard, mode)
                    self.assertEqual(runner.rollout_impl, 'fast')
                    self.assertTrue(runner.window_ahead)
                    self.assertTrue(runner.merged_stream)
                    self.assertEqual(runner.l2_persist0, 27 if r == 1 else 0)
        runner = WholeSearchCUDAGraph(None, layout='late', batch_size=8, **B.RUNNER_OPTIONS[T24])
        self.assertIsNone(runner.l2_discard)

    def test_option_checks(self):
        FR.check_l2_discard_options(None, False, False)
        FR.check_l2_discard_options('d4', True, False)
        FR.check_l2_discard_options('all', True, True)
        for bad in ('off', 'D4', True, 1, 'd3'):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    FR.check_l2_discard_options(bad, True, True)
        with self.assertRaisesRegex(ValueError, 'merged_stream'):
            FR.check_l2_discard_options('d4', False, True)
        with self.assertRaisesRegex(ValueError, 'window_ahead'):
            FR.check_l2_discard_options('all', True, False)
        t19_merged = dict(B.RUNNER_OPTIONS[T24], merged_stream=False, l2_discard='d4')
        with self.assertRaisesRegex(ValueError, 'merged_stream'):
            WholeSearchCUDAGraph(None, layout='late', batch_size=8, **t19_merged)
        no_wa = dict(B.RUNNER_OPTIONS[T24], window_ahead=False, slot_share_window=True, l2_discard='all')
        with self.assertRaisesRegex(ValueError, 'window_ahead'):
            WholeSearchCUDAGraph(None, layout='late', batch_size=8, **no_wa)
        z, actions = tree_inputs(2, 2600)
        with torch.inference_mode(), self.assertRaises(ValueError):
            FR.rollout_fast(None, z, actions, 'late', **dict(rollout_options(T24), l2_discard='everything'))


# --------------------------------------------------------------------------------------------------
# Whole-line arithmetic and the op
# --------------------------------------------------------------------------------------------------

def brute_force_lines(start, nbytes):
    """Every 128-byte line [k*128, (k+1)*128) that lies entirely inside [start, start + nbytes), by enumeration."""
    lines = []
    k = start // 128
    while k * 128 < start + nbytes:
        line_start = k * 128
        if line_start >= start and line_start + 128 <= start + nbytes:
            lines.append(line_start)
        k += 1
    return lines


class LineRangeTest(unittest.TestCase):
    def test_examples(self):
        self.assertEqual(L2D.whole_line_range(0, 128), (0, 1))
        self.assertEqual(L2D.whole_line_range(0, 127)[1], 0)        # one byte short of a line
        self.assertEqual(L2D.whole_line_range(64, 128)[1], 0)       # straddles two lines: neither is whole
        self.assertEqual(L2D.whole_line_range(1, 255), (128, 1))    # [1, 256): only [128, 256)
        self.assertEqual(L2D.whole_line_range(128, 384), (128, 3))
        self.assertEqual(L2D.whole_line_range(130, 1000), (256, 6))  # [130, 1130): [256, 1024)
        self.assertEqual(L2D.whole_line_range(4096, 0)[1], 0)
        self.assertEqual(L2D.whole_line_range(4096, -5)[1], 0)

    def test_matches_brute_force(self):
        rng = random.Random(26)
        for _ in range(2000):
            start = rng.randrange(0, 1 << 20)
            nbytes = rng.randrange(0, 3000)
            lines = brute_force_lines(start, nbytes)
            first, count = L2D.whole_line_range(start, nbytes)
            with self.subTest(start=start, nbytes=nbytes):
                self.assertEqual(count, len(lines))
                if count:
                    self.assertEqual(first, lines[0])
                    self.assertEqual(first % 128, 0)
                    self.assertGreaterEqual(first, start)
                    self.assertLessEqual(first + count * 128, start + nbytes)

    def test_tensor_lines(self):
        base = torch.zeros(4096)
        self.assertIsNone(L2D.tensor_lines(base.reshape(64, 64).t()))   # not one byte range
        piece = base[5:3000]
        first, count = L2D.tensor_lines(piece)
        self.assertEqual((first, count), L2D.whole_line_range(piece.data_ptr(), 2995 * 4))
        self.assertEqual(L2D.tensor_lines(base[:0])[1], 0)

    def test_launch_blocks(self):
        self.assertEqual(L2D.launch_blocks(1), 1)
        self.assertEqual(L2D.launch_blocks(L2D.THREADS), 1)
        self.assertEqual(L2D.launch_blocks(L2D.THREADS + 1), 2)
        self.assertEqual(L2D.launch_blocks(10 ** 9), L2D.MAX_BLOCKS)

    def test_build_flags(self):
        L2D.check_build_flags(L2D.CUDA_FLAGS)
        with self.assertRaises(ValueError):
            L2D.check_build_flags(('--use_fast_math',))


class OpTest(unittest.TestCase):
    def test_schema(self):
        """x and after are read-only (no functionalization, no clone), the token is mutated (never dead code)."""
        schema = torch.ops.lewm.l2_discard.default._schema
        mutable = {}
        for argument in schema.arguments:
            mutable[argument.name] = argument.alias_info is not None and argument.alias_info.is_write
        self.assertEqual(mutable, dict(x=False, after=False, token=True))
        self.assertEqual(len(schema.returns), 0)

    def test_cpu_is_a_noop(self):
        x = torch.randn(64, 96)
        before = x.clone()
        L2D.discard(x, [torch.ones(1)], 'test')
        self.assertTrue(torch.equal(x, before))

    def test_after_is_required(self):
        with self.assertRaises(ValueError):
            L2D.discard(torch.zeros(4), [], 'test')

    def test_hooks(self):
        x = torch.randn(64, 96)
        strided = torch.randn(96, 64).t()
        with L2D.spying() as calls, L2D.site_log() as labels, L2D.poison_mode():
            L2D.discard(x, [torch.ones(1)], 'site.a')
            L2D.discard(strided, [torch.ones(1)], 'site.b')
        self.assertTrue(torch.isnan(x).all())
        self.assertTrue(torch.isfinite(strided).all())   # not contiguous: never dropped, never poisoned
        self.assertEqual([label for label, _ in labels], ['site.a', 'site.b'])
        self.assertEqual(calls[0], (x.data_ptr(), x.numel() * 4, (64, 96)))
        self.assertEqual(len(calls), 2)
        # The hooks are off again.
        y = torch.randn(8)
        L2D.discard(y, [torch.ones(1)])
        self.assertTrue(torch.isfinite(y).all())

    def test_prepare_keeps_one_token_per_device(self):
        token = L2D.prepare('cpu')
        self.assertIs(L2D.prepare(CPU), token)
        self.assertEqual(token.device, CPU)
        self.assertFalse(token.is_inference())

    @torch.inference_mode()
    def test_compiled_op_is_kept_and_ordered(self):
        """Under torch.compile (Inductor, CPU) both discards run on every call, on the real buffers and after every
        reader: the poisoned compiled function gives the unpoisoned compiled result."""
        L2D.prepare('cpu')

        def f(a, b, w):
            y = a @ b
            parts = y.chunk(3, -1)
            z = torch.relu(parts[0]) @ w + parts[2]     # views of y read
            L2D.discard(y, [z])
            q = torch.relu(z) * 2.0
            h = q @ w.t()
            L2D.discard(q, [h])
            return h + 1.0

        gen = torch.Generator().manual_seed(2626)
        a = torch.randn(64, 32, generator=gen)
        b = torch.randn(32, 48, generator=gen)
        w = torch.randn(16, 16, generator=gen)
        compiled = torch.compile(f, dynamic=False)
        with L2D.spying() as calls:
            plain = compiled(a, b, w)
        self.assertEqual(len(calls), 2)
        with L2D.spying() as calls, L2D.poison_mode():
            poisoned = compiled(a, b, w)
        self.assertEqual(len(calls), 2)
        self.assertTrue(torch.equal(poisoned, plain))
        self.assertTrue(torch.isfinite(poisoned).all())


# --------------------------------------------------------------------------------------------------
# Rollouts (eager, CPU)
# --------------------------------------------------------------------------------------------------

class RolloutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')
        cls.options = rollout_options(T24)

    def run_rollout(self, z, actions, roots, mode, **changes):
        options = dict(self.options, wide_chunk_roots=roots, l2_discard=mode, **changes)
        return FR.rollout_fast(self.model, z, actions, 'late', **options)

    @torch.inference_mode()
    def test_every_mode_equals_the_reference(self):
        """R = 2 (one group) and R = 8 with g = 4 (two groups): bitwise equal, also with poisoned discards."""
        for r, seed in ((2, 2601), (8, 2602)):
            z, actions = tree_inputs(r, seed)
            ref = self.run_rollout(z, actions, G, None)
            for mode in ('d4', 'all'):
                with self.subTest(r=r, mode=mode):
                    out = self.run_rollout(z, actions, G, mode)
                    self.assertTrue(torch.equal(out, ref))
                    with L2D.poison_mode():
                        poisoned = self.run_rollout(z, actions, G, mode)
                    self.assertTrue(torch.isfinite(poisoned).all())
                    self.assertTrue(torch.equal(poisoned, ref))

    @torch.inference_mode()
    def test_sites_per_mode(self):
        """'d4': only merged stream sites, per root group; 'all': every step and the conditioning. The QKV output is
        dropped only at depths 3-4 (depths 0-2 cache its K|V columns)."""
        r = 8
        groups = r // G
        z, actions = tree_inputs(r, 2603)
        layers = len(self.model.predictor.transformer.layers)
        with L2D.site_log() as d4_labels:
            self.run_rollout(z, actions, G, 'd4')
        counts = label_counts(d4_labels)
        for label in counts:
            self.assertTrue(label.startswith(D4_PREFIXES), label)
        self.assertEqual(counts['d4.qkv'], (layers - 1) * groups)
        self.assertEqual(counts['d4.value'], (layers - 1) * groups)
        self.assertEqual(counts['d4.mlp.hidden'], (layers - 1) * groups)
        self.assertEqual(counts['d4.last.qkv'], groups)
        self.assertEqual(counts['d4.last.value'], groups)
        self.assertEqual(counts['d4.last.mlp.hidden'], groups)
        with L2D.site_log() as all_labels:
            self.run_rollout(z, actions, G, 'all')
        counts = label_counts(all_labels)
        for prefix in ALL_PREFIXES:
            self.assertTrue(any(label.startswith(prefix) for label in counts), prefix)
        for label in counts:
            self.assertTrue(label.startswith(ALL_PREFIXES), label)
            self.assertFalse(label.startswith(('prefix0.qkv', 'wa1.qkv', 'wa2.qkv')), label)
        self.assertEqual(counts['cond.encoder_hidden'], 1)
        self.assertEqual(counts['cond.adaln_input'], 1)
        self.assertEqual(counts['d3.qkv'], layers * groups)
        # 'all' contains every 'd4' site.
        for label, count in label_counts(d4_labels).items():
            self.assertEqual(counts[label], count)

    @torch.inference_mode()
    def test_partials_sites(self):
        """At R = 1 (no chunking; the depth-4 merged rows M = 420 and depth 0 M = 30 are SKF shapes) the K-slice
        partials of to_out and the MLP down projection are dropped too."""
        z, actions = tree_inputs(1, 2604)
        ref = self.run_rollout(z, actions, G, None)
        with L2D.site_log() as labels, L2D.poison_mode():
            out = self.run_rollout(z, actions, G, 'all')
        self.assertTrue(torch.equal(out, ref))
        counts = label_counts(labels)
        for label in ('d4.to_out.partials', 'd4.mlp.partials', 'prefix0.to_out.partials', 'prefix0.mlp.partials'):
            self.assertGreater(counts.get(label, 0), 0, label)

    @torch.inference_mode()
    def test_discarded_ranges_are_fresh(self):
        """No discarded tensor overlaps a model weight / buffer or the rollout inputs (only fresh intermediates). The
        output is not checked: it is made later and may reuse the memory of a tensor freed after its discard."""
        r = 8
        z, actions = tree_inputs(r, 2605)
        with L2D.spying() as calls:
            self.run_rollout(z, actions, G, 'all')
        self.assertGreater(len(calls), 0)
        kept = [tensor_range(z), tensor_range(actions)]
        for tensor in self.model.parameters():
            kept.append(tensor_range(tensor))
        for tensor in self.model.buffers():
            kept.append(tensor_range(tensor))
        for start, nbytes, shape in calls:
            for kept_start, kept_bytes in kept:
                self.assertFalse(ranges_overlap(start, nbytes, kept_start, kept_bytes), shape)

    @torch.inference_mode()
    def test_chunk_conditioning_drops_per_group(self):
        """T21 (chunk_conditioning): each group's conditioning drops its own intermediates; still bitwise."""
        r = 8
        z, actions = tree_inputs(r, 2606)
        ref = self.run_rollout(z, actions, G, None, chunk_conditioning=True)
        with L2D.site_log() as labels, L2D.poison_mode():
            out = self.run_rollout(z, actions, G, 'all', chunk_conditioning=True)
        self.assertTrue(torch.equal(out, ref))
        counts = label_counts(labels)
        # One up-front table (timesteps 0-2) + each group's timestep-3 and timestep-4 rows.
        self.assertEqual(counts['cond.adaln_input'], 1 + 2 * (r // G))

    @torch.inference_mode()
    def test_encoder_with_hidden_is_the_module(self):
        rows = torch.randn(37, 10)
        encoder = self.model.action_encoder
        self.assertTrue(FR.encoder_parts_ok(encoder))
        emb, hidden = FR.encoder_with_hidden(encoder, rows)
        self.assertTrue(torch.equal(emb, encoder(rows.unsqueeze(1))[:, 0]))
        self.assertEqual(tuple(hidden.shape), (37, 1, encoder.embed[0].out_features))


# --------------------------------------------------------------------------------------------------
# The compiled rollout (Inductor on CPU)
# --------------------------------------------------------------------------------------------------

class CompiledRolloutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.model = M.load_model('cpu')

    def graph_breaks(self):
        return sum(torch._dynamo.utils.counters['graph_break'].values())

    @torch.inference_mode()
    def test_compiled_all_at_r8(self):
        """R = 8, g = 4, 'all': every eager site is a call of the compiled rollout, the result is bitwise the plain
        compiled rollout (also poisoned, so Inductor runs every discard after the readers), no extra graph break."""
        torch._dynamo.reset()
        r = 8
        z, actions = tree_inputs(r, 2607)
        plan = O.tree_plan('late', 'cpu', batch_size=r)
        tables = FR.get_conditioning_tables(self.model, plan)
        flat = FR.get_flat_gather(plan)
        chunk_plan = FR.get_chunk_plan(plan, G)
        extra = dict(plan=plan, tables=tables, flat_gather=flat, wide_chunk_roots=G, chunk_plan=chunk_plan,
                     chunk_tables=FR.get_conditioning_tables(self.model, chunk_plan),
                     chunk_flat_gathers=FR.get_group_flat_gathers(flat, r // G))
        options = rollout_options(T24)
        L2D.prepare('cpu')

        def plain_fn(z_in, actions_in):
            return FR.rollout_fast(self.model, z_in, actions_in, 'late', **extra, **options)

        def discard_fn(z_in, actions_in):
            return FR.rollout_fast(self.model, z_in, actions_in, 'late', l2_discard='all', **extra, **options)

        with L2D.site_log() as labels:
            discard_fn(z, actions)
        torch._dynamo.utils.counters.clear()
        plain = torch.compile(plain_fn, dynamic=False)(z, actions)
        plain_breaks = self.graph_breaks()
        torch._dynamo.utils.counters.clear()
        compiled = torch.compile(discard_fn, dynamic=False)
        with L2D.spying() as calls:
            out = compiled(z, actions)
        self.assertEqual(self.graph_breaks(), plain_breaks)
        self.assertEqual(len(calls), len(labels))
        self.assertTrue(torch.equal(out, plain))
        with L2D.spying() as calls, L2D.poison_mode():
            poisoned = compiled(z, actions)
        self.assertEqual(len(calls), len(labels))
        self.assertTrue(torch.isfinite(poisoned).all())
        self.assertTrue(torch.equal(poisoned, plain))


# --------------------------------------------------------------------------------------------------
# Runner build and profile_request stages (CPU)
# --------------------------------------------------------------------------------------------------

class RunnerBuildTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    def build_until_compile(self, name, r):
        """_build with the tuners and torch.compile mocked; FR.rollout_fast and l2_discard.prepare spied.
        Returns (the cem_round given to torch.compile, the kwargs of every eager rollout, the event order)."""
        runner = WholeSearchCUDAGraph(self.model, layout='late', batch_size=r, **B.RUNNER_OPTIONS[name])
        runner.effective_gemm_backends = CUT  # no CUTLASS build on CPU
        compiled = []
        rollouts = []
        events = []
        real_rollout = FR.rollout_fast
        real_prepare = L2D.prepare

        def rollout_spy(*args, **kwargs):
            rollouts.append(kwargs)
            return real_rollout(*args, **kwargs)

        def prepare_spy(device):
            events.append('prepare')
            return real_prepare(device)

        def fake_compile(fn, **kwargs):
            events.append('compile')
            compiled.append(fn)
            raise Stop()

        with (mock.patch.object(LT, 'check_strict_fp32'),
              mock.patch.object(LT, 'tune_shapes', return_value=fake_tune_report()),
              mock.patch.object(LT, 'tune_partials', return_value=fake_tune_report()),
              mock.patch.object(LT, 'summarize_partials', return_value=fake_summary()),
              mock.patch.object(NG, 'tune_narrow', return_value=dict(fake_tune_report())),
              mock.patch.object(NG, 'summarize_narrow', return_value=fake_summary()),
              mock.patch.object(FR, 'rollout_fast', side_effect=rollout_spy),
              mock.patch.object(L2D, 'prepare', side_effect=prepare_spy),
              mock.patch.object(CP.torch, 'compile', side_effect=fake_compile),
              contextlib.redirect_stdout(io.StringIO())):
            with self.assertRaises(Stop):
                runner._build(torch.device('cpu'))
        return compiled[0], rollouts, events

    def test_build_prepares_and_passes_the_option(self):
        """R = 8: the token is made before torch.compile; the recordings run without l2_discard; the compiled round
        passes it to rollout_fast."""
        for name, mode in MODES.items():
            with self.subTest(name=name):
                cem_round, rollouts, events = self.build_until_compile(name, 8)
                self.assertEqual(events, ['prepare', 'compile'])
                self.assertEqual(len(rollouts), 2)   # _tune_gemms, _tune_narrow
                for kwargs in rollouts:
                    self.assertIsNone(kwargs.get('l2_discard'))
                z = torch.zeros(8, 1, 192)
                target = torch.zeros(8, 192)
                mean = torch.zeros(8, 5, 10)
                std = torch.ones(8, 5, 10)
                eps = torch.zeros(8, 300, 5, 10)

                def rollout_stop(*args, **kwargs):
                    raise Stop()

                with torch.inference_mode(), mock.patch.object(FR, 'rollout_fast', side_effect=rollout_stop) as spy:
                    with self.assertRaises(Stop):
                        cem_round(z, target, mean, std, eps)
                self.assertEqual(spy.call_args.kwargs['l2_discard'], mode)

    def test_t24_build_does_not_prepare(self):
        cem_round, rollouts, events = self.build_until_compile(T24, 8)
        self.assertEqual(events, ['compile'])


class StagesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')

    def timed_kwargs(self, name, r):
        """The timed make_stage_fns keyword arguments profile_round_stages passes for `name` (nothing runs)."""
        from test_profile_nested import timed_stage_call
        _, kwargs = timed_stage_call(name, r)
        return kwargs

    def test_profile_request_passes_the_option(self):
        for name, mode in MODES.items():
            with self.subTest(name=name):
                self.assertEqual(self.timed_kwargs(name, 8)['l2_discard'], mode)
        self.assertIsNone(self.timed_kwargs(T24, 8)['l2_discard'])

    @torch.inference_mode()
    def test_stage_chain_equals_without_the_option(self):
        """The eager stage chain of _dca at R = 8 (g = 4) equals T24's bitwise, also poisoned."""
        r = 8
        kwargs = self.timed_kwargs(DCA, r)
        base = dict(kwargs, l2_discard=None)
        gen = torch.Generator().manual_seed(2608)
        z = torch.randn(r, 1, 192, generator=gen)
        target = torch.randn(r, 192, generator=gen)
        mean = torch.zeros(r, 5, 10)
        std = torch.ones(r, 5, 10)
        eps = torch.randn(r, 300, 5, 10, generator=gen)
        fns, _ = P.make_stage_fns(self.model, 'late', False, True, CPU, **base)
        ref = P.run_stage_chain(fns, z, target, mean, std, eps)
        fns, _ = P.make_stage_fns(self.model, 'late', False, True, CPU, **kwargs)
        with L2D.site_log() as labels, L2D.poison_mode():
            out = P.run_stage_chain(fns, z, target, mean, std, eps)
        self.assertGreater(len(labels), 0)
        for got, want in zip(out, ref):
            self.assertTrue(torch.equal(got, want))


# --------------------------------------------------------------------------------------------------
# GPU
# --------------------------------------------------------------------------------------------------

@unittest.skipUnless(torch.cuda.is_available() and os.environ.get('LEWM_CANDIDATE_TESTS') == '1',
                     'needs CUDA and LEWM_CANDIDATE_TESTS=1')
class KernelCudaTest(unittest.TestCase):
    def setUp(self):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        L2D.load_extension()

    def outside_bytes_intact(self, buffer, piece, pattern):
        """The bytes of `buffer` outside piece's whole-line range equal `pattern` (bytes inside are undefined)."""
        first, count = L2D.tensor_lines(piece)
        got = buffer.view(torch.uint8).cpu()
        want = pattern.view(torch.uint8).cpu()
        start = first - buffer.data_ptr()
        end = start + count * L2D.LINE_BYTES
        self.assertGreater(count, 0)
        self.assertTrue(torch.equal(got[:start], want[:start]))
        self.assertTrue(torch.equal(got[end:], want[end:]))

    def test_partial_lines_are_kept(self):
        """A piece starting and ending mid-line: every byte outside its whole lines is intact (its own partial
        lines, the neighbours' bytes), eagerly and inside a captured CUDA graph."""
        device = torch.device('cuda')
        pattern = torch.arange(1 << 16, dtype=torch.float32, device=device)
        for begin, end in ((5, 3000), (1, 31), (32, 65000), (7, 7 + 32 * 5)):
            with self.subTest(begin=begin, end=end):
                buffer = pattern.clone()
                piece = buffer[begin:end]
                piece.mul_(1.0)   # the piece's lines are dirty in L2 now
                L2D.run_discard(piece)
                torch.cuda.synchronize()
                if L2D.tensor_lines(piece)[1] > 0:
                    self.outside_bytes_intact(buffer, piece, pattern)
                else:
                    self.assertTrue(torch.equal(buffer, pattern))
        buffer = pattern.clone()
        piece = buffer[9:40001]
        graph = torch.cuda.CUDAGraph()
        token = L2D.prepare(device)
        with torch.cuda.graph(graph):
            piece.add_(0.0)
            torch.ops.lewm.l2_discard(piece, [buffer[:1]], token)
        for _ in range(3):
            buffer.copy_(pattern)
            graph.replay()
        torch.cuda.synchronize()
        self.outside_bytes_intact(buffer, piece, pattern)


@unittest.skipUnless(torch.cuda.is_available() and os.environ.get('LEWM_CANDIDATE_TESTS') == '1',
                     'needs CUDA and LEWM_CANDIDATE_TESTS=1')
class RunnerCudaTest(unittest.TestCase):
    """_dc4 and _dca vs T24 at R = 8 (whole-search capture + replay)."""

    @classmethod
    def setUpClass(cls):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        cls.model = M.load_model('cuda')
        cls.r = 8
        _, cls.pixels, cls.goals, cls.seeds = B.batch_inputs(12, 47, cls.r)
        cls.base = None

    def t24_result(self):
        """T24's first request (built once per class)."""
        if RunnerCudaTest.base is None:
            RunnerCudaTest.base, _ = self.request(T24)
        return RunnerCudaTest.base

    def request(self, name, poison=False):
        """(first request, second request) of a fresh R = 8 runner of `name` (built in poison mode when asked)."""
        context = contextlib.nullcontext()
        if poison:
            context = L2D.poison_mode()
        with (torch._dynamo.config.patch(recompile_limit=B.BATCH_SWEEP_RECOMPILE_LIMIT),
              mock.patch.dict(B._RUNNER_CACHE, {})):
            B.apply_l2_policy(name, 'cuda', self.r)
            with context:
                runner = B.get_batch_runner(self.model, name, self.r)
                first = runner.request(self.pixels, self.goals, self.seeds)
            second = runner.request(self.pixels, self.goals, self.seeds)
        self.assertIsNotNone(runner._graph)
        return first, second

    def check_equal(self, out, base, label):
        for key in ('actions', 'std', 'cost'):
            diff = float((out[key] - base[key]).abs().max())
            print(f'\n{label} vs T24 R={self.r} {key} max abs diff: {diff:.3e}', flush=True)
            self.assertTrue(torch.equal(out[key], base[key]), f'{label} {key}')

    def test_discard_configs_equal_t24(self):
        base = self.t24_result()
        for name in (DC4, DCA):
            with self.subTest(name=name):
                out, again = self.request(name)
                self.check_equal(out, base, name)
                for key in ('actions', 'std', 'cost'):
                    self.assertTrue(torch.equal(out[key], again[key]), key)   # the replay is deterministic

    def test_poisoned_dca_equals_t24(self):
        """_dca built (traced and captured) in poison mode: every discard fills its tensor with NaN in the captured
        graph. Bitwise T24 means no kernel reads a discarded tensor after its discard."""
        base = self.t24_result()
        out, again = self.request(DCA, poison=True)
        self.check_equal(out, base, DCA + ' (poisoned)')
        self.check_equal(again, base, DCA + ' (poisoned, replay)')


if __name__ == '__main__':
    unittest.main()
