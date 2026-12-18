"""Tests for profile_request's nested stage state when the cache is a dict (CPU only).

With window_ahead (I38) the cache passed from depth 1 to depth 3 is a dict ('prefix' / 'slot0' / 'slot1').
  - clone_nested / copy_nested handle dicts inside tuples and lists, and raise a clear TypeError for other keys;
  - the T19 config's timed stage functions at R = 2 run the same step per depth as rollout_fast, and the same
    round as the runner's fused round within 1e-5;
  - the stage capture code, run eagerly, clones and copies the dict caches and passes the stage check.
CUDA graphs, torch.compile and the CUDA kernels are tested on the GPU only (profile_request.py --mode stages).

Run: cd lewm && python -m unittest test_profile_nested -v
"""
import contextlib
import types
import unittest
from unittest import mock

import torch

import benchmark as B
import fast_rollout as FR
import model as M
import optimized as O
import profile_request as P

T19_WA = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa'
R = 2
CLOSE = dict(rtol=1e-5, atol=1e-5)
CPU = torch.device('cpu')
# fast_rollout's step functions (each one is called as step(model, x, ...)).
STEP_NAMES = ('fast_prefix_step', 'kernel_prefix_step', 'window_ahead_prefix_step', 'window_ahead_slot2_step',
              'fast_merged_stream_step', 'fast_merged_shared_window_step', 'fast_shared_window_step',
              'fast_slot_window_step', 'fast_window_step')


class Stop(Exception):
    pass


# --------------------------------------------------------------------------------------------------
# clone_nested / copy_nested
# --------------------------------------------------------------------------------------------------

def i38_state(seed):
    """A depth-2 stage output of the I38 shape: (x, {'prefix': None, 'slot0': [...], 'slot1': [...]}, pred), and a
    depth-1 cache dict with (first, second) pairs under 'prefix'."""
    gen = torch.Generator().manual_seed(seed)
    slot0 = [torch.randn(4, 1, 6, generator=gen), torch.randn(4, 1, 6, generator=gen)]
    slot1 = [torch.randn(8, 1, 6, generator=gen), torch.randn(8, 1, 6, generator=gen)]
    pairs = [(torch.randn(4, 1, 6, generator=gen), torch.randn(4, 1, 6, generator=gen))]
    depth2 = (torch.randn(8, 3, 6, generator=gen), {'prefix': None, 'slot0': slot0, 'slot1': slot1},
              torch.randn(8, 1, 6, generator=gen))
    depth1 = (torch.randn(4, 2, 6, generator=gen), {'prefix': pairs, 'slot0': [t.clone() for t in slot0]},
              torch.randn(4, 1, 6, generator=gen))
    return depth1, depth2


def all_tensors(obj):
    """Every tensor of a nested None / tensor / tuple / list / dict, in walk order."""
    if obj is None:
        return []
    if isinstance(obj, torch.Tensor):
        return [obj]
    if isinstance(obj, dict):
        values = list(obj.values())
    else:
        values = list(obj)
    out = []
    for value in values:
        out.extend(all_tensors(value))
    return out


class CloneNestedTest(unittest.TestCase):
    def test_dict_inside_tuple(self):
        """A dict inside a tuple: same keys and key order, None stays None, new tensors with equal values."""
        for state in i38_state(1):
            with self.subTest(keys=sorted(state[1])):
                copy = P.clone_nested(state)
                self.assertIsInstance(copy, tuple)
                self.assertIsInstance(copy[1], dict)
                self.assertEqual(list(copy[1]), list(state[1]))
                for key in state[1]:
                    if state[1][key] is None:
                        self.assertIsNone(copy[1][key])
                    else:
                        self.assertIsInstance(copy[1][key], list)
                old = all_tensors(state)
                new = all_tensors(copy)
                self.assertEqual(len(new), len(old))
                for a, b in zip(new, old):
                    self.assertIsNot(a, b)
                    self.assertNotEqual(a.data_ptr(), b.data_ptr())
                    self.assertTrue(torch.equal(a, b))
                # The clone is independent of the original.
                new[1].add_(1.0)
                self.assertFalse(torch.equal(new[1], old[1]))

    def test_key_order_is_kept(self):
        obj = {'slot1': torch.ones(2), 'prefix': None, 'slot0': [torch.zeros(2)]}
        self.assertEqual(list(P.clone_nested(obj)), ['slot1', 'prefix', 'slot0'])

    def test_old_types_unchanged(self):
        self.assertIsNone(P.clone_nested(None))
        t = torch.arange(3.0)
        c = P.clone_nested(t)
        self.assertIsNot(c, t)
        self.assertTrue(torch.equal(c, t))
        mixed = (t, [t, (t, None)])
        c = P.clone_nested(mixed)
        self.assertIsInstance(c, tuple)
        self.assertIsInstance(c[1], list)
        self.assertIsInstance(c[1][1], tuple)
        self.assertIsNone(c[1][1][1])
        with self.assertRaisesRegex(TypeError, 'clone_nested: unsupported type int'):
            P.clone_nested((t, 3))
        with self.assertRaisesRegex(TypeError, 'clone_nested: unsupported type str'):
            P.clone_nested({'a': 'text'})


class CopyNestedTest(unittest.TestCase):
    def test_copy_writes_into_dst(self):
        """copy_nested writes the source values into dst's own tensors (dicts inside tuples, pairs inside lists)."""
        for src in i38_state(2):
            with self.subTest(keys=sorted(src[1])):
                dst = P.clone_nested(src)
                for tensor in all_tensors(dst):
                    tensor.zero_()
                before = all_tensors(dst)
                P.copy_nested(dst, src)
                after = all_tensors(dst)
                for a, b, s in zip(after, before, all_tensors(src)):
                    self.assertIs(a, b)  # same tensor objects: written in place
                    self.assertTrue(torch.equal(a, s))

    def test_copy_matches_by_key(self):
        """A source dict with another insertion order is copied key by key (dst's key order)."""
        dst = {'a': torch.zeros(2), 'b': torch.zeros(3)}
        src = {'b': torch.full((3,), 2.0), 'a': torch.full((2,), 1.0)}
        P.copy_nested(dst, src)
        self.assertTrue(torch.equal(dst['a'], src['a']))
        self.assertTrue(torch.equal(dst['b'], src['b']))
        self.assertEqual(list(dst), ['a', 'b'])

    def test_mismatched_keys_raise(self):
        _, depth2 = i38_state(3)
        dst = P.clone_nested(depth2)
        src = P.clone_nested(depth2)
        del src[1]['slot1']
        with self.assertRaisesRegex(TypeError, r"dict keys differ \(missing in src: \['slot1'\], extra in src: \[\]"):
            P.copy_nested(dst, src)
        src[1]['other'] = None
        with self.assertRaisesRegex(TypeError, r"missing in src: \['slot1'\], extra in src: \['other'\]"):
            P.copy_nested(dst, src)
        # A dict against a list, or a None value against a list value, is a structure error.
        with self.assertRaisesRegex(TypeError, 'structures differ \\(dict vs list\\)'):
            P.copy_nested({'slot0': []}, [])
        bad = P.clone_nested(depth2)
        bad[1]['prefix'] = [torch.zeros(1)]
        with self.assertRaisesRegex(TypeError, 'structures differ \\(NoneType vs list\\)'):
            P.copy_nested(dst, bad)

    def test_old_types_unchanged(self):
        P.copy_nested(None, None)
        dst = (torch.zeros(2), [torch.zeros(3), None])
        src = (torch.ones(2), (torch.ones(3), None))  # a tuple may still fill a list of the same length
        P.copy_nested(dst, src)
        self.assertTrue(torch.equal(dst[0], src[0]))
        self.assertTrue(torch.equal(dst[1][0], src[1][0]))
        with self.assertRaisesRegex(TypeError, 'structures differ \\(list vs list\\)'):
            P.copy_nested([torch.zeros(1)], [torch.zeros(1), torch.zeros(1)])
        with self.assertRaisesRegex(TypeError, 'structures differ \\(Tensor vs NoneType\\)'):
            P.copy_nested(torch.zeros(1), None)


# --------------------------------------------------------------------------------------------------
# The T19 (window_ahead) stage functions and the stage capture machinery, eagerly on CPU
# --------------------------------------------------------------------------------------------------

def timed_stage_call(name, r):
    """(positional args, keyword args) of the timed make_stage_fns call that profile_round_stages makes for `name`
    at batch size r (the runner, inputs and the eager FLOP split are mocked; nothing runs)."""
    calls = []

    def fake_make_stage_fns(*args, **kwargs):
        calls.append((args, kwargs))
        if len(calls) == 2:
            raise Stop()
        return {}, None

    runner = types.SimpleNamespace(_graph=object(), lt_report=None, request=lambda *a: None)
    args = types.SimpleNamespace(scene=12, seed=47, repeats=1, bootstrap_resamples=10, batch_size=r)
    seeds = list(range(47, 47 + r))
    with (mock.patch.object(P, 'model_device', return_value=CPU),
          mock.patch.object(B, 'batch_inputs', return_value=(None, None, None, seeds)),
          mock.patch.object(B, 'get_runner', return_value=runner),
          mock.patch.object(B, 'apply_l2_policy'),
          mock.patch.object(P, 'batch_round_inputs', return_value={}),
          mock.patch.object(P, 'make_stage_fns', side_effect=fake_make_stage_fns)):
        try:
            P.profile_round_stages(args, None, name)
        except Stop:
            pass
    if len(calls) != 2:
        raise AssertionError(f'expected 2 make_stage_fns calls, got {len(calls)}')
    return calls[1]


def round_inputs(r, seed, first_round):
    """Random round inputs: z [r, 1, 192], target [r, 192], mean / std [r, 5, 10], eps [r, 300, 5, 10]."""
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn(r, 1, 192, generator=gen)
    target = torch.randn(r, 192, generator=gen)
    eps = torch.randn(r, M.CANDIDATES, M.HORIZON, M.ACTION_DIM, generator=gen)
    if first_round:
        mean = torch.zeros(r, M.HORIZON, M.ACTION_DIM)
        std = torch.ones(r, M.HORIZON, M.ACTION_DIM)
    else:
        mean = 0.3 * torch.randn(r, M.HORIZON, M.ACTION_DIM, generator=gen)
        std = 0.5 + torch.rand(r, M.HORIZON, M.ACTION_DIM, generator=gen)
    return dict(z=z, target=target, mean=mean, std=std, eps=eps)


@contextlib.contextmanager
def recorded_steps():
    """Patch every fast_rollout step function with a spy; yields the list of (step name, rows of x) in call order."""
    calls = []

    def make_spy(step_name, real):
        def spy(model, x, *args, **kwargs):
            calls.append((step_name, x.shape[0]))
            return real(model, x, *args, **kwargs)
        return spy

    with contextlib.ExitStack() as stack:
        for step_name in STEP_NAMES:
            real = getattr(FR, step_name)
            stack.enter_context(mock.patch.object(FR, step_name, side_effect=make_spy(step_name, real)))
        yield calls


def eager_capture(self, device):
    """StageRun._capture without a CUDA graph: one eager call (self.graph stays None, so run() calls fn again)."""
    return self.fn(*self.args)


class WindowAheadStagesTest(unittest.TestCase):
    """The T19 '_as_wa' config's timed stages at R = 2 vs rollout_fast and the runner's round (eager, CPU)."""

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.model = M.load_model('cpu')
        args, kwargs = timed_stage_call(T19_WA, R)
        cls.config_args = args[1:4]  # layout, use_cuda_attn, use_shared_window
        cls.stage_kwargs = kwargs

    def make_fns(self, **changes):
        kwargs = dict(self.stage_kwargs, **changes)
        layout, use_cuda_attn, use_shared_window = self.config_args
        return P.make_stage_fns(self.model, layout, use_cuda_attn, use_shared_window, CPU, **kwargs)

    def rollout_options(self, **changes):
        """rollout_fast keyword arguments of the same options (the runner's cem_round passes these)."""
        options = dict(self.stage_kwargs, **changes)
        del options['batch_size']
        _, use_cuda_attn, use_shared_window = self.config_args
        options['use_cuda_attn'] = use_cuda_attn
        options['use_shared_window'] = use_shared_window
        return options

    def fused_round(self, inputs, **changes):
        """cuda_planner's cem_round (the stage check's full_round_fused), eagerly: rollout_fast then the refit."""
        layout = self.config_args[0]
        mean = inputs['mean']
        std = inputs['std']
        candidates = inputs['eps'] * std.unsqueeze(1) + mean.unsqueeze(1)
        candidates = torch.cat((mean.unsqueeze(1), candidates[:, 1:]), dim=1)
        plan = O.tree_plan(layout, 'cpu', batch_size=R)
        candidates = plan.materialize(candidates)
        pred = FR.rollout_fast(self.model, inputs['z'], candidates, layout, **self.rollout_options(**changes))
        costs = (pred - inputs['target'][:, None]).square().sum(-1)
        vals, idx = torch.topk(costs, k=M.ELITES, dim=1, largest=False)
        batch_idx = torch.arange(R).unsqueeze(1).expand(-1, M.ELITES)
        elites = candidates[batch_idx, idx]
        return (elites.mean(dim=1), elites.std(dim=1), vals), pred

    def assert_round_close(self, got, want):
        for key, a, b in zip(('mean', 'std', 'vals'), got, want):
            with self.subTest(output=key):
                torch.testing.assert_close(a, b, **CLOSE)

    def test_profile_passes_the_t19_options(self):
        """profile_round_stages gives the timed stages every T19 option, window_ahead included."""
        self.assertEqual(self.config_args, ('late', False, True))
        kwargs = self.stage_kwargs
        self.assertTrue(kwargs['window_ahead'])
        self.assertFalse(kwargs['slot_share_window'])
        self.assertEqual(kwargs['batch_size'], R)
        options = B.RUNNER_OPTIONS[T19_WA]
        for key in ('hoist_conditioning', 'attn_impl', 'd0_shortcut', 'kv_slots', 'd2_three_part', 'flat_mod_gather',
                    'merged_stream', 'gemm_impl', 'lt_nocopy', 'splitk_fuse', 'narrow_gemm', 'narrow_rows',
                    'side_norm', 'fuse_partials', 'merge_shared_window', 'wide_chunk_roots', 'wide_chunk_min_depth'):
            with self.subTest(option=key):
                self.assertEqual(kwargs[key], options[key])

    @torch.inference_mode()
    def test_same_steps_per_depth_as_rollout_fast(self):
        """The stages run the same step function per depth as rollout_fast; the cache from depth 1 to depth 3 is the
        I38 dict; the prediction is the same within 1e-5."""
        inputs = round_inputs(R, 1, first_round=True)
        fns, plan = self.make_fns()
        candidates = fns['sample'](inputs['mean'], inputs['std'], inputs['eps'])
        with recorded_steps() as want_steps:
            ref = FR.rollout_fast(self.model, inputs['z'], candidates, 'late', **self.rollout_options())
        with recorded_steps() as stage_steps:
            mods = fns['conditioning'](candidates)
            x, cache, pred = fns['depth0'](inputs['z'], candidates, mods)
            cache_keys = []
            for depth in range(1, 5):
                x, cache, pred = fns[f'depth{depth}'](x, cache, candidates, mods)
                if isinstance(cache, dict):
                    cache_keys.append(list(cache))
                else:
                    cache_keys.append(cache)
        counts = [int(count) for count in plan.counts]
        expected = [('fast_prefix_step', counts[0]), ('window_ahead_prefix_step', counts[1]),
                    ('window_ahead_prefix_step', counts[2]), ('window_ahead_slot2_step', counts[3]),
                    ('fast_merged_stream_step', counts[3])]
        self.assertEqual(want_steps, expected)
        self.assertEqual(stage_steps, want_steps)
        self.assertEqual(cache_keys, [['prefix', 'slot0'], ['prefix', 'slot0', 'slot1'], None, None])
        torch.testing.assert_close(pred.reshape(R, M.CANDIDATES, -1), ref, **CLOSE)

    @torch.inference_mode()
    def test_stage_chain_matches_fused_round(self):
        """run_stage_chain (what staged_one_graph captures) gives the runner's round within 1e-5, with and without
        root-group chunking (g = 1: two groups, from depth 3 and from depth 0, so the I38 dict is sliced per group)."""
        inputs = round_inputs(R, 2, first_round=True)
        for changes in ({}, dict(wide_chunk_roots=1), dict(wide_chunk_roots=1, wide_chunk_min_depth=0)):
            with self.subTest(**changes):
                fns, _ = self.make_fns(**changes)
                out = P.run_stage_chain(fns, inputs['z'], inputs['target'], inputs['mean'], inputs['std'],
                                        inputs['eps'])
                want, _ = self.fused_round(inputs, **changes)
                self.assert_round_close(out, want)

    @torch.inference_mode()
    def test_capture_and_replay_chain(self):
        """capture_stage_graphs + make_replay_chain with eager stage runs: the dict caches are cloned into the next
        depth's inputs and copied there on every replay; the replayed chain passes the stage check, also after new
        round inputs are written into the static inputs (so every link, the I38 dicts included, really copies)."""
        for changes in ({}, dict(wide_chunk_roots=1, wide_chunk_min_depth=0)):
            with self.subTest(**changes):
                fns, _ = self.make_fns(**changes)
                inputs = round_inputs(R, 3, first_round=True)
                with mock.patch.object(P.StageRun, '_capture', eager_capture):
                    runs, links = P.capture_stage_graphs(fns, inputs, CPU)
                self.assertEqual([stage for stage, _ in links], P.stage_order_for(fns))
                destinations = dict(links)
                self.assertEqual(list(destinations['depth1'][1]), ['prefix', 'slot0'])
                self.assertEqual(list(destinations['depth2'][1]), ['prefix', 'slot0', 'slot1'])
                self.assertIsNone(destinations['depth3'][1])
                for run in runs.values():
                    self.assertIsNone(run.capture_error)
                replay_chain = P.make_replay_chain(runs, links)
                want, _ = self.fused_round(inputs, **changes)
                staged = replay_chain()
                self.assert_round_close(staged, want)

                # Round 1 inputs written into the same static input tensors.
                new_inputs = round_inputs(R, 4, first_round=False)
                for key, value in new_inputs.items():
                    inputs[key].copy_(value)
                want, _ = self.fused_round(new_inputs, **changes)
                staged = replay_chain()
                one = P.run_stage_chain(fns, inputs['z'], inputs['target'], inputs['mean'], inputs['std'],
                                        inputs['eps'])
                check = P.stage_check(staged, one, one, want)
                self.assertTrue(check['staged_chain_within_tolerance'], check)
                self.assert_round_close(staged, want)


if __name__ == '__main__':
    unittest.main()
