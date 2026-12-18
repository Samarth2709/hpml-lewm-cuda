"""Unit tests for PRECISION_TRACK, config aliases, tighter tree layouts, and adaptive CEM.

Run: cd lewm && python -m pytest test_precision_track.py -q
"""
import sys
from pathlib import Path
import unittest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as B
import model as M
import optimized as O
import precision_track as PT


class PrecisionTrackUnitTests(unittest.TestCase):
    @torch.inference_mode()
    def test_safe_bf16_hoist_merge_uses_one_action_encoding_per_rollout(self):
        spec = PT.PRECISION_CONFIGS['optimized_tree_bf16_safe_hoist_merge']
        self.assertEqual({k: v for k, v in spec.items() if k != 'hoist_merge'},
                         PT.PRECISION_CONFIGS['optimized_tree_bf16_safe'])
        model = PT.get_cast_model(M.load_model('cpu'), 'bf16', keep_head_fp32=True)
        plan = O.tree_plan('late', 'cpu')
        generator = torch.Generator().manual_seed(47)
        actions = plan.materialize(torch.randn(300, 5, 10, generator=generator))
        z = torch.randn(1, 1, 192, generator=generator)
        rows = []
        hook = model.action_encoder.register_forward_pre_hook(lambda _, args: rows.append(args[0].shape))
        try:
            with PT.precision_context('cpu', 'bf16'):
                ref = O.rollout(model, z, actions, layout='late', raw_ops=True, plan=plan)
                self.assertEqual(len(rows), 5)
                rows.clear()
                got = PT.prepare_hoist_merge_rollout(model, 'late', plan)(z, actions)
        finally:
            hook.remove()
        self.assertEqual(rows, [(sum(plan.counts), 1, 10)])
        self.assertEqual(got.shape, ref.shape)
        # Re-batching the BF16 GEMMs can change rounding. Check the operator at BF16 precision.
        self.assertLess(float((got.float() - ref.float()).norm() / ref.float().norm()),
                        torch.finfo(torch.bfloat16).eps)

    def test_config_aliases_resolve_to_valid_configs(self):
        for alias, target in B.CONFIG_ALIASES.items():
            self.assertEqual(B.resolve_config(alias), target)
            self.assertIn(target, B.CONFIGS, f'Alias {alias} points to missing config {target}')
        self.assertEqual(B.resolve_config('baseline'), 'baseline')

    def test_tighter_tree_layouts_valid_ancestry(self):
        for layout in ('l15', 'l15x30', 'l10x20', 'l10x30', 'l20x60'):
            plan = O.TreePlan(layout, 'cpu', batch_size=1)
            self.assertEqual(plan.single_counts[-1], 300)
            samples = torch.randn(300, 5, 10)
            mat = plan.materialize(samples)
            self.assertEqual(tuple(mat.shape), (1, 300, 5, 10))
            # Leaves sharing a depth-0 node must share their depth-0 action exactly
            for node in range(plan.single_counts[0]):
                idx = (plan.leaf_nodes[0] == node).nonzero(as_tuple=True)[0]
                self.assertTrue((mat[0, idx, 0] == mat[0, idx[0], 0]).all())

    def test_solve_adaptive_matches_model_solve_at_full_budget(self):
        def fake_cost(cands):
            return cands.square().sum(dim=(-2, -1))
        ref = M.solve(fake_cost, seed=42, device='cpu', plan=None)
        got = PT.solve_adaptive(fake_cost, seed=42, device='cpu', plan=None,
                                max_rounds=M.ROUNDS, min_rounds=M.ROUNDS)
        self.assertEqual(got['rounds_run'], M.ROUNDS)
        self.assertTrue(torch.equal(ref['actions'], got['actions']))
        self.assertTrue(torch.equal(ref['std'], got['std']))

    def test_solve_adaptive_early_stops_when_converged(self):
        def easy_cost(cands):
            return (cands - 0.1).square().sum(dim=(-2, -1))
        got = PT.solve_adaptive(easy_cost, seed=42, device='cpu', plan=None,
                                max_rounds=30, min_rounds=5, std_tol=0.5, mean_tol=0.5)
        self.assertLess(got['rounds_run'], 30)
        self.assertGreaterEqual(got['rounds_run'], 5)

    def test_precision_context_restores_flags(self):
        with PT.precision_context('cpu', 'fp32'):
            pass
        with PT.precision_context('cpu', 'tf32'):
            pass
        with PT.precision_context('cpu', 'bf16'):
            self.assertTrue(torch.is_autocast_enabled('cpu'))
        self.assertFalse(torch.is_autocast_enabled('cpu'))

    def test_get_cast_model_keeps_norms_fp32(self):
        m = torch.nn.Sequential(
            torch.nn.Linear(8, 8),
            torch.nn.LayerNorm(8),
            torch.nn.BatchNorm1d(8),
        ).eval()
        mc = PT.get_cast_model(m, 'bf16')
        self.assertEqual(mc[0].weight.dtype, torch.bfloat16)
        self.assertEqual(mc[1].weight.dtype, torch.float32)
        self.assertEqual(mc[2].weight.dtype, torch.float32)
        # Original model stays untouched FP32
        self.assertEqual(m[0].weight.dtype, torch.float32)

    def test_keep_head_fp32_preserves_action_encoder_and_pred_proj(self):
        class Dummy(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.action_encoder = torch.nn.Linear(4, 4)
                self.predictor = torch.nn.Linear(4, 4)
                self.pred_proj = torch.nn.Linear(4, 4)
        m = Dummy().eval()
        mc = PT.get_cast_model(m, 'bf16', keep_head_fp32=True)
        self.assertEqual(mc.action_encoder.weight.dtype, torch.float32)
        self.assertEqual(mc.pred_proj.weight.dtype, torch.float32)
        self.assertEqual(mc.predictor.weight.dtype, torch.bfloat16)


if __name__ == '__main__':
    unittest.main()
