"""Unit and integration tests for the opt-in XPU graph with fused kernels.

Run: cd lewm && python -m pytest test_bf16_xpu_fused.py -q
"""
from pathlib import Path
import sys
from unittest.mock import Mock, patch

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as B
import model as M
import optimized as O
import precision_track as PT

requires_xpu = pytest.mark.skipif(not hasattr(torch, 'xpu') or not torch.xpu.is_available(),
                                  reason='No XPU')


def test_fused_policy_is_opt_in_and_xpu_only():
    assert B.BF16_XPU_FUSED not in B.CONFIG_ALIASES.values()
    assert B.CONFIGS[B.BF16_XPU_FUSED] == B.CONFIGS[B.BF16_XPU_GRAPH]
    assert B.CONFIGS[B.BF16_XPU_FUSED][1] == dict(
        precision='bf16', layout='late', keep_head_fp32=True, hoist_merge=True)
    assert (M.ROUNDS, M.CANDIDATES, M.ELITES, M.HORIZON, M.ACTION_DIM) == (30, 300, 30, 5, 10)
    for device in ['cpu', 'cuda', 'mps']:
        fake = Mock()
        fake.parameters.side_effect = lambda: iter([Mock(device=torch.device(device))])
        with pytest.raises(ValueError, match='does not support'):
            B.get_precision_runner(fake, B.BF16_XPU_FUSED)


def test_parent_and_fused_search_runners_are_separate():
    fake = Mock()
    fake.parameters.side_effect = lambda: iter([Mock(device=torch.device('xpu:0'))])
    with patch.dict(B._RUNNER_CACHE, {}, clear=True), patch('bf16_replay.EncoderGraph'), \
            patch('bf16_replay.XPUReplaySearch', side_effect=[Mock(), Mock()]) as search:
        first = B.get_precision_runner(fake, B.BF16_XPU_FUSED)
        parent = B.get_precision_runner(fake, B.BF16_XPU_GRAPH)
        assert first.search is not parent.search
        assert first is B.get_precision_runner(fake, B.BF16_XPU_FUSED)
        assert B.get_precision_runner(fake, B.BF16_ENCODER_GRAPH).search is None
        assert [call.kwargs for call in search.call_args_list] == [{'fused': True}, {'fused': False}]


@requires_xpu
@torch.inference_mode()
@pytest.mark.parametrize('tokens', [1, 2, 3])
def test_pointwise_strided_rows_preserve_bf16_rounding(tokens):
    import bf16_xpu_fused as F
    gen = torch.Generator().manual_seed(948 + tokens)
    # Pitched modulation and gated values, including a final-position slice.
    x = torch.randn(30, 3, 192, generator=gen).to('xpu')
    factors = torch.randn(30, 3, 6, 192, generator=gen).to('xpu', torch.bfloat16)
    x = x[:, -1:] if tokens == 1 else x[:, :tokens].contiguous()
    a, b = (z[:, -1:] if tokens == 1 else z[:, :tokens].clone(memory_format=torch.contiguous_format)
            for z in (factors[:, :, 1], factors[:, :, 5]))
    with PT.precision_context(torch.device('xpu'), 'bf16'):
        assert torch.equal(F.modulation(x, a, b), O.modulation(x, a, b))
        assert torch.equal(F.residual(x, a, b), O.residual(x, a, b))
        with pytest.raises(ValueError):
            F.residual(x, a.float(), b)


@requires_xpu
@torch.inference_mode()
@pytest.mark.parametrize('queries,keys', [(1, 2), (1, 3), (2, 2), (3, 3)])
def test_value_reduction_matches_explicit_attention(queries, keys):
    import bf16_xpu_fused as F
    gen = torch.Generator().manual_seed(710 + keys + queries)
    data = torch.randn(7, keys, 3, 16, 64, generator=gen).to('xpu', torch.bfloat16)
    q, k, v = data.permute(2, 0, 3, 1, 4).unbind(0)
    q = q[:, :, -queries:]
    mask = O.attention_mask(queries, keys, q.device, queries > 1)
    with PT.precision_context(q.device, 'bf16'):
        expected = O.explicit_attention(q, k, v, mask)
        assert torch.equal(F.attention(q, k, v, mask), expected)


@requires_xpu
@torch.inference_mode()
def test_child_kernel_reads_nontrivial_ancestry():
    import bf16_xpu_fused as F
    gen = torch.Generator().manual_seed(9001)
    inputs = torch.randn(13, 3, 16, 64, generator=gen).to('xpu', torch.bfloat16)
    parent = torch.tensor([2, 1, 0, 2, 1, 0, 1], device='xpu')
    _, kp, vp = inputs[:6].reshape(3, 2, 3, 16, 64).permute(2, 0, 3, 1, 4).unbind(0)
    q, k, v = inputs[6:, None].permute(2, 0, 3, 1, 4).unbind(0)
    ka = torch.cat((kp.index_select(0, parent), k), dim=2)
    va = torch.cat((vp.index_select(0, parent), v), dim=2)
    with PT.precision_context(q.device, 'bf16'):
        assert torch.equal(F._products(q, kp, k, parent), q.unsqueeze(-2) * ka.unsqueeze(-3))
        expected = O.single_query_attention(q, ka, va, O.explicit_attention)
        assert torch.equal(F.child_attention(q, kp, vp, k, v, parent), expected)


@requires_xpu
@torch.inference_mode()
def test_replay_refreshes_inputs_seeds_and_owns_outputs():
    model = M.load_model('xpu')
    a, b = M.image_pair(12), M.image_pair(6)
    snapshots = []
    try:
        for pair, seed in [(a, 47), (b, 42), ((b[0], a[1]), 19), (a, 1203), (a, 47)]:
            new = B.run(model, pair, seed, B.BF16_XPU_FUSED)
            old = B.run(model, pair, seed, B.BF16_XPU_GRAPH)
            assert new['rounds_run'] == old['rounds_run'] == 30
            for field in ('actions', 'std', 'cost'):
                assert torch.equal(new[field], old[field])
                assert torch.isfinite(new[field]).all()
                snapshots.append((new[field], new[field].clone()))
        assert all(torch.equal(value, frozen) for value, frozen in snapshots)
    finally:
        B.drop_model_runners(model)
