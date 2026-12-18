"""Regression tests for fixed-buffer encoder and search replay.

Run: cd lewm && python -m pytest test_bf16_replay.py -q
"""
from pathlib import Path
import sys
from unittest.mock import Mock, patch

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as B
from bf16_replay import EncoderGraph
import model as M
import precision_track as PT


def test_registry_keeps_parent_and_budget():
    parent = B.CONFIGS[B.HOIST_SERVING_POLICY]
    assert parent[0] == 'precision_track'
    for name in (B.BF16_ENCODER_GRAPH, B.BF16_XPU_GRAPH):
        assert B.CONFIGS[name][1] == parent[1]
        assert B.CONFIGS[name][1].get('max_rounds', M.ROUNDS) == 30
        assert name not in B.CONFIG_ALIASES.values()
        with pytest.raises(ValueError, match='does not support cpu'):
            B.get_precision_runner(torch.nn.Linear(1, 1), name)


def test_cuda_dispatch_shares_the_existing_search_in_either_build_order():
    # Check runner ownership without requiring a CUDA driver.
    model = Mock()
    param = Mock(device=torch.device('cuda:0'))
    model.parameters.side_effect = lambda: iter([param])
    with patch.dict(B._RUNNER_CACHE, {}, clear=True), patch('bf16_replay.EncoderGraph'):
        for names in ((B.HOIST_SERVING_POLICY, B.BF16_ENCODER_GRAPH),
                      (B.BF16_ENCODER_GRAPH, B.HOIST_SERVING_POLICY)):
            B._RUNNER_CACHE.clear()
            runners = {name: B.get_precision_runner(model, name) for name in names}
            assert runners[B.BF16_ENCODER_GRAPH].search is runners[B.HOIST_SERVING_POLICY]
            assert runners[B.HOIST_SERVING_POLICY].hoist_merge
            assert runners[B.HOIST_SERVING_POLICY].keep_head_fp32
            with pytest.raises(ValueError, match='does not support cuda'):
                B.get_precision_runner(model, B.BF16_XPU_GRAPH)


def test_invalid_input_cannot_broadcast_into_replay_buffers():
    encoder = EncoderGraph.__new__(EncoderGraph)
    encoder.images = torch.empty(2, 1, 3, 224, 224)
    frame = torch.zeros(1, 1, 3, 224, 224)
    for bad in (frame[0], frame[:, :, :, :1], frame.double(), None):
        with pytest.raises(ValueError, match='pixels'):
            encoder(bad, frame)
        with pytest.raises(ValueError, match='goal'):
            encoder(frame, bad)


@pytest.mark.parametrize('device', ['cuda', 'xpu'])
@torch.inference_mode()
def test_replay_refreshes_images_seeds_and_returns_owned_plans(device):
    if not torch.get_device_module(device).is_available():
        pytest.skip(f'No {device} device')
    model = M.load_model(device)
    first, second = M.image_pair(12), M.image_pair(6)
    configs = [B.BF16_ENCODER_GRAPH]
    if device == 'xpu':
        configs.append(B.BF16_XPU_GRAPH)
    with PT.benchmark_reference_precision(device):
        held = {}
        for index, (pair, seed) in enumerate(((first, 47), (second, 42),
                                              ((first[0], second[1]), 47), (first, 47))):
            expected = B.run(model, pair, seed, B.HOIST_SERVING_POLICY)
            for config in configs:
                out = B.run(model, pair, seed, config)
                assert out['rounds_run'] == expected['rounds_run'] == 30
                for key in ('actions', 'std', 'cost'):
                    assert torch.isfinite(out[key]).all()
                    assert torch.equal(out[key], expected[key])
                    if index == 0:
                        held[config, key] = (out[key], out[key].clone())
                    original, snapshot = held[config, key]
                    assert torch.equal(original, snapshot)
                runner = B.get_precision_runner(model, config)
                assert runner.encoder.graph is not None
                if device == 'cuda':
                    assert runner.used_compile
    B.drop_model_runners(model)
