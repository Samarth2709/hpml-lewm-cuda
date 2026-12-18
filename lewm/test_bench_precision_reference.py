"""Standalone precision benchmarks must protect and record their eager CUDA reference.

Run: cd lewm && python -m pytest test_bench_precision_reference.py -q
"""
import json
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_precision_cuda as cuda_bench
import bench_precision_mps as portable_bench
import precision_track as PT


def tf32_flags():
    return (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)


@pytest.fixture
def permissive_cuda_defaults():
    previous = torch.backends.cudnn.benchmark
    with PT.precision_context('cuda', 'tf32'):
        try:
            torch.backends.cudnn.benchmark = True
            yield
        finally:
            torch.backends.cudnn.benchmark = previous


@pytest.mark.parametrize('entrypoint', [cuda_bench, portable_bench])
def test_standalone_cuda_reference_and_labeled_tf32(entrypoint, monkeypatch, tmp_path, permissive_cuda_defaults):
    monkeypatch.delenv('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE', raising=False)
    monkeypatch.delenv('NVIDIA_TF32_OVERRIDE', raising=False)
    monkeypatch.setattr(torch.cuda, 'set_device', lambda device: None)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda device: None)
    monkeypatch.setattr(cuda_bench, 'gpu_metadata', lambda device: dict(
        gpu_name='test', compute_capability='8.6', vram_gb=12, torch='test', cuda='test'))
    monkeypatch.setattr(entrypoint.M, 'image_pair', lambda scene: (None, None))

    def load_model(device):
        assert tf32_flags() == (False, False)
        return object()

    def run(model, pair, seed, config):
        assert tf32_flags() == (False, False)
        if config == 'baseline_tf32':
            with PT.precision_context('cuda', entrypoint.B.CONFIGS[config][1]['precision']):
                assert tf32_flags() == (True, True)
            assert tf32_flags() == (False, False)
        value = float(config == 'baseline_tf32')
        return dict(actions=torch.full((1, 5, 10), value), std=torch.ones(1, 5, 10),
                    cost=torch.full((1,), 2 * value))

    monkeypatch.setattr(entrypoint.M, 'load_model', load_model)
    monkeypatch.setattr(entrypoint.B, 'run', run)
    out = tmp_path / 'bench.json'
    monkeypatch.setattr(sys, 'argv', ['bench', '--device', 'cuda:0', '--configs', 'baseline',
                                      'baseline_tf32', '--warmups', '1', '--repeats', '1', '--out', str(out)])
    entrypoint.main()
    if entrypoint is cuda_bench:
        result = json.loads(out.read_text())['results']['baseline_tf32']
        assert result['max_abs_diff_vs_reference'] == {'actions': 1.0, 'std': 0.0, 'cost': 2.0}
    settings = json.loads(out.read_text())['reference_precision']
    assert settings == dict(device_type='cuda', autocast_enabled=False, cuda_matmul_allow_tf32=False,
                            cudnn_allow_tf32=False, cudnn_benchmark=False,
                            TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=None, NVIDIA_TF32_OVERRIDE=None)
    assert tf32_flags() == (True, True)
    assert torch.backends.cudnn.benchmark


def test_forced_tf32_cannot_be_recorded_as_strict(monkeypatch):
    monkeypatch.setenv('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE', '1')
    with pytest.raises(ValueError, match='TORCH_ALLOW_TF32_CUBLAS_OVERRIDE'):
        with PT.benchmark_reference_precision('cuda'):
            pytest.fail('Benchmark accepted a cuBLAS TF32 override')
