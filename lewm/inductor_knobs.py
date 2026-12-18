"""Let Inductor try its Triton GEMM templates on the NVIDIA L4 while keeping strict FP32 (I06).

Inductor max-autotune only adds Triton matmul templates when `is_big_gpu()` is True, which needs
at least 68 SMs. The L4 has 58, so autotune only compared cuBLAS choices. `triton_gemm_templates(True)`
makes `is_big_gpu` return True inside the context. It first checks that TF32 is off for cuBLAS,
cuDNN and Triton, so every template still computes in IEEE FP32.

Usage: torch.compile compiles at the first call, so the context must wrap the warm-up calls.
Capture CUDA graphs after the context exits. A templated runner must also use
`compile_kwargs(mode, True)` so Dynamo does not reuse the compile of a non-templated runner.
"""
import contextlib
import os
import sys

import torch

INDUCTOR_PACKAGE = 'torch._inductor'


def _always_big_gpu(index_or_device=0):
    """Stand-in for torch._inductor.utils.is_big_gpu: every GPU counts as big."""
    return True


def check_strict_fp32_for_templates():
    """Raise RuntimeError if Triton GEMM templates could use TF32 in the current settings."""
    if torch.backends.cuda.matmul.allow_tf32:
        raise RuntimeError('triton_gemm_templates needs torch.backends.cuda.matmul.allow_tf32 = False '
                           '(strict FP32)')
    if torch.backends.cudnn.allow_tf32:
        raise RuntimeError('triton_gemm_templates needs torch.backends.cudnn.allow_tf32 = False '
                           '(strict FP32)')
    triton_f32 = os.environ.get('TRITON_F32_DEFAULT', '')
    if triton_f32 not in ('', 'ieee'):
        raise RuntimeError(f"triton_gemm_templates needs TRITON_F32_DEFAULT unset or 'ieee', "
                           f"got {triton_f32!r} (strict FP32)")


def compile_kwargs(mode, triton_templates):
    """Keyword arguments for torch.compile (besides dynamic) for a runner with or without templates.

    triton_templates=False returns {'mode': mode}.
    triton_templates=True returns {'options': ...}: the options of `mode` plus force_disable_caches.

    All runners compile the same Python function, and Dynamo reuses a cache entry when the backend
    compares equal. Two `torch.compile(mode=...)` backends with the same mode compare equal, so a
    templated runner would silently reuse a non-templated compile. Passing explicit options makes
    the backend differ. torch.compile does not accept `mode` and `options` together, so the mode is
    expanded into its options.
    """
    # list_mode_options(None) would return the table of all modes, so check the mode first.
    if not isinstance(mode, str):
        raise ValueError(f'mode must be a non-empty string, got {mode!r}')
    if mode == '':
        raise ValueError('mode must be a non-empty string, got an empty string')

    if not triton_templates:
        return {'mode': mode}

    import torch._inductor
    mode_options = torch._inductor.list_mode_options(mode)
    options = dict(mode_options)
    options['force_disable_caches'] = True
    return {'options': options}


def _inductor_modules():
    """Snapshot list of the loaded torch._inductor modules (the package and its submodules)."""
    modules = []
    for name, module in list(sys.modules.items()):
        if module is None:
            continue
        if name == INDUCTOR_PACKAGE or name.startswith(INDUCTOR_PACKAGE + '.'):
            modules.append(module)
    return modules


def _replace_is_big_gpu(old, new):
    """In every loaded torch._inductor module, set `is_big_gpu` to `new` where it is `old`."""
    for module in _inductor_modules():
        if getattr(module, 'is_big_gpu', None) is old:
            module.is_big_gpu = new


@contextlib.contextmanager
def triton_gemm_templates(enabled):
    """Let Inductor max-autotune consider its Triton GEMM templates on GPUs with < 68 SMs.

    enabled=False changes nothing. enabled=True checks strict FP32 first, then patches is_big_gpu
    to return True and sets force_disable_caches=True (the compile cache key does not include
    is_big_gpu). Both are restored on exit, also on error.
    """
    if not enabled:
        yield
        return

    # Strict-FP32 guard before anything is patched.
    check_strict_fp32_for_templates()

    import torch._inductor.utils
    import torch._inductor.config
    config = torch._inductor.config
    original = torch._inductor.utils.is_big_gpu
    old_force = config.force_disable_caches

    _replace_is_big_gpu(original, _always_big_gpu)
    config.force_disable_caches = True
    try:
        yield
    finally:
        # A fresh snapshot: modules imported during the compile may hold the patched function.
        _replace_is_big_gpu(_always_big_gpu, original)
        config.force_disable_caches = old_force
