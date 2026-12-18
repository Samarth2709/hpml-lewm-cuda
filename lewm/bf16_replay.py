"""Graph replay for the single-request BF16 planner (FP32 head, hoisted and merged GEMMs) on CUDA or XPU."""
import torch

import model as M
import precision_track as PT
from cuda_planner import check_image_batch, split_encoder_output


def capture(device, operation):
    """Warm up on a side stream, capture `operation` in a graph, and return (graph, its output tensors)."""
    backend = torch.get_device_module(device)
    with backend.device(device):
        stream = backend.Stream(device=device)
        graph = backend.CUDAGraph() if device.type == 'cuda' else backend.XPUGraph()
        stream.wait_stream(backend.current_stream(device))
        with backend.stream(stream):
            for _ in range(3):
                operation()
            stream.synchronize()
            with backend.graph(graph, stream=stream):
                result = operation()
        backend.current_stream(device).wait_stream(stream)
    return graph, result


class EncoderGraph:
    """Graph-captured BF16 image encoder with the same ops as the matching eager planner.

    The returned tensors are the graph's buffers and are overwritten by the next call."""

    def __init__(self, model):
        self.device = next(model.parameters()).device
        self.model = PT.get_cast_model(model, 'bf16', keep_head_fp32=True)
        self.images = torch.empty((2, 1, 3, 224, 224), device=self.device)
        self.graph = None

    def _encode(self):
        with torch.autocast(self.device.type, dtype=torch.bfloat16, cache_enabled=False):
            if self.device.type == 'cuda':
                embeddings = self.model.encode({'pixels': self.images})['emb'].float()
                return split_encoder_output(embeddings, 1)
            # The portable reference encodes the two images in separate calls; keep that arithmetic.
            z = self.model.encode({'pixels': self.images[:1]})['emb'].float()
            target = self.model.encode({'pixels': self.images[1:]})['emb'][:, -1].float()
            return z, target

    @torch.inference_mode()
    def __call__(self, pixels, goal):
        for name, value in (('pixels', pixels), ('goal', goal)):
            check_image_batch(name, value, 1)
            if value.dtype != torch.float32:
                raise ValueError(f'{name} must be a float32 image')
        self.images[:1].copy_(pixels, non_blocking=True)
        self.images[1:].copy_(goal, non_blocking=True)
        if self.graph is None:
            self.graph, self.outputs = capture(self.device, self._encode)
        self.graph.replay()
        return self.outputs


class XPUReplaySearch:
    """CEM search that replays one captured round 30 times. Seeded noise is drawn outside the graph."""

    def __init__(self, model, spec, *, fused=False):
        self.device = next(model.parameters()).device
        self.runner = PT.CompiledPrecisionCUDARunner(model, **spec)
        if fused:
            # Do not import the optional XPU Triton backend for any other planner.
            from bf16_xpu_fused import prepare_rollout
            self.one_round = self.runner._make_round(self.device, prepare_rollout=prepare_rollout)
        else:
            self.one_round = self.runner._make_round(self.device)
        self.mean = torch.zeros(1, M.HORIZON, M.ACTION_DIM, device=self.device)
        self.std = torch.ones_like(self.mean)
        self.noise = torch.zeros(1, M.CANDIDATES, M.HORIZON, M.ACTION_DIM, device=self.device)
        self.graph = None

    def _step(self):
        mean, std, cost = self.one_round(self.z, self.target, self.mean, self.std, self.noise)
        self.mean.copy_(mean)
        self.std.copy_(std)
        return cost

    def request_latents(self, z, target, seed):
        if self.graph is None:
            self.z = z.clone()
            self.target = target.clone()
            self.graph, self.cost = capture(self.device, self._step)
        else:
            self.z.copy_(z)
            self.target.copy_(target)
        self.mean.zero_()
        self.std.fill_(1)
        generator = torch.Generator(device=self.device).manual_seed(seed)
        for _ in range(M.ROUNDS):
            torch.randn(self.noise.shape, generator=generator, device=self.device, out=self.noise)
            self.graph.replay()
        return dict(actions=self.mean.cpu(), std=self.std.cpu(), cost=self.cost.cpu(), rounds_run=M.ROUNDS)


class ReplayPlanner:
    """Planner built from EncoderGraph and a replayed search. Handles one request at a time (fixed buffers)."""

    def __init__(self, model, spec, search):
        self.model = model
        self.spec = spec
        self.encoder = EncoderGraph(model)
        self.search = search

    @property
    def used_compile(self):
        return getattr(self.search, 'used_compile', False)

    @torch.inference_mode()
    def request(self, pixels, goal, seed):
        if self.search is None:
            return PT.request_precision(self.model, pixels, goal, seed, encoder=self.encoder, **self.spec)
        z, target = self.encoder(pixels, goal)
        return self.search.request_latents(z, target, seed)
