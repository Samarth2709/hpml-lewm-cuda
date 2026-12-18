"""Search tree with shared work, for one planning call, in FP32 or BF16.

It adds three changes to the search tree in optimizations.py:
- ReplayTree.conditioning computes the action conditioning once per round for each distinct action.
- merged_window runs the parent and child matrix multiplies of the last step together.
- ReplayPlanner replays the image encoder and the whole search as CUDA graphs.
"""
from copy import deepcopy

import torch
from torch.nn import functional as F

import model as M
import optimizations as O


class FP32(torch.nn.Module):
    """Run a module in FP32 inside a BF16 autocast region."""

    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            return self.module(x.float())


def merged_window(model, x, terms, parent):
    """Project the two shared slots per parent and each leaf's final slot together."""
    predictor = model.predictor
    transformer = predictor.transformer
    h = transformer.input_proj(x + predictor.pos_embedding[:, :3])
    split = 2 * len(x)
    h = torch.cat((h[:, :2].reshape(split, 1, -1), h[:, 2:].index_select(0, parent)))
    for index, block in enumerate(transformer.layers):
        attn = block.attn
        shift, scale, gate, shift_ff, scale_ff, gate_ff = terms[:, :, index].chunk(6, -1)
        hidden = O.modulation(block.norm1(h), shift, scale)
        qkv = attn.to_qkv(attn.norm(hidden))
        shared = qkv[:split].reshape(len(x), 2, -1)
        pq, pk, pv = (O.split_heads(attn, t) for t in shared.chunk(3, -1))
        q, k, v = (O.split_heads(attn, t) for t in qkv[split:].chunk(3, -1))
        k = torch.cat((pk.index_select(0, parent), k), dim=2)
        v = torch.cat((pv.index_select(0, parent), v), dim=2)
        value = O.merge_heads(O.short_attention(q, k, v, False), 1)
        if index == len(transformer.layers) - 1:
            # Only the final slot is projected to a prediction.
            h, gate, shift_ff, scale_ff, gate_ff = (t[split:] for t in (h, gate, shift_ff, scale_ff, gate_ff))
        else:
            prefix = O.merge_heads(O.short_attention(pq, pk, pv, True), 2)
            value = torch.cat((prefix.reshape(split, 1, -1), value))
        h = O.residual(h, gate, attn.to_out(value))
        hidden = O.modulation(block.norm2(h), shift_ff, scale_ff)
        h = O.residual(h, gate_ff, block.mlp(hidden))
    return O.predicted_latents(model, h)


class ReplayTree:
    """Predictor rollout over the search tree.

    `bf16` runs the encoder and predictor in BF16. `hoist_merge=False` gives the plain BF16 tree,
    which is the reference for the BF16 comparison.
    """

    def __init__(self, model, *, bf16=False, hoist_merge=True):
        self.device = next(model.parameters()).device
        self.bf16 = bf16
        self.model = deepcopy(model).eval() if bf16 else model
        self.plan = O.tree_plan('late', str(self.device))
        self.hoist_merge = hoist_merge
        if bf16:
            for part in (self.model.encoder, self.model.projector, self.model.predictor):
                for layer in part.modules():
                    if isinstance(layer, (torch.nn.Linear, torch.nn.Conv2d)):
                        layer.bfloat16()
            self.model.action_encoder = FP32(self.model.action_encoder)
            self.model.pred_proj = FP32(self.model.pred_proj)
        if hoist_merge:
            layers = self.model.predictor.transformer.layers
            self.weight = torch.cat([b.adaLN_modulation[1].weight.detach() for b in layers])
            self.bias = torch.cat([b.adaLN_modulation[1].bias.detach() for b in layers])

    def conditioning(self, actions):
        # One row per distinct action at its depth, one projection for all six blocks.
        rows = torch.cat([actions[0, ids, depth] for depth, ids in enumerate(self.plan.representatives)])
        embedded = self.model.action_encoder(rows[:, None])
        c = self.model.predictor.transformer.cond_proj(embedded)
        table = F.linear(F.silu(c), self.weight, self.bias)
        return table.unflatten(-1, (-1, 6 * 192)).split(self.plan.counts)

    def __call__(self, z, actions):
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16, cache_enabled=False):
            if not self.hoist_merge:
                return O.rollout(self.model, z, actions, 'late', self.plan).float()
            # The late tree branches at depths 2 and 4. Propagate each prefix once.
            c0, c1, c2, c3, c4 = self.conditioning(actions)
            branch = self.plan.parents[2]
            x1, cache = O.prefix_step(self.model, z.expand(len(c0), -1, -1), c0, 0, None)
            x2, cache = O.prefix_step(self.model, x1, c1, 1, cache)
            x2 = x2.index_select(0, branch)
            x3, _ = O.prefix_step(self.model, x2, c2, 2, O.gather_cache(cache, branch))
            x = torch.cat((x1.index_select(0, branch), x2, x3), dim=1)
            c = torch.cat((c1.index_select(0, branch), c2, c3), dim=1)
            x4 = O.window_step(self.model, x, c)
            shared = torch.stack((c2, c3), dim=1).flatten(0, 1)
            final = merged_window(self.model, torch.cat((x2, x3, x4), dim=1),
                                  torch.cat((shared, c4)), self.plan.parents[4])
            return final.reshape(1, M.CANDIDATES, 192).float()


def capture(device, operation):
    """Warm up `operation` three times, then record it as one CUDA or XPU graph."""
    backend = torch.get_device_module(device)
    with backend.device(device):
        stream = backend.Stream(device=device)
        stream.wait_stream(backend.current_stream(device))
        graph = backend.CUDAGraph() if device.type == 'cuda' else backend.XPUGraph()
        with backend.stream(stream):
            for _ in range(3):
                operation()
            stream.synchronize()
            with backend.graph(graph, stream=stream):
                output = operation()
        backend.current_stream(device).wait_stream(stream)
    return graph, output


class ReplayPlanner:
    """Planner that replays two captured graphs, one for image encoding and one for the search.

    Random numbers are drawn outside the graphs.
    """

    def __init__(self, model, *, bf16=False, hoist_merge=True):
        self.device = next(model.parameters()).device
        if self.device.type not in ('cuda', 'xpu'):
            raise ValueError('Graph replay requires CUDA or XPU')
        if bf16 and self.device.type == 'cuda' and not torch.cuda.is_bf16_supported():
            raise ValueError('This CUDA device does not support BF16')
        self.bf16 = bf16
        self.tree = ReplayTree(model, bf16=bf16, hoist_merge=hoist_merge)
        self.images = torch.empty(2, 1, 3, 224, 224, device=self.device)
        self.mean = torch.zeros(1, M.HORIZON, M.ACTION_DIM, device=self.device)
        self.std = torch.ones_like(self.mean)
        # CUDA captures the whole search. On Arc, reuse one round to bound graph memory.
        rounds = M.ROUNDS if self.device.type == 'cuda' else 1
        self.noise = torch.zeros(rounds, 1, M.CANDIDATES, M.HORIZON, M.ACTION_DIM, device=self.device)
        self.step = O.compile_cem_round(model, 'late', predict=self.tree)
        self.encoder = self.graph = None

    def encode(self):
        """Encode the current image and the goal image."""
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16, cache_enabled=False):
            if self.device.type == 'xpu':
                # Match the original single-image arithmetic on Arc.
                return torch.cat([self.tree.model.encode({'pixels': x})['emb'].float()
                                  for x in self.images.split(1)])
            return self.tree.model.encode({'pixels': self.images})['emb'].float()

    def search(self):
        """Run the captured CEM rounds and return the mean cost of the best plans."""
        mean, std = self.mean, self.std
        for noise in self.noise.unbind():
            mean, std, values = self.step(self.latents[:1], self.latents[1:, -1], mean, std, noise)
        self.mean.copy_(mean)
        self.std.copy_(std)
        return values.mean(dim=1)

    @torch.inference_mode()
    def request(self, pixels, goal, seed):
        """One planning call. Copies the images in, replays both graphs and returns the plan on the CPU."""
        for dest, src in zip(self.images.split(1), (pixels, goal)):
            if src.shape != dest.shape or src.dtype != torch.float32:
                raise ValueError('Expected one float32 image of shape [1,1,3,224,224]')
            dest.copy_(src, non_blocking=True)
        if self.encoder is None:
            self.encoder, self.latents = capture(self.device, self.encode)
        self.encoder.replay()
        if self.graph is None:
            self.graph, self.cost = capture(self.device, self.search)
        self.mean.zero_()
        self.std.fill_(1)
        generator = torch.Generator(device=self.device).manual_seed(int(seed))
        buffers = self.noise.unbind()
        for _ in range(M.ROUNDS // len(buffers)):
            for noise in buffers:
                torch.randn(noise.shape, generator=generator, device=self.device, out=noise)
            self.graph.replay()
        return dict(actions=self.mean.cpu(), std=self.std.cpu(), cost=self.cost.cpu())
