"""Pretrained LeWorldModel (PushT), the native CEM planner, and the baseline predictor rollout.

Everything here is the unoptimized reference. `optimized.py` replaces only the rollout
(and optionally the proposal layout); weights, FP32 arithmetic and the CEM budget stay fixed.
"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import urllib.request

import numpy as np
import torch
from torch import nn
from vendor import jepa, module
from vendor.encoder import Encoder, preprocess

ASSETS = Path(__file__).resolve().parent/'assets'
WEIGHTS_URL = 'https://huggingface.co/quentinll/lewm-pusht/resolve/22b330c28c27ead4bfd1888615af1340e3fe9052/weights.pt'
SHA256 = {'weights.pt': '48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607',
          'development_scenes.npz': '36f82e755bd1e6bb018a0ca3b244f60ca3ac32320ed334af5216ff5cd81e6235',
          'eval_starts.npz': '9ca2548a85ae05d1343318f6f0390b2cb29b3cc95083acf2520e880eb920e43e',
          'cohort/pusht_96_episode_evaluation_cohort.npz': '0a7e80f12cdbd06c87367b7f3e184271d903e916ff3b95be47a8186486dc488a'}
# Native CEM budget: 300 candidates, 30 elites, 30 rounds, 5 predicted steps of 10-D action blocks.
CANDIDATES, ELITES, ROUNDS, HORIZON, ACTION_DIM = 300, 30, 30, 5, 10


def asset(name):
    path = ASSETS/name
    if name == 'weights.pt' and not path.exists():
        print('Downloading pinned checkpoint from Hugging Face...', flush=True)
        urllib.request.urlretrieve(WEIGHTS_URL, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256[name]:
        raise ValueError(f'Pinned asset hash mismatch: {path}')
    return path


class NativeEncoder(Encoder):
    def forward(self, pixels, **kwargs):
        x = self.embeddings(pixels, interpolate_pos_encoding=True)
        return SimpleNamespace(last_hidden_state=self.layernorm(self.encoder(x).last_hidden_state))


def load_model(device):
    cfg = json.loads((ASSETS/'config.json').read_text())
    vision = json.loads((ASSETS/'vision_config_provenance.json').read_text())['config']
    predictor = {k: v for k, v in cfg['predictor'].items() if not k.startswith('_')}
    actions = {k: v for k, v in cfg['action_encoder'].items() if not k.startswith('_')}
    proj = lambda: module.MLP(192, 2048, 192, norm_fn=nn.BatchNorm1d)
    model = jepa.JEPA(NativeEncoder(vision), module.ARPredictor(**predictor), module.Embedder(**actions), proj(), proj())
    model.load_state_dict(torch.load(asset('weights.pt'), map_location='cpu', weights_only=True), strict=True)
    assert all(p.dtype == torch.float32 for p in model.parameters())
    return model.to(device).eval()


def image_pair(scene):
    """Current and goal images of one recorded development scene (0-23), preprocessed on CPU."""
    with np.load(asset('development_scenes.npz')) as data:
        images = data['pixels'][3*scene:3*scene+3]
    pixels = preprocess(images)
    return pixels[0:1, None], pixels[2:3, None]


def baseline_rollout(model, z, actions):
    """Released LeWM rollout: re-embed all actions and run the full 3-position window every step."""
    b, n, total, _ = actions.shape
    history, width = z.shape[1:]
    x = z[:, None].expand(b, n, history, width).reshape(b*n, history, width).contiguous()
    acts = actions.reshape(b*n, total, -1)
    for end in range(history, total+1):
        c = model.action_encoder(acts[:, :end])[:, -3:]
        pred = model.predict(x[:, -3:], c)[:, -1:]
        if end < total:
            x = torch.cat((x, pred), dim=1)
    return pred.reshape(b, n, width)


def solve(cost, seed, device, plan=None):
    """Native CEM. `plan` (a TreePlan) only rewrites sampled candidates into a shared-prefix tree."""
    gen = torch.Generator(device=device).manual_seed(seed)
    mean = torch.zeros(1, HORIZON, ACTION_DIM, device=device)
    std = torch.ones_like(mean)
    batch = torch.arange(1, device=device).unsqueeze(1).expand(-1, ELITES)
    for _ in range(ROUNDS):
        candidates = torch.randn(1, CANDIDATES, HORIZON, ACTION_DIM, generator=gen, device=device)
        candidates = candidates*std.unsqueeze(1) + mean.unsqueeze(1)
        candidates[:, 0] = mean
        if plan is not None:
            candidates = plan.materialize(candidates[0])
        vals, idx = torch.topk(cost(candidates), k=ELITES, dim=1, largest=False)
        elites = candidates[batch, idx]
        mean, std = elites.mean(dim=1), elites.std(dim=1)
    return {'actions': mean.cpu().clone(), 'std': std.cpu().clone(), 'cost': vals.mean(dim=1).cpu().clone()}


@torch.inference_mode()
def request(model, pixels, goal, seed, rollout=baseline_rollout, plan=None):
    """One planning request: CPU images in, CPU plan out (encode both images, then 30 CEM rounds)."""
    device = next(model.parameters()).device
    z = model.encode({'pixels': pixels.to(device)})['emb']
    target = model.encode({'pixels': goal.to(device)})['emb'][:, -1]
    cost = lambda candidates: (rollout(model, z, candidates) - target[:, None]).square().sum(-1)
    return solve(cost, seed, device, plan)
