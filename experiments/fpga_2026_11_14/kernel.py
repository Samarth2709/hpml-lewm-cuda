"""Step 1: the predictor as plain folded matrix loops, checked against PyTorch.

Exact float folds (no approximation):
  * action patch_embed (1x1 conv) folded into the first embed Linear
  * affine LayerNorms folded into the Linear that follows them
  * eval-mode BatchNorm folded into pred_proj's first Linear
  * the "+1" of AdaLN scale folded into the modulation bias
"""
import math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
LEWM = HERE.parent / 'lewm'
D, HEADS, DH, DEPTH, T = 192, 16, 64, 6, 3


def load_torch_model():
    import torch
    sys.path.insert(0, str(LEWM))
    import experiment as ex
    return ex, ex.load_model('cpu')


def fold(sd):
    """state_dict (numpy float64) -> dict of folded float64 tensors."""
    g = lambda k: np.asarray(sd[k], dtype=np.float64)
    P = {'pos': g('predictor.pos_embedding')[0]}
    # action encoder: conv1x1 then Linear -> one Linear
    wc, bc = g('action_encoder.patch_embed.weight')[:, :, 0], g('action_encoder.patch_embed.bias')
    w0, b0 = g('action_encoder.embed.0.weight'), g('action_encoder.embed.0.bias')
    P['ae1_w'], P['ae1_b'] = w0 @ wc, w0 @ bc + b0
    P['ae2_w'], P['ae2_b'] = g('action_encoder.embed.2.weight'), g('action_encoder.embed.2.bias')
    for i in range(DEPTH):
        p = f'predictor.transformer.layers.{i}.'
        w, b = g(p + 'adaLN_modulation.1.weight'), g(p + 'adaLN_modulation.1.bias').copy()
        b[D:2 * D] += 1.0; b[4 * D:5 * D] += 1.0          # scale chunks become (1+scale)
        P[f'mod{i}_w'], P[f'mod{i}_b'] = w, b
        ga, be = g(p + 'attn.norm.weight'), g(p + 'attn.norm.bias')
        wq = g(p + 'attn.to_qkv.weight')
        P[f'qkv{i}_w'], P[f'qkv{i}_b'] = wq * ga[None], wq @ be
        P[f'out{i}_w'], P[f'out{i}_b'] = g(p + 'attn.to_out.0.weight'), g(p + 'attn.to_out.0.bias')
        ga, be = g(p + 'mlp.net.0.weight'), g(p + 'mlp.net.0.bias')
        w1, b1 = g(p + 'mlp.net.1.weight'), g(p + 'mlp.net.1.bias')
        P[f'fc1_{i}_w'], P[f'fc1_{i}_b'] = w1 * ga[None], w1 @ be + b1
        P[f'fc2_{i}_w'], P[f'fc2_{i}_b'] = g(p + 'mlp.net.4.weight'), g(p + 'mlp.net.4.bias')
    ga, be = g('predictor.transformer.norm.weight'), g('predictor.transformer.norm.bias')
    w1, b1 = g('pred_proj.net.0.weight'), g('pred_proj.net.0.bias')
    s = g('pred_proj.net.1.weight') / np.sqrt(g('pred_proj.net.1.running_var') + 1e-5)
    w1b, b1b = w1 * s[:, None], (b1 - g('pred_proj.net.1.running_mean')) * s + g('pred_proj.net.1.bias')
    P['pp1_w'], P['pp1_b'] = w1b * ga[None], w1b @ be + b1b
    P['pp2_w'], P['pp2_b'] = g('pred_proj.net.3.weight'), g('pred_proj.net.3.bias')
    return P


def gelu(x):
    import torch
    x = np.asarray(x, dtype=np.float64)
    return 0.5 * x * (1.0 + torch.special.erf(torch.from_numpy(x / math.sqrt(2.0))).numpy())


def silu(x): return x / (1.0 + np.exp(-x))


def layernorm(x, eps=1e-6):
    c = x - x.mean(-1, keepdims=True)
    return c / np.sqrt((c * c).mean(-1, keepdims=True) + eps)


def predictor_call(P, x, a, probe=None):
    """x[..., T, 192] history latents (no pos), a[..., T, 10] actions -> all T rows of the
    prediction [..., T, 192]. Causal: row r depends only on rows <= r. probe collects ranges."""
    def rec(name, v):
        if probe is not None: probe.setdefault(name, []).append(float(np.abs(v).max()))
        return v
    lin = lambda v, n: v @ P[n + '_w'].T + P[n + '_b']
    rec('act', a)
    cs = rec('cs', silu(rec('c', lin(silu(rec('ae1', lin(a, 'ae1'))), 'ae2'))))
    x = rec('x', x + P['pos'][:x.shape[-2]])
    Tn = x.shape[-2]
    for i in range(DEPTH):
        m = lin(cs, f'mod{i}')
        sh1, sc1, g1, sh2, sc2, g2 = (rec(f'mod_{n}', m[..., j * D:(j + 1) * D])
                                      for j, n in enumerate(('shift1', 'scale1', 'gate1', 'shift2', 'scale2', 'gate2')))
        n = layernorm(rec('m1', layernorm(x) * sc1 + sh1))
        qkv = lin(n, f'qkv{i}')
        q, k, v = (rec(nm, qkv[..., j * 1024:(j + 1) * 1024].reshape(*x.shape[:-1], HEADS, DH))
                   for j, nm in enumerate(('q', 'k', 'v')))
        ao = np.zeros_like(v)
        for r in range(Tn):                                   # causal attention, row by row
            s = np.einsum('...hd,...jhd->...hj', q[..., r, :, :], k[..., :r + 1, :, :]) / 8.0
            rec('score', s)
            p = np.exp(s - s.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
            ao[..., r, :, :] = np.einsum('...hj,...jhd->...hd', p, v[..., :r + 1, :, :])
        br = rec('br1', lin(ao.reshape(*x.shape[:-1], 1024), f'out{i}'))
        x = rec('x', x + g1 * br)
        n = layernorm(rec('m2', layernorm(x) * sc2 + sh2))
        h = rec('h', lin(n, f'fc1_{i}'))
        br = rec('br2', lin(gelu(h), f'fc2_{i}'))
        x = rec('x', x + g2 * br)
    h = rec('ph', lin(layernorm(x), 'pp1'))
    return rec('out', lin(gelu(h), 'pp2'))


def rollout(P, z0, actions, call=predictor_call):
    """z0[B,192] one encoded frame, actions[B,5,10] -> final predicted latent [B,192].
    Matches the source controller: history grows 1,2,3 then slides, positions reset each call."""
    hist, n = z0[:, None], actions.shape[1]
    for end in range(1, n + 1):
        lo = max(0, end - T)
        pred = call(P, hist[:, -T:], actions[:, lo:end])[:, -1]
        hist = np.concatenate((hist, pred[:, None]), 1)
    return hist[:, -1]


def mac_count():
    per_token_block = D * 3072 + 1024 * D + D * 2048 + 2048 * D + D * 1152
    cond = 10 * 768 + 768 * D
    attn = HEADS * DH * (6 + 6)                # 6 causal score dots + 6 weighted sums, 3 tokens
    return {'linear_per_token_block': per_token_block, 'cond_per_token': cond,
            'attention_per_block_3tok': attn, 'pred_proj': 2 * D * 2048,
            'one_call_3_tokens': 3 * (DEPTH * per_token_block + cond) + DEPTH * attn + 2 * D * 2048}


if __name__ == '__main__':
    import torch, json
    ex, model = load_torch_model()
    P = fold({k: v.double().numpy() for k, v in model.state_dict().items()})
    d = np.load(HERE / 'real_latents.npz')
    z, a = d['z'].astype(np.float64), d['actions'].astype(np.float64)
    with torch.inference_mode():
        ref = ex.rollout(model, torch.tensor(d['z'][:, :1]), torch.tensor(d['actions'][:, None]))[:, 0].double().numpy()
        ref3 = model.predict(torch.tensor(d['z']), model.action_encoder(torch.tensor(d['actions'][:, :3]))).double().numpy()
    mine = rollout(P, z[:, 0], a)
    mine3 = predictor_call(P, z, a[:, :3])
    rep = {'rollout_5_step_max_abs_err': float(np.abs(mine - ref).max()),
           'single_call_all_rows_max_abs_err': float(np.abs(mine3 - ref3.reshape(mine3.shape)).max()),
           'reference_abs_max': float(np.abs(ref).max()), 'mac': mac_count()}
    m = rep['mac']['one_call_3_tokens']
    rep['mac']['native_solve_300x30x5_calls'] = m * 300 * 30 * 5
    print(json.dumps(rep, indent=1))
    (HERE / 'results').mkdir(exist_ok=True)
    (HERE / 'results/step1_kernel.json').write_text(json.dumps(rep, indent=1) + '\n')
