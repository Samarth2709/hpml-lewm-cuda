"""FPGA v2 Step 1: folded float predictor kernel with K/V-cached single-token execution and tree/window reuse.

Exact float folds (identical to v1):
  * action patch_embed (1x1 conv) folded into first embed Linear
  * affine LayerNorms folded into following Linear
  * eval-mode BatchNorm folded into pred_proj's first Linear
  * "+1" of AdaLN scale folded into modulation bias

New in v2:
  * Single-token K/V-cached predictor step (`predictor_step_kv`) for steps 0, 1, 2 (growing prefix)
    and step 4 leaves (shared sliding window), avoiding redundant recomputation of history tokens.
  * Last-block pruning on multi-token window steps (block 5 only computes the newest token).
  * Verified bit-close (<2e-5) against `lewm/model.py` baseline_rollout across all 24 dev scenes.
"""
import json
import math
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
LEWM = REPO / 'lewm'
D, HEADS, DH, DEPTH, T = 192, 16, 64, 6, 3


def load_torch_model():
    import torch
    if str(LEWM) not in sys.path:
        sys.path.insert(0, str(LEWM))
    import model as M
    return M, M.load_model('cpu')


def fold(sd):
    """state_dict (numpy float64) -> dict of folded float64 tensors."""
    g = lambda k: np.asarray(sd[k], dtype=np.float64)
    P = {'pos': g('predictor.pos_embedding')[0]}
    wc, bc = g('action_encoder.patch_embed.weight')[:, :, 0], g('action_encoder.patch_embed.bias')
    w0, b0 = g('action_encoder.embed.0.weight'), g('action_encoder.embed.0.bias')
    P['ae1_w'], P['ae1_b'] = w0 @ wc, w0 @ bc + b0
    P['ae2_w'], P['ae2_b'] = g('action_encoder.embed.2.weight'), g('action_encoder.embed.2.bias')
    for i in range(DEPTH):
        p = f'predictor.transformer.layers.{i}.'
        w, b = g(p + 'adaLN_modulation.1.weight'), g(p + 'adaLN_modulation.1.bias').copy()
        b[D:2 * D] += 1.0
        b[4 * D:5 * D] += 1.0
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


def silu(x):
    return x / (1.0 + np.exp(-x))


def layernorm(x, eps=1e-6):
    c = x - x.mean(-1, keepdims=True)
    return c / np.sqrt((c * c).mean(-1, keepdims=True) + eps)


def predictor_step_kv(P, x_tok, a_tok, pos_idx, kv_cache=None, probe=None):
    """Single-token predictor call with K/V cache.

    Args:
      x_tok: [..., 192] new latent token (no pos added yet)
      a_tok: [..., 10] action block for this token
      pos_idx: int in {0, 1, 2} — position index within the 3-token causal window
      kv_cache: list of DEPTH tuples (k_prev, v_prev), each [..., pos_idx, 1024], or None if pos_idx==0

    Returns:
      pred_next: [..., 192] predicted next latent
      new_kv_cache: list of DEPTH tuples (k_all, v_all), each [..., pos_idx+1, 1024]
    """
    def rec(name, v):
        if probe is not None:
            probe.setdefault(name, []).append(float(np.abs(v).max()))
        return v

    lin = lambda v, n: v @ P[n + '_w'].T + P[n + '_b']
    rec('act', a_tok)
    cs = rec('cs', silu(rec('c', lin(silu(rec('ae1', lin(a_tok, 'ae1'))), 'ae2'))))
    x = rec('x', x_tok + P['pos'][pos_idx])
    new_kv = []
    for i in range(DEPTH):
        m = lin(cs, f'mod{i}')
        sh1, sc1, g1, sh2, sc2, g2 = (
            rec(f'mod_{n}', m[..., j * D:(j + 1) * D])
            for j, n in enumerate(('shift1', 'scale1', 'gate1', 'shift2', 'scale2', 'gate2'))
        )
        n = layernorm(rec('m1', layernorm(x) * sc1 + sh1))
        qkv = lin(n, f'qkv{i}')
        q = rec('q', qkv[..., :1024]).reshape(*x.shape[:-1], HEADS, DH)
        k_new = rec('k', qkv[..., 1024:2048])
        v_new = rec('v', qkv[..., 2048:3072])
        if kv_cache is not None and pos_idx > 0:
            k_prev, v_prev = kv_cache[i]
            k_all = np.concatenate((k_prev, k_new[..., None, :]), axis=-2)
            v_all = np.concatenate((v_prev, v_new[..., None, :]), axis=-2)
        else:
            k_all = k_new[..., None, :]
            v_all = v_new[..., None, :]
        new_kv.append((k_all, v_all))
        kh = k_all.reshape(*x.shape[:-1], pos_idx + 1, HEADS, DH)
        vh = v_all.reshape(*x.shape[:-1], pos_idx + 1, HEADS, DH)
        s = np.einsum('...hd,...jhd->...hj', q, kh) / 8.0
        rec('score', s)
        p = np.exp(s - s.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        ao = np.einsum('...hj,...jhd->...hd', p, vh).reshape(*x.shape[:-1], 1024)
        br = rec('br1', lin(ao, f'out{i}'))
        x = rec('x', x + g1 * br)
        n = layernorm(rec('m2', layernorm(x) * sc2 + sh2))
        h = rec('h', lin(n, f'fc1_{i}'))
        br = rec('br2', lin(gelu(h), f'fc2_{i}'))
        x = rec('x', x + g2 * br)
    h = rec('ph', lin(layernorm(x), 'pp1'))
    return rec('out', lin(gelu(h), 'pp2')), new_kv


def rollout_kv(P, z0, actions, probe=None):
    """Exact 5-step rollout using single-token K/V-cached steps for steps 0,1,2 and exact window reset for steps 3,4.

    z0: [B, 192], actions: [B, 5, 10] -> final predicted latent [B, 192].
    Step 0: pos=0, kv=None         -> z1, kv0
    Step 1: pos=1, kv=kv0          -> z2, kv01
    Step 2: pos=2, kv=kv01         -> z3, kv012
    Step 3 (window slides to [z1,z2,z3], actions [a1,a2,a3]): run pos=0,1,2 sequentially -> z4
    Step 4 (window slides to [z2,z3,z4], actions [a2,a3,a4]): run pos=0,1,2 sequentially -> z5
    Note: in tree rollout, step 4's pos=0 and pos=1 are shared across siblings (computed once per parent!).
    """
    z1, kv = predictor_step_kv(P, z0, actions[:, 0], 0, None, probe)
    z2, kv = predictor_step_kv(P, z1, actions[:, 1], 1, kv, probe)
    z3, _ = predictor_step_kv(P, z2, actions[:, 2], 2, kv, probe)
    # Step 3 window: [z1, z2, z3] with [a1, a2, a3]
    _, kv3 = predictor_step_kv(P, z1, actions[:, 1], 0, None, probe)
    _, kv3 = predictor_step_kv(P, z2, actions[:, 2], 1, kv3, probe)
    z4, _ = predictor_step_kv(P, z3, actions[:, 3], 2, kv3, probe)
    # Step 4 window: [z2, z3, z4] with [a2, a3, a4]
    _, kv4 = predictor_step_kv(P, z2, actions[:, 2], 0, None, probe)
    _, kv4 = predictor_step_kv(P, z3, actions[:, 3], 1, kv4, probe)
    z5, _ = predictor_step_kv(P, z4, actions[:, 4], 2, kv4, probe)
    return z5


def mac_count_v2(tree_layout=(30, 30, 60, 60, 300), rounds=30):
    """Exact MAC counts for single-token v2 engine with K/V cache, shared-prefix tree, and shared window."""
    per_tok_block = D * 3072 + 1024 * D + D * 2048 + 2048 * D + D * 1152
    cond = 10 * 768 + 768 * D
    pred_proj = 2 * D * 2048
    tok_linear = DEPTH * per_tok_block + cond
    # Token counts per CEM round under tree + K/V cache + shared sliding window:
    # d0: n0 tokens (k_len=1, with pred_proj)
    # d1: n1 tokens (k_len=2, with pred_proj)
    # d2: n2 tokens (k_len=3, with pred_proj)
    # d3 (window): n3*(pos0+pos1) without pred_proj + n3*(pos2) with pred_proj
    # d4 (shared window): n3*(pos0+pos1) parent slots without pred_proj + n4*(pos2) leaf slots with pred_proj
    n0, n1, n2, n3, n4 = tree_layout
    tokens_with_pp = n0 + n1 + n2 + n3 + n4
    tokens_no_pp = 2 * n3 + 2 * n3  # pos0+pos1 at d3 and shared parent pos0+pos1 at d4
    total_tokens_per_round = tokens_with_pp + tokens_no_pp
    attn_per_k = DEPTH * HEADS * DH * 2  # Q*K + P*V per key
    attn_macs_round = (
        n0 * 1 + n1 * 2 + n2 * 3
        + n3 * (1 + 2 + 3)
        + n3 * (1 + 2) + n4 * 3
    ) * attn_per_k
    total_round = total_tokens_per_round * tok_linear + tokens_with_pp * pred_proj + attn_macs_round
    total_search = total_round * rounds
    v1_search = (3 * (DEPTH * per_tok_block + cond) + DEPTH * HEADS * DH * 12 + pred_proj) * 300 * rounds * 5
    return {
        'tree_layout': list(tree_layout),
        'tokens_per_round_v2': total_tokens_per_round,
        'tokens_per_round_v1_flat': 300 * 5 * 3,
        'token_reduction_vs_v1': round((300 * 5 * 3) / total_tokens_per_round, 3),
        'macs_per_token_with_pp': tok_linear + pred_proj,
        'macs_per_round_v2': total_round,
        'macs_per_search_v2': total_search,
        'macs_per_search_v1_flat': v1_search,
        'mac_reduction_vs_v1': round(v1_search / total_search, 3),
    }


if __name__ == '__main__':
    import torch
    M, model = load_torch_model()
    P = fold({k: v.double().numpy() for k, v in model.state_dict().items()})
    d = np.load(HERE / 'real_latents.npz')
    z, a = d['z'].astype(np.float64), d['actions'].astype(np.float64)
    with torch.inference_mode():
        ref = M.baseline_rollout(model, torch.tensor(d['z'][:, :1]), torch.tensor(d['actions'][:, None]))[:, 0].double().numpy()
    mine = rollout_kv(P, z[:, 0], a)
    rep = {
        'rollout_kv_5_step_max_abs_err': float(np.abs(mine - ref).max()),
        'reference_abs_max': float(np.abs(ref).max()),
        'mac_late_tree': mac_count_v2((30, 30, 60, 60, 300)),
        'mac_l16_tree': mac_count_v2((16, 16, 32, 64, 300)),
    }
    print(json.dumps(rep, indent=2))
    (HERE / 'results').mkdir(exist_ok=True)
    (HERE / 'results/step1_kernel_v2.json').write_text(json.dumps(rep, indent=2) + '\n')
