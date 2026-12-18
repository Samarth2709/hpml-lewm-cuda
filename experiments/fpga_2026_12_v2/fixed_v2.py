"""FPGA v2 Step 2/4: fixed-point compiler and bit-accurate integer machine for the v2 single-token engine.

Key upgrades over v1 (`experiments/fpga_2026_11_14/fixed.py`):
  1. Single-token (`R=1`) K/V-cached execution (`k_len` in {1, 2, 3}): 100% of MAC lanes stay busy
     on active tokens across all 5 rollout depths and shared-prefix tree nodes.
  2. Per-row 16-bit unsigned mantissa scaling (`mantissa_scale=True`): quantizes each output row
     to full W-bit signed range (`[-wmax, wmax]`) instead of power-of-two shifts, cutting W=8
     quantization error roughly in half with only ONE scalar multiply per output channel.
  3. Optional W8A8 MATVEC input quantization (`a_mv_bits=8`) for DSP48E2 dual-MAC packing (2 MACs
     per DSP48E2 on AMD VU47P).

Number conventions:
  activations  A=16 bit signed in vector SRAM, per-tensor binary point (frac bits), saturating
  weights      W bit signed, per-output-row mantissa `m_r` (16-bit unsigned) + shift `sh_r` (6-bit)
  rounding     round to nearest, ties toward +inf: rnd(v, s) = (v + 2^(s-1)) >> s
"""
import math
import numpy as np
import kernel_v2 as K

A = 16
AMAX, AMIN = (1 << (A - 1)) - 1, -(1 << (A - 1))
D, HEADS, DH, DEPTH = K.D, K.HEADS, K.DH, K.DEPTH
FN, FE, FP_, FD = 11, 14, 15, 11
MREC, MREC_SH = round(2 ** 24 / D), 24
NUM = round(math.sqrt(D) * 2 ** 36)
KSH = 36 - FN
ACT_NONE, ACT_GELU, ACT_SILU, ACT_EXP = 0, 1, 2, 3
TSEG, TSH = 512, 6


def rnd(v, s):
    v = np.asarray(v, dtype=np.int64)
    if np.isscalar(s) or np.ndim(s) == 0:
        return v if s == 0 else (v + (np.int64(1) << np.int64(s - 1))) >> np.int64(s)
    s = np.asarray(s, dtype=np.int64)
    return np.where(s > 0, (v + (np.int64(1) << np.maximum(s - 1, 0))) >> s, v)


def sat(v):
    return np.clip(v, AMIN, AMAX)


def sat_bits(v, bits):
    lim = 1 << (bits - 1)
    return np.clip(v, -lim, lim - 1)


def frac_for(maxabs, margin=1.25):
    return int(A - 1 - math.ceil(math.log2(max(maxabs * margin, 1e-9))))


def make_table(fn, f_in):
    if fn == ACT_EXP:
        off, f_out, hi = TSEG, FE, 1 << FE
        func = lambda x: np.exp(x)
    else:
        off, f_out, hi = TSEG // 2, f_in, None
        func = K.gelu if fn == ACT_GELU else K.silu
    xs = (np.arange(TSEG + 1) - off) * (1 << TSH) / (1 << f_in)
    v = np.round(func(xs) * (1 << f_out)).astype(np.int64)
    return v[:-1], v[1:] - v[:-1], off, hi


def act_apply(tab, v):
    val, diff, off, hi = tab
    v = np.asarray(v, dtype=np.int64)
    idx, t = (v >> TSH) + off, v & ((1 << TSH) - 1)
    ic = np.clip(idx, 0, TSEG - 1)
    mid = val[ic] + ((diff[ic] * t + (1 << (TSH - 1))) >> TSH)
    return np.where(idx < 0, 0, np.where(idx >= TSEG, v if hi is None else hi, mid))


class Program:
    pass


def calibrate(P, z, a, seed=0, n_rand=64):
    probe = {}
    rng = np.random.default_rng(seed)
    acts = np.concatenate([a] + [rng.standard_normal(a.shape) * s for s in (1.0, 1.0, 0.5, 2.0)][:max(1, n_rand // 16)], 0)
    z0 = np.concatenate([z[:, 0]] * (len(acts) // len(z)), 0)
    K.rollout_kv(P, z0, acts, probe=probe)
    return {k: max(v) for k, v in probe.items()}


def quantize_matrix(w, b, fx, fy_rows, W, mantissa_scale=True, a_mv_bits=16):
    """Quantize one linear layer (w[n, k], b[n]) with optional per-row 16-bit mantissa scaling.

    In hardware, MATVEC computes:
      1. If a_mv_bits == 8: a_q = sat8(rnd(a, 8))  (effective input frac = fx - 8)
      2. acc = sum_k(a_q[k] * wi[r, k]) + bi[r]    (signed 48-bit)
      3. If mantissa_scale:
           scaled = acc * m_r                       (48-bit signed * 16-bit unsigned -> 64-bit signed)
           y = sat(rnd(scaled, sh_r))
         Else:
           y = sat(rnd(acc, sh_r))
    """
    wmax = (1 << (W - 1)) - 1
    fx_eff = fx - (16 - a_mv_bits)
    fy_rows = np.broadcast_to(np.asarray(fy_rows, dtype=np.int64), (len(w),))
    rowmax = np.maximum(np.abs(w).max(1), 1e-30)

    if not mantissa_scale:
        fw = np.floor(np.log2(wmax / rowmax)).astype(np.int64)
        fw = np.minimum(fw, 38 - fx_eff)
        fw = np.maximum(fw, fy_rows - fx_eff)
        wi = np.clip(np.round(w * np.exp2(fw)[:, None]), -wmax, wmax).astype(np.int64)
        bi = np.round(b * np.exp2(fw + fx_eff)).astype(np.int64)
        sh = fw + fx_eff - fy_rows
        mr = np.ones(len(w), dtype=np.int64)
        assert sh.min() >= 0 and sh.max() < 64 and np.abs(bi).max() < 2 ** 39
        return wi, bi, sh, mr

    # Full-range per-row quantization: w_real ~= wi * scale_r
    scale_r = rowmax / wmax
    wi = np.clip(np.round(w / scale_r[:, None]), -wmax, wmax).astype(np.int64)
    # Bias is added in accumulator domain before multiplying by scale_r:
    # acc = sum(a_q * wi) + bi  represents real value acc * scale_r * 2^(-fx_eff)
    # To convert to fy_rows: y_real * 2^fy_rows = acc * (scale_r * 2^(fy_rows - fx_eff))
    # Represent mult = scale_r * 2^(fy_rows - fx_eff) as m_r * 2^(-sh_r) with m_r in [32768, 65535].
    mult = scale_r * np.exp2(fy_rows - fx_eff)
    exp = np.floor(np.log2(np.maximum(mult, 1e-30))).astype(np.int64)
    sh = 15 - exp
    # Ensure sh in [0, 63]
    sh = np.clip(sh, 0, 63)
    mr = np.clip(np.round(mult * np.exp2(sh)), 1, 65535).astype(np.int64)
    bi = np.round(b / (scale_r * np.exp2(-fx_eff))).astype(np.int64)
    assert np.abs(bi).max() < 2 ** 39, f"bias overflow: {np.abs(bi).max()}"
    return wi, bi, sh, mr


def compile_step_model(P, ranges, W=8, k_len=3, with_pred_proj=True, mantissa_scale=True, a_mv_bits=16, margin=1.25):
    """Compile a single-token (`R=1`) K/V-cached predictor step program.

    k_len in {1, 2, 3}: number of causal keys/values (pos_idx = k_len - 1).
    Previous k_len - 1 keys/values for each of the 6 blocks are loaded into KV_K0..KV_K1 / KV_V0..KV_V1.
    The current token's K/V is written into slot k_len - 1 (and can be stored out if needed).
    """
    assert k_len in (1, 2, 3)
    f = {n: frac_for(ranges[n], margin) for n in
         ('x', 'm1', 'm2', 'q', 'k', 'v', 'br1', 'br2', 'out', 'act',
          'mod_shift1', 'mod_scale1', 'mod_gate1', 'mod_shift2', 'mod_scale2', 'mod_gate2')}
    f['ae1'] = f['c'] = min(frac_for(max(ranges['ae1'], ranges['c']), margin), 11)
    f['h'] = min(frac_for(max(ranges['h'], ranges['ph']), margin), 11)
    f['mod_shift1'], f['mod_shift2'] = f['m1'], f['m2']
    f['n'] = FN

    pr = Program()
    pr.f, pr.W, pr.k_len, pr.with_pred_proj = f, W, k_len, with_pred_proj
    pr.mantissa_scale, pr.a_mv_bits = mantissa_scale, a_mv_bits
    pr.ops, pr.mats = [], {}
    pr.tab = {
        ACT_GELU: make_table(ACT_GELU, f['h']),
        ACT_EXP: make_table(ACT_EXP, FD),
        ACT_SILU: make_table(ACT_SILU, f['c']),
    }

    def mv(name, src, dst, fx, fy_rows, act=ACT_NONE):
        n, k = P[name + '_w'].shape
        pr.mats[name] = quantize_matrix(P[name + '_w'], P[name + '_b'], fx, fy_rows, W, mantissa_scale, a_mv_bits)
        pr.ops.append(dict(op='MATVEC', mat=name, a=src, dst=dst, k=k, n=n, act=act))

    def ln(src, dst, fsrc):
        pr.ops.append(dict(op='SUM', a=src, n=D))
        pr.ops.append(dict(op='LNMEAN'))
        pr.ops.append(dict(op='SUMSQ', a=src, n=D))
        pr.ops.append(dict(op='LNINV', eps=max(1, round(D * 1e-6 * 4 ** fsrc))))
        pr.ops.append(dict(op='EW', a=src, dst=dst, n=D, presub=1, b=('sc', 'RM'), c=None, sh='dyn'))

    ew = lambda a, b, c, dst, sh, n=D: pr.ops.append(dict(op='EW', a=a, dst=dst, n=n, presub=0, b=b, c=c, sh=sh))
    slot = lambda name, off=0: (name, off)

    # Load current token X, POS[pos_idx], ACT, plus cached K/V for prior positions 0..k_len-2
    pr.ops.append(dict(op='LOAD', dst=slot('X'), n=D))
    pr.ops.append(dict(op='LOAD', dst=slot('POS'), n=D))
    pr.ops.append(dict(op='LOAD', dst=slot('ACT'), n=10))
    for i in range(DEPTH):
        for j in range(k_len - 1):
            pr.ops.append(dict(op='LOAD', dst=slot(f'K{i}_{j}'), n=1024))
            pr.ops.append(dict(op='LOAD', dst=slot(f'V{i}_{j}'), n=1024))

    ew(slot('X'), ('imm', 1), slot('POS'), slot('X'), 0)
    mv('ae1', slot('ACT'), slot('AEH'), f['act'], f['ae1'], ACT_SILU)
    mv('ae2', slot('AEH'), slot('CS'), f['ae1'], f['c'], ACT_SILU)
    chunks = ('mod_shift1', 'mod_scale1', 'mod_gate1', 'mod_shift2', 'mod_scale2', 'mod_gate2')
    fmod = np.repeat([f[c] for c in chunks], D)
    for i in range(DEPTH):
        mv(f'mod{i}', slot('CS'), slot('MOD', i * 6 * D), f['c'], fmod)

    fqkv = np.repeat([f['q'], f['k'], f['v']], 1024)
    for i in range(DEPTH):
        mo = lambda j: slot('MOD', (i * 6 + j) * D)
        ln(slot('X'), slot('N'), f['x'])
        ew(slot('N'), ('vm', mo(1)), mo(0), slot('M'), FN + f['mod_scale1'] - f['m1'])
        ln(slot('M'), slot('N'), f['m1'])
        mv(f'qkv{i}', slot('N'), slot('QKV'), FN, fqkv)
        # Causal attention over k_len keys: 0..k_len-2 from KV cache, k_len-1 from QKV[1024:2048]/QKV[2048:3072]
        for h in range(HEADS):
            for j in range(k_len):
                k_slot = slot('QKV', 1024 + h * DH) if j == k_len - 1 else slot(f'K{i}_{j}', h * DH)
                pr.ops.append(dict(op='DOT', a=slot('QKV', h * DH), b=k_slot, j=j, n=DH, sh=f['q'] + f['k'] + 3 - FD))
            pr.ops.append(dict(op='SOFTMAX', k_len=k_len))
            for j in range(k_len):
                v_slot = slot('QKV', 2048 + h * DH) if j == k_len - 1 else slot(f'V{i}_{j}', h * DH)
                pr.ops.append(dict(op='EW', a=v_slot, dst=slot('AO', h * DH), n=DH, presub=0,
                                   b=('sc', f'P{j}'), c=slot('AO', h * DH) if j else None, sh=FP_))
        mv(f'out{i}', slot('AO'), slot('BR'), f['v'], f['br1'])
        ew(slot('BR'), ('vm', mo(2)), slot('X'), slot('X'), f['br1'] + f['mod_gate1'] - f['x'])
        ln(slot('X'), slot('N'), f['x'])
        ew(slot('N'), ('vm', mo(4)), mo(3), slot('M'), FN + f['mod_scale2'] - f['m2'])
        ln(slot('M'), slot('N'), f['m2'])
        mv(f'fc1_{i}', slot('N'), slot('H'), FN, f['h'], ACT_GELU)
        mv(f'fc2_{i}', slot('H'), slot('BR'), f['h'], f['br2'])
        ew(slot('BR'), ('vm', mo(5)), slot('X'), slot('X'), f['br2'] + f['mod_gate2'] - f['x'])
        # Save new K, V for downstream K/V cache if needed
        pr.ops.append(dict(op='STORE', a=slot('QKV', 1024), n=1024, kind=f'K{i}'))
        pr.ops.append(dict(op='STORE', a=slot('QKV', 2048), n=1024, kind=f'V{i}'))

    if with_pred_proj:
        ln(slot('X'), slot('N'), f['x'])
        mv('pp1', slot('N'), slot('H'), FN, f['h'], ACT_GELU)
        mv('pp2', slot('H'), slot('OUT'), f['h'], f['out'])
        pr.ops.append(dict(op='STORE', a=slot('OUT'), n=D, kind='OUT'))

    for o in pr.ops:
        if o['op'] == 'EW':
            assert o['sh'] == 'dyn' or 0 <= o['sh'] <= 31, o
        if o['op'] == 'DOT':
            assert 0 <= o['sh'] < 48

    slots = dict(X=D, POS=D, ACT=10, AEH=768, CS=D, MOD=DEPTH * 6 * D, N=D, M=D, QKV=3072, AO=1024, BR=D, H=2048, OUT=D)
    for i in range(DEPTH):
        for j in range(k_len - 1):
            slots[f'K{i}_{j}'] = 1024
            slots[f'V{i}_{j}'] = 1024
    pr.slots = slots
    return pr


def isqrt48(s):
    r = np.floor(np.sqrt(s.astype(np.float64))).astype(np.int64)
    r = np.where(r * r > s, r - 1, r)
    return np.where((r + 1) * (r + 1) <= s, r + 1, r)


class MachineV2:
    """Bit-exact integer model for the v2 single-token (`R=1`) engine. State arrays have shape [B, n]."""

    def __init__(self, pr, hook=None, persistent=False):
        self.pr, self.hook, self.persistent, self.state = pr, hook, persistent, None
        self.wf = {k: (w.astype(np.float64).T.copy(), b, sh, mr) for k, (w, b, sh, mr) in pr.mats.items()}

    def run(self, x, pos, act, kv_in=None, n_ops=None):
        """x: [B, 192], pos: [B, 192], act: [B, 10], kv_in: list of (k, v) per block per prior pos."""
        pr = self.pr
        B = x.shape[0]
        if self.persistent and self.state is not None:
            vm, sc, score, acc = self.state
        else:
            vm = {k: np.zeros((B, n), dtype=np.int64) for k, n in pr.slots.items()}
            sc = {k: np.zeros((B,), dtype=np.int64) for k in ('MEAN', 'RM', 'SH', 'P0', 'P1', 'P2')}
            score = np.zeros((B, 3), dtype=np.int64)
            acc = np.zeros((B,), dtype=np.int64)

        load_list = [x, pos, act]
        if kv_in is not None:
            for item in kv_in:
                load_list.append(item)
        inputs = iter(load_list)
        stores = {}
        get = lambda s, n: vm[s[0]][:, s[1]:s[1] + n]

        for oi, o in enumerate(pr.ops if n_ops is None else pr.ops[:n_ops]):
            k = o['op']
            if k == 'LOAD':
                vm[o['dst'][0]][:, :o['n']] = next(inputs)
            elif k == 'STORE':
                stores[o['kind']] = get(o['a'], o['n']).copy()
            elif k == 'MATVEC':
                w, b, sh, mr = self.wf[o['mat']]
                a_raw = get(o['a'], o['k'])
                if pr.a_mv_bits < 16:
                    a_sh = 16 - pr.a_mv_bits
                    a_q = sat_bits(rnd(a_raw, a_sh), pr.a_mv_bits).astype(np.float64)
                else:
                    a_q = a_raw.astype(np.float64)
                acc_mv = (a_q @ w).astype(np.int64) + b
                if pr.mantissa_scale:
                    # Exact 64-bit integer product (fits in int64: |acc_mv| < 2^44, mr < 2^16 -> < 2^60)
                    scaled = acc_mv * mr
                    y = sat(rnd(scaled, sh))
                else:
                    y = sat(rnd(acc_mv, sh))
                if o['act']:
                    y = act_apply(pr.tab[o['act']], y)
                vm[o['dst'][0]][:, o['dst'][1]:o['dst'][1] + o['n']] = y
            elif k == 'SUM':
                acc = get(o['a'], o['n']).sum(-1)
            elif k == 'LNMEAN':
                sc['MEAN'] = rnd(acc * MREC, MREC_SH)
            elif k == 'SUMSQ':
                c = get(o['a'], o['n']) - sc['MEAN'][:, None]
                acc = (c * c).sum(-1)
            elif k == 'LNINV':
                s = acc + o['eps']
                bl = np.floor(np.log2(s.astype(np.float64))).astype(np.int64)
                bl = np.where((np.int64(1) << bl) > s, bl - 1, bl)
                bl = np.where((np.int64(2) << bl) <= s, bl + 1, bl)
                e2 = (47 - bl) // 2
                root = isqrt48(s << (2 * e2))
                sc['RM'] = NUM // root
                sc['SH'] = np.maximum(KSH - e2, 0)
            elif k == 'EW':
                a = get(o['a'], o['n'])
                if o['presub']:
                    a = a - sc['MEAN'][:, None]
                bk, bv = o['b']
                b = get(bv, o['n']) if bk == 'vm' else (sc[bv][:, None] if bk == 'sc' else bv)
                sh = sc['SH'][:, None] if o['sh'] == 'dyn' else o['sh']
                y = rnd(a * b, sh)
                if o['c'] is not None:
                    y = y + get(o['c'], o['n'])
                vm[o['dst'][0]][:, o['dst'][1]:o['dst'][1] + o['n']] = sat(y)
            elif k == 'DOT':
                q = get(o['a'], o['n'])
                kk = get(o['b'], o['n'])
                score[:, o['j']] = rnd((q * kk).sum(-1), o['sh'])
            elif k == 'SOFTMAX':
                kl = o['k_len']
                s = score[:, :kl]
                d = np.maximum(s - s.max(-1, keepdims=True), -(1 << 15))
                e = act_apply(pr.tab[ACT_EXP], d)
                tot = e.sum(-1, keepdims=True)
                p = (e << FP_) // tot
                p[:, kl - 1] = (1 << FP_) - p[:, :kl - 1].sum(-1)
                for j in range(3):
                    sc[f'P{j}'] = p[:, j] if j < kl else np.zeros((B,), dtype=np.int64)
            if self.hook is not None:
                self.hook(oi, o, vm, sc, score, acc)
        self.state = (vm, sc, score, acc)
        return stores


def int_rollout_kv(P, ranges, z0, actions, W=8, mantissa_scale=True, a_mv_bits=16):
    """Run exact 5-step integer rollout with K/V cache across batch B."""
    prs = {kl: compile_step_model(P, ranges, W=W, k_len=kl, with_pred_proj=True,
                                  mantissa_scale=mantissa_scale, a_mv_bits=a_mv_bits)
           for kl in (1, 2, 3)}
    machs = {kl: MachineV2(prs[kl]) for kl in (1, 2, 3)}
    f = prs[1].f
    q = lambda v, fr: sat(np.round(v * (1 << fr)).astype(np.int64))
    B = z0.shape[0]
    pos_i = [np.broadcast_to(q(P['pos'][p], f['x']), (B, D)) for p in range(3)]
    acts_i = [q(actions[:, t], f['act']) for t in range(5)]

    def step(x_i, a_i, kl, kv_prev):
        kv_flat = []
        if kv_prev is not None:
            for i in range(DEPTH):
                for j in range(kl - 1):
                    kv_flat.append(kv_prev[i][0][j])
                    kv_flat.append(kv_prev[i][1][j])
        st = machs[kl].run(x_i, pos_i[kl - 1], a_i, kv_in=kv_flat)
        new_kv = []
        for i in range(DEPTH):
            ks = (kv_prev[i][0] if kv_prev else []) + [st[f'K{i}']]
            vs = (kv_prev[i][1] if kv_prev else []) + [st[f'V{i}']]
            new_kv.append((ks, vs))
        # Convert OUT (f['out']) to X (f['x']) for next step
        out_f = st['OUT'].astype(np.float64) / (1 << f['out'])
        return q(out_f, f['x']), out_f, new_kv

    z0_i = q(z0, f['x'])
    z1_i, _, kv = step(z0_i, acts_i[0], 1, None)
    z2_i, _, kv = step(z1_i, acts_i[1], 2, kv)
    z3_i, _, _ = step(z2_i, acts_i[2], 3, kv)
    # Step 3 window: [z1, z2, z3], [a1, a2, a3]
    _, _, kv3 = step(z1_i, acts_i[1], 1, None)
    _, _, kv3 = step(z2_i, acts_i[2], 2, kv3)
    z4_i, _, _ = step(z3_i, acts_i[3], 3, kv3)
    # Step 4 window: [z2, z3, z4], [a2, a3, a4]
    _, _, kv4 = step(z2_i, acts_i[2], 1, None)
    _, _, kv4 = step(z3_i, acts_i[3], 2, kv4)
    _, z5_f, _ = step(z4_i, acts_i[4], 3, kv4)
    return z5_f


if __name__ == '__main__':
    import json
    _, model = K.load_torch_model()
    P = K.fold({k: v.double().numpy() for k, v in model.state_dict().items()})
    d = np.load(K.HERE / 'real_latents.npz')
    z, a = d['z'].astype(np.float64), d['actions'].astype(np.float64)
    ranges = calibrate(P, z[:12], a[:12])
    ref = K.rollout_kv(P, z[12:, 0], a[12:])
    ref_norm = float(np.linalg.norm(ref, axis=-1).mean())
    rows = []
    for label, W, ms, amv in [
        ('v1_W8A16_pow2', 8, False, 16),
        ('v2_W8A16_mantissa', 8, True, 16),
        ('v2_W10A16_mantissa', 10, True, 16),
        ('v2_W8A9_mantissa_dualmac', 8, True, 9),
        ('v2_W8A8_mantissa_dualmac', 8, True, 8),
        ('v2_W6A16_mantissa', 6, True, 16),
    ]:
        out = int_rollout_kv(P, ranges, z[12:, 0], a[12:], W=W, mantissa_scale=ms, a_mv_bits=amv)
        rel_err = float(np.linalg.norm(out - ref, axis=-1).mean() / ref_norm)
        max_abs = float(np.abs(out - ref).max())
        rows.append({'config': label, 'W': W, 'mantissa_scale': ms, 'a_mv_bits': amv,
                     'rel_l2_err_pct': round(rel_err * 100, 3), 'max_abs_err': round(max_abs, 5)})
        print(f"{label:28s} rel_l2={rel_err*100:.3f}%  max_abs={max_abs:.5f}", flush=True)
    (K.HERE / 'results/step2_formats_v2.json').write_text(json.dumps(rows, indent=2) + '\n')
