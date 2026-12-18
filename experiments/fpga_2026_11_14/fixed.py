"""Step 2/4: fixed-point compiler and bit-accurate integer model of the predictor engine.

The compiler turns the folded float model into (a) a list of engine operations and (b) the
integer weight stream. `Machine.run` executes exactly those operations with integer arithmetic,
defining every value the hardware must produce. Integers are carried in float64 for the big
matrix products (exact below 2^53) and int64 elsewhere.

Number conventions
  activations  A=16 bit signed, per-tensor binary point (frac bits), saturating
  weights      W bit signed, per-output-row binary point, shift carried in the row header
  rounding     round to nearest, ties toward +inf:  rnd(v,s) = (v + 2^(s-1)) >> s
"""
import math
from pathlib import Path
import numpy as np
import kernel as K

A = 16
AMAX, AMIN = (1 << (A - 1)) - 1, -(1 << (A - 1))
D, HEADS, DH, DEPTH, R = K.D, K.HEADS, K.DH, K.DEPTH, K.T
FN, FE, FP_, FD = 11, 14, 15, 11          # LayerNorm out, exp out, probability, score-difference frac bits
MREC, MREC_SH = round(2 ** 24 / D), 24    # mean = rnd(sum * MREC, 24)
NUM = round(math.sqrt(D) * 2 ** 36)       # LayerNorm reciprocal numerator
KSH = 36 - FN
ACT_NONE, ACT_GELU, ACT_SILU, ACT_EXP = 0, 1, 2, 3
TSEG, TSH = 512, 6                        # table segments, input bits per segment


def rnd(v, s):
    v = np.asarray(v, dtype=np.int64)
    if np.isscalar(s) or np.ndim(s) == 0:
        return v if s == 0 else (v + (np.int64(1) << np.int64(s - 1))) >> np.int64(s)
    s = np.asarray(s, dtype=np.int64)
    return np.where(s > 0, (v + (np.int64(1) << np.maximum(s - 1, 0))) >> s, v)


def sat(v): return np.clip(v, AMIN, AMAX)


def frac_for(maxabs, margin=1.25):
    """Largest frac bits so that maxabs*margin fits in A bits."""
    return int(A - 1 - math.ceil(math.log2(max(maxabs * margin, 1e-9))))


def make_table(fn, f_in):
    """512 segments of 2^TSH input steps. Returns (val[512], diff[512], offset, hi_const or None)."""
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
    """Record max |value| of every signal on real scenes: recorded actions and CEM-like N(0,1) actions."""
    probe = {}
    rng = np.random.default_rng(seed)
    acts = np.concatenate([a] + [rng.standard_normal(a.shape) * s for s in (1.0, 1.0, 0.5, 2.0)][:max(1, n_rand // 16)], 0)
    z0 = np.concatenate([z[:, 0]] * (len(acts) // len(z)), 0)
    K.rollout(P, z0, acts, call=lambda P_, x, c: K.predictor_call(P_, x, c, probe))
    return {k: max(v) for k, v in probe.items()}


def compile_model(P, ranges, W=8, per_row=True, margin=1.25, f_override=None):
    """Formats, quantized weight rows and the operation list (value-level; addresses added by emit)."""
    f = {n: frac_for(ranges[n], margin) for n in
         ('x', 'm1', 'm2', 'q', 'k', 'v', 'br1', 'br2', 'out', 'act',
          'mod_shift1', 'mod_scale1', 'mod_gate1', 'mod_shift2', 'mod_scale2', 'mod_gate2')}
    # activation inputs: table domain is +-8 at 11 frac bits, +-16 at 10; one SiLU table serves both layers
    f['ae1'] = f['c'] = min(frac_for(max(ranges['ae1'], ranges['c']), margin), 11)
    f['h'] = min(frac_for(max(ranges['h'], ranges['ph']), margin), 11)
    f['mod_shift1'], f['mod_shift2'] = f['m1'], f['m2']     # added after the product, so share its format
    f['n'] = FN
    if f_override: f.update(f_override)
    pr = Program(); pr.f, pr.W, pr.ops, pr.mats = f, W, [], {}
    pr.tab = {ACT_GELU: make_table(ACT_GELU, f['h']), ACT_EXP: make_table(ACT_EXP, FD),
              ACT_SILU: make_table(ACT_SILU, f['c'])}
    wmax = (1 << (W - 1)) - 1

    def matrix(name, fx, fy_rows):
        w, b = P[name + '_w'], P[name + '_b']
        rowmax = np.abs(w).max(1) if per_row else np.full(len(w), np.abs(w).max())
        fw = np.floor(np.log2(wmax / np.maximum(rowmax, 1e-30))).astype(np.int64)
        fw = np.minimum(fw, 40 - fx)
        fw = np.maximum(fw, fy_rows - fx)                     # output shift must be >= 0
        wi = np.clip(np.round(w * np.exp2(fw)[:, None]), -wmax - 1, wmax).astype(np.int64)
        bi = np.round(b * np.exp2(fw + fx)).astype(np.int64)
        sh = fw + fx - fy_rows
        assert sh.min() >= 0 and sh.max() < 64 and np.abs(bi).max() < 2 ** 39
        pr.mats[name] = (wi, bi, sh)

    def mv(name, src, dst, fx, fy_rows, act=ACT_NONE):
        n, k = P[name + '_w'].shape
        matrix(name, fx, np.broadcast_to(np.asarray(fy_rows, dtype=np.int64), (n,)))
        pr.ops.append(dict(op='MATVEC', mat=name, a=src, dst=dst, k=k, n=n, act=act))

    def ln(src, dst, fsrc):
        pr.ops.append(dict(op='SUM', a=src, n=D))
        pr.ops.append(dict(op='LNMEAN'))
        pr.ops.append(dict(op='SUMSQ', a=src, n=D))
        pr.ops.append(dict(op='LNINV', eps=max(1, round(D * 1e-6 * 4 ** fsrc))))
        pr.ops.append(dict(op='EW', a=src, dst=dst, n=D, presub=1, b=('sc', 'RM'), c=None, sh='dyn'))

    ew = lambda a, b, c, dst, sh, n=D: pr.ops.append(dict(op='EW', a=a, dst=dst, n=n, presub=0, b=b, c=c, sh=sh))
    slot = lambda name, off=0: (name, off)
    pr.ops.append(dict(op='LOAD', dst=slot('X'), n=D))
    pr.ops.append(dict(op='LOAD', dst=slot('POS'), n=D))
    pr.ops.append(dict(op='LOAD', dst=slot('ACT'), n=10))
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
        for h in range(HEADS):
            for j in range(R):
                pr.ops.append(dict(op='DOT', a=slot('QKV', h * DH), b=slot('QKV', 1024 + h * DH), j=j, n=DH,
                                   sh=f['q'] + f['k'] + 3 - FD))
            pr.ops.append(dict(op='SOFTMAX'))
            for j in range(R):
                pr.ops.append(dict(op='EW', a=slot('QKV', 2048 + h * DH), abc=j, dst=slot('AO', h * DH), n=DH, presub=0,
                                   b=('sc', f'P{j}'), c=slot('AO', h * DH) if j else None, sh=FP_))
        mv(f'out{i}', slot('AO'), slot('BR'), f['v'], f['br1'])
        ew(slot('BR'), ('vm', mo(2)), slot('X'), slot('X'), f['br1'] + f['mod_gate1'] - f['x'])
        ln(slot('X'), slot('N'), f['x'])
        ew(slot('N'), ('vm', mo(4)), mo(3), slot('M'), FN + f['mod_scale2'] - f['m2'])
        ln(slot('M'), slot('N'), f['m2'])
        mv(f'fc1_{i}', slot('N'), slot('H'), FN, f['h'], ACT_GELU)
        mv(f'fc2_{i}', slot('H'), slot('BR'), f['h'], f['br2'])
        ew(slot('BR'), ('vm', mo(5)), slot('X'), slot('X'), f['br2'] + f['mod_gate2'] - f['x'])
    ln(slot('X'), slot('N'), f['x'])
    mv('pp1', slot('N'), slot('H'), FN, f['h'], ACT_GELU)
    mv('pp2', slot('H'), slot('OUT'), f['h'], f['out'])
    for r in range(R): pr.ops.append(dict(op='STORE', a=slot('OUT'), n=D, row=r))   # every row, host picks T-1
    for o in pr.ops:
        if o['op'] == 'EW': assert o['sh'] == 'dyn' or 0 <= o['sh'] < 48, o
        if o['op'] == 'DOT': assert 0 <= o['sh'] < 48
    pr.slots = dict(X=D, POS=D, ACT=10, AEH=768, CS=D, MOD=DEPTH * 6 * D, N=D, M=D, QKV=3072, AO=1024, BR=D, H=2048, OUT=D)
    return pr


def isqrt48(s):
    """Integer square root of a non-negative int64 array (exact)."""
    r = np.floor(np.sqrt(s.astype(np.float64))).astype(np.int64)
    r = np.where(r * r > s, r - 1, r)
    return np.where((r + 1) * (r + 1) <= s, r + 1, r)


class Machine:
    """Value-exact model. State arrays have shape [B, R, n]."""

    def __init__(self, pr, hook=None, persistent=False):
        self.pr, self.hook, self.persistent, self.state = pr, hook, persistent, None
        self.wf = {k: (w.astype(np.float64).T.copy(), b, sh) for k, (w, b, sh) in pr.mats.items()}

    def run(self, x, pos, act, n_ops=None):
        pr = self.pr
        B = x.shape[0]
        if self.persistent and self.state is not None:
            vm, sc, score, acc = self.state
        else:
            vm = {k: np.zeros((B, R, n), dtype=np.int64) for k, n in pr.slots.items()}
            sc = {k: np.zeros((B, R), dtype=np.int64) for k in ('MEAN', 'RM', 'SH', 'P0', 'P1', 'P2')}
            score = np.zeros((B, R, R), dtype=np.int64)
            acc = np.zeros((B, R), dtype=np.int64)
        inputs = iter((x, pos, act)); out = None
        get = lambda s, n: vm[s[0]][:, :, s[1]:s[1] + n]
        for oi, o in enumerate(pr.ops if n_ops is None else pr.ops[:n_ops]):
            k = o['op']
            if k == 'LOAD':
                vm[o['dst'][0]][:, :, :o['n']] = next(inputs)
            elif k == 'STORE':
                out = get(o['a'], o['n']).copy()
            elif k == 'MATVEC':
                w, b, sh = self.wf[o['mat']]
                a = get(o['a'], o['k']).astype(np.float64)
                y = sat(rnd((a @ w).astype(np.int64) + b, sh))
                if o['act']: y = act_apply(pr.tab[o['act']], y)
                vm[o['dst'][0]][:, :, o['dst'][1]:o['dst'][1] + o['n']] = y
            elif k == 'SUM':
                acc = get(o['a'], o['n']).sum(-1)
            elif k == 'LNMEAN':
                sc['MEAN'] = rnd(acc * MREC, MREC_SH)
            elif k == 'SUMSQ':
                c = get(o['a'], o['n']) - sc['MEAN'][:, :, None]
                acc = (c * c).sum(-1)
            elif k == 'LNINV':
                s = acc + o['eps']
                bl = np.floor(np.log2(s.astype(np.float64))).astype(np.int64)
                bl = np.where((np.int64(1) << bl) > s, bl - 1, bl); bl = np.where((np.int64(2) << bl) <= s, bl + 1, bl)
                e2 = (47 - bl) // 2
                root = isqrt48(s << (2 * e2))
                sc['RM'] = NUM // root
                sc['SH'] = np.maximum(KSH - e2, 0)
            elif k == 'EW':
                a = get(o['a'], o['n'])
                if 'abc' in o: a = np.broadcast_to(a[:, o['abc']:o['abc'] + 1], a.shape)
                if o['presub']: a = a - sc['MEAN'][:, :, None]
                bk, bv = o['b']
                b = get(bv, o['n']) if bk == 'vm' else (sc[bv][:, :, None] if bk == 'sc' else bv)
                sh = sc['SH'][:, :, None] if o['sh'] == 'dyn' else o['sh']
                y = rnd(a * b, sh)
                if o['c'] is not None: y = y + get(o['c'], o['n'])
                vm[o['dst'][0]][:, :, o['dst'][1]:o['dst'][1] + o['n']] = sat(y)
            elif k == 'DOT':
                q = get(o['a'], o['n']); kk = get(o['b'], o['n'])[:, o['j']]
                score[:, :, o['j']] = rnd((q * kk[:, None]).sum(-1), o['sh'])
            elif k == 'SOFTMAX':
                for r in range(R):
                    s = score[:, r, :r + 1]
                    d = np.maximum(s - s.max(-1, keepdims=True), -(1 << 15))
                    e = act_apply(pr.tab[ACT_EXP], d)
                    tot = e.sum(-1, keepdims=True)
                    p = (e << FP_) // tot                     # floor for j < r; the last weight takes the remainder
                    p[:, r] = (1 << FP_) - p[:, :r].sum(-1)
                    for j in range(R):
                        sc[f'P{j}'][:, r] = p[:, j] if j <= r else 0
            if k == 'DOT': assert np.abs(score).max() < 2 ** 31
            if self.hook is not None: self.hook(oi, o, vm, sc, score, acc)
        self.state = (vm, sc, score, acc)
        return out


def int_call(P, pr, mach):
    """Wrap the integer machine with the float interface of kernel.predictor_call."""
    f = pr.f
    q = lambda v, fr: sat(np.round(v * (1 << fr)).astype(np.int64))
    pos = q(P['pos'], f['x'])

    def call(P_, x, a):
        B, Tn = x.shape[0], x.shape[1]
        xi = np.zeros((B, R, D), dtype=np.int64); ai = np.zeros((B, R, 10), dtype=np.int64)
        xi[:, :Tn] = q(x, f['x']); ai[:, :Tn] = q(a, f['act'])
        out = mach.run(xi, np.broadcast_to(pos, (B, R, D)), ai)
        return out[:, :Tn].astype(np.float64) / (1 << f['out'])
    return call
