"""FPGA v2 Step 4: encode programs/streams for wm_engine_v2 and predict exact cycles & checksums."""
import numpy as np
import fixed_v2 as F

A, AW = 16, 13
OPC = dict(HALT=0, LOAD=1, STORE=2, EW=3, MATVEC=4, SUM=5, SUMSQ=6, DOT=7, LNMEAN=8, LNINV=9, SOFTMAX=10)
SCIDX = dict(RM=0, P0=1, P1=2, P2=3)
DR_EW, DR_RED, DR_MV = 4, 9, 14
PRIME = 0x100000001B3
CFOLD = 0x9E3779B97F4A7C15


class LayoutV2:
    def __init__(self, pr, L):
        self.L, self.base, w = L, {}, 0
        for name, n in pr.slots.items():
            self.base[name] = w
            w += -(-n // L)
        self.words = w
        self.maw = max(1, (w - 1).bit_length())
        self.depth = 1 << self.maw
        assert L % 4 == 0 and 64 % L == 0 and self.maw <= AW

    def addr(self, slot):
        assert slot[1] % self.L == 0
        return self.base[slot[0]] + slot[1] // self.L


def encode(pr, lay):
    L, words = lay.L, []
    for o in pr.ops:
        k = o['op']
        f = dict(op=OPC[k])
        nw = lambda n: -(-n // L)
        if k == 'LOAD':
            f.update(dst=lay.addr(o['dst']), nw=nw(o['n']))
        elif k == 'STORE':
            f.update(a=lay.addr(o['a']), nw=nw(o['n']))
        elif k == 'MATVEC':
            assert o['n'] % L == 0
            f.update(a=lay.addr(o['a']), dst=lay.addr(o['dst']), nw=nw(o['k']), nout=o['n'], act=o['act'])
        elif k == 'SUM':
            f.update(a=lay.addr(o['a']), nw=nw(o['n']), bsel=2, imm=1)
        elif k == 'SUMSQ':
            f.update(a=lay.addr(o['a']), nw=nw(o['n']), bsel=3, presub=1)
        elif k == 'DOT':
            f.update(a=lay.addr(o['a']), b=lay.addr(o['b']), nw=nw(o['n']), jrow=o['j'], sh=o['sh'], bsel=0)
        elif k == 'LNINV':
            f.update(imm=o['eps'])
        elif k == 'SOFTMAX':
            f.update(klen=o['k_len'])
        elif k == 'EW':
            f.update(a=lay.addr(o['a']), dst=lay.addr(o['dst']), nw=nw(o['n']), presub=o['presub'])
            bk, bv = o['b']
            if bk == 'vm':
                f.update(bsel=0, b=lay.addr(bv))
            elif bk == 'sc':
                f.update(bsel=1, bidx=SCIDX[bv])
            else:
                f.update(bsel=2, imm=bv)
            if o['c'] is not None:
                f.update(cen=1, c=lay.addr(o['c']))
            if o['sh'] == 'dyn':
                f.update(dynsh=1)
            else:
                assert 0 <= o['sh'] <= 31
                f.update(sh=o['sh'])
        g = lambda n: f.get(n, 0)
        assert g('imm') < 2 ** 17 and g('nw') < 1024 and g('nout') < 4096
        w = (g('op') | g('dst') << 4 | g('a') << 17 | g('b') << 30 | g('c') << 43 | g('nw') << 56 | g('nout') << 66
             | g('sh') << 78 | g('imm') << 84 | g('presub') << 102 | g('bsel') << 103 | g('bidx') << 105
             | g('cen') << 110 | g('dynsh') << 111 | g('act') << 112 | g('jrow') << 114 | g('klen') << 116)
        words.append(w)
    words.append(0)
    return words


def weight_stream(pr, L):
    """Per output row: header {mr[61:46], sh[45:40], bias[39:0]}, then ceil(K/L) words of W-bit lanes."""
    W, out = pr.W, []
    assert L * W >= 62
    mask = (1 << W) - 1
    for o in pr.ops:
        if o['op'] != 'MATVEC':
            continue
        wi, bi, sh, mr = pr.mats[o['mat']]
        n, k = wi.shape
        nw = -(-k // L)
        pad = np.zeros((n, nw * L), dtype=np.int64)
        pad[:, :k] = wi
        lanes = (pad & mask).reshape(n, nw, L)
        for r in range(n):
            hdr = ((int(mr[r]) & 0xFFFF) << 46) | ((int(sh[r]) & 0x3F) << 40) | (int(bi[r]) & ((1 << 40) - 1))
            out.append(hdr)
            for j in range(nw):
                v = 0
                for l in range(L - 1, -1, -1):
                    v = (v << W) | int(lanes[r, j, l])
                out.append(v)
    return out


def pack_words(vec, L):
    n = len(vec)
    nw = -(-n // L)
    pad = np.zeros(nw * L, dtype=np.int64)
    pad[:n] = vec
    out = []
    for j in range(nw):
        v = 0
        for l in range(L - 1, -1, -1):
            v = (v << 16) | (int(pad[j * L + l]) & 0xFFFF)
        out.append(v)
    return out


def din_stream(pr, L, x, pos, act, kv_in=None):
    """x: [C, 192], pos: [192], act: [C, 10], kv_in: list of [C, 1024] arrays."""
    C = x.shape[0]
    arrays = [x, np.broadcast_to(pos[None], (C, len(pos))), act]
    if kv_in:
        arrays.extend(kv_in)
    out = []
    for arr in arrays:
        for c in range(C):
            out += pack_words(arr[c], L)
    return out


def table_words(pr):
    t = [0] * 2048
    for fn, (val, diff, off, hi) in pr.tab.items():
        for i in range(F.TSEG):
            t[fn * 512 + i] = ((int(val[i]) & 0xFFFF) << 16) | (int(diff[i]) & 0xFFFF)
    return t


def op_cycles(o, L, EW_L=2, C=1, dual_mac=0):
    """Exact active clock cycles of one operation in wm_engine_v2, including fetch and decode."""
    k = o['op']
    nw = lambda n: -(-n // L)
    ew_steps = L // EW_L
    dm = 1 if (dual_mac and (C % 2 == 0)) else 0
    if k == 'LOAD':
        c = C * nw(o['n']) + 2
    elif k == 'STORE':
        c = C * nw(o['n']) + 3
    elif k == 'MATVEC':
        c = o['n'] * (nw(o['k']) + 1) + DR_MV + 1
    elif k in ('SUM', 'SUMSQ'):
        c = (1 + dm) * nw(o['n']) + DR_RED + 1
    elif k == 'DOT':
        c = (2 + dm) * nw(o['n']) + DR_RED + 1
    elif k == 'EW':
        rd_phases = 1 + (o['b'][0] == 'vm') + (o['c'] is not None)
        c = nw(o['n']) * (rd_phases + ew_steps) + DR_EW + 1
    elif k == 'LNMEAN':
        c = 6
    elif k == 'LNINV':
        c = 72
    elif k == 'SOFTMAX':
        kl = o['k_len']
        c = 3 + 4 * kl + 42 * (kl - 1) + 3
    else:
        raise ValueError(k)
    return c + 2


def op_macs(o, L, EW_L=2, C=1):
    k = o['op']
    nw = lambda n: -(-n // L)
    if k == 'MATVEC':
        return o['n'] * nw(o['k']) * L * C
    if k in ('SUM', 'SUMSQ', 'DOT'):
        return nw(o['n']) * L * C
    if k == 'EW':
        return nw(o['n']) * L * C
    return 0


class MirrorV2:
    """Runs MachineV2 and records exact per-op (pc, cycles, macs, checksum) for Verilator verification."""

    def __init__(self, pr, L, EW_L=2, C=1, dual_mac=0):
        self.pr, self.lay, self.EW_L, self.C, self.dual_mac = pr, LayoutV2(pr, L), EW_L, C, dual_mac
        n = self.lay.depth * L + 6 + 3 + 1
        pw = np.ones(n, dtype=np.uint64)
        pw[1:] = np.uint64(PRIME)
        with np.errstate(over='ignore'):
            self.pow = np.multiply.accumulate(pw)[::-1].copy()
        self.mach = F.MachineV2(pr, hook=self._hook, persistent=True)
        self.trace, self.cyc, self.mac = [], 0, 0

    def _hook(self, oi, o, vm, sc, score, acc):
        lay, L, hall = self.lay, self.lay.L, 0
        for c in range(self.C):
            img = np.zeros((lay.depth * L,), dtype=np.int64)
            for name, n in self.pr.slots.items():
                b = lay.base[name] * L
                img[b:b + n] = vm[name][c]
            scal = np.array([
                sc['MEAN'][c] & 0xFFFF,
                sc['RM'][c] & 0x3FFFF,
                sc['SH'][c] & 0x3F,
                sc['P0'][c] & 0x3FFFF,
                sc['P1'][c] & 0x3FFFF,
                sc['P2'][c] & 0x3FFFF,
            ], dtype=np.int64)
            vals = np.concatenate([
                img & 0xFFFF,
                scal,
                score[c] & 0xFFFFFFFF,
                np.array([acc[c] & ((1 << 48) - 1)], dtype=np.int64),
            ])
            with np.errstate(over='ignore'):
                h = int(np.sum((vals.astype(np.uint64) + np.uint64(1)) * self.pow, dtype=np.uint64))
            hall = (hall * CFOLD + h) & ((1 << 64) - 1)
        self.cyc += op_cycles(o, L, self.EW_L, self.C, dual_mac=self.dual_mac)
        self.mac += op_macs(o, L, self.EW_L, self.C)
        self.trace.append((oi, self.cyc, self.mac, hall))

    def call(self, x, pos, act, kv_in=None):
        self.cyc, self.mac = 0, 0
        return self.mach.run(x, np.broadcast_to(pos[None], (self.C, len(pos))), act, kv_in=kv_in)


def write_hex(path, words, bits):
    with open(path, 'w') as fh:
        fh.write('\n'.join(f'{w:0{(bits + 3) // 4}x}' for w in words) + '\n')
