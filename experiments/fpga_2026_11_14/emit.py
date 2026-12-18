"""Step 4: turn a compiled program into ROM/stream files and predict every cycle and checksum."""
import numpy as np
import fixed as F

R, A, AW = F.R, 16, 13
OPC = dict(HALT=0, LOAD=1, STORE=2, EW=3, MATVEC=4, SUM=5, SUMSQ=6, DOT=7, LNMEAN=8, LNINV=9, SOFTMAX=10)
SCIDX = dict(RM=0, P0=1, P1=2, P2=3)
DR_EW, DR_RED, DR_MV = 6, 9, 13
PRIME = 0x100000001B3
CFOLD = 0x9E3779B97F4A7C15


class Layout:
    def __init__(self, pr, L):
        self.L, self.base, w = L, {}, 0
        for name, n in pr.slots.items():
            self.base[name] = w; w += -(-n // L)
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
        k = o['op']; f = dict(op=OPC[k])
        nw = lambda n: -(-n // L)
        if k == 'LOAD': f.update(dst=lay.addr(o['dst']), nw=nw(o['n']))
        elif k == 'STORE': f.update(a=lay.addr(o['a']), nw=nw(o['n']), jrow=o['row'])
        elif k == 'MATVEC':
            assert o['n'] % L == 0
            f.update(a=lay.addr(o['a']), dst=lay.addr(o['dst']), nw=nw(o['k']), nout=o['n'], act=o['act'])
        elif k == 'SUM': f.update(a=lay.addr(o['a']), nw=nw(o['n']), bsel=2, imm=1)
        elif k == 'SUMSQ': f.update(a=lay.addr(o['a']), nw=nw(o['n']), bsel=3, presub=1)
        elif k == 'DOT': f.update(a=lay.addr(o['a']), b=lay.addr(o['b']), nw=nw(o['n']), jrow=o['j'], sh=o['sh'], bsel=0)
        elif k == 'LNINV': f.update(imm=o['eps'])
        elif k == 'EW':
            f.update(a=lay.addr(o['a']), dst=lay.addr(o['dst']), nw=nw(o['n']), presub=o['presub'])
            if 'abc' in o: f.update(abc=1, arow=o['abc'])
            bk, bv = o['b']
            if bk == 'vm': f.update(bsel=0, b=lay.addr(bv))
            elif bk == 'sc': f.update(bsel=1, bidx=SCIDX[bv])
            else: f.update(bsel=2, imm=bv)
            if o['c'] is not None: f.update(cen=1, c=lay.addr(o['c']))
            if o['sh'] == 'dyn': f.update(dynsh=1)
            else:
                assert 0 <= o['sh'] <= 31, 'elementwise shift must fit the 5-bit engine shifter'
                f.update(sh=o['sh'])
        g = lambda n: f.get(n, 0)
        assert g('imm') < 2 ** 17 and g('nw') < 1024 and g('nout') < 4096
        w = (g('op') | g('dst') << 4 | g('a') << 17 | g('b') << 30 | g('c') << 43 | g('nw') << 56 | g('nout') << 66
             | g('sh') << 78 | g('imm') << 84 | g('presub') << 102 | g('bsel') << 103 | g('bidx') << 105
             | g('abc') << 107 | g('arow') << 108 | g('cen') << 110 | g('dynsh') << 111 | g('act') << 112 | g('jrow') << 114)
        words.append(w)
    words.append(0)
    return words


def weight_stream(pr, L):
    """Per output row: one header word {shift[45:40], bias[39:0]}, then K/L words of W-bit lanes."""
    W, out = pr.W, []
    assert L * W >= 46
    mask = (1 << W) - 1
    for o in pr.ops:
        if o['op'] != 'MATVEC': continue
        wi, bi, sh = pr.mats[o['mat']]
        n, k = wi.shape; nw = -(-k // L)
        pad = np.zeros((n, nw * L), dtype=np.int64); pad[:, :k] = wi
        lanes = (pad & mask).reshape(n, nw, L)
        for r in range(n):
            out.append((int(sh[r]) << 40) | (int(bi[r]) & ((1 << 40) - 1)))
            for j in range(nw):
                v = 0
                for l in range(L - 1, -1, -1): v = (v << W) | int(lanes[r, j, l])
                out.append(v)
    return out


def pack_words(vec, L):
    """int array [n] -> list of L-lane 16-bit words (zero padded)."""
    n = len(vec); nw = -(-n // L)
    pad = np.zeros(nw * L, dtype=np.int64); pad[:n] = vec
    out = []
    for j in range(nw):
        v = 0
        for l in range(L - 1, -1, -1): v = (v << 16) | (int(pad[j * L + l]) & 0xFFFF)
        out.append(v)
    return out


def din_stream(pr, L, x, pos, act):
    """LOAD order: X, POS, ACT; within each, candidate by candidate, row by row. x, act: [C, R, n]; pos: [R, n]."""
    out = []
    for arr in (x, np.broadcast_to(pos, (x.shape[0],) + pos.shape), act):
        for c in range(x.shape[0]):
            for r in range(R): out += pack_words(arr[c, r], L)
    return out


def table_words(pr):
    t = [0] * 2048
    for fn, (val, diff, off, hi) in pr.tab.items():
        for i in range(F.TSEG):
            t[fn * 512 + i] = ((int(val[i]) & 0xFFFF) << 16) | (int(diff[i]) & 0xFFFF)
    return t


def op_cycles(o, L, C=1):
    """Active clock cycles of one operation, including its fetch and decode."""
    k = o['op']; nw = lambda n: -(-n // L)
    if k == 'LOAD': c = C * R * nw(o['n']) + 2
    elif k == 'STORE': c = C * nw(o['n']) + 3
    elif k == 'MATVEC': c = o['n'] * (nw(o['k']) + 1) + DR_MV + 1
    elif k in ('SUM', 'SUMSQ'): c = nw(o['n']) + DR_RED + 1
    elif k == 'DOT': c = 2 * nw(o['n']) + DR_RED + 1
    elif k == 'EW': c = nw(o['n']) * (1 + (o['b'][0] == 'vm') + (o['c'] is not None)) + DR_EW + 1
    elif k == 'LNMEAN': c = 3 * R + 3
    elif k == 'LNINV': c = R * 69 + 3
    elif k == 'SOFTMAX': c = sum(3 + 4 * (r + 1) + 42 * r for r in range(R)) + 3
    return c + 2


def op_macs(o, L, C=1):
    k = o['op']; nw = lambda n: -(-n // L)
    if k == 'MATVEC': return o['n'] * nw(o['k']) * L * R * C
    if k in ('SUM', 'SUMSQ', 'DOT', 'EW'): return nw(o['n']) * L * R * C
    return 0


class Mirror:
    """Runs the integer machine for one hardware call and records what the testbench must see."""

    def __init__(self, pr, L, C=1):
        self.pr, self.lay, self.C = pr, Layout(pr, L), C
        n = R * self.lay.depth * L + R * 6 + R * R + R
        pw = np.ones(n, dtype=np.uint64); pw[1:] = np.uint64(PRIME)
        with np.errstate(over='ignore'): self.pow = np.multiply.accumulate(pw)[::-1].copy()
        self.mach = F.Machine(pr, hook=self._hook, persistent=True)
        self.trace, self.cyc, self.mac = [], 0, 0

    def _hook(self, oi, o, vm, sc, score, acc):
        lay, L, hall = self.lay, self.lay.L, 0
        for c in range(self.C):                                  # one checksum per candidate, then folded together
            img = np.zeros((R, lay.depth * L), dtype=np.int64)
            for name, n in self.pr.slots.items():
                b = lay.base[name] * L; img[:, b:b + n] = vm[name][c]
            scal = np.stack([sc[k][c] for k in ('MEAN', 'RM', 'SH', 'P0', 'P1', 'P2')], 1)   # [R, 6]
            vals = np.concatenate([(img & 0xFFFF).ravel(), scal.ravel() & np.array([0xFFFF, 0x3FFFF, 0x3F, 0x3FFFF, 0x3FFFF, 0x3FFFF] * R),
                                   score[c].ravel() & 0xFFFFFFFF, acc[c] & ((1 << 48) - 1)])
            with np.errstate(over='ignore'):
                h = int(np.sum((vals.astype(np.uint64) + np.uint64(1)) * self.pow, dtype=np.uint64))
            hall = (hall * CFOLD + h) & (2 ** 64 - 1)
        self.cyc += op_cycles(o, L, self.C); self.mac += op_macs(o, L, self.C)
        self.trace.append((oi, self.cyc, self.mac, hall))

    def call(self, x, pos, act):
        """x: [C, R, 192], act: [C, R, 10], pos: [R, 192]. Returns every candidate's rows, [C, R, 192]."""
        self.cyc, self.mac = 0, 0
        return self.mach.run(x, pos[None], act)


def write_hex(path, words, bits):
    with open(path, 'w') as fh:
        fh.write('\n'.join(f'{w:0{(bits + 3) // 4}x}' for w in words) + '\n')
