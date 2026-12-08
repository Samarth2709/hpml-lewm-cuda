"""Build and run Verilator simulation for wm_engine_v2 and verify bit-exact + cycle-exact agreement."""
import argparse
import json
import subprocess
import sys
import time
import numpy as np
import kernel_v2 as K
import fixed_v2 as F
import emit_v2 as E

HERE = K.HERE


def setup(W=8, k_len=3, with_pred_proj=True, mantissa_scale=True, a_mv_bits=16):
    d = np.load(HERE / 'real_latents.npz')
    z, a = d['z'].astype(np.float64), d['actions'].astype(np.float64)
    _, model = K.load_torch_model()
    P = K.fold({k: v.double().numpy() for k, v in model.state_dict().items()})
    ranges = F.calibrate(P, z[:12], a[:12])
    pr = F.compile_step_model(P, ranges, W=W, k_len=k_len, with_pred_proj=with_pred_proj,
                              mantissa_scale=mantissa_scale, a_mv_bits=a_mv_bits)
    return P, ranges, pr, z, a


def build(L, EW_L, W, lay, wdepth, ddepth, ncalls, rtl, bdir, C=1, mantissa_scale=1, dual_mac=0, a_mv_bits=16):
    cmd = [
        'verilator', '--binary', '-j', '4', '--timing', '-Wno-fatal', '-O3',
        '--top-module', 'tb_v2', '-Mdir', str(bdir / 'obj'),
        f'-GL={L}', f'-GEW_L={EW_L}', f'-GW={W}', f'-GMAW={lay.maw}',
        f'-GWDEPTH={wdepth}', f'-GDDEPTH={ddepth}', f'-GNCALLS={ncalls}', f'-GC={C}',
        f'-GMANTISSA_SCALE={int(mantissa_scale)}', f'-GDUAL_MAC={int(dual_mac)}', f'-GA_MV={a_mv_bits}',
        str(HERE / 'tb/tb_v2.sv'), str(rtl),
    ]
    r = subprocess.run(cmd, cwd=bdir, capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stdout[-3000:] + r.stderr[-3000:])


def run_case(P, pr, L, calls, EW_L=2, stall=0, rtl=None, tag='sim_v2', keep_build=False, dual_mac=0):
    """calls: list of (x[C,192], act[C,10], kv_in_list_or_None)."""
    norm_calls = []
    for item in calls:
        x, act = item[0], item[1]
        kv_in = item[2] if len(item) > 2 else None
        if x.ndim == 1:
            x, act = x[None], act[None]
        norm_calls.append((x, act, kv_in))
    C = norm_calls[0][0].shape[0]
    rtl = rtl or HERE / 'rtl/wm_engine_v2.v'
    bdir = HERE / 'build' / tag
    bdir.mkdir(parents=True, exist_ok=True)
    lay = E.LayoutV2(pr, L)
    mir = E.MirrorV2(pr, L, EW_L=EW_L, C=C, dual_mac=dual_mac)
    pos = F.sat(np.round(P['pos'][pr.k_len - 1] * (1 << pr.f['x'])).astype(np.int64))
    din, exp_out, exp_trace = [], [], []
    for x, act, kv_in in norm_calls:
        din += E.din_stream(pr, L, x, pos, act, kv_in)
        exp_out.append(mir.call(x, pos, act, kv_in))
        exp_trace.append(list(mir.trace))
        mir.trace.clear()
    ws = E.weight_stream(pr, L)
    E.write_hex(bdir / 'prog.hex', E.encode(pr, lay) + [0] * (1024 - len(pr.ops) - 1), 128)
    E.write_hex(bdir / 'act_table.hex', E.table_words(pr), 32)
    E.write_hex(bdir / 'wstream.hex', ws, L * pr.W)
    E.write_hex(bdir / 'din.hex', din, L * 16)
    if not (keep_build and (bdir / 'obj/Vtb_v2').exists()):
        build(L, EW_L, pr.W, lay, len(ws), len(din), len(norm_calls), rtl, bdir,
              C=C, mantissa_scale=pr.mantissa_scale, dual_mac=dual_mac, a_mv_bits=pr.a_mv_bits)
    t = time.time()
    r = subprocess.run([str(bdir / 'obj/Vtb_v2'), f'+stall={stall}'], cwd=bdir, capture_output=True, text=True, timeout=600)
    lines = (bdir / 'trace.txt').read_text().split('\n') if (bdir / 'trace.txt').exists() else []
    got = [l.split() for l in lines if l and not l.startswith('END')]
    end = [l.split() for l in lines if l.startswith('END')]
    flat = [t_ for c in exp_trace for t_ in c]
    res = dict(
        L=L, EW_L=EW_L, W=pr.W, C=C, k_len=pr.k_len, mantissa_scale=pr.mantissa_scale,
        dual_mac=dual_mac, a_mv_bits=pr.a_mv_bits, calls=len(norm_calls), stall=stall,
        ops_expected=len(flat), ops_seen=len(got), finished=bool(end),
        sim_seconds=round(time.time() - t, 2),
    )
    bad_sum = bad_cyc = bad_mac = 0
    first = None
    for i, (e, g) in enumerate(zip(flat, got)):
        ok_s = int(g[3], 16) == e[3]
        ok_c = int(g[1]) == e[1] - 1
        ok_m = int(g[2]) == e[2]
        bad_sum += not ok_s
        bad_cyc += not ok_c
        bad_mac += not ok_m
        if first is None and not (ok_s and ok_c and ok_m):
            first = dict(index=i, op=pr.ops[e[0]]['op'], pc=int(g[0]),
                         cyc=(int(g[1]), e[1] - 1), mac=(int(g[2]), e[2]), checksum_ok=ok_s)
    outw = [int(l, 16) for l in (bdir / 'out.hex').read_text().split()] if (bdir / 'out.hex').exists() else []
    store_ops = [o for o in pr.ops if o['op'] == 'STORE']
    exp_words = [w for st in exp_out for o in store_ops for c in range(C) for w in E.pack_words(st[o['kind']][c], L)]
    res.update(
        checksum_mismatches=bad_sum, cycle_mismatches=bad_cyc, mac_mismatches=bad_mac,
        first_mismatch=first, output_words_match=outw == exp_words,
        cycles_per_call=flat[len(exp_trace[0]) - 1][1] if flat else None,
        macs_per_call=exp_trace[0][-1][2] if exp_trace else None,
        weight_words_per_call=len(ws),
        passed=bool(end) and len(got) == len(flat) and not (bad_sum or bad_cyc or bad_mac) and outw == exp_words,
    )
    return res, exp_out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--L', type=int, default=16)
    ap.add_argument('--EW_L', type=int, default=2)
    ap.add_argument('--W', type=int, default=8)
    ap.add_argument('--C', type=int, default=1)
    ap.add_argument('--k_len', type=int, default=1)
    ap.add_argument('--dual_mac', type=int, default=0)
    ap.add_argument('--stall', type=int, default=0)
    args = ap.parse_args()
    a_mv = 9 if args.dual_mac else 16
    P, ranges, pr, z, a = setup(W=args.W, k_len=args.k_len, mantissa_scale=True, a_mv_bits=a_mv)
    q = lambda v, fr: F.sat(np.round(v * (1 << fr)).astype(np.int64))
    xs = np.stack([q(z[12 + i, 0], pr.f['x']) for i in range(args.C)])
    acts = np.stack([q(a[12 + i, 0], pr.f['act']) for i in range(args.C)])
    kv_in = None
    if args.k_len > 1:
        rng = np.random.default_rng(7)
        kv_in = [rng.integers(-4000, 4000, size=(args.C, 1024), dtype=np.int64)
                 for _ in range(F.DEPTH * 2 * (args.k_len - 1))]
    res, _ = run_case(P, pr, args.L, [(xs, acts, kv_in)], EW_L=args.EW_L, stall=args.stall,
                      tag=f'v2_L{args.L}EW{args.EW_L}W{args.W}C{args.C}K{args.k_len}D{args.dual_mac}',
                      dual_mac=args.dual_mac)
    print(json.dumps(res, indent=2))
    sys.exit(0 if res['passed'] else 1)
