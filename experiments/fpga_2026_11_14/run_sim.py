"""Build the Verilator model, run predictor calls on real inputs and compare everything with the reference."""
import argparse, json, subprocess, sys, time
from pathlib import Path
import numpy as np
import kernel as K, fixed as F, emit as E

HERE = K.HERE


def setup(W=8):
    d = np.load(HERE / 'real_latents.npz'); z, a = d['z'].astype(np.float64), d['actions'].astype(np.float64)
    _, model = K.load_torch_model()
    P = K.fold({k: v.double().numpy() for k, v in model.state_dict().items()})
    pr = F.compile_model(P, F.calibrate(P, z[:12], a[:12]), W=W)
    return P, pr, z, a


def build(L, W, lay, wdepth, ddepth, ncalls, rtl, bdir, C=1):
    cmd = ['verilator', '--binary', '-j', '4', '--timing', '-Wno-fatal', '-O3', '--top-module', 'tb', '-Mdir', str(bdir / 'obj'),
           f'-GL={L}', f'-GW={W}', f'-GMAW={lay.maw}', f'-GWDEPTH={wdepth}', f'-GDDEPTH={ddepth}', f'-GNCALLS={ncalls}', f'-GC={C}',
           str(HERE / 'tb/tb.sv'), str(rtl)]
    r = subprocess.run(cmd, cwd=bdir, capture_output=True, text=True)
    if r.returncode: sys.exit(r.stdout[-3000:] + r.stderr[-3000:])


def run_case(P, pr, L, calls, stall=0, rtl=None, tag='sim', keep_build=False, C=None):
    """calls: list of (x[C,R,192], act[C,R,10]) integer arrays (the candidate axis may be omitted when C is 1)."""
    calls = [(x[None], a[None]) if x.ndim == 2 else (x, a) for x, a in calls]
    C = C or calls[0][0].shape[0]
    assert all(x.shape[0] == C for x, _ in calls)
    rtl = rtl or HERE / 'rtl/wm_engine.v'
    bdir = HERE / 'build' / tag; bdir.mkdir(parents=True, exist_ok=True)
    lay = E.Layout(pr, L); mir = E.Mirror(pr, L, C)
    pos = F.sat(np.round(P['pos'] * (1 << pr.f['x'])).astype(np.int64))
    din, exp_out, exp_trace = [], [], []
    for x, act in calls:
        din += E.din_stream(pr, L, x, pos, act)
        exp_out.append(mir.call(x, pos, act)); exp_trace.append(list(mir.trace)); mir.trace.clear()
    ws = E.weight_stream(pr, L)
    E.write_hex(bdir / 'prog.hex', E.encode(pr, lay) + [0] * (1024 - len(pr.ops) - 1), 128)
    E.write_hex(bdir / 'act_table.hex', E.table_words(pr), 32)
    E.write_hex(bdir / 'wstream.hex', ws, L * pr.W)
    E.write_hex(bdir / 'din.hex', din, L * 16)
    if not (keep_build and (bdir / 'obj/Vtb').exists()):
        build(L, pr.W, lay, len(ws), len(din), len(calls), rtl, bdir, C)
    t = time.time()
    r = subprocess.run([str(bdir / 'obj/Vtb'), f'+stall={stall}'], cwd=bdir, capture_output=True, text=True, timeout=3600)
    lines = (bdir / 'trace.txt').read_text().split('\n') if (bdir / 'trace.txt').exists() else []
    got = [l.split() for l in lines if l and not l.startswith('END')]
    end = [l.split() for l in lines if l.startswith('END')]
    flat = [t_ for c in exp_trace for t_ in c]
    res = dict(L=L, W=pr.W, C=C, calls=len(calls), stall=stall, ops_expected=len(flat), ops_seen=len(got), finished=bool(end),
               sim_seconds=round(time.time() - t, 1))
    bad_sum = bad_cyc = bad_mac = 0; first = None
    for i, (e, g) in enumerate(zip(flat, got)):
        ok_s, ok_c, ok_m = int(g[3], 16) == e[3], int(g[1]) == e[1] - 1, int(g[2]) == e[2]
        bad_sum += not ok_s; bad_cyc += not ok_c; bad_mac += not ok_m
        if first is None and not (ok_s and ok_c and ok_m):
            first = dict(index=i, op=pr.ops[e[0]]['op'], pc=int(g[0]), cyc=(int(g[1]), e[1] - 1), mac=(int(g[2]), e[2]), checksum_ok=ok_s)
    outw = [int(l, 16) for l in (bdir / 'out.hex').read_text().split()] if (bdir / 'out.hex').exists() else []
    exp_words = [w for o in exp_out for r in range(F.R) for c in range(C) for w in E.pack_words(o[c, r], L)]
    res.update(checksum_mismatches=bad_sum, cycle_mismatches=bad_cyc, mac_mismatches=bad_mac, first_mismatch=first,
               output_words_match=outw == exp_words, cycles_per_call=flat[len(exp_trace[0]) - 1][1] if flat else None,
               macs_per_call=exp_trace[0][-1][2], weight_words_per_call=len(ws),
               passed=bool(end) and len(got) == len(flat) and not (bad_sum or bad_cyc or bad_mac) and outw == exp_words)
    if end: res['weight_words_consumed_last_call'] = int(end[0][1])
    return res, exp_out


def real_calls(P, pr, z, a, scene, n=1):
    q = lambda v, fr: F.sat(np.round(v * (1 << fr)).astype(np.int64))
    return [(q(z[s], pr.f['x']), q(a[s, :3], pr.f['act'])) for s in range(scene, scene + n)]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--L', type=int, default=16); ap.add_argument('--W', type=int, default=8)
    ap.add_argument('--scene', type=int, default=12); ap.add_argument('--n', type=int, default=1); ap.add_argument('--stall', type=int, default=0)
    args = ap.parse_args()
    P, pr, z, a = setup(args.W)
    res, _ = run_case(P, pr, args.L, real_calls(P, pr, z, a, args.scene, args.n), args.stall, tag=f'L{args.L}W{args.W}')
    print(json.dumps(res, indent=1))
