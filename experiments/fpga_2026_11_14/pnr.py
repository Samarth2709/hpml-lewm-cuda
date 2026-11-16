"""Step 6: synthesize and place-and-route on a Lattice ECP5-85 with Yosys + nextpnr."""
import json, re, subprocess, sys, time
import kernel as K, fixed as F, emit as E, run_sim as S

L = int(sys.argv[1]); W = int(sys.argv[2]); freq = sys.argv[3] if len(sys.argv) > 3 else '50'
tag = sys.argv[4] if len(sys.argv) > 4 else f'pnr_L{L}W{W}'
flags = sys.argv[5] if len(sys.argv) > 5 else '-abc9 -nowidelut'   # wide-LUT mapping roughly doubled the mux logic
P, pr, z, a = S.setup(W)
lay = E.Layout(pr, L); d = K.HERE / 'build' / tag; d.mkdir(parents=True, exist_ok=True)
E.write_hex(d / 'prog.hex', E.encode(pr, lay) + [0] * (1024 - len(pr.ops) - 1), 128)
E.write_hex(d / 'act_table.hex', E.table_words(pr), 32)
ys = (f"read_verilog -sv {K.HERE}/rtl/wm_engine.v {K.HERE}/rtl/wm_top.v; chparam -set L {L} -set W {W} -set MAW {lay.maw} wm_top; "
      f"synth_ecp5 {flags} -top wm_top -json out.json; tee -o stat.txt stat")
t = time.time()
r = subprocess.run(['yosys', '-q', '-l', 'yosys.log', '-p', ys], cwd=d, capture_output=True, text=True)
rep = {'L': L, 'W': W, 'synth_flags': flags, 'freq_target': freq, 'part': 'Lattice ECP5 LFE5UM5G-85F CABGA756', 'synth_seconds': round(time.time() - t), 'synth_ok': r.returncode == 0}
if r.returncode: rep['error'] = (r.stdout + r.stderr)[-1500:]
else:
    st = (d / 'stat.txt').read_text()
    for cell in ('LUT4', 'TRELLIS_FF', 'DP16KD', 'MULT18X18D', 'CCU2C', 'TRELLIS_DPR16X4', 'PFUMX', 'L6MUX21'):
        m = re.findall(rf'\b{cell}\s+(\d+)', st); rep[cell] = int(m[-1]) if m else 0
    t = time.time()
    r = subprocess.run(['nextpnr-ecp5', '--um5g-85k', '--package', 'CABGA756', '--json', 'out.json', '--freq', freq, '--report', 'report.json',
                        '--lpf-allow-unconstrained', '--timing-allow-fail', '--seed', '1', '-l', 'nextpnr.log', '-q'], cwd=d, capture_output=True, text=True)
    rep.update(pnr_seconds=round(time.time() - t), pnr_ok=r.returncode == 0)
    if r.returncode: rep['error'] = (r.stdout + r.stderr)[-1500:]
    else:
        j = json.load(open(d / 'report.json'))
        rep['fmax_mhz'] = {k: round(v['achieved'], 2) for k, v in j['fmax'].items()}
        rep['utilization'] = {k: (v['used'], v['available']) for k, v in j['utilization'].items() if v['used']}
json.dump(rep, open(K.HERE / f'results/step6_{tag}.json', 'w'), indent=1); print(json.dumps(rep, indent=1))
