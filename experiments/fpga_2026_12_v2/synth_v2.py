"""Step 6 (v2): Real Yosys Xilinx UltraScale+ (VU47P / AWS F2) synthesis comparing v1 vs v2.

Measures exact post-synthesis LUTs, DSP48E2s, FFs, RAMB18E2, RAMB36E2 using Yosys `synth_xilinx -family xcup`.
No place-and-route or timing is claimed; clock frequency is swept transparently in step3_f2_v2.py.
"""
import json
import re
import subprocess
import time
from pathlib import Path
import kernel_v2 as K
import fixed_v2 as F
import emit_v2 as E
import run_sim_v2 as S

HERE = K.HERE
V1_DIR = HERE.parent / 'fpga_2026_11_14'


def parse_xilinx_stat(st):
    """Parse totals from Yosys 0.71 `=== design hierarchy ===` section (format: `COUNT   CELLTYPE`)."""
    tail = st.split('=== design hierarchy ===')[-1]
    def cnt(pat):
        return sum(int(m) for m in re.findall(pat, tail, flags=re.MULTILINE))
    return {
        'LUT': cnt(r'^\s*(\d+)\s+LUT[1-6]\b'),
        'DSP48E2': cnt(r'^\s*(\d+)\s+DSP48E2\b'),
        'FF': cnt(r'^\s*(\d+)\s+FD[A-Z]{2}\b'),
        'RAMB18E2': cnt(r'^\s*(\d+)\s+RAMB18E2\b'),
        'RAMB36E2': cnt(r'^\s*(\d+)\s+RAMB36E2\b'),
        'CARRY4': cnt(r'^\s*(\d+)\s+CARRY4\b'),
    }


def synth_one(tag, rtl_files, top, params, hex_dir, reuse=False):
    d = HERE / 'build' / f'synth_{tag}'
    d.mkdir(parents=True, exist_ok=True)
    if reuse and (d / 'stat.txt').exists():
        cells = parse_xilinx_stat((d / 'stat.txt').read_text())
        return {'tag': tag, 'params': params, 'synth_seconds': 0.0, 'cells': cells}
    for fn in ('prog.hex', 'act_table.hex'):
        src = hex_dir / fn
        if src.exists():
            (d / fn).write_bytes(src.read_bytes())
    chp = ' '.join(f'-set {k} {v}' for k, v in params.items())
    reads = ' '.join(str(p.resolve()) for p in rtl_files)
    ys = (f"read_verilog -sv {reads}; chparam {chp} {top}; "
          f"synth_xilinx -family xcup -top {top}; tee -o stat.txt stat")
    t0 = time.time()
    r = subprocess.run(['yosys', '-q', '-l', 'yosys.log', '-p', ys], cwd=d, capture_output=True, text=True)
    dt = round(time.time() - t0, 1)
    if r.returncode != 0:
        raise RuntimeError(f"yosys failed for {tag}:\n{(r.stdout + r.stderr)[-2000:]}")
    cells = parse_xilinx_stat((d / 'stat.txt').read_text())
    return {'tag': tag, 'params': params, 'synth_seconds': dt, 'cells': cells}


def main():
    P, ranges, pr, z, a = S.setup(W=8, k_len=3, mantissa_scale=True, a_mv_bits=16)
    lay = E.LayoutV2(pr, 16)
    hex_v2 = HERE / 'build' / 'synth_hex_v2'
    hex_v2.mkdir(parents=True, exist_ok=True)
    E.write_hex(hex_v2 / 'prog.hex', E.encode(pr, lay) + [0] * (1024 - len(pr.ops) - 1), 128)
    E.write_hex(hex_v2 / 'act_table.hex', E.table_words(pr), 32)

    # Generate v1 hex files for apples-to-apples Yosys 0.71 baseline
    hex_v1 = HERE / 'build' / 'synth_hex_v1'
    hex_v1.mkdir(parents=True, exist_ok=True)
    (hex_v1 / 'prog.hex').write_text('0' * 32 + '\n')
    (hex_v1 / 'act_table.hex').write_text('00000000\n' * 2048)

    v1_rtls = [V1_DIR / 'rtl/wm_engine.v', V1_DIR / 'rtl/wm_top.v']
    v2_rtls = [HERE / 'rtl/wm_engine_v2.v', HERE / 'rtl/wm_top_v2.v']

    lay64 = E.LayoutV2(pr, 64)
    hex_v2_64 = HERE / 'build' / 'synth_hex_v2_L64'
    hex_v2_64.mkdir(parents=True, exist_ok=True)
    E.write_hex(hex_v2_64 / 'prog.hex', E.encode(pr, lay64) + [0] * (1024 - len(pr.ops) - 1), 128)
    E.write_hex(hex_v2_64 / 'act_table.hex', E.table_words(pr), 32)

    runs = [
        ('v1_L16W10_C1', v1_rtls, 'wm_top', dict(L=16, W=10, MAW=10), hex_v1),
        ('v2_W8A16_L16EW2_C1', v2_rtls, 'wm_top_v2', dict(L=16, EW_L=2, W=8, MAW=lay.maw, C=1, MANTISSA_SCALE=1, DUAL_MAC=0, A_MV=16), hex_v2),
        ('v2_W8A16_L16EW2_C2', v2_rtls, 'wm_top_v2', dict(L=16, EW_L=2, W=8, MAW=lay.maw, C=2, MANTISSA_SCALE=1, DUAL_MAC=0, A_MV=16), hex_v2),
        ('v2_W8A9_DUALMAC_L16EW2_C2', v2_rtls, 'wm_top_v2', dict(L=16, EW_L=2, W=8, MAW=lay.maw, C=2, MANTISSA_SCALE=1, DUAL_MAC=1, A_MV=9), hex_v2),
        ('v2_W8A9_DUALMAC_L16EW2_C4', v2_rtls, 'wm_top_v2', dict(L=16, EW_L=2, W=8, MAW=lay.maw, C=4, MANTISSA_SCALE=1, DUAL_MAC=1, A_MV=9), hex_v2),
        ('v2_W8A9_DUALMAC_L64EW4_C2', v2_rtls, 'wm_top_v2', dict(L=64, EW_L=4, W=8, MAW=lay64.maw, C=2, MANTISSA_SCALE=1, DUAL_MAC=1, A_MV=9), hex_v2_64),
        ('v2_W8A9_DUALMAC_L64EW4_C4', v2_rtls, 'wm_top_v2', dict(L=64, EW_L=4, W=8, MAW=lay64.maw, C=4, MANTISSA_SCALE=1, DUAL_MAC=1, A_MV=9), hex_v2_64),
    ]
    import sys
    reuse = '--reuse' in sys.argv
    out = {}
    for tag, rtls, top, params, hdir in runs:
        res = synth_one(tag, rtls, top, params, hdir, reuse=reuse)
        out[tag] = res
        print(f"{tag:28s} ({res['synth_seconds']:5.1f}s): {res['cells']}", flush=True)

    # Compute exact marginal per-candidate costs
    def diff_per_cand(hi, lo, dc):
        return {k: round((out[hi]['cells'][k] - out[lo]['cells'][k]) / dc, 2) for k in out[hi]['cells']}

    summary = {
        'tool': subprocess.check_output(['yosys', '-V'], text=True).strip(),
        'kind': 'SYNTHESIS ONLY (synth_xilinx -family xcup). No place-and-route, no timing, UltraRAM not mapped.',
        'runs': out,
        'marginal_per_candidate': {
            'v2_W8A16_L16EW2': diff_per_cand('v2_W8A16_L16EW2_C2', 'v2_W8A16_L16EW2_C1', 1),
            'v2_W8A9_DUALMAC_L16EW2': diff_per_cand('v2_W8A9_DUALMAC_L16EW2_C4', 'v2_W8A9_DUALMAC_L16EW2_C2', 2),
            'v2_W8A9_DUALMAC_L64EW4': diff_per_cand('v2_W8A9_DUALMAC_L64EW4_C4', 'v2_W8A9_DUALMAC_L64EW4_C2', 2),
        },
    }
    print('\nMarginal per extra candidate:')
    print(json.dumps(summary['marginal_per_candidate'], indent=2))
    (HERE / 'results/step6_f2_synth_v2.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
