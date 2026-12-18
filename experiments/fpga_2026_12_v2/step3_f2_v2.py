"""FPGA v2 Step 3/6: Honest AWS F2 (AMD VU47P) capacity, latency, and speedup budget from REAL Yosys synthesis.

Uses:
  - Exact cycle counts from `emit_v2.op_cycles` (confirmed cycle-for-cycle by Verilator `tests_v2.py`).
  - Real post-synthesis LUT, DSP48E2, FF, and BRAM counts from `results/step6_f2_synth_v2.json` (Yosys 0.71 synth_xilinx -family xcup).
  - Transparent clock sweep (150, 200, 250, 300 MHz) since no Vivado place-and-route was run.
"""
import json
import math
import kernel_v2 as K
import fixed_v2 as F
import emit_v2 as E
import run_sim_v2 as S

HERE = K.HERE
# AMD Virtex UltraScale+ VU47P (AWS F2), 88% usable after AWS small shell
VU47P = dict(
    part='AMD Virtex UltraScale+ HBM VU47P (AWS F2)',
    shell_factor=0.88,
    lut_total=1_303_680,
    dsp_total=9_024,
    ramb36_total=2_016,
    bram_mbit_total=70.9,
    uram_mbit_total=270.0,
)
L4_FP32_S = 0.09424       # Verified AWS L4 strict-FP32 I45 latency (94.24 ms)
APPLE_GPU_S = 0.793       # v1 README Apple MPS reference (793 ms)
V1_F2_250MHZ_S = 2.45     # v1 step6_f2_synth_only_L16W10.json logic-limited projection at 250 MHz


def round_cycles(prs_with_pp, prs_no_pp, L, EW_L, C, dual_mac, tree_layout=(30, 30, 60, 60, 300)):
    """Exact active cycles for ONE CEM round under tree + K/V cache + shared sliding window.

    Calls per round:
      d0: n0 tokens, k_len=1, with_pred_proj=True
      d1: n1 tokens, k_len=2, with_pred_proj=True
      d2: n2 tokens, k_len=3, with_pred_proj=True
      d3: n3 tokens x (k_len=1 no_pp, k_len=2 no_pp, k_len=3 with_pp)
      d4: n3 parent tokens x (k_len=1 no_pp, k_len=2 no_pp) + n4 leaf tokens x (k_len=3 with_pp)
    """
    n0, n1, n2, n3, n4 = tree_layout
    schedule = [
        (n0, 1, True),
        (n1, 2, True),
        (n2, 3, True),
        (n3, 1, False),
        (n3, 2, False),
        (n3, 3, True),
        (n3, 1, False),
        (n3, 2, False),
        (n4, 3, True),
    ]
    total_cyc = 0
    total_passes = 0
    for n_tok, kl, pp in schedule:
        pr = prs_with_pp[kl] if pp else prs_no_pp[kl]
        passes = math.ceil(n_tok / C)
        c_pass = min(C, n_tok)
        cyc_one = sum(E.op_cycles(o, L, EW_L=EW_L, C=c_pass, dual_mac=dual_mac) for o in pr.ops)
        total_cyc += passes * cyc_one
        total_passes += passes
    return total_cyc, total_passes


def main():
    synth = json.loads((HERE / 'results/step6_f2_synth_v2.json').read_text())
    P, ranges, _, _, _ = S.setup(W=8, k_len=3, mantissa_scale=True, a_mv_bits=16)

    prs_pp = {kl: F.compile_step_model(P, ranges, W=8, k_len=kl, with_pred_proj=True, mantissa_scale=True, a_mv_bits=16) for kl in (1, 2, 3)}
    prs_nopp = {kl: F.compile_step_model(P, ranges, W=8, k_len=kl, with_pred_proj=False, mantissa_scale=True, a_mv_bits=16) for kl in (1, 2, 3)}

    lut_usable = int(VU47P['lut_total'] * VU47P['shell_factor'])
    dsp_usable = int(VU47P['dsp_total'] * VU47P['shell_factor'])
    mem_usable_mbit = round((VU47P['bram_mbit_total'] + VU47P['uram_mbit_total']) * VU47P['shell_factor'], 1)
    weight_mbit_w8 = round(sum(w.size for w, _, _, _ in prs_pp[3].mats.values()) * 8 / 1e6, 1)

    # Exact post-synthesis per-candidate costs from Yosys 0.71
    m_w8a16 = synth['marginal_per_candidate']['v2_W8A16_L16EW2']
    m_dual16 = synth['marginal_per_candidate']['v2_W8A9_DUALMAC_L16EW2']
    m_dual64 = synth['marginal_per_candidate']['v2_W8A9_DUALMAC_L64EW4']

    configs = [
        dict(name='v2_W8A16_L16EW2_late', L=16, EW_L=2, W=8, dual_mac=0, tree=(30, 30, 60, 60, 300),
             lut_per_c=m_w8a16['LUT'], dsp_per_c=m_w8a16['DSP48E2'], source='direct Yosys synth_xilinx'),
        dict(name='v2_W8A9_DUALMAC_L16EW2_late', L=16, EW_L=2, W=8, dual_mac=1, tree=(30, 30, 60, 60, 300),
             lut_per_c=m_dual16['LUT'], dsp_per_c=m_dual16['DSP48E2'], source='direct Yosys synth_xilinx'),
        dict(name='v2_W8A9_DUALMAC_L64EW4_late', L=64, EW_L=4, W=8, dual_mac=1, tree=(30, 30, 60, 60, 300),
             lut_per_c=m_dual64['LUT'], dsp_per_c=m_dual64['DSP48E2'], source='direct Yosys synth_xilinx'),
        dict(name='v2_W8A9_DUALMAC_L64EW4_l16', L=64, EW_L=4, W=8, dual_mac=1, tree=(16, 16, 32, 64, 300),
             lut_per_c=m_dual64['LUT'], dsp_per_c=m_dual64['DSP48E2'], source='direct Yosys synth_xilinx'),
    ]

    rows = []
    for cfg in configs:
        lay = E.LayoutV2(prs_pp[3], cfg['L'])
        act_mbit_per_c = lay.words * cfg['L'] * 16 / 1e6
        c_by_lut = int(lut_usable // cfg['lut_per_c'])
        c_by_dsp = int(dsp_usable // cfg['dsp_per_c'])
        c_by_mem = int((mem_usable_mbit - weight_mbit_w8) // act_mbit_per_c)
        c_fit = min(c_by_lut, c_by_dsp, c_by_mem)
        if cfg['dual_mac']:
            c_fit = (c_fit // 2) * 2
        # Cap at 300 (max leaves in a single CEM round)
        c_use = min(c_fit, 300)
        cyc_r, passes_r = round_cycles(prs_pp, prs_nopp, cfg['L'], cfg['EW_L'], c_use, cfg['dual_mac'], cfg['tree'])
        cyc_search = cyc_r * 30
        times = {mhz: round(cyc_search / (mhz * 1e6), 3) for mhz in (150, 200, 250, 300)}
        vs_v1_250 = round(V1_F2_250MHZ_S / times[250], 2)
        vs_apple_250 = round(APPLE_GPU_S / times[250], 2)
        row = {
            'name': cfg['name'],
            'source': cfg['source'],
            'L': cfg['L'], 'EW_L': cfg['EW_L'], 'W': cfg['W'], 'dual_mac': cfg['dual_mac'],
            'tree_layout': list(cfg['tree']),
            'lut_per_cand': cfg['lut_per_c'],
            'dsp_per_cand': cfg['dsp_per_c'],
            'act_mbit_per_cand': round(act_mbit_per_c, 3),
            'weight_mbit_on_chip_uram': weight_mbit_w8,
            'weights_fit_on_chip_uram': weight_mbit_w8 <= VU47P['uram_mbit_total'] * VU47P['shell_factor'],
            'max_cands_by_lut': c_by_lut,
            'max_cands_by_dsp': c_by_dsp,
            'max_cands_by_mem_with_resident_weights': c_by_mem,
            'cands_used_per_pass': c_use,
            'passes_per_round': passes_r,
            'cycles_per_round': cyc_r,
            'cycles_per_30_round_search': cyc_search,
            'seconds_per_search': times,
            'speedup_vs_v1_f2_at_250mhz': vs_v1_250,
            'vs_apple_gpu_at_250mhz': vs_apple_250,
            'vs_l4_fp32_at_250mhz': round(L4_FP32_S / times[250], 3),
        }
        rows.append(row)
        print(f"{cfg['name']:30s} C={c_use:3d} (LUT:{c_by_lut} DSP:{c_by_dsp} MEM:{c_by_mem}) "
              f"250MHz={times[250]:.3f}s  300MHz={times[300]:.3f}s  vs_v1={vs_v1_250}x  vs_Apple={vs_apple_250}x")

    out = {
        'kind': 'Post-synthesis resource capacity (Yosys 0.71 synth_xilinx -family xcup) + Verilator-verified exact cycle counts + assumed clock sweep. No Vivado P&R or on-board timing.',
        'part': VU47P,
        'usable_after_shell': {'LUT': lut_usable, 'DSP48E2': dsp_usable, 'on_chip_mbit': mem_usable_mbit},
        'v1_f2_250mhz_seconds': V1_F2_250MHZ_S,
        'apple_gpu_seconds': APPLE_GPU_S,
        'l4_fp32_seconds': L4_FP32_S,
        'configs': rows,
    }
    (HERE / 'results/step3_f2_budget_v2.json').write_text(json.dumps(out, indent=2) + '\n')


if __name__ == '__main__':
    main()
