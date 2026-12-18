"""FPGA v2 Step 8: Horowitz (ISSCC 2014) per-op energy estimate comparing v1 (DRAM weights) vs v2 (on-chip URAM + tree)."""
import json
import kernel_v2 as K
import fixed_v2 as F

HERE = K.HERE
# Same Horowitz 45nm custom-silicon figures used in v1 step8_energy.py (estimate only, not measured board power)
PJ_MAC_8B = 0.2      # 8-bit multiply-add
PJ_MAC_16B = 1.1     # 16x8 multiply-add (conservative vs 32b 3.1 pJ)
PJ_SRAM_WORD = 10.0  # on-chip SRAM / URAM 64b-256b access
PJ_DRAM_BIT = 20.0   # external DRAM bit


def main():
    mac_late = K.mac_count_v2((30, 30, 60, 60, 300), rounds=30)
    macs_v2 = mac_late['macs_per_search_v2']
    # On-chip weight reads: 9 passes/round * 30 rounds = 270 passes of 93.6 Mbit weights from on-chip URAM
    # At 128 bits (L=16, W=8) per URAM word: 775,040 words/pass * 270 passes = 209.3M on-chip reads
    uram_reads = 775_040 * 270
    # Activation SRAM reads/writes: ~1.5x weight reads across active tokens
    act_sram_ops = int(macs_v2 / 16) * 2

    e_mac_w8a16_j = macs_v2 * PJ_MAC_16B * 1e-12
    e_mac_w8a9_j = macs_v2 * PJ_MAC_8B * 1e-12
    e_uram_w_j = uram_reads * PJ_SRAM_WORD * 1e-12
    e_act_sram_j = act_sram_ops * PJ_SRAM_WORD * 1e-12

    v2_w8a16_j = e_mac_w8a16_j + e_uram_w_j + e_act_sram_j
    v2_w8a9_j = e_mac_w8a9_j + e_uram_w_j + e_act_sram_j
    v1_dram_j = 120.6  # from v1 README (2.68 mJ/call * 45,000 calls = 120.6 J)

    rep = {
        'kind': 'Horowitz (ISSCC 2014, 45 nm) operation-count energy estimate only — not measured FPGA board power (excludes FPGA routing overhead & static power).',
        'v1_flat_dram_search_joules': v1_dram_j,
        'v2_W8A16_onchip_uram_tree_joules': round(v2_w8a16_j, 3),
        'v2_W8A9_dualmac_onchip_uram_tree_joules': round(v2_w8a9_j, 3),
        'breakdown_w8a16_joules': {
            'macs': round(e_mac_w8a16_j, 4),
            'onchip_uram_weights': round(e_uram_w_j, 4),
            'onchip_activation_sram': round(e_act_sram_j, 4),
            'external_dram_weights': 0.0,
        },
        'energy_reduction_vs_v1_w8a16': round(v1_dram_j / v2_w8a16_j, 1),
        'energy_reduction_vs_v1_w8a9': round(v1_dram_j / v2_w8a9_j, 1),
    }
    print(json.dumps(rep, indent=2))
    (HERE / 'results/step8_energy_v2.json').write_text(json.dumps(rep, indent=2) + '\n')


if __name__ == '__main__':
    main()
