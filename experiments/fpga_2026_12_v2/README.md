# Predictor Engine RTL v2 (December 2026)

Major architectural redesign of the v1 FPGA predictor engine (`experiments/fpga_2026_11_14/`), verified **bit-exact and cycle-exact** in Verilator 5.054 (`15/15` regression cases, `18/18` mutants caught) and synthesized for AWS F2 (AMD Virtex UltraScale+ VU47P) using **Yosys 0.71 (`synth_xilinx -family xcup`)**.

> **Honest claim boundary:** All cycle counts and arithmetic checksums are verified bit-for-bit in Verilator; all LUT/DSP48E2/FF/BRAM counts are real Yosys 0.71 Xilinx UltraScale+ post-synthesis outputs. No Vivado place-and-route, static timing analysis, or physical AWS F2 board execution was run; clock frequencies (150–300 MHz) are swept transparently as assumptions.

## Architectural Upgrades (v1 → v2)

1. **Split Bare-MAC Lanes + Narrow Time-Multiplexed Elementwise Unit (`wm_engine_v2.v`, `wm_ew_unit`):**
   - v1 placed a 36→19-bit variable barrel shifter, overflow detector, saturating adder, and 4-way operand mux on every MAC lane (`16,204 LUTs/cand` at `L=16`), capping VU47P at 70 candidates.
   - v2 strips the `L` MAC lanes down to bare multiply-accumulate + adder tree and moves `OP_EW` into a narrow `EW_L`-lane unit (`EW_L=2` or `4`, time-multiplexed over `L/EW_L` cycles). At `L=16, EW_L=2`, marginal LUTs drop **4.06×** (`16,204 → 3,990 LUTs/cand`).
2. **Single-Token (`R=1`) K/V-Cached Execution + Shared-Prefix Tree Reuse (`kernel_v2.py`, `fixed_v2.py`):**
   - Replaces v1's hardcoded 3-row flat rollout (`45,000` 3-row calls = `1.513T` MACs/search) with a single-token (`R=1`) engine supporting dynamic `k_len ∈ {1, 2, 3}` cached attention and the team's `eval96`-validated `late` (`30→30→60→60→300`) shared-prefix tree + shared sliding window.
   - Exact compute drops **6.105×** (`1.513T → 247.8B` MACs/search, `max_abs_err = 3.50e-5` vs PyTorch `lewm/model.py`).
3. **Per-Row 16-Bit Mantissa Scaling (`MANTISSA_SCALE=1`):**
   - Replaces power-of-two-only row shifts with full-range per-row quantization plus a single scalar 16-bit unsigned mantissa multiply per output channel.
   - Cuts `W=8` max error nearly in half (`0.0793 → 0.0430`, `1.088%` rel L2 on held-out scenes 12–23) and improves `W=10` to `0.275%` rel L2 (vs `0.41%` in v1).
   - 8-bit weights occupy **93.6 Mbit**, fitting **100% on-chip** inside VU47P's `270 Mbit` UltraRAM (zero external DRAM/HBM weight streaming during CEM search).
4. **Single-DSP48E2 Dual-MAC Packing (`DUAL_MAC=1`, `W=8`, `A_MV=9`):**
   - Packs two candidates' 9-bit signed activations into one `27×18` signed `DSP48E2` multiplier (`(a0 << 18 + a1) * w`, with exact 1-bit sign-borrow correction) while time-sharing that same single DSP on the `<0.5%` non-MATVEC ops (`SUM`/`SUMSQ`/`DOT`).
   - Confirmed in real Yosys `synth_xilinx`: **0.5 DSP48E2 per MAC lane** (`16 DSP48E2/cand` at `L=16`, `42 DSP48E2/cand` at `L=64`).

## Quantitative Comparison (v1 vs v2 on AWS F2 VU47P, 88% Shell)

| Metric | v1 (`L=16, W=10`, flat) | v2 `W8A16` (`L=16, EW=2`) | v2 `W8A9 DUAL_MAC` (`L=16, EW=2`) | v2 `W8A9 DUAL_MAC` (`L=64, EW=4`) |
|---|---:|---:|---:|---:|
| Marginal LUTs / candidate (Yosys `xcup`) | 16,204 | **3,990** (4.06× ↓) | 4,489 (3.61× ↓) | 13,519 (at 4× lanes) |
| Marginal DSP48E2 / candidate (Yosys `xcup`) | 53 | **24** (2.21× ↓) | **16** (3.31× ↓) | **42** (at 4× lanes) |
| Max candidates fitting on VU47P (88% shell) | 70 (LUT-limited) | **287** | 254 | **84** (5,376 MAC lanes) |
| MACs per 30-round search | 1.513 T | **247.8 B** (6.1× ↓) | **247.8 B** (6.1× ↓) | **247.8 B** (6.1× ↓) |
| Weight memory & residency | 117 Mbit (DRAM stream) | **93.6 Mbit (on-chip URAM)** | **93.6 Mbit (on-chip URAM)** | **93.6 Mbit (on-chip URAM)** |
| Projected search latency @ 250 MHz (assumed clk) | 2.45 s | 1.178 s (2.08× ↑) | 1.161 s (2.11× ↑) | **0.394 s (6.22× ↑)** |
| Projected search latency @ 300 MHz (assumed clk) | 2.04 s | 0.982 s | 0.968 s | **0.328 s (2.42× vs Apple GPU)** |
| Horowitz 45nm energy estimate / search | 120.6 J (93% DRAM) | **0.584 J (206× ↓)** | **0.361 J (334× ↓)** | **0.361 J (334× ↓)** |

## Verification Receipts

- `results/step1_kernel_v2.json` — K/V-cached float rollout vs PyTorch (`max_abs_err = 3.50e-5`) & exact MAC counts
- `results/step2_formats_v2.json` — Held-out scenes 12–23 quantization sweep (`W8A16` mantissa vs `W8A16` pow2 vs `W10A16` vs `W8A9`)
- `results/step5_regression_v2.json` — Verilator 5.054 bit-exact & cycle-exact regression (`L ∈ {8,16,64}`, `k_len ∈ {1,2,3}`, `C ∈ {1,2,4}`, `stall ∈ {0,1}`, `DUAL_MAC ∈ {0,1}`)
- `results/step5_mutation_v2.json` — **18/18 mutants caught (100%)**
- `results/step6_f2_synth_v2.json` — Real Yosys 0.71 `synth_xilinx -family xcup` cell counts
- `results/step3_f2_budget_v2.json` — VU47P capacity & clock-sweep latency projections
- `results/step8_energy_v2.json` — Horowitz per-op energy breakdown
