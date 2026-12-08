# HPML Final Summary — Verified Results & Artifact Index

Consolidated side-by-side reference across all project tracks (GPU-first primary results + FPGA v1→v2 hardware appendix). Every number links to a raw verified artifact in this repository.

## 1. Primary Track — NVIDIA L4 Strict-FP32 (`lewm/`)

Hardware: AWS `g6.xlarge` (1× NVIDIA L4 24 GB, 72 W TDP), strict FP32 (`TF32` off, no autocast/fast-math), CEM `N=300, K=30, 30 rounds, horizon 5`.

| Track | Config / Alias | Metric | Speedup | PushT `eval96` (288 eps) | Raw Artifact |
| --- | --- | --- | --- | --- | --- |
| Baseline | `baseline` | `937.7 ms` | `0.97×` | `198/288` (`68.75%`, REF) | `results/20261122T182400Z-g6_xlarge-cuda/benchmark.json` |
| Baseline | `baseline_compiled` | `914.0 ms` | `1.00×` | `198/288` (`68.75%`, REF) | `results/20261122T182400Z-g6_xlarge-cuda/benchmark.json` |
| Latency | `I00 optimized_tree_cuda` | `152.2 ms` | `6.01×` | `196/288` (`68.06%`, PASS) | `results/20261122T182400Z-g6_xlarge-cuda/benchmark.json` |
| Latency | `I45` (`fp32_best_latency`) | **`94.24 ms`** (`6.77 J/req`) | **`9.54×`** vs compiled (`9.92×` vs eager) | **`196/288`** (`-0.69 pp`, PASS) | `results/20261201T081854Z-g6_xlarge-cuda/benchmark_final.json` |
| Throughput | `T27` (`R=16`) | `13.96 req/s` | `12.59×` vs `baseline_compiled_batched` | `196/288` (`-0.69 pp`, PASS) | `results/20261201T234350Z-g6_xlarge-cuda/throughput_stageB_T27.json` |
| Throughput | `T29` (`fp32_best_throughput`, `R=16`) | **`14.07 req/s`** (`13.80` @ `R=8`) | **`13.02×`** (`12.33×` @ `R=8`) | **`196/288`** (`-0.69 pp`, PASS) | `results/20261202T154006Z-g6_xlarge-cuda/throughput_final.json` |

## 2. Separately Labeled `PRECISION_TRACK` & Search-Changing Variants (`lewm/precision_track.py`)

### 2A. NVIDIA GeForce RTX 3060 CUDA (`cheese`, Ampere SM 8.6, 12 GB VRAM, PyTorch `2.11.0+cu128`)

5 warm-ups + 50 shuffled interleaved repeats (scene 12, seed 47), whole-search `torch.cuda.CUDAGraph`, paired against `baseline` (`1686.58 ms`) and strict-FP32 `optimized_tree_fp32_graph` (`273.05 ms`, `0.0000` plan diff vs `optimized_tree`). Closed-loop PushT `eval96` (288 episodes) paired vs frozen L4 `baseline` (`198/288 = 68.75%`, pass if 95% cluster-bootstrap CI lower bound `> -7.5 pp`).

| Config | RTX 3060 Median (95% CI) | vs Baseline | vs FP32 Graph | PushT `eval96` (288 eps) | Raw Artifact |
| --- | ---: | ---: | ---: | --- | --- |
| `baseline` (FP32 eager) | `1686.58 ms` `[1685.7, 1687.4]` | `1.00×` | `0.16×` | `198/288` (`68.75%`, frozen L4 REF) | `results/20261208-cheese-rtx3060-cuda/bench_rtx3060_cuda.json` |
| `baseline_bf16` (unmodified rollout + graph) | `541.94 ms` `[541.4, 543.3]` | `3.11×` | `0.50×` | — | `results/20261208-cheese-rtx3060-cuda/bench_rtx3060_cuda.json` |
| `baseline_fp16` (unmodified rollout + graph) | `534.26 ms` `[533.8, 535.9]` | `3.16×` | `0.51×` | — | `results/20261208-cheese-rtx3060-cuda/bench_rtx3060_cuda.json` |
| `optimized_tree_fp32_graph` (strict FP32) | `273.05 ms` `[272.8, 273.4]` | `6.18×` | `1.00×` | `196/288` (`68.06%`, `0.0000` diff) | `results/20261208-cheese-rtx3060-cuda/bench_rtx3060_cuda.json` |
| `optimized_tree_tf32` (`tf32_best`) | **`229.25 ms`** `[229.0, 229.6]` | **`7.36×`** | **`1.19×`** | **`204/288` (`70.83%`, `+2.08 pp`, CI `[-3.47, +7.29]`, PASS)** | `results/20261208-cheese-rtx3060-cuda/eval96_rtx3060_precision.json` |
| `optimized_tree_bf16_safe` (`bf16_safe`) | **`223.35 ms`** `[223.1, 223.7]` | **`7.55×`** | **`1.22×`** | **`202/288` (`70.14%`, `+1.39 pp`, CI `[-3.47, +6.25]`, PASS)** | `results/20261208-cheese-rtx3060-cuda/eval96_rtx3060_precision.json` |
| `optimized_tree_fp16_safe` (`fp16_safe`) | **`211.99 ms`** `[211.6, 212.2]` | **`7.96×`** | **`1.29×`** | **`203/288` (`70.49%`, `+1.74 pp`, CI `[-3.47, +6.94]`, PASS)** | `results/20261208-cheese-rtx3060-cuda/eval96_rtx3060_precision.json` |
| `optimized_tree_bf16` / `optimized_tree_fp16` | `208.83` / `195.85 ms` | `8.08×` / `8.61×` | `1.31×` / `1.39×` | `191/288` (`-2.43 pp`, CI `[-8.68, +3.47]`, all-FP16 ablation) | `results/20261208-cheese-rtx3060-cuda/bench_rtx3060_cuda.json` |
| `fast_search_bf16_safe` (20 rounds, FP32 heads) | **`153.09 ms`** `[153.0, 153.2]` | **`11.02×`** | **`1.78×`** | **`198/288` (`68.75%`, `+0.00 pp`, CI `[-5.21, +4.86]`, `p=1.000`, PASS)** | `results/20261208-cheese-rtx3060-cuda/eval96_rtx3060_precision.json` |

### 2B. Apple M3 Pro MPS Screening (18 GB unified memory, PyTorch 2.15.0 MPS)

3 warm-ups + 15 shuffled interleaved repeats on scene 12, plus closed-loop PushT `dev24` (48 eps) and all-FP16 `eval96` (288 eps) ablation showing why protecting `action_encoder` + `pred_proj` in FP32 (`*_safe`) is essential.

| Config | M3 Pro MPS Median (95% CI) | Speedup vs MPS Baseline | PushT `dev24` (48 eps) | PushT `eval96` (288 eps) | Raw Artifact |
| --- | --- | --- | --- | --- | --- |
| `baseline` (FP32) | `1607.8 ms` `[1603.6, 1612.2]` | `1.00×` | — | `198/288` (`68.75%`, frozen L4) | `results/20261208-m3pro-mps/bench_m3pro_mps.json` |
| `baseline_fp16` | `1514.9 ms` `[1512.6, 1517.3]` | `1.06×` | — | — | `results/20261208-m3pro-mps/bench_m3pro_mps.json` |
| `optimized_tree` (FP32) | `500.3 ms` `[497.8, 503.8]` | `3.21×` | `32/48` (`66.7%`) | `196/288` (`68.06%`, PASS) | `results/20261208-m3pro-mps/dev24_precision_screen.json` |
| `optimized_tree_fp16` (all-FP16 ablation) | `517.7 ms` `[516.3, 522.1]` | `3.11×` | **`33/48`** (`68.8%`, PASS) | `191/288` (`66.32%`, `-2.43 pp`, `p=0.464`, CI `[-8.68, +3.47]`) | `results/20261208-m3pro-mps/eval96_precision_track.json` |
| `optimized_tree_bf16` | `518.1 ms` `[517.6, 519.6]` | `3.10×` | **`33/48`** (`68.8%`) | — | `results/20261208-m3pro-mps/dev24_precision_screen.json` |
| `fast_search_fp16` (20 rnd + early-stop) | **`379.6 ms`** `[378.1, 380.5]` | **`4.24×`** | `31/48` (`64.6%`) | — | `results/20261208-m3pro-mps/bench_m3pro_mps.json` |
| `ultra_fast_fp16` (15 rnd + early-stop) | **`285.7 ms`** `[284.3, 287.6]` | **`5.63×`** | `32/48` (`66.7%`) | `183/288` (`63.54%`, `-5.21 pp`, `p=0.067`) | `results/20261208-m3pro-mps/eval96_precision_track.json` |

## 3. Hardware Comparison Appendix — FPGA Predictor Engine v1 → v2 (`experiments/fpga_2026_12_v2/`)

Verified bit-exact & cycle-exact in **Verilator 5.054** (`15/15` regression cases, `18/18` mutants caught) and synthesized for AWS F2 (AMD VU47P) using **Yosys 0.71 (`synth_xilinx -family xcup`)**. Clock frequencies are explicit sweep assumptions (no Vivado P&R or board execution).

| Design | LUTs/Cand (Yosys) | DSP48E2/Cand (Yosys) | Max Cands (88% VU47P) | Search MACs | Weight Residency | Est. Latency @ 250 MHz | Horowitz Energy Est. |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| v1 (`L=16, W=10`, flat) | 16,204 | 53 | 70 | 1.513 T | 117 Mbit (DRAM) | 2.450 s | 120.6 J |
| v2 `W8A16` (`L=16, EW=2`) | **3,990** (4.06× ↓) | **24** (2.21× ↓) | **287** | **247.8 B** (6.1× ↓) | **93.6 Mbit (URAM)** | 1.178 s (2.08× ↑) | **0.584 J** (206× ↓) |
| v2 `W8A9 DUAL_MAC` (`L=16, EW=2`) | 4,489 (3.61× ↓) | **16** (3.31× ↓) | 254 | **247.8 B** | **93.6 Mbit (URAM)** | 1.161 s (2.11× ↑) | **0.361 J** (334× ↓) |
| v2 `W8A9 DUAL_MAC` (`L=64, EW=4`) | 13,519 (at 4× lanes) | **42** (0.5/lane) | **84** (5,376 lanes) | **247.8 B** | **93.6 Mbit (URAM)** | **0.394 s** (**6.22× ↑**) | **0.361 J** (334× ↓) |
