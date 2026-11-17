# Predictor engine RTL, 14–15 November 2026

A complete LeWorldModel predictor call implemented in Verilog, checked bit for bit against a reference anchored to PyTorch, and placed and routed on a Lattice ECP5-85 with open-source tools.

**Status:** simulated and routed. Nothing here ran on a physical FPGA, and the routed design is far slower than the GPU baseline. See [What can and cannot be claimed](#what-can-and-cannot-be-claimed).

This follows next-step 1 of the root `context.md` ("build one complete predictor block in RTL") and goes further: all six blocks, the action conditioning path and the output projection are in the one engine.

## What was built

One predictor call takes three history latents and three action blocks and returns the predicted latent. The engine does all of it on chip:

- action encoder and the per-block AdaLN modulation vectors
- six conditional transformer blocks: LayerNorm, modulation, causal attention with softmax, MLP with GELU, gates and residuals
- final LayerNorm and the `pred_proj` MLP

The engine is a small programmed vector machine, not a hand-wired pipeline. A 860-instruction program in ROM sequences eleven operation types over a shared datapath. Loading a different program and weight stream runs a different model of the same operator family without changing the Verilog.

The hardware exploits one piece of structure: every weight is applied to all three history tokens, so each weight word read feeds three rows of multipliers. With `L` lanes per word the datapath has `3 × L` multipliers.

Weights do not fit in block memory on any small part (about 11.7 million weights, 117 Mbit at 10 bits). They arrive as a sequential stream in program order, as they would from external memory. Each output row is preceded by a header word carrying its bias and its own binary-point shift.

## Results by workflow step

### 1. Plain-loop kernel

`kernel.py` rewrites the predictor as folded matrix loops. Four folds are exact in floating point: the action 1×1 convolution into the first embed layer, affine LayerNorms into the following linear layer, eval-mode BatchNorm into `pred_proj`, and the "+1" of AdaLN scale into the modulation bias.

| Check | Result |
|---|---|
| 5-step rollout against PyTorch, 24 real scenes | max abs error 4.1e-5 |
| Single call, all three rows | max abs error 1.2e-5 |
| Multiplies in one 3-token call | 33.6 million |
| Multiplies in one native search (300 × 30 × 5 calls) | 1.51 trillion |

### 2. Number formats

Activations are 16-bit signed with a per-tensor binary point. Weights have a per-output-row binary point. All rounding is to nearest. Formats were calibrated on scenes 0–11 and scored on scenes 12–23, using 300 candidates and 5-step rollouts per scene.

| Weight bits | Latent error after 5 steps | Worst cost error | Top-30 overlap (mean) |
|---|---|---|---|
| 6 | 6.4% | 23.8% | 0.947 |
| 8 | 1.5% | 3.0% | 0.983 |
| **10** | **0.41%** | **0.9%** | **0.994** |

10 bits is the narrowest width under the 1% target, so the design uses 10. Per-row weight scaling roughly halves the error against one scale per matrix at 6 and 8 bits. The sweep was stopped at its time limit before the 12-bit rows ran.

Full native-budget search (300 candidates, 30 elites, 30 rounds, horizon 5) with the integer model against the float model, same random numbers, both final plans scored by the float model:

| Scene | Starting cost | Float plan | Integer plan | Gap / starting cost |
|---|---|---|---|---|
| 12 | 147.9 | 0.688 | 0.700 | 0.008% |
| 17 | 330.6 | 0.820 | 0.843 | 0.007% |
| 22 | 134.1 | 1.219 | 1.271 | 0.038% |

The plans are not identical. The two searches drift apart over 30 rounds and the chosen actions differ by up to about 1 normalized unit. The integer plan's final cost is 2–4% worse than the float plan's in all three scenes. Round-0 elite sets were identical. This is a latent-cost comparison, not a physical-simulator task evaluation.

### 3. Architecture numbers

Cycle counts come from the formula in `emit.py:op_cycles`, which the simulation confirms exactly. Matrix products are 88–97% of the cycles.

| Lanes | Multipliers (lanes × rows) | Cycles per call | Weight stream per call |
|---|---|---|---|
| 8 | 24 | 1,548,253 | 14.4 MB |
| 16 | 48 | 810,226 | 14.8 MB |
| 32 | 96 | 441,598 | 15.6 MB |
| 64 | 192 | 257,284 | 17.3 MB |

Row memory is 786 kbit allocated for the three rows at every lane count. The program ROM is 131 kbit and the four activation tables 262 kbit.

### 4–5. Verilog, reference model and tests

`fixed.py` compiles the float model into an operation list and integer weights and executes them exactly. `emit.py` predicts the cycle count, multiply count and a checksum of all state after every operation. The testbench logs the same three numbers after every operation and the comparison must be exact.

Final regression on the current RTL at 10-bit weights: **60 runs, 256 batched calls, all passed** at 8, 16, 32 and 64 lanes. Cases:

- real scenes the formats were tuned on, and 12 they were not
- two full 5-call planning rollouts, where history grows 1, 2, 3 tokens and stale data is left in unused rows
- random stalls on all three streams
- random states over the full signed range
- random weights, biases and shifts over their full range
- zero, all-maximum, all-minimum and alternating inputs with every weight at an extreme
- 2 and 4 candidates sharing every weight read, each candidate with different real and random inputs
- random elementwise shifts with full-range inputs, added after mutation testing showed the real program never overflows the output shifter

The rollout case also checks that the hardware's final latent equals a stateless run of the integer model, which confirms that stale rows cannot leak into a causal prediction.

Mutation testing: **43 of 43 injected bugs caught**, including five that mix candidates up. Two earlier rounds found gaps:

- The first round caught 27 of 30. The three survivors were equivalent mutations; two of them exposed redundant logic that was then removed, and all three were replaced with real bugs.
- After the output shifter was rewritten (iteration 5 below), two real bugs in its overflow logic survived. The suite was too weak: no case pushed an elementwise product past the shifter's window. The random-shift case above was added and catches both.

### 6–7. Place and route

Part: Lattice ECP5 LFE5UM5G-85F, CABGA756. Yosys 0.33 and nextpnr-ecp5, 16 lanes, 10-bit weights, with the thin pin wrapper `rtl/wm_top.v` (86 pins).

| Iteration | Routed clock | LUT4 | Multipliers | What changed |
|---|---|---|---|---|
| 1 | failed | – | – | Score registers had three drivers. Simulation had not noticed. Made them per-row. |
| 2 | 46.0 MHz | 27,242 | 64 | First routed result. Slowest path: row select into the LayerNorm mean multiply. |
| 3 | 50.3 MHz | 26,831 | 62 | Mean multiply split into three registered steps. Slowest path: synthesis had built multipliers for bit-offset arithmetic. |
| 4 | **66.7 MHz** | 22,816 | 54 | Computed bit offsets replaced by small array indexing. |
| 5 | 63.9 MHz | 20,856 | 54 | Size fix for 32 lanes: output shifter builds only the 19 bits it uses, and synthesis no longer maps multiplexers to wide LUTs (`-nowidelut`). |

Utilization at 16 lanes: 38% of logic cells after iteration 4 and 32% after iteration 5, with 54 of 156 multipliers and 66 of 208 block memories. Iteration 5 traded about 4% of clock for the smaller design; each result is one placement seed, so that difference may be noise. The full regression and mutation set above were run after iteration 5. The elementwise shift is now limited to 0–31, which `emit.py` checks.

Why iteration 5: synthesizing one lane's pieces in isolation showed the output shifter cost 410 LUTs with wide-LUT mapping and 174 without.

**32 lanes: no routed result.** Three attempts on the same part, each stopped at a 2 hour job limit:

| Attempt | Logic cells used | Connections left unrouted | Trend when stopped |
|---|---|---|---|
| RTL of iteration 4, default router | 71% | 55,234 of 242,099 | converging slowly |
| RTL of iteration 4, `router2` | 71% | – | congestion growing (overused wires 21,237 to 58,255) |
| RTL of iteration 5, default router | 58% | 6,948 of 194,099 | converging |

Iteration 5 took routing from 77% to 96% complete in the same time, but it still did not finish, so there is no routed clock at 32 lanes. nextpnr's estimate after placement was 46.8 MHz, which is not a routed clock. If that estimate held, 32 lanes would give about 9.4 ms per call against 12.7 ms at 16 lanes, a gain of about a quarter.

### 8. Energy

An estimate only. No board, so nothing was measured. `step8_energy.py` multiplies the verified operation counts by the rough 45 nm per-operation figures in Horowitz, "Computing's energy problem (and what we can do about it)", ISSCC 2014: 8-bit multiply 0.2 pJ, 32-bit multiply 3.1 pJ, 32-bit add 0.1 pJ, on-chip memory access about 10 pJ, external DRAM about 20 pJ per bit. Those figures describe custom silicon. FPGA logic costs several times more and FPGA static power is not counted at all.

| Component, 16 lanes, 10-bit weights | Per call | Share |
|---|---|---|
| Weight stream from external memory | 2,480 µJ | 92.6% |
| Row-memory accesses | 178 µJ | 6.7% |
| Matrix multiply-adds | 20.7 µJ | 0.8% |
| Other multiply-adds | 0.2 µJ | under 0.1% |
| **Total** | **2.68 mJ** | |

That is about 121 J for a native 45,000-call search. Memory traffic is over 99% of the estimate, so the thing to reduce is how often each weight is re-read, not the multipliers.

## Candidate batching and the AWS F2 part

The planner evaluates 300 candidate action sequences against the same weights. The engine now takes a parameter `C`: every weight word feeds `C` candidates × 3 token rows × `L` lanes at once. Each candidate has its own row memories and LayerNorm/softmax unit; program, control and weight stream are shared.

**Verified in simulation.** Two candidates take 810,337 cycles where one takes 810,226 (16 lanes), and four take 1,548,919 where one takes 1,548,253 (8 lanes). Throughput scales with `C`; weight traffic does not. The regression suite has cases with 2 and 4 candidates, each candidate given different inputs, and the mutation set has bugs that mix candidates up.

**On paper for the F2 part** (AMD VU47P: 9,024 DSP slices, 70.9 Mb block RAM, 270 Mb UltraRAM, 16 GiB HBM; the AWS small shell leaves about 88%). `step3_f2.py` uses the exact cycle formula and an assumed clock, because no place and route for this part was run. A native search is 30 rounds × 5 steps × 300 candidates. The Apple GPU reference is 0.79 s.

| Candidates per pass × lanes | Multipliers | Search at 200 MHz | at 250 MHz | at 300 MHz |
|---|---|---|---|---|
| 300 × 8 | 7,200 | 1.21 s | 0.97 s | 0.81 s |
| 150 × 16 | 7,200 | 1.24 s | 0.99 s | 0.83 s |
| 75 × 32 | 7,200 | 1.34 s | 1.07 s | 0.89 s |

That is the ceiling set by multiplier count alone: **slower than the GPU at 200–250 MHz and level with it at 300 MHz.** It fails the workflow's step 3 check.

**Synthesis for the part makes it worse.** Yosys `synth_xilinx -family xcup`, 16 lanes, synthesis only (no place and route, no timing, UltraRAM not mapped):

| Per candidate | LUTs | DSP | Flip-flops | Block RAM |
|---|---|---|---|---|
| Cost | 16,204 | 53 | 10,143 | 45 RAMB18 + 8 RAMB36 |
| Candidates that fit in 88% of the part | 70 | 149 | – | – |

Logic runs out before multipliers do. At 70 candidates per pass a search needs 5 passes per step, about 2.5 s at 250 MHz and 3.1 s at 200 MHz: **three to four times slower than the GPU.** Most of the per-lane logic is the elementwise datapath (shifter, saturation, operand select), which matrix products never use but every lane carries.

**What would have to change to reach the ceiling:** split the lanes so matrix products use a bare multiply-and-add lane and elementwise operations use a small separate datapath. That is a redesign, not built. Even then the ceiling above is parity with an Apple laptop GPU, and an NVIDIA GPU is expected to be faster than that.

**Memory on paper:** the 10-bit weights are 117 Mbit and could live on chip in UltraRAM. Working memory is 109 Mbit at 150 candidates and 219 Mbit at 300. Both together fit by bit count at 150 candidates, not at 300. Block shapes were not checked. With weights on chip no external weight interface is needed; with weights in HBM the stream is 2 to 4 GB per search.

## What can and cannot be claimed

| Claim | Status |
|---|---|
| Matches the model | Yes, for the integer model: bit exact on 256 batched calls. The integer model differs from PyTorch by 0.41% latent error after 5 steps at 10-bit weights. |
| Runs at 63.9 MHz | Post-route, ECP5-85, 16 lanes, current RTL. The previous RTL routed at 66.7 MHz. |
| Fits on an ECP5-85 | Logic, multipliers and block memory fit at 16 lanes. The weights do not: they need about 15 MB of external memory, which was modeled as a stream and not implemented. |
| Faster than the GPU | **No.** At 63.9 MHz and 16 lanes one call takes 12.7 ms, so a native 45,000-call search would take about 9.5 minutes against about 0.8 s on the Apple GPU. That is roughly 700 times slower. The part has 156 multipliers, so no design on it could come within 100 times of the GPU. |
| Ran on an FPGA | **No.** No bitstream was loaded on a board. |
| Faster than the GPU on the AWS F2 part | **No, on paper.** Multiplier count caps it at parity at 300 MHz; synthesis says logic limits it to three to four times slower. Nothing was placed, routed or run for that part. |
| Works for other checkpoints | Untested. Only one trained checkpoint of this model exists in the project, so the formats were tuned on one. |

## Limits

- **Throughput.** Sharing each weight read across candidates is built and verified, but the paper budget for the F2 part does not beat the GPU (see above). No speedup is projected from this work.
- **Weight traffic.** Every call re-reads the whole weight stream, about 15 MB. At GPU-matching rates that is an external-memory bandwidth problem before it is a logic problem.
- **External memory.** The weight stream is a testbench file. No DDR or HBM interface exists.
- **Rollout control.** History shifting and the search loop are driven from outside the engine. The output-to-input format conversion between calls is done by the host.
- **Task quality.** No physical-simulator evaluation was run. The 24 scenes are the same development sample used by earlier passes.
- **Stall design.** One global enable freezes the whole engine on backpressure. It is simple and exact but will limit clock speed on larger builds.
- **Target part.** The project's stated target is an AWS F2 VU47P. These results are for an ECP5 and do not transfer.

## Reproduce

Needs Verilator 5.020, Yosys 0.33, nextpnr-ecp5, Python with PyTorch 2.8 (CPU), torchvision and einops. Restore the checkpoint first with `python3 tools/fetch_assets.py`.

```bash
cd experiments/fpga_2026_11_14
python3 kernel.py                 # step 1
python3 step2_formats.py          # step 2 sweep (slow)
python3 step2_cem.py 10 12,17,22  # step 2 full-budget search (about 30 minutes)
python3 step3_budget.py 10        # step 3
python3 tests.py 10 16,32,8,64    # step 5 regression
python3 mutate.py                 # step 5 mutation testing
python3 pnr.py 16 10 70           # step 6
python3 step8_energy.py 10 16     # step 8 estimate
python3 step3_f2.py 10            # paper budget for the AWS F2 part
```

## Files

| File | Purpose |
|---|---|
| `kernel.py` | Folded float kernel, PyTorch comparison, multiply count |
| `fixed.py` | Fixed-point compiler and bit-accurate integer machine |
| `emit.py` | Program, weight-stream and table files; cycle, multiply and checksum prediction |
| `rtl/wm_engine.v` | Engine: row memories, datapath, activation tables, LayerNorm and softmax unit |
| `rtl/wm_top.v` | Pin wrapper for place and route |
| `tb/tb.sv` | Testbench with per-operation checksum logging and random stalls |
| `run_sim.py`, `tests.py`, `mutate.py` | Simulation harness, regression suite, mutation testing |
| `pnr.py` | Synthesis and place and route |
| `step8_energy.py` | Energy estimate from operation counts |
| `step3_f2.py` | Paper budget for the candidate-batched engine on the AWS F2 part |
| `real_latents.npz` | Encoded latents and actions for the 24 recorded PushT scenes |
| `results/` | JSON output of every step |
