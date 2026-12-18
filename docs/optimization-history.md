# Optimization history

This page lists every change we tried on the NVIDIA L4, in order. Code comments cite the step IDs (I01, T01, ...).

- I steps speed up one planning call (latency). The final latency config is I45: 93 ms per call.
- T steps speed up batches of calls (throughput). The final throughput config is T29.
- The full logs are in the Git tag `archive/pre-cleanup` (`docs/optimization-log.md` and `docs/optimization-log-throughput.md`).

## How to read the tables

- Each step was timed against the best config at that time, in strict FP32, with the same search budget.
- Result is the speed ratio against that best. Above 1.00x is faster. Below 1.00x is slower.
- "Same plans" means the plans match the previous best up to FP32 rounding (largest difference below 1e-5).
- A change that alters the search had to pass the 288-episode task check (96 start states x 3 seeds).
- A round is one CEM round: all 300 candidate plans go through the model once. A call has 30 rounds.
- Depths 0 to 4 are the 5 levels of the shared-prefix search tree. Early depths have few rows, so they are "narrow".
- Custom kernels are our own strict-FP32 CUDA matrix multiply kernels for small row counts.
- Pinned L2 means a persisting-L2 window: part of the L2 cache is kept for chosen weights.

## Single-call latency (I steps)

| Step | What we changed | Why (the bottleneck) | Result | Kept? |
| --- | --- | --- | --- | --- |
| I01 | Compute action conditioning once per unique action block, as one matrix multiply per round | Conditioning took about 9% of a round and repeated many rows | 1.12x | Yes, same plans |
| I02 | Batch, compile and CUDA-graph the image encoder | Eager image encoding took 6.3% of the time | 1.04x | Yes, same plans |
| I03 | Fused Triton MLP kernel in FP32 | MLP matrix multiplies and GELU took 35-40% of a round | 0.68x | No, slower than cuBLAS |
| I04 | Merge parent and child rows into one matrix multiply per layer at depth 4 | Depth 4 made many separate matrix multiply calls | 1.09x | Yes, same plans |
| I05 | Fused Triton MLP only for inputs of 128 rows or fewer | MLP latency at narrow depths | 0.84x | No |
| I06 | Let `torch.compile` try Triton matrix multiply templates | Autotuning only tried cuBLAS | 0.96x | No |
| I07 | One persistent CUDA kernel for depths 0 to 2 | Depths 0 to 2 are a chain of small steps (33% of a round) | 0.88x | No |
| I07b | 12 tuned versions of the I07 kernel | Same as I07 | 0.91x for the best version | No, idea dropped |
| I08 | Pick the fastest cuBLASLt algorithm for each matrix shape | Matrix multiplies were 79% of GPU time | 1.01x | Yes, same plans |
| I09 | Triton kernel for attention over 1 to 3 keys | Short attention used 3 kernels | 1.00x | No, no gain |
| I10 | Share window slot 0 at depth 3 (30 of 180 rows) | Depth-3 window took 22% of a round | 1.00x | No, no gain |
| I11 | New tree shape `late3` (30/30/30/60/300 nodes per depth) | Narrow depth 2 and the depth-3 window | 1.07x | No, failed the 288-episode task check (5.2 points fewer successes) |
| I12 | Pin packed weights in L2 | We guessed small matrix multiplies waited on DRAM | 0.97x | No, L2 hit rate was already 93% |
| I13 | Run the 450-row conditioning on a second stream, next to depth 0 | Conditioning blocks depth 0 while SMs sit idle | 0.99x | No |
| I14 | Fuse bias and GELU into the cuBLASLt call | About 30 separate GELU kernels per round | Not timed | No, cuBLASLt uses an approximate GELU, so plans change |
| I15 | Other tree shapes (l50b3, l60, l30x75, mix3) | Narrow depths and the depth-3 window | 0.76-0.94x | No, all slower |
| I16 | Triton short attention that reads K and V in parts, with no concatenation | About 90 attention kernels and copies per round | 1.05x | Yes, same plans |
| I17 | Write the merged attention output in place and feed strided rows to cuBLASLt | Copies before and after merged attention | 1.01x | Yes, same plans |
| I18 | Search every cuBLASLt algorithm and setting, not only the default list | The default list gave 7-8 choices per shape | 1.01x | Yes, same plans |
| I19 | Wider search for shapes with 60 rows or fewer | About 65 small calls per round at about 7 µs each | 1.00x | No, found the same kernels |
| I20 | Skip the Q projection and attention at depth 0 (one key, so the output equals V) | Wasted attention work at depth 0 | 1.01x | Yes, bit-identical |
| I21 | One flat `index_select` per window step | Many small `stack` kernels in the conditioning gather | 1.004x | Yes, bit-identical |
| I22 | Write K and V into fixed slots in place | `cat` kernels for prefix K and V | 1.00x | No gain, but the code path stays inside `_all3` |
| I23 | Batched FP32 matrix multiply over K slices with a fused sum | 65 split-K reduce kernels per round (5.8%) | 0.79x | No |
| I24 | LayerNorm on each side before the depth-4 merge | 11 merged LayerNorm kernels at depth 4 | 1.00x | No alone, kept later in I28 |
| I25 | Three-part attention that reads depth-2 K and V in place | 12 K/V copy kernels at depth 2 | 1.00x | No alone, kept later in I28 |
| I26 | Tuned cuBLASLt partial sums over K slices, summed inside the next kernel | Same 65 split-K reduce kernels as I23 | 1.03x | Yes, same plans |
| I27 | Custom kernels for each small shape (64 rows or fewer), with fused exact GELU | 83 small matrix multiplies each paid cuBLAS's minimum kernel time (about 20% of a round) | 1.02x | Yes, same plans |
| I28 | Per-side partial sums inside the depth-4 merged step, plus I24 and I25 | About 13 extra add kernels per round left by I26 | 1.02x | Yes, same plans |
| I29 | Fuse attention into the output projection kernel | 13 short attention kernels per round | 1.00x | No, each block repeated the attention work |
| I30 | Custom kernels up to 192 rows; tuned encoder linear layers | Depth-3 180-row matrix multiplies and the untuned encoder | 1.01x | Yes, same plans |
| I31 | Custom kernels for every matrix multiply up to 480 rows | Depth-4 and other wide matrix multiplies | 0.97x | No, wins in isolation did not hold in the full call |
| I32 | One merged 420-row residual stream through depth 4 | 22 residual and LayerNorm kernels per round at depth 4 | 1.01x | Yes, bit-identical |
| I33 | Custom kernel for the 420-row partials; tuned conditioning | Leftover sites from the profile | 1.00x | No, within noise |
| I34 | Prefetch depth-0 weights into L2 on a side stream | Depth 0 lost about 146 µs per round to a cold L2 | 0.98x | No, the extra traffic cost more |
| I35 | Pipelined versions of the custom kernels with `cp.async` (3-4 stages) | Custom kernels (about 27% of a round) waited on memory loads | 1.01x | Yes, bit-identical |
| I36 | Tune depth-0 kernels with a cold L2; 5-6 stage pipelines | Depth-0 kernels were tuned warm but run cold | 1.00x | No |
| I37 | Prefer pipelined kernels when they are within 10% of the fastest | The tuner kept the plain kernels | 1.00x | No |
| I38 | Compute depth-3 window slots 0 and 1 early, inside depths 1 and 2 ("window-ahead") | Depth-3 window took 21.8% of a round | 0.99x | No for single calls, kept for batches in T19 |
| I39 | Prefetch the next depth-0 weights from inside the running kernel | Cold L2 at depth 0 | 0.99x | No, code removed |
| I40 | Fused BatchNorm and GELU in the prediction head; fused action embedding | Small leftover kernels | 1.00x | No, within noise |
| I41 | Add CUTLASS kernels as candidates | Matrix multiply kernel choice | 0.99x | No |
| I42 | Tune the slowest matrix multiplies inside a full round | Kernels were tuned in isolation | 1.003x | Yes, small gain (one choice changed) |
| I43 | Second pass of the I42 tuner on the top 12 sites | Remaining matrix multiplies | 1.00x, no new choice | No |
| I44 | Same tuner with 33 cuBLASLt, `F.linear` and custom options | The heaviest cuBLASLt sites | No better choice found | No |
| I45 | Pin the first-used depth-0 weights (27 MiB) in L2 | Depth 0 lost about 116 µs per round to a cold L2 | 1.04x | Yes, bit-identical (final latency config) |
| I46 | Pin 30 or 33 MiB instead | Same as I45 | 1.00x | No, 27 MiB is enough |
| I47 | Re-run the I42 tuner after I45 | L2 contents changed | 0.99x | No, the tuner's pick was a false positive |
| I48 | Pick the pinned weights by time saved per MiB | Which weights to pin | 1.00x | No, within noise |
| I49 | Pin 21, 24 or 27 MiB, with a fused action encoder | Check the best pinned size | 0.99-1.00x | No, 27 MiB stays best |
| I50 | Compute conditioning in two groups | The conditioning table competes for L2 | 0.98-0.99x | No |
| I51 | Mark depth 3 and 4 activations evict-first in L2 | Activations push weights out of L2 | 0.98-1.00x | No, code removed |
| I52 | Pinned host copies, no memset, graphed noise, fused encoder QKV | About 2.5 ms per call outside the search graph | 0.99x | No, code removed |
| I53 | Compute conditioning for steps 1 to 4 on a side stream | A 120 µs conditioning matrix multiply ran before depth 0 | 0.99x | No, the GPU is power-limited, so side work slows depth 0 |
| I54 | Lower the GPU power limit from 72 W to 40 W (measurement only) | Energy per call | Lowest energy 6.16 J per call at 50-55 W (6.2% less), for 23-36% more latency | Recorded only |
| I55 | Re-test depth-3 slot sharing on the current best | 30 repeated depth-3 rows | 0.97x | No |
| I56 | Tune the 300, 420 and 480-row sites with less tile padding | Padded rows in kernel tiles | 1.00x | No |
| I57 | Lock memory or SM clocks (measurement only) | Energy and latency | No setting lowers latency at 72 W; 1,275 MHz uses 6% less energy for 15% more latency | Recorded only |
| I58 | Time a grid barrier against a kernel boundary (micro-benchmark) | Would one fused kernel for the narrow depths pay off? | A barrier costs about the same as a kernel boundary, so at most 0.5% gain | Not built |
| I59 | A 192 x 64 custom tile for the depth-3 QKV matrix multiply | Uneven work across SMs | 1.00x | No, code kept behind an option |
| I60 | Stack two tiny wins: one more tuner choice and a value-ordered pinned window | Gains below 0.5% | 1.005x at first, then 0.995x and 0.999x on two fresh machines | No, failed the final re-check |

## Batched throughput (T steps)

Batch size is the number of planning calls served together.

| Step | What we changed | Why (the bottleneck) | Result | Kept? |
| --- | --- | --- | --- | --- |
| T01 | Throughput benchmark and batched profiling | We needed a measurement first | At batch 4 and up the GPU hits its 72 W cap; depth 4 cost grows faster than the batch | Tooling |
| T02 | Run the wide depths in groups of calls ("root groups") | Depth-4 data spills out of L2 at batch 8 and up (58% of a round) | 1.00x at batch 8, 1.05x at batch 16 | Not alone, kept inside T05+T02 |
| T03 | CUDA-graph the encoder for the whole batch | Eager encoder (2% of batch time) | 1.00x at batch 16 | No gain at batch 8 and up, kept later in T14 |
| T04 | Other group sizes | Group size | 0.96-1.00x against groups of 4 | No |
| T05+T02 | Use I16 and I17 in batched mode, with T02 groups | Attention work and the depth-4 L2 spill | 1.13x at batch 8, 1.15x at batch 16 | Yes, passed the 288-episode task check |
| T06 | Split the batch across two CUDA streams | Memory-bound kernels ran one at a time | 0.94-1.00x | No |
| T07 | Pick cuBLASLt algorithms under sustained load | Algorithms tuned in short bursts act differently at the power cap | 0.96-0.98x | No |
| T08 | Save the cuBLASLt choices to a file and reuse them | Each process picked different algorithms, which added several % of noise | Tooling | Yes |
| T09 | Add CUTLASS kernels as candidates | Matrix multiplies were 83% of GPU time | 1.02-1.03x | Yes, inside T13 |
| T10 | Exact GELU fused into the CUTLASS kernel | A separate GELU pass | No gain over T09 | No |
| T11 | Share depth-3 slot rows across the batch | Repeated depth-3 work | 1.02-1.03x | Yes, inside T13 |
| T12 | Bring the I18 full cuBLASLt search to batched mode | Algorithm choice for batched shapes | Not timed: the search took 4-11 min per shape | No, T13 used I20-I22 without it |
| T13 | Stack T09, T11 and I20-I22 | Combine the small wins | 1.03x at batch 8, 1.06x at batch 16 (13.2-13.3 calls/s) | Yes, passed the task check |
| T14 | One config for every batch size, with the graphed encoder | Eager encoder at small batches | 1.04x at batch 1, 1.00x at batch 4-16 | Yes |
| T15 | Group sizes 2, 8 or none | Group size | 0.94-1.00x | No |
| T16 | Use I26 and I27 in batched mode | Small matrix multiplies at batch 1 | 1.06x at batch 1, 1.00x at batch 8 and 16 | Yes, passed the task check |
| T17 | Add I24, I25, I28, I30 and I32 | Bring later latency wins to batches | 1.03x at batch 1, 1.00x at batch 8, 1.01x at batch 16 | Yes, passed the task check |
| T18 | 128-bit loads in the CUTLASS kernels | Number of load instructions | Not built: CUTLASS 3.5.1 does not support it for these kernels | No |
| T19 | Add I35 pipelined kernels and I38 window-ahead | Bring later latency wins to batches | 1.04x at batch 1, 1.00x at batch 16 | Yes, passed the task check |
| T20 | Other group sizes at batch 32 | Large batches | 0.85-0.98x | No |
| T21 | Compute conditioning per root group | A 425 MB conditioning output went through DRAM every round | 0.95-0.99x | No |
| T22 | Lock the SM clock lower to save energy | Energy per call | In a 6-minute run: 2.4% less energy for 1.4% less throughput | No, too small |
| T23 | Add I45 pinned L2 (27, 18 or 9 MiB) | Bring I45 to batches | 27 MiB: 1.04x at batch 1, 0.96x at batch 16 | No, it slows batches |
| T24 | Pin the 27 MiB only for batch size 1 | Keep the I45 gain without the batch loss | 1.04x at batch 1, 1.00x at batch 8 and 16 | Yes, bit-identical |
| T25 | Look for repeated rows, foldable LayerNorm and more pinning (analysis only) | Energy | Nothing worth building | No |
| T26 | Tell L2 to drop dead data instead of writing it back to DRAM | 56% of DRAM traffic was writes, mostly dead intermediate data | 0.95-0.99x; DRAM writes did not drop | No |
| T27 | Stop grouping depth 3; group only depth 4 | Depth 3 had the lowest throughput of any stage | 1.01x at batch 8, 1.03x at batch 16 | Yes, passed the task check |
| T28 | Group sizes chosen per depth | Group size per depth | 0.85-1.00x | No |
| T29 | Run depth 4 in groups of 2 instead of 4 | After T27, smaller depth-4 groups fit in L2 | 1.01x at batch 8 and 16 | Yes, passed the task check (final throughput config) |
| T30 | Value-ordered pinned window on T27 | Same idea as I60 | 1.00x at batch 1 | No |
| T31 | Run depth 4 one call at a time | Group size | 0.93-0.95x | No |
