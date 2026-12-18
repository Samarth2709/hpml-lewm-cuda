# HPML Final Project: TreeCEM

**Tree-Structured Search for Fast Latent World-Model Planning**

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

---

## Team Information

- **Team ID:** 25
- **Members:**
  - Sayem Kamal (sk5336, [@sayemkamal](https://github.com/sayemkamal))
  - Samarth Kumbla (sk5335, [@Samarth2709](https://github.com/Samarth2709))
  - Jivin Yalamanchili (jy3375, [@jiviny](https://github.com/jiviny))
  - Samay Lakhani (svl2111, [@BlockchainRev](https://github.com/BlockchainRev))

### Contribution Statements

- **Sayem Kamal:** found that most plans share their first steps, and built the [search tree](../../commit/b159151) and the [shared sliding window](../../commit/eb16a40). Profiled the attention stages and tested the kernel and batching ideas that we rejected. Integrated the model into the [FP32 baseline](../../commit/bea403f) and prepared the final repository.
- **Samarth Kumbla:** set up the L4 baseline and the fixed test settings, and profiled the GPU with Nsight. [Captured all 30 rounds in one CUDA Graph](../../commit/e3d1a1f). Ran the kernel tuning that took one call from 153 ms to 93 ms, and [batched requests](../../commit/104913c) for the 13.55 calls/s result.
- **Jivin Yalamanchili:** built the optimized BF16 planner and the Intel Arc kernels. Repeated the main results on new L4 machines and checked that the GPU planners return correct plans. Added the shared-work planners to the short planner in [pull request 1](../../pull/1) and wrote the scripts that recompute the tables.
- **Samay Lakhani:** built the lower-precision planners (TF32, FP16 and BF16) and the search with fewer rounds, and ran their 288-episode task checks. Measured the planners on an RTX 3060 and an Apple M3 Pro. Wrote the first version of the dashboard and co-authored the [pointwise fusion experiment](../../commit/42c3628).

## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | https://github.com/Samarth2709/treecem |
| Experiment-tracking dashboard | [results/dashboard](results/dashboard/README.md) |
| Final report | [`deliverables/Team25_HPML_Final_Report.pdf`](deliverables/Team25_HPML_Final_Report.pdf) |
| Final presentation | [`deliverables/Team25_HPML_Final_Presentation.pptx`](deliverables/Team25_HPML_Final_Presentation.pptx) |

The report and presentation in `deliverables/` are the same files we uploaded to CourseWorks.

---

## 1. Problem Statement

- [LeWorldModel](https://github.com/lucas-maes/le-wm) picks robot actions by trying many action plans inside a learned model before it moves.
- On the PushT task, one planning call scores 300 plans over 30 search rounds. That takes about 0.9 seconds on an NVIDIA L4, which is too slow for a robot.
- Our planner, TreeCEM, runs the cross-entropy method (CEM) search as a tree so that plans with the same first steps share that work.
- We sped up **inference** only, for single planning calls and for batches of calls.
- The main bottleneck was repeated work. Every search round recomputed the same early steps for all 300 plans. After we removed that, thousands of small matrix multiplies were the limit.

---

## 2. Model and Setup

- **Model:** pretrained LeWorldModel for PushT ([`quentinll/lewm-pusht`](https://huggingface.co/quentinll/lewm-pusht), 72 MB). We did not change the weights.
- **Framework:** PyTorch 2.8 with CUDA Graphs, Triton and custom CUDA kernels
- **Dataset:** PushT simulator from `stable-worldmodel` 0.0.6 (MIT license), with 288 fixed test episodes (96 start positions × 3 seeds)
- **Changes from the upstream implementation:** we rewrote the planning loop. The model is the same.
- **Hardware:** 1× NVIDIA L4 24 GB, CUDA 12.8, PyTorch 2.8, Python 3.11 and 3.12. We also ran checks on an RTX 3060, an Apple M3 Pro and an Intel Arc GPU.

---

## 3. Baseline, Bottleneck and Optimizations

- **Baseline:** the original planner compiled with `torch.compile`, full FP32 precision. It takes 901 ms per planning call. All speedups in this README compare against it.
  - The same planner without `torch.compile` (eager) takes about 925 ms. We use it only as the reference in the precision tests.
  - The same baseline measured 878 ms to 914 ms in other runs on other L4 machines. Each speedup uses the baseline from its own run.
- **Bottleneck:** we profiled one call with Nsight Systems and Nsight Compute. The [dashboard](results/dashboard/README.md) has the time breakdown, the top kernels and a roofline.
  - One attention kernel used 60% of GPU time. Every round recomputed attention over the same early steps for all 300 plans.
  - After we removed that repeated work, each call ran about 5,000 small kernels of about 8 µs each.
  - In the final version, 87% of GPU time is small matrix multiplies.

**How the planner works.** Each planning call tries 300 action plans, 5 steps ahead each. The predictor runs a transformer over every plan, step by step. It conditions each step on that step's actions. After each of the 30 rounds, the planner keeps the 30 best plans and samples new plans around them.

- **Search tree:** most of the 300 plans start with the same actions. The search tree runs each shared start once and branches only where plans differ.
- **Shared window:** the predictor looks back over a short window of past steps. Plans in the tree share most of that window, so we compute it once.
- **Narrow kernels:** near the root of the tree there are only a few unique plans. Their matrix multiplies have few rows, so we wrote our own CUDA kernels for those shapes.

| Hypothesis | Optimization | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| Attention over the same early steps is recomputed every round | Cache those steps and run the whole call as one CUDA Graph. Plans stay the same as the baseline. | Up to 2.5×, since that attention was 60% of GPU time | 2.5× (901 → 354 ms) |
| Most of the 300 plans share their first steps | Compute shared steps once in a search tree | Large, since early steps need far fewer rows | 2.3× more (354 → 155 ms) |
| The same conditioning rows and image encodings are computed many times | Compute conditioning once per action block, graph the image encoder, merge parent and child matrix multiplies | Up to 1.2× from conditioning (9% of a round) and encoding (6%), plus larger matrix multiplies | 1.30× more (153 → 118 ms) |
| Matrix multiplies are 79% of GPU time and use generic kernels | Pick the fastest kernel for each matrix shape (cuBLASLt and our own narrow kernels) | Moderate, limited by that 79% share | 1.21× more (118 → 98 ms) |
| Weights are read from GPU memory again every round | Keep 27 MB of weights pinned in the L2 cache | Small | 1.05× more (98 → 93 ms) |
| One call leaves the GPU underused | Batch 8 calls and run the last search step two calls at a time | Large gain in calls per second | 12.1× (1.12 → 13.55 calls/s) |
| The same repeated work exists in the BF16 planner | Move the shared conditioning and merged matrix multiplies into the BF16 planner | Similar to FP32 | 1.16× (66 → 57 ms) |

- Rows 1 to 3 and row 7 are in both planners in this repo. Rows 4 to 6 are only in `lewm/`.
- Rows 3 to 5 come from a separate run that adds one change at a time. In that run the search tree took 153 ms, not 155 ms, so the ratios start from 153 ms.
- [`docs/optimization-history.md`](docs/optimization-history.md) lists every change we tried, including the ones that failed.

---

## 4. Results Summary

| Metric | Baseline | Optimized | Change | Source (run or file) |
| --- | --- | --- | --- | --- |
| Task success (PushT, 288 episodes) | 198 | 196 | −0.7 points | [`measurements.zip`](results/independent_2026_12_11/measurements.zip) |
| Latency (p50), one call, FP32 | 901 ms | 93 ms | 9.7× faster | [`measurements.zip`](results/independent_2026_12_11/measurements.zip) |
| Throughput, batch of 8, FP32 | 1.12 calls/s | 13.55 calls/s | 12.1× | [`measurements.zip`](results/independent_2026_12_11/measurements.zip) |
| Latency (p50), one call, BF16 | 65.9 ms | 56.7 ms | 1.16× faster | [`bf16_two_launches.json`](results/independent_2026_12_11/bf16_two_launches.json) |
| Energy per call, batch of 8, FP32 | 62.9 J | 5.2 J | 12× less | [`measurements.zip`](results/independent_2026_12_11/measurements.zip) |

![Latency of one planning call](results/dashboard/latency.svg)

![Latency after each change](results/dashboard/steps.svg)

**All planners in one run (December 16).** One process timed these planners together on one L4. It uses the short planner in the repository root, which does not have the tuned kernels. That is why its FP32 result is 115 ms and not 93 ms.

| Planner | Latency (p50) | Against compiled baseline | Task success (of 288) |
| --- | --- | --- | --- |
| Compiled baseline, FP32 | 877.8 ms | 1.00× | 198 (eager baseline) |
| Search tree, FP32 | 149.7 ms | 5.86× | 196 |
| Search tree with shared work, FP32 | 115.3 ms | 7.61× | 196 |
| Search tree with shared work, BF16 | 56.3 ms | 15.58× | 200 |

Source: [`results/dashboard/measurements.zip`](results/dashboard/measurements.zip), with notes in [`matched_l4.md`](results/dashboard/matched_l4.md).

**Measurement method:**

- Each timed call includes copying the images to the GPU, the full search and copying the plan back.
- Each setup gets 2 to 3 warm-up calls, then 10 to 25 timed calls per scene in shuffled order.
- We report the median with a 95% confidence interval.

**Headline result:** on one NVIDIA L4, we cut a PushT planning call from 901 ms to 93 ms in FP32 (9.7× faster). Task success stayed about the same (196 vs 198 of 288 episodes). With BF16 the call takes 56 ms.

---

## 5. Repository Structure

The repo has two versions of the planner.

- **Short planner (repository root):** about 2,300 lines with the main optimizations. Read this one first. The December 16 comparison uses it.
- **Full planner (`lewm/`):** every optimization, with the tuned CUDA kernels and batching. It gives the 93 ms and 13.55 calls/s results. [`lewm/README.md`](lewm/README.md) lists the files to read first.

```
.
├── README.md
├── LICENSE, THIRD_PARTY_NOTICES.txt
├── requirements.txt        # pinned versions for the short planner (Python 3.12)
├── model.py                # short planner: model loading and the original planner
├── optimizations.py        # short planner: compiled baseline, cached planner and search tree
├── tree_replay.py          # short planner: shared work in FP32 and BF16
├── experiments.py          # short planner: timing, PushT evaluation and result summaries
├── upstream.py             # downloads the original model and simulator code
├── test_project.py         # tests for the short planner
├── assets/                 # test scenes and the 96 start positions
├── lewm/                   # full planner, CUDA kernels, benchmark, evaluation and tests
├── configs/                # settings for the December 16 comparison and the list of tuning runs
├── scripts/                # run_baseline.sh, run_optimized.sh, run_eval.sh, profile.sh, verify_*.py
├── src/                    # statistics for the tables and the dashboard builder
├── tools/                  # AWS launcher, Nsight helpers, checks for the BF16 results
├── results/                # raw measurements, profiles and the dashboard
├── docs/                   # full list of optimizations we tried
└── deliverables/           # final report and presentation
```

---

## 6. How to Reproduce

### 6.1 Environment

For the short planner, use Python 3.12.

```bash
git clone https://github.com/Samarth2709/treecem.git
cd treecem
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q test_project.py
```

For the full planner in `lewm/`, use Python 3.11 in a second environment. Those are the versions we measured with.

```bash
python3.11 -m venv .venv-lewm && source .venv-lewm/bin/activate
pip install -r lewm/requirements.txt
bash tools/aws/get_cutlass.sh
```

**Requirements:** Linux, CUDA 12.8 and an NVIDIA GPU. We used a 24 GB L4. The CUDA tests skip when there is no GPU.

### 6.2 Data

Nothing to download by hand. The model (about 73 MB) downloads on the first run with a hash check. The test episodes are already in the repo.

### 6.3 Baseline and Optimized Runs

Short planner, the December 16 comparison.

```bash
python experiments.py benchmark --device cuda --scenes 12 6 20 --seed 47 --warmups 3 --repeats 30 \
    --configs baseline baseline_compiled optimized_tree_cuda optimized_tree_fp32_replay optimized_tree_bf16_safe_hoist_merge \
    --output runs/comparison/benchmark.json
```

Full planner. The scripts write to `runs/`.

```bash
bash scripts/run_baseline.sh
bash scripts/run_optimized.sh
```

### 6.4 Evaluation

Each command runs 288 PushT episodes per planner.

```bash
python experiments.py evaluate --device cuda --set eval96 \
    --policies baseline optimized_tree_cuda optimized_tree_fp32_replay optimized_tree_bf16_safe_hoist_merge \
    --output runs/comparison/eval96.json
```

```bash
bash scripts/run_eval.sh
```

### 6.5 Profiling

```bash
bash scripts/profile.sh
# open runs/profile/*.nsys-rep in Nsight Systems
```

### 6.6 Quickstart: Headline Result

These commands reproduce the 901 ms to 93 ms result. They take about 30 minutes on an L4, mostly because the first optimized call compiles its kernels.

```bash
pip install -r lewm/requirements.txt && bash tools/aws/get_cutlass.sh
python lewm/benchmark.py --device cuda --seed 47 --scenes 12 20 --repeats 10 --warmups 2 \
    --configs baseline_compiled optimized_cuda fp32_best_latency --output runs/headline.json
```

To check the saved numbers without a GPU, install NumPy and run these two scripts. The first checks the December 16 comparison. The second checks the other tables on the dashboard.

```bash
python scripts/verify_report.py
python scripts/verify_tuning_results.py
```

**Checkpoints:** not needed. The code downloads the public checkpoint.

---

## 7. Experiment Tracking

- **Dashboard:** [results/dashboard](results/dashboard/README.md)
- **Platform:** static export in `results/dashboard/`, rebuilt with `python src/build_dashboard.py`
- **Run tags:** baseline runs are tagged `baseline`, optimized runs `optimized`.
- **Report or saved view:** [dashboard page](results/dashboard/README.md) with charts and tables for every run. It shows latency, the GPU time breakdown, the top kernels and a roofline. It also shows throughput, GPU use, memory, power, energy and task success.

---

## 8. Correctness, Trade-offs and Observations

**Correctness or quality check:** we ran all 288 PushT episodes for the baseline and the optimized planner. The optimized planner solved 196 and the baseline solved 198. That is within the 7.5 point margin we set before the test.

- **Repeated work was the biggest cost:** caching the shared early steps gave 2.5×, and the search tree gave another 2.3×.
- **Small kernels came next:** after that the GPU stayed busy but ran thousands of small matrix multiplies, so later changes made each one cheaper.
- **Pinned weights:** only 5% faster for one call.
- **Trade-offs:** the tree changes which plans get tried, so a few episodes flip (28 gained, 30 lost). The kernel tuning is specific to the L4. The BF16 planner is faster once warm but takes longer on its first call.
- **What did not work:** Triton matrix kernels and a persistent kernel were slower than cuBLAS. FP16 failed the quality check, and 20 search rounds failed it on one of two L4s.

---

## 9. AI Use Disclosure

> _Team to complete and check before submission._

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| Claude Code | Repo cleanup, README wording, code comments and the dashboard builder | `README.md`, `src/build_dashboard.py`, `results/dashboard/`, comments in `lewm/` | Reran the verify scripts and the tests after each change |
| _team to complete_ | | | |

By submitting, the team confirms that the analysis, interpretations, and conclusions are our own and that all AI assistance is disclosed above.

---

## 10. License and Citation

Released under the MIT License. See [`LICENSE`](LICENSE). Code and data from other projects keep their own licenses ([`THIRD_PARTY_NOTICES.txt`](THIRD_PARTY_NOTICES.txt)).

```bibtex
@misc{team25_2026hpml,
  title  = {TreeCEM: Tree-Structured Search for Fast Latent World-Model Planning},
  author = {Kamal, Sayem and Kumbla, Samarth and Lakhani, Samay and Yalamanchili, Jivin},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/Samarth2709/treecem}
}
```

**Contact:** open a GitHub Issue.
