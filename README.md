# HPML Final Project: TreeCEM

**Tree-Structured Search for Fast Latent World-Model Planning**

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

**Result:** TreeCEM plans a robot's next actions 9.7× faster than the original planner on one NVIDIA L4 (901 ms to 93 ms per call). Task success stays about the same.

![Latency of one planning call](results/dashboard/latency.svg)

---

## Team Information

- **Team ID:** 25
- **Members:**
  - Sayem Kamal (sk5336, [@sayemkamal](https://github.com/sayemkamal))
  - Samarth Kumbla (sk5335, [@Samarth2709](https://github.com/Samarth2709))
  - Jivin Yalamanchili (jy3375, [@jiviny](https://github.com/jiviny))
  - Samay Lakhani (svl2111, [@BlockchainRev](https://github.com/BlockchainRev))

### Contribution Statements

- **Sayem Kamal:** found that many plans start with the same steps, and built the search tree that shares that work. Profiled the planner to see where the time goes and tested ideas that did not work out. Put together the final repository and its documentation.
- **Samarth Kumbla:** set up the baseline and the measurements on the L4 GPU. Led the GPU tuning, which made each matrix multiply faster. Added batching so that the GPU can serve several planning calls at once.
- **Jivin Yalamanchili:** built the faster BF16 version of the planner and moved the work to an Intel GPU. Repeated the main results on new machines and made sure that the GPU planners give correct results. Wrote the tests and the scripts that check our numbers.
- **Samay Lakhani:** explored lower precision and shorter searches to trade speed against task success. Benchmarked the planners on other hardware and ran the task-success tests for those versions. Built the first version of the results dashboard.

## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | https://github.com/Samarth2709/treecem |
| Experiment-tracking dashboard | [results/dashboard](results/dashboard/README.md) |
| Live dashboard | https://samarth2709.github.io/treecem/ |
| Technical blog post (bonus) | https://samarthkumbla.com/worldmodel |
| Final report | [`deliverables/Team25_HPML_Final_Report.pdf`](deliverables/Team25_HPML_Final_Report.pdf) |
| Final presentation | [`deliverables/Team25_HPML_Final_Presentation.pptx`](deliverables/Team25_HPML_Final_Presentation.pptx) |

The files in `deliverables/` are the copies for CourseWorks.

---

## 1. Problem Statement

- [LeWorldModel](https://github.com/lucas-maes/le-wm) picks robot actions by trying many action plans inside a learned model before it moves.
- On the PushT task, one planning call scores 300 plans over 30 search rounds. That takes about 0.9 seconds on an NVIDIA L4, which is too slow for a robot.
- Our planner, TreeCEM, runs the cross-entropy method (CEM) search as a tree so that plans with the same first steps share that work.
- We sped up **inference** only, for single planning calls and for batches of calls.
- The main bottleneck was repeated work. Every search round computed the same early steps again for all 300 plans. After we removed that, the limit was thousands of small matrix multiplies.

---

## 2. Model and Setup

- **Model:** pretrained LeWorldModel for PushT ([`quentinll/lewm-pusht`](https://huggingface.co/quentinll/lewm-pusht), 72 MB). We did not change the weights.
- **Framework:** PyTorch 2.8 with CUDA Graphs, Triton and custom CUDA kernels
- **Dataset:** PushT simulator from `stable-worldmodel` 0.0.6 (MIT license), with 288 fixed test episodes (96 start positions × 3 seeds)
- **Changes from the upstream implementation:** we rewrote the planning loop. The model is the same.
- **Hardware:** 1× NVIDIA L4 24 GB, CUDA 12.8, PyTorch 2.8, Python 3.11 and 3.12. We also ran checks on an RTX 3060, an Apple M3 Pro and an Intel Arc GPU.

---

## 3. Baseline, Bottleneck and Optimizations

- **Baseline:** the original planner compiled with `torch.compile`, full FP32 precision. It takes 901 ms per planning call. The 9.7× result compares the tuned FP32 tree with that baseline.
  - The same planner without `torch.compile` (eager) takes about 925 ms. We use eager FP32 as the reference for task success.
  - The same baseline measured 878 ms to 914 ms in other runs on other L4 machines. The table below also reports gains over individual optimization steps.
- **Bottleneck:** we profiled one call with Nsight Systems and Nsight Compute. The chart below shows where the GPU time goes. The [dashboard](results/dashboard/README.md) also has the top kernels and a roofline.
  - One attention kernel used 60% of GPU time. Every round recomputed attention over the same early steps for all 300 plans.
  - After we removed that repeated work, each call ran about 16,000 small kernels of about 8 µs each.
  - In the final version, 87% of GPU time is small matrix multiplies.

![Where the GPU time goes](results/dashboard/profile.svg)

**How the planner works.** Each planning call tries 300 action plans, 5 steps ahead each. The model predicts the result of every plan, step by step. After each of the 30 rounds, the planner keeps the 30 best plans and samples new plans around them.

- **Search tree:** we sample 300 plans that share early actions by design. The tree evaluates 480 unique steps per round instead of 1,500.
- **Shared window:** the model looks back over the last few steps. Plans in the tree share most of those steps, so we compute them once.
- **Narrow kernels:** near the root of the tree there are only a few unique plans. Their matrix multiplies have few rows, so we wrote our own CUDA kernels for those shapes.

| Hypothesis | Optimization | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| Every round computes attention over the same early steps again | Cache those steps and run the whole call as one CUDA Graph. Plans stay the same as the baseline. | Up to 2.5×, since that attention was 60% of GPU time | 2.5× (901 → 354 ms) |
| Most of the 300 plans share their first steps | Compute shared steps once in a search tree | Large, since early steps need far fewer rows | 2.3× more (354 → 155 ms) |
| The planner computes the same action inputs and image encodings many times | Compute each action input once per round, replay the image encoder as a CUDA Graph, and combine parent and child matrix multiplies | Up to 1.2× from action inputs (9% of a round) and encoding (6%), plus larger matrix multiplies | 1.30× more (153 → 118 ms) |
| Matrix multiplies are 79% of GPU time and use generic kernels | Pick the fastest kernel for each matrix shape (library kernels and our own) | Moderate, limited by that 79% share | 1.21× more (118 → 98 ms) |
| Every round reads the weights from GPU memory again | Keep 27 MB of weights in the GPU's L2 cache | Small | 1.05× more (98 → 93 ms) |
| One call leaves the GPU underused | Batch 8 calls and run the last search step two calls at a time | Large gain in calls per second | 12.1× (1.12 → 13.55 calls/s) |
| The BF16 planner has the same repeated work | Add the shared action inputs and combined matrix multiplies to the BF16 planner | Similar to FP32 | 1.16× (66 → 57 ms) |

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
| Latency (p50), BF16 tree before and after hoisting and merging | 65.9 ms | 56.7 ms | 1.16× faster | [`bf16_two_launches.json`](results/independent_2026_12_11/bf16_two_launches.json) |
| Energy per call, batch of 8, FP32 | 62.9 J | 5.2 J | 12× less | [`measurements.zip`](results/independent_2026_12_11/measurements.zip) |

**Matched timing on scene 12 (December 16).** We also timed the planners together in one process on one L4. This run uses the short planner in the repository root, which does not have the tuned kernels. That is why its FP32 result is 115 ms and not 93 ms.

| Planner | Latency (p50) | Against compiled baseline | Task success (of 288) |
| --- | --- | --- | --- |
| Compiled baseline, FP32 | 877.8 ms | 1.00× | 198 (eager baseline) |
| Search tree, FP32 | 149.7 ms | 5.86× | 196 |
| Search tree with shared work, FP32 | 115.3 ms | 7.61× | 196 |
| Search tree with shared work, BF16 | 56.3 ms | 15.58× | 200 |

Source: [`results/dashboard/measurements.zip`](results/dashboard/measurements.zip), with notes in [`matched_l4.md`](results/dashboard/matched_l4.md).

**Measurement method:**

- Each timed call includes copying the images to the GPU, the full search and copying the plan back.
- The FP32 headline pools 10 timed calls per planner on each of scenes 12 and 20 after 2 warm-ups. The batch-of-eight and BF16 comparisons above use 8 timed batches and 25 timed calls respectively. The December 16 comparison uses 3 warm-ups and 30 shuffled calls per planner per scene.
- We report median latency and 95% confidence intervals for the speedup ratios.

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
├── experiments/            # FPGA design study (simulation and synthesis only)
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
- **Platform:** static export in `results/dashboard/`, rebuilt with `python -m pip install matplotlib==3.9.4` followed by `python src/build_dashboard.py`
- **Run tags:** baseline runs are tagged `baseline`, optimized runs `optimized`.
- **Report or saved view:** [dashboard page](results/dashboard/README.md) with charts and tables for every run. It shows latency, the GPU time breakdown, the top kernels, a roofline, throughput, GPU use, power, energy, task success and the optimization history.

---

## 8. Correctness, Trade-offs and Observations

**Correctness or quality check:** we ran all 288 PushT episodes for the baseline and the optimized planner. The optimized planner solved 196 and the baseline solved 198. That is within the 7.5 point margin we set before the test.

- **Repeated work was the biggest cost:** caching the shared early steps gave 2.5×, and the search tree gave another 2.3×.
- **Small kernels came next:** after that the GPU stayed busy but ran thousands of small matrix multiplies, so later changes made each one cheaper.
- **Weights in the L2 cache:** only 5% faster for one call.
- **Trade-offs:** the tree changes which plans get tried, so a few episodes flip (28 gained, 30 lost). The kernel tuning is specific to the L4. The BF16 planner is faster once warm but takes longer on its first call.
- **What did not work:** matrix kernels written in Triton were slower than the library kernels. FP16 failed the quality check, and 20 search rounds failed it on one of two L4s.

---

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| Claude Code | Asking questions to learn how world models, CEM planning, KV caching, pruning and CUDA Graphs work | None | N/A |
| Claude Code, Codex | Talking through our optimization ideas, getting suggestions for others, and finding quick ways to test them | `lewm/`, `docs/optimization-history.md` | Timed each change on the L4 |
| Claude Code, Codex | Helping write parts of the code, including boilerplate, and debugging it (planner, CUDA kernels and test scripts) | `lewm/`, `scripts/`, `tools/` | Ran the tests and the 288-episode task check |
| Claude Code | Making the charts and the dashboard | `src/build_dashboard.py`, `results/dashboard/` | Ran the scripts that recompute the numbers from the raw data |
| Claude Code | Cleaning up the repo, and drafting and editing the README and code comments | `README.md`, `docs/`, `lewm/` | Ran the tests again after the cleanup |
| Claude Code | Helping make and refine the slides, speaker notes and demo animation | `deliverables/` | Reviewed them slide by slide |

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
