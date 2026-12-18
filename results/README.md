# Results

Start with the [dashboard](dashboard/README.md). It shows every headline number with a chart or a table.

| Folder | What is in it |
| --- | --- |
| [`dashboard/`](dashboard/) | The experiment dashboard. Rebuild it with `python src/build_dashboard.py`. It also holds the December 16 comparison of all planners in one run ([notes](dashboard/matched_l4.md), `measurements.zip`). |
| [`independent_2026_12_11/`](independent_2026_12_11/) | The final L4 runs of the full planner in `lewm/`: latency, batching, BF16 and the 288-episode task checks. Raw files are in `measurements.zip`. |
| [`profiles/`](profiles/) | Nsight Systems traces before (baseline and search tree) and after (final version). |
| [`aws_tuning/`](aws_tuning/) | Runs from our tuning on AWS, one folder per kept step, named by date and step. |
| [`20261122T182400Z-g6_xlarge-cuda/`](20261122T182400Z-g6_xlarge-cuda/), [`20261122T193543Z-g6_xlarge-cuda/`](20261122T193543Z-g6_xlarge-cuda/) | November 22 runs of the short planner in the repository root: latency, batching and task success. `python experiments.py summarize` prints them. |
| [`other_gpus/`](other_gpus/) | Smaller checks on an RTX 3060 and an Apple M3 Pro. |
| [`bf16_graph_2026_12_13/`](bf16_graph_2026_12_13/), [`bf16_xpu_fused_2026_12_13/`](bf16_xpu_fused_2026_12_13/) | BF16 planner on an Intel Arc 140V. |

To check the numbers without a GPU, run these from the repository root. The first checks the December 16 comparison. The second checks the other tables on the dashboard.

```bash
python scripts/verify_report.py
python scripts/verify_tuning_results.py
```

Step names such as I45 and T29 match [`docs/optimization-history.md`](../docs/optimization-history.md). Commit IDs in these notes that are marked as development commits are from the team's working repository, before the code moved here.
