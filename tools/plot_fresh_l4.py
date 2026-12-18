"""Render the independently measured 30-round BF16 result as a two-column report figure."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from audit_fresh_l4 import CANDIDATE, PARENT, RUNS, analyze
from src.l4_evidence import FOLDER, read_l4


def plot(repo, output):
    evidence = analyze(repo)
    fresh = FOLDER / "modal"
    plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 8.5, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, (latency, quality) = plt.subplots(1, 2, figsize=(7.16, 3.05),
                                          gridspec_kw={"width_ratios": (1.23, 1)})
    fig.subplots_adjust(left=.12, right=.985, wspace=.53, top=.86, bottom=.28)
    colors = {PARENT:"#647487", CANDIDATE:"#00766a"}
    labels = []
    for label, (_, filenames) in RUNS.items():
        for filename in filenames:
            run = read_l4(repo, fresh / label / f"{filename}.json")
            row = len(labels)
            labels.append(f"{label.upper()} · scene {run['scene']}")
            for name, dy in ((PARENT,-.15), (CANDIDATE,.15)):
                values = np.array(run["raw_ms"][name])
                jitter = np.random.default_rng(4711).uniform(-.085, .085, len(values))
                latency.scatter(values, row + dy + jitter, s=5, color=colors[name], alpha=.42,
                                edgecolors="none")
                latency.scatter(np.median(values), row+dy, s=19, color=colors[name], marker="D",
                                edgecolors="white", linewidths=.4, zorder=3)
    latency.set(yticks=range(len(labels)), yticklabels=labels, ylim=(5.55,-.55),
                xlabel="Full request latency (ms)")
    latency.axhline(2.5, color="#cbd2d6", lw=.6)
    latency.set_title("(a)  Paired latency samples", loc="left", fontsize=10, weight="bold")
    latency.legend(handles=[Line2D([],[],marker="o",ls="",color=c,markersize=4,label=label)
                           for c,label in [(colors[PARENT],"BF16 parent"),(colors[CANDIDATE],"Hoist + merge")]],
                   loc="upper center", bbox_to_anchor=(.5,-.28), ncol=2, frameon=False,
                   columnspacing=1, handletextpad=.2)
    comparisons = []
    labels = []
    for label, launch in evidence["launches"].items():
        for metric, reference in (("vs_parent","parent"),("vs_strict","strict FP32")):
            labels.append(f"{label.upper()} vs. {reference}")
            comparisons.append(launch["quality"][metric])
    for row, gate in enumerate(comparisons):
        mean = gate["change_pp"]
        low, high = gate["ci_pp"]
        quality.errorbar(mean, row, xerr=[[mean-low],[high-mean]], fmt="o", ms=4,
                         color=colors[CANDIDATE], ecolor=colors[CANDIDATE], lw=1.3, capsize=2.6)
    quality.axvline(0, color="#78838a", lw=.8, zorder=0)
    quality.axvline(-7.5, color="#a65f2d", lw=1.1, ls="--", zorder=0)
    quality.axhline(1.5, color="#cbd2d6", lw=.6)
    quality.set(yticks=range(4), yticklabels=labels, ylim=(3.55,-.55), xlim=(-9,9),
                xticks=[-7.5,-5,0,5], xlabel="Candidate minus reference (percentage points)")
    quality.set_title("(b)  Paired PushT success", loc="left", fontsize=10, weight="bold")
    quality.legend(handles=[Line2D([],[],ls="--",lw=1,color="#a65f2d",label="Quality margin (−7.5 pp)")],
                   loc="upper center",bbox_to_anchor=(.5,-.28),frameon=False,handlelength=1.7)
    for ax in (latency, quality):
        ax.grid(axis="x", color="#e4e8e9", lw=.45)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=3)
        ax.spines["bottom"].set_color("#9aabb0")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(Path(__file__).resolve().parents[1], args.output)
