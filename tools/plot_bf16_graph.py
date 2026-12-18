"""Draw matched Arc speed ratios directly from the validated raw measurements."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FuncFormatter

from audit_bf16_graph import audit, FOLDER, PARENT, ENCODER, COMBINED, SEARCH, SCENES

INK = '#122c44'
MUTED = '#445d70'
TEAL = '#00766c'
BLUE = '#3158ad'


def render(results, output):
    fig, axes = plt.subplots(1, 4, figsize=(15, 6), dpi=130)
    fig.subplots_adjust(left=.075, right=.976, top=.67, bottom=.22, wspace=.23)
    fig.text(.025, .906, 'Graph replay on Intel Arc 140V', color=INK, size=22, weight='bold')
    fig.text(.025, .842, 'Safe BF16  /  30 search rounds  /  One request at a time  /  Warm medians  /  Eager execution uses no graph replay',
             color=MUTED, size=12)
    panels = (
        ('Encoding time', 'Encoder replay vs eager', 'encoder', PARENT, ENCODER, BLUE),
        ('Full request', 'Encoder replay vs eager', 'request', PARENT, ENCODER, BLUE),
        ('Full request', 'Both vs search replay alone', 'search_control', SEARCH, COMBINED, BLUE),
        ('Full request', 'Both vs eager', 'request', PARENT, COMBINED, TEAL),
    )
    for col, (ax, (title, detail, stage, ref, policy, color)) in enumerate(zip(axes, panels)):
        rows = [results['scenes'][s][stage] for s in SCENES]
        lo = min(1., *(r[policy]['ci'][0] for r in rows))
        hi = max(1., *(r[policy]['ci'][1] for r in rows))
        delta = max(.04, hi - lo)
        ax.set_xlim(max(0, lo - delta * .12), hi + delta * .12)
        ax.set_ylim(-.55, 2.53)
        ax.set_title(title, fontsize=13, weight='bold', color=INK, pad=23)
        ax.text(.5, 1.03, detail, color=MUTED, fontsize=10.5, ha='center', transform=ax.transAxes)
        ax.set_yticks([2, 1, 0], [f'Scene {s}' for s in SCENES] if col == 0 else [])
        ax.tick_params(axis='both', length=0, labelsize=10, colors=MUTED, pad=7)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3, steps=[1, 2, 4, 5, 10]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _, span=delta: f'{x:.2f}×' if span < .4 else f'{x:.1f}×'))
        for edge in ax.spines.values():
            edge.set_visible(False)
        ax.axvline(1., color='#8fa2b1', lw=1.3, ls=(0, (3, 3)), zorder=-1)
        for idx, row in enumerate(rows):
            y = 2 - idx
            parent, target = row[ref], row[policy]
            ax.axhline(y - .49, color='#e4ebef', lw=.9, zorder=-2)
            ax.hlines(y, *target['ci'], color=color, lw=2.5)
            ax.vlines(target['ci'], y - .06, y + .06, color=color, lw=1.5)
            ax.plot(target['ratio'], y, 'o', color=color, ms=8, markeredgecolor='white', markeredgewidth=.9)
            for offset, label, size, c in (
                (.24, f"{target['ratio']:.3f}×", 12.3, color),
                (-.25, f"{parent['median_ms']:.2f} → {target['median_ms']:.2f} ms", 10, MUTED),
            ):
                ax.text(.5, y + offset, label, transform=ax.get_yaxis_transform(),
                        va='center', ha='center', fontsize=size, color=c,
                        fontweight='bold' if offset > 0 else 'normal',
                        bbox=dict(fc='white', ec='none', pad=.2))
    q = results['quality']
    fig.text(.025, .088, 'Dashed line = 1× (unchanged). Whiskers show paired 95% bootstrap intervals. Per scene, 50 encoder pairs, 25 full-request triples and 25 search-control pairs.',
             size=10.2, color=MUTED)
    fig.text(.025, .033, f"Encoder + search matched all {results['exact_replans']} plans. Both planners solved {q['reference_successes']} of {q['paired_cases']} episodes. These measurements use Intel XPU.",
             size=10.6, weight='bold', color=INK)
    fig.savefig(output, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=FOLDER)
    args = parser.parse_args()
    render(audit(args.folder), args.folder / 'arc_speedups.png')
