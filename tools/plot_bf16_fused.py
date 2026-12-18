"""Plot verified warm-request timings for the Intel BF16 graph."""
import argparse
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle

from audit_bf16_fused import audit, DEFAULT


def plot(report, folder):
    family = 'Segoe UI' if 'Segoe UI' in {f.name for f in font_manager.fontManager.ttflist} else 'DejaVu Sans'
    plt.rcParams.update({'font.family': family})
    w, h = 1240, 766
    fig = plt.figure(figsize=(w/100, h/100), dpi=100, facecolor='white')
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.axis('off')
    dark = '#142639'
    mute = '#495F74'
    blue = '#2356BD'
    green = '#00796E'
    gray = '#61768D'
    rule = '#DCE5EC'

    def text(x, y, s, size=16, color=dark, bold=False, align='left'):
        ax.text(x, y, s, fontsize=size*.72, color=color, va='center', ha=align,
                fontweight='bold' if bold else 'normal', zorder=5)

    def line(x, y, u, v, color=rule, thick=1):
        ax.plot([x, u], [y, v], color=color, lw=thick*.72, solid_capstyle='butt', zorder=1)

    def dot(x, y, c):
        ax.plot([x], [y], 'o', ms=9, mec='white', mew=1.25, color=c, zorder=4)

    rows = [(trial, scene, report[key][scene]) for trial, key in [('A', 'timing_a'), ('B', 'timing_b')]
            for scene in ('6', '12', '20')]
    reduction = [r['reduction_pct'] for _, _, r in rows]
    text(34, 32, 'INTEL ARC 140V    /    PUSHT    /    30 SEARCH ROUNDS', 15, blue, True)
    text(34, 73, f'Fused BF16 kernels cut warm latency by {min(reduction):.1f}–{max(reduction):.1f}%', 30, dark, True)
    text(34, 113, 'Two fresh processes compared the same three scenes. Each row shows the median of 25 paired requests in randomized order.', 17, mute)
    dot(42, 155, green)
    text(60, 155, 'New fused graph', 17, green, True)
    dot(261, 155, blue)
    text(279, 155, 'Current GitHub graph  ·  fa0f780', 17, blue, True)
    text(1203, 155, 'Lower latency is better', 16, mute, False, 'right')
    for x, s, align in [(33, 'RUN', 'left'), (100, 'SCENE', 'left'), (227, 'MEDIAN TIME  (ms)', 'left'),
                        (972, 'SPEEDUP', 'right'), (1202, '95% PAIRED INTERVAL', 'right')]:
        text(x, 201, s, 14, mute, True, align)
    line(34, 222, 1205, 222)
    ax.add_patch(Rectangle((30, 348), 1180, 126, facecolor='#F5F8FB', ec='none', zorder=0))
    top = max(550, int(max(r['before_ms'] for _, _, r in rows)/50+2)*50)
    lo = int(min(r['after_ms'] for _, _, r in rows)/50-1)*50

    def px(ms):
        return 226+598*(ms-lo)/(top-lo)

    for t in range(lo, top+1, 50):
        line(px(t), 222, px(t), 474)
        text(px(t), 491, str(t), 14, mute, False, 'center')
    for j, (trial, scene, r) in enumerate(rows):
        y = 243+j*42
        text(44, y, trial, 17, dark, True)
        text(122, y, scene, 17, dark, False, 'center')
        x1, x2 = px(r['after_ms']), px(r['before_ms'])
        line(x1, y, x2, y, '#ABC4D6', 3)
        dot(x1, y, green)
        dot(x2, y, blue)
        text(x1-12, y, f"{r['after_ms']:.2f}", 16, green, True, 'right')
        text(x2+12, y, f"{r['before_ms']:.2f}", 16, blue, True)
        text(972, y, f"{r['ratio']:.3f}×", 18, dark, True, 'right')
        text(1202, y, f"{r['ci95'][0]:.3f}–{r['ci95'][1]:.3f}×", 17, mute, False, 'right')
    line(34, 474, 1205, 474)
    q = report['quality']
    text(34, 533, f"All {q['exact_plans']} plans matched exactly.", 19, green, True)
    text(360, 533, f"Both versions solved {q['graph_successes']} of 288 cases. Actions, uncertainty estimates and costs matched on both plans per case.", 16, mute)
    line(34, 565, 1205, 565, '#C0CFDB', 1.3)
    text(34, 600, 'Speedup depends on the starting version', 22, dark, True)
    text(34, 632, 'Scene 12, seed 47. Each row uses a matched run. FP32 uses a different search and showed slight variations in its reported cost.', 16, mute)
    for i, (label, r) in enumerate([('Original FP32 flat search', report['eager_scene12']),
                                    ('Earlier BF16 without graph replay', report['portable']['12']),
                                    ('GitHub BF16 graph in run A', report['timing_a']['12'])]):
        y = 667+i*34
        text(34, y, label, 17)
        text(411, y, f"{r['pairs']} pairs", 15, mute)
        text(586, y, f"{r['before_ms']:,.2f} ms   →   {r['after_ms']:.2f} ms", 16, dark)
        line(865, y, 865+220*r['ratio']/max(report['eager_scene12']['ratio'], report['portable']['12']['ratio']), y,
             green if i == 2 else gray, 9)
        text(1200, y, f"{r['ratio']:.2f}×", 18, green if i == 2 else dark, True, 'right')
    fig.savefig(folder / 'speedup.png', dpi=200, metadata={'Software': None})
    plt.close(fig)
    with (folder / 'timings.csv').open('w', encoding='utf8', newline='') as output:
        csvout = csv.writer(output)
        csvout.writerow(['reference', 'run', 'scene', 'pairs', 'before_ms', 'after_ms', 'ratio', 'ci_low',
                         'ci_high', 'reduction_pct', 'before_p95_ms', 'after_p95_ms', 'wins'])
        for baseline, trial, scene, r in ([('github_graph', *row) for row in rows] +
                                           [('portable_bf16', 'C', s, v) for s, v in report['portable'].items()] +
                                           [('eager_fp32', 'D', '12', report['eager_scene12'])]):
            csvout.writerow([baseline, trial, scene, r['pairs'], r['before_ms'], r['after_ms'], r['ratio'],
                             *r['ci95'], r['reduction_pct'], r['before_p95'], r['after_p95'], r['wins']])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=DEFAULT)
    args = parser.parse_args()
    plot(audit(args.folder), args.folder)
