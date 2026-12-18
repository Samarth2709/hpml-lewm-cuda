"""Build the static experiment dashboard in results/dashboard/.

Run from the repository root:  python src/build_dashboard.py
It reads only recorded results, so it needs no GPU. It writes index.html (open it in a
browser), README.md (GitHub shows it in the folder view) and one SVG file per chart.
"""
import csv
import html
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.l4_evidence import FOLDER, read_l4  # noqa: E402

OUT = REPO / 'results' / 'dashboard'
MODAL = FOLDER / 'modal'
ROOT_LINK = '../../'  # from results/dashboard/ to the repository root

I45 = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_x_all3_skl_sn_fp_ln2_d2a_nr_ef_ms_as_rt1_p27'
T29 = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1_cd4g2'
BF16 = 'optimized_tree_bf16_safe'
# Raw nvidia-smi samples of the batch-of-8 runs, and the legend names for the two series.
SMI_RUN = 'results/aws_tuning/2026-12-02_step_T29_final_throughput'
# Runs that try the same plans as the original planner. The search tree runs do not.
SAME_PLANS = {'Compiled baseline', 'Cached + CUDA Graph', 'Compiled baseline, batch'}
SERIES_LABEL = {'baseline': 'Compiled baseline, batch', 'optimized': 'Final, batch'}
BF16_OPT = BF16 + '_hoist_merge'

# Plain names for the configurations, and the short name to use on the command line.
NAMES = {
    'baseline': ('Eager baseline', 'baseline'),
    'baseline_compiled': ('Compiled baseline', 'baseline_compiled'),
    'optimized_cuda': ('Cached + CUDA Graph', 'optimized_cuda'),
    'optimized_tree_cuda': ('Search tree', 'optimized_tree_cuda'),
    I45: ('Final, one call', 'fp32_best_latency'),
    'baseline_compiled_batched': ('Compiled baseline, batch', 'baseline_compiled_batched'),
    'optimized_tree_cuda_cond_merge_lt': ('Search tree, batch', 'optimized_tree_cuda_cond_merge_lt'),
    T29: ('Final, batch', 'fp32_best_throughput'),
    'optimized_tree_fp32_graph': ('Search tree, FP32', 'optimized_tree_fp32_graph'),
    'optimized_tree_tf32': ('Search tree, TF32', 'optimized_tree_tf32'),
    'optimized_tree_fp16_safe': ('Search tree, FP16', 'optimized_tree_fp16_safe'),
    BF16: ('BF16 search tree', BF16),
    'fast_search_bf16_safe': ('BF16 search tree, 20 rounds', 'fast_search_bf16_safe'),
    BF16_OPT: ('BF16 search tree, optimized', BF16_OPT),
    'optimized_tree_fp32_replay': ('Search tree with shared work, FP32', 'optimized_tree_fp32_replay'),
}
ABLATION_STEPS = ['Search tree', '+ shared conditioning', '+ graphed image encoder',
                  '+ merged window products', '+ tuned matrix kernels', '+ 27 MB of weights pinned in L2']

# Chart colors: default categorical slots 1 to 4, in order, with dark-mode steps.
COLORS = {'optimized': ('#257de0', '#338ced'), 'baseline': ('#f47230', '#e76624'),
          'Matrix multiply': ('#257de0', '#338ced'), 'Attention': ('#f47230', '#e76624'),
          'Norm and elementwise': ('#00b894', '#00a888'), 'Other': ('#f2a600', '#d28e05')}


def name(config):
    return NAMES[config.split('@')[0]][0]


def read_csv(filename):
    with (OUT / filename).open(encoding='utf-8', newline='') as source:
        return list(csv.DictReader(source))


def read_json(path):
    path = Path(path)
    if path.is_relative_to(FOLDER):
        return read_l4(REPO, path)
    return json.loads((REPO / path).read_text(encoding='utf-8'))


def target(path):
    # Files that are not on disk are inside measurements.zip.
    path = Path(path) if (REPO / path).exists() else FOLDER / 'measurements.zip'
    return ROOT_LINK + path.as_posix()


def link(path, text='raw data'):
    return f'<a href="{html.escape(target(path))}">{text}</a>'


def md_link(path, text='raw data'):
    return f'[{text}]({target(path)})'


# ---------------------------------------------------------------- data

def collect():
    timing = read_csv('speedups.csv')
    quality = read_csv('quality.csv')
    single = [r for r in timing if r['panel'] == 'single request']
    batch = next(r for r in timing if r['panel'] == 'eight requests' and r['launch'] == 'B')
    bf16 = [r for r in timing if r['panel'] == 'BF16 hoist and merge']

    throughput = read_json(MODAL / 'b/throughput.json')
    sustained = throughput['points']['8']['sustained']
    comparisons = read_json(MODAL / 'strict_service_comparisons.json')
    precision = read_json(MODAL / 'a/precision.json')
    precision_quality = [read_json(MODAL / f'{w}/precision_quality.json')['summary'] for w in 'ae']

    data = dict(single=single, batch=batch, bf16=bf16, quality=quality, sustained=sustained)
    data['ablation'] = [dict(step=step, median=r['median_ms'], p95=r['p95_ms'])
                        for step, r in zip(ABLATION_STEPS, comparisons['incremental_strict_latency']['rows'])]
    data['sweep'] = [dict(batch=int(size), config=config, rate=row['throughput_req_s'])
                     for size, point in throughput['points'].items()
                     for config, row in point['pooled'].items()]
    data['precision'] = [dict(config=config, rounds=round(r['rounds_mean']), median=r['median_ms'],
                              quality=[(q[config]['successes'], q[config]['gate_passed']) if config in q else None
                                       for q in precision_quality])
                         for config, r in precision['results'].items()]
    data['profile'] = profile()
    data['roofline'] = roofline()
    data['other'] = other_hardware()
    return data


def profile():
    rows = []
    for label, folder, config in [('Compiled baseline', 'before_baseline_and_tree', 'baseline_compiled'),
                                  ('Search tree', 'before_baseline_and_tree', 'optimized_tree_cuda'),
                                  ('Final, one call', 'after_final_latency', I45)]:
        path = f'results/profiles/{folder}/bottleneck_table.json'
        table = read_json(path)
        trace = table['nsys'][config]
        ms = {k: v['ms_per_request'] for k, v in trace['categories'].items()}
        # Attention kernels are filed under other categories by name, so split them out.
        attention = 0.0
        for kernel in table['top_kernels'][config]:
            if 'ttention' in kernel['name'] or 'fmha' in kernel['name']:
                attention += kernel['ms_per_request']
                ms[kernel['category']] -= kernel['ms_per_request']
        parts = {'Matrix multiply': ms['gemm'], 'Attention': attention,
                 'Norm and elementwise': ms['reduction_norm'] + ms['pointwise'],
                 'Other': ms['other'] + ms['topk_sort'] + ms['copy_memset'] + ms['short_attention']}
        gaps = trace['gaps']
        top = [dict(name=short_kernel(k['name']), calls=k['calls_per_request'], ms=k['ms_per_request'],
                    share=k['pct_of_kernel_time'], mean_us=k['mean_us']) for k in table['top_kernels'][config][:5]]
        rows.append(dict(label=label, parts=parts, top=top, total=sum(parts.values()), source=path,
                         kernels=gaps['kernels'] / gaps['ranges'], mean_us=gaps['mean_kernel_us'],
                         idle=100 * gaps['idle_share']))
    return rows


def short_kernel(name):
    """Kernel name as Nsight shows it, without template arguments."""
    name = name.replace('void ', '').replace('<unnamed>::', '').split('<')[0].split('(')[0]
    return name + (' (our kernel)' if name.startswith('narrow_linear') else '')


def roofline():
    """Achieved FP32 rate and DRAM traffic per kernel type, from Nsight Compute on one search-tree round."""
    path = 'results/profiles/before_baseline_and_tree/bottleneck_table.json'
    table = read_json(path)
    groups = dict(table['ncu_by_category']['optimized_tree_cuda'], round=table['ncu_round']['optimized_tree_cuda'])
    labels = {'gemm': 'Matrix multiply', 'pointwise': 'Elementwise', 'reduction_norm': 'Norm', 'round': 'Whole round'}
    rows = [dict(label=labels[k], kernels=g['kernels'], tflops=g['fp32_tflops'], gbps=g['dram_gb_per_s'],
                 intensity=g['fp32_tflops'] * 1000 / g['dram_gb_per_s'], sm=g['sm_pct'], dram=g['dram_pct'],
                 occupancy=g['occupancy_pct']) for k, g in groups.items() if k in labels]
    return dict(rows=rows, peak_tflops=table['fp32_peak_tflops'], peak_gbps=300.0, source=path)


def other_hardware():
    rtx = 'results/other_gpus/rtx3060/bench_rtx3060_cuda.json'
    m3 = 'results/other_gpus/m3_pro/bench_m3pro_mps.json'
    arc = 'results/bf16_graph_2026_12_13/arc_summary.json'
    r, m = read_json(rtx)['results'], read_json(m3)['results']
    a = read_json(arc)['scenes']['12']['request']
    return [
        dict(gpu='NVIDIA RTX 3060', precision='FP32', before='Eager baseline', after='Search tree with CUDA Graph',
             before_ms=r['baseline']['median_ms'], after_ms=r['optimized_tree_fp32_graph']['median_ms'], source=rtx),
        dict(gpu='Apple M3 Pro', precision='FP32', before='Eager baseline', after='Search tree',
             before_ms=m['baseline']['median_ms'], after_ms=m['optimized_tree']['median_ms'], source=m3),
        dict(gpu='Intel Arc 140V', precision='BF16', before='BF16 search tree, optimized',
             after='Same, whole call replayed as one graph',
             before_ms=a[BF16_OPT]['median_ms'], after_ms=a[BF16_OPT + '_xpu_graph']['median_ms'], source=arc),
    ]


# ---------------------------------------------------------------- charts

def bar_chart(rows, unit, title, legend=()):
    """Horizontal bars. Each row is (label, [(series, value), ...]); several pairs stack."""
    left, width, bar, gap, top = 230, 440, 22, 14, 8 if not legend else 34
    scale = width / max(sum(v for _, v in parts) for _, parts in rows)
    height = top + len(rows) * (bar + gap) + 6
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {height}" role="img" '
           f'aria-label="{html.escape(title)}" font-family="system-ui, sans-serif" font-size="13">',
           '<style>text{fill:#191919}.muted{fill:#666}'
           + ''.join(f'.s{i}{{fill:{c[0]}}}' for i, c in enumerate(COLORS.values()))
           + '@media (prefers-color-scheme: dark){text{fill:#efefef}.muted{fill:#9c9c9c}'
           + ''.join(f'.s{i}{{fill:{c[1]}}}' for i, c in enumerate(COLORS.values())) + '}</style>']
    keys = list(COLORS)
    x = left
    for series in legend:
        out.append(f'<rect x="{x}" y="6" width="12" height="12" rx="2" class="s{keys.index(series)}"/>'
                   f'<text x="{x + 17}" y="16">{html.escape(series)}</text>')
        x += 30 + 7.5 * len(series)
    for i, (label, parts) in enumerate(rows):
        y = top + i * (bar + gap)
        out.append(f'<text x="{left - 10}" y="{y + 16}" text-anchor="end">{html.escape(label)}</text>')
        x = left
        for series, value in parts:
            w = max(value * scale - 2, 1)
            out.append(f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{bar}" rx="3" class="s{keys.index(series)}">'
                       f'<title>{html.escape(label)}, {html.escape(series)}: {value:,.1f} {unit}</title></rect>')
            x += value * scale
        total = sum(v for _, v in parts)
        out.append(f'<text x="{x + 6:.1f}" y="{y + 16}" class="muted">{total:,.1f} {unit}</text>')
    out.append('</svg>')
    return '\n'.join(out)


def scatter_chart(points, title, x_label, y_label, x_range, y_range, log_y=False, roof=None):
    """Points on a log x axis. Each point is (label, x, y, filled). roof=(peak_y, slope) draws a roofline."""
    import math
    left, top, width, height = 70, 16, 620, 300
    def sx(x):
        return left + width * math.log10(x / x_range[0]) / math.log10(x_range[1] / x_range[0])
    def sy(y):
        if log_y:
            return top + height * (1 - math.log10(y / y_range[0]) / math.log10(y_range[1] / y_range[0]))
        return top + height * (1 - (y - y_range[0]) / (y_range[1] - y_range[0]))
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {top + height + 52}" role="img" '
           f'aria-label="{html.escape(title)}" font-family="system-ui, sans-serif" font-size="13">',
           '<style>text{fill:#191919}.muted{fill:#666}.grid{stroke:#e3e3e3}.roof{stroke:#666}'
           '.dot{fill:#257de0}.ring{fill:none;stroke:#f47230;stroke-width:2.5}'
           '@media (prefers-color-scheme: dark){text{fill:#efefef}.muted{fill:#9c9c9c}.grid{stroke:#333}'
           '.roof{stroke:#9c9c9c}.dot{fill:#338ced}.ring{stroke:#e76624}}</style>']
    x = x_range[0]
    while x <= x_range[1] * 1.001:
        out.append(f'<line class="grid" x1="{sx(x):.1f}" x2="{sx(x):.1f}" y1="{top}" y2="{top + height}"/>'
                   f'<text class="muted" x="{sx(x):.1f}" y="{top + height + 18}" text-anchor="middle">{x:g}</text>')
        x *= 10
    ticks = []
    y = y_range[0]
    while y <= y_range[1] * 1.001:
        ticks.append(y)
        y = y * 10 if log_y else y + (y_range[1] - y_range[0]) / 5
    for y in ticks:
        out.append(f'<line class="grid" x1="{left}" x2="{left + width}" y1="{sy(y):.1f}" y2="{sy(y):.1f}"/>'
                   f'<text class="muted" x="{left - 8}" y="{sy(y) + 4:.1f}" text-anchor="end">{y:g}</text>')
    out.append(f'<text x="{left + width / 2}" y="{top + height + 42}" text-anchor="middle">{html.escape(x_label)}</text>'
               f'<text transform="translate(16 {top + height / 2}) rotate(-90)" text-anchor="middle">'
               f'{html.escape(y_label)}</text>')
    if roof:
        peak, slope = roof
        knee = peak / slope
        out.append(f'<polyline class="roof" fill="none" stroke-width="2" points="{sx(x_range[0]):.1f},'
                   f'{sy(x_range[0] * slope):.1f} {sx(knee):.1f},{sy(peak):.1f} {sx(x_range[1]):.1f},{sy(peak):.1f}"/>'
                   f'<text class="muted" x="{sx(x_range[1]) - 4:.1f}" y="{sy(peak) - 6:.1f}" text-anchor="end">'
                   f'FP32 peak {peak:g} TFLOP/s</text>'
                   f'<text class="muted" x="{sx(0.12):.1f}" y="{sy(0.12 * slope) - 10:.1f}">'
                   f'DRAM {slope * 1000:.0f} GB/s</text>')
    for label, x, y, filled, *left_label in points:
        shape = 'dot' if filled else 'ring'
        tx, anchor = (sx(x) - 10, 'end') if left_label else (sx(x) + 10, 'start')
        out.append(f'<circle class="{shape}" cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="6">'
                   f'<title>{html.escape(label)}: {x:,.1f}, {y:,.2f}</title></circle>'
                   f'<text x="{tx:.1f}" y="{sy(y) + 4:.1f}" text-anchor="{anchor}">{html.escape(label)}</text>')
    out.append('</svg>')
    return '\n'.join(out)


def smi_samples(config):
    """nvidia-smi samples of one sustained batch-of-8 run: (seconds, GPU utilization in %, board power in W)."""
    from datetime import datetime
    rows = []
    with (REPO / SMI_RUN / f'throughput_final_smi_{config}_r8.csv').open(encoding='utf-8', newline='') as source:
        for row in csv.reader(source):
            rows.append((datetime.strptime(row[0], '%Y/%m/%d %H:%M:%S.%f'), float(row[1]), float(row[5])))
    start = rows[0][0]
    return [((when - start).total_seconds(), util, power) for when, util, power in rows]


def line_chart(panels, x_max, x_label, title):
    """Stacked panels that share the x axis. Each panel is (y label, y ticks, {series: [(x, y), ...]})."""
    left, width, height, gap, top = 70, 620, 130, 46, 56
    total = top + len(panels) * (height + gap) + 18
    keys = list(COLORS)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {total}" role="img" '
           f'aria-label="{html.escape(title)}" font-family="system-ui, sans-serif" font-size="13">',
           # Inline SVG styles apply to the whole page, so these class names differ from the bar chart's.
           '<style>text{fill:#191919}.muted{fill:#666}.grid{stroke:#e3e3e3}'
           + ''.join(f'.ln{i}{{fill:none;stroke-linejoin:round;stroke:{c[0]}}}.lg{i}{{fill:{c[0]}}}' for i, c in enumerate(COLORS.values()))
           + '@media (prefers-color-scheme: dark){text{fill:#efefef}.muted{fill:#9c9c9c}.grid{stroke:#333}'
           + ''.join(f'.ln{i}{{stroke:{c[1]}}}.lg{i}{{fill:{c[1]}}}' for i, c in enumerate(COLORS.values())) + '}</style>']
    x = left
    for series in panels[0][2]:
        out.append(f'<rect x="{x}" y="8" width="18" height="4" rx="2" class="lg{keys.index(series)}"/>'
                   f'<text x="{x + 24}" y="15">{html.escape(SERIES_LABEL[series])}</text>')
        x += 54 + 7.5 * len(SERIES_LABEL[series])
    for i, (y_label, ticks, lines) in enumerate(panels):
        y0 = top + i * (height + gap)
        def sy(v):
            return y0 + height * (1 - v / ticks[-1])
        for tick in ticks:
            out.append(f'<line class="grid" x1="{left}" x2="{left + width}" y1="{sy(tick):.1f}" y2="{sy(tick):.1f}"/>'
                       f'<text class="muted" x="{left - 8}" y="{sy(tick) + 4:.1f}" text-anchor="end">{tick:g}</text>')
        out.append(f'<text x="{left}" y="{y0 - 12}">{html.escape(y_label)}</text>')
        # The baseline line is wider, so it stays visible where the two lines overlap.
        for series, points in lines.items():
            path = ' '.join(f'{left + width * px / x_max:.1f},{sy(py):.1f}' for px, py in points)
            out.append(f'<polyline class="ln{keys.index(series)}" stroke-width="{5 if series == "baseline" else 2}" '
                       f'points="{path}"><title>{html.escape(SERIES_LABEL[series])}</title></polyline>')
    bottom = top + len(panels) * (height + gap) - gap
    for second in range(0, x_max + 1, 5):
        out.append(f'<text class="muted" x="{left + width * second / x_max:.1f}" y="{bottom + 18}" '
                   f'text-anchor="middle">{second}</text>')
    out.append(f'<text x="{left + width / 2}" y="{bottom + 40}" text-anchor="middle">{html.escape(x_label)}</text></svg>')
    return '\n'.join(out)


def charts(d):
    smi = {'baseline': smi_samples('baseline_compiled_batched'), 'optimized': smi_samples(T29)}
    tag = {'baseline_compiled': 'baseline'}
    latency = [('Compiled baseline', [('baseline', float(d['single'][0]['reference_median_ms']))])]
    latency += [(name(r['candidate_config']), [('optimized', float(r['candidate_median_ms']))]) for r in d['single']]
    steps = [(s['step'], [('optimized', s['median'])]) for s in d['ablation']]
    sweep = [(f"{name(s['config'])} ({s['batch']})", [(tag.get(s['config'].replace('_batched', ''), 'optimized')
                                                      if 'baseline' not in s['config'] else 'baseline', s['rate'])])
             for s in sorted(d['sweep'], key=lambda s: (s['batch'], s['rate']))]
    stacked = [(p['label'], list(p['parts'].items())) for p in d['profile']]
    return {
        'latency': bar_chart(latency, 'ms', 'Latency of one planning call'),
        'steps': bar_chart(steps, 'ms', 'Latency after each change'),
        'sweep': bar_chart(sweep, 'calls/s', 'Throughput by batch size'),
        'profile': bar_chart(stacked, 'ms', 'GPU time per call by kernel type', legend=list(COLORS)[2:]),
        'roofline': scatter_chart([(r['label'], r['intensity'], r['tflops'], True, *([1] if r['label'] == 'Whole round' else []))
                                   for r in d['roofline']['rows']],
                                  'Roofline of one search-tree round', 'FLOPs per byte read from DRAM (log scale)',
                                  'TFLOP/s (log scale)', (0.1, 1000), (0.01, 100), log_y=True,
                                  roof=(d['roofline']['peak_tflops'], d['roofline']['peak_gbps'] / 1000)),
        'system': line_chart([('GPU utilization (%)', [0, 25, 50, 75, 100], {k: [(s, u) for s, u, _ in v] for k, v in smi.items()}),
                              ('Board power (W)', [0, 20, 40, 60, 80], {k: [(s, w) for s, _, w in v] for k, v in smi.items()})],
                             15, 'Seconds since sampling started', 'GPU utilization and power over time'),
        'tradeoff': scatter_chart(tradeoff_points(d), 'Latency and task success', 'Median latency per call in ms (log scale)',
                                  'Task successes out of 288', (10, 1000), (180, 205)),
    }


def tradeoff_points(d):
    """Latency and successes on L4 E for the precision runs, plus the final FP32 version (L4 B)."""
    points = []
    for p in d['precision']:
        q = p['quality'][1]
        if q is not None:
            verdict = 'baseline' if p['config'] == 'baseline' else 'pass' if q[1] else 'fail'
            left = [1] if p['config'] in ('baseline', 'fast_search_bf16_safe') else []
            label = name(p['config']) + ('' if verdict == 'baseline' else f' ({verdict})')
            points.append((label, p['median'], int(q[0].split('/')[0]), verdict != 'fail',
                           *left))
    final = d['single'][-1]
    wins = next(r['candidate_successes'] for r in d['quality'] if r['launch'] == 'B' and r['candidate_config'] == I45)
    points.append(('Final, one call, FP32 (pass)', float(final['candidate_median_ms']), int(wins), True))
    return points


# ---------------------------------------------------------------- tables

def table(head, rows):
    cells = ''.join(f'<th>{h}</th>' for h in head)
    body = ''.join('<tr>' + ''.join(f'<td>{c}</td>' for c in row) + '</tr>' for row in rows)
    return f'<div class="scroll"><table><thead><tr>{cells}</tr></thead><tbody>{body}</tbody></table></div>'


def md_table(head, rows):
    lines = ['| ' + ' | '.join(head) + ' |', '|' + ' --- |' * len(head)]
    return '\n'.join(lines + ['| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows])


def sections(d):
    """Each section is (title, text, chart key or None, table head, html rows, markdown rows)."""
    s, b = d['single'], d['batch']
    eight = 8000 / float(b['reference_median_ms']), 8000 / float(b['candidate_median_ms'])
    sus = d['sustained']
    base_sus, opt_sus = sus['baseline_compiled_batched'], sus[T29]
    final = s[-1]
    q = {(r['launch'], r['candidate_config'], r['reference_config']): r for r in d['quality']}
    fp32 = q[('B', I45, 'baseline')]
    out = []

    def add(title, text, chart, head, rows, md_rows=None):
        out.append((title, text, chart, head, rows, md_rows if md_rows is not None else rows))

    config = [
        ('Model', 'Pretrained LeWorldModel for PushT (quentinll/lewm-pusht), weights unchanged'),
        ('Task', 'Plan robot pushing actions from two images (current view and goal)'),
        ('Search', 'Cross-entropy method, 300 plans per round, 30 rounds, 5 steps ahead, keep best 30'),
        ('Test set', '96 fixed start states, 3 seeds each, 288 episodes'),
        ('GPU', 'NVIDIA L4 24 GB, 72 W power limit'),
        ('Software', 'PyTorch 2.8.0, CUDA 12.8, Python 3.11'),
        ('Precision', 'FP32 with TF32 off, unless a row says BF16'),
        ('Baseline', 'Original planner compiled with torch.compile, FP32, 901 ms per call. All speedups use it. '
         'The eager (not compiled) planner, about 925 ms, is the reference only in the precision tests.'),
        ('Timing', 'Whole call: images to GPU, full search, plan back to CPU. Warm-up calls first, then the median.'),
    ]
    add('Run setup', 'Every run uses these settings.', None, ['Setting', 'Value'], config)

    runs = [('Compiled baseline', 'baseline', 'FP32', 'One call', f"{float(s[0]['reference_median_ms']):.1f} ms",
             '1.0×', s[0]['source'], s[0])]
    runs += [(name(r['candidate_config']), 'optimized', 'FP32', 'One call', f"{float(r['candidate_median_ms']):.1f} ms",
              f"{float(r['speedup']):.1f}×", r['source'], r) for r in s]
    runs += [('Compiled baseline, batch', 'baseline', 'FP32', 'Batch of 8', f'{eight[0]:.2f} calls/s', '1.0×', b['source'], b),
             ('Final, batch', 'optimized', 'FP32', 'Batch of 8', f'{eight[1]:.2f} calls/s', f"{float(b['speedup']):.1f}×", b['source'], b)]
    n12 = next(r for r in d['bf16'] if r['launch'] == 'N' and r['scenes'] == '12')
    runs += [('BF16 search tree', 'baseline', 'BF16', 'One call', f"{float(n12['reference_median_ms']):.1f} ms", '1.0×', n12['source'], n12),
             ('BF16 search tree, optimized', 'optimized', 'BF16', 'One call', f"{float(n12['candidate_median_ms']):.1f} ms",
              f"{float(n12['speedup']):.2f}×", n12['source'], n12)]
    cli = {v[0]: v[1] for v in NAMES.values()}

    def protocol(row):
        # Scenes, warm-up calls (as recorded in the raw run files) and timed calls of one run.
        warmups = 3 if row['precision'] == 'safe BF16' else 2
        return row['scenes'].replace(',', ', '), warmups, row['n_pairs']

    def checks(run):
        # 95% interval of the speedup, and whether the run tries the same plans as the original planner.
        interval = '' if run[1] == 'baseline' else f"{float(run[7]['ci95_low']):.2f}× to {float(run[7]['ci95_high']):.2f}×"
        return interval, 'yes' if run[0] in SAME_PLANS else 'no'

    add('Runs', 'Each row is one configuration measured on the same L4. The tag column marks baseline and '
        'optimized runs. Speedup compares each row with the baseline of the same kind. Timed calls are in '
        'shuffled order after the warm-up calls. The search tree changes which plans the planner tries, '
        'so the task success section checks those versions.', None,
        ['Run', 'Tag', 'Precision', 'Workload', 'Scenes', 'Warm-up calls', 'Timed calls', 'Result (median)', 'Speedup',
         '95% interval of speedup', 'Same plans as baseline', 'Name in code', 'Data'],
        [(r[0], f'<span class="tag {r[1]}">{r[1]}</span>', *r[2:4], *protocol(r[7]), *r[4:6], *checks(r),
          f'<code>{cli[r[0]]}</code>', link(r[6])) for r in runs],
        [(*r[:4], *protocol(r[7]), *r[4:6], *checks(r), f'`{cli[r[0]]}`', md_link(r[6])) for r in runs])

    add('Latency of one planning call', 'Lower is better. The final version is '
        f"{float(final['speedup']):.1f}× faster than the compiled baseline.", 'latency', [], [])

    add('Latency after each change', 'This project only speeds up inference, so there are no training or '
        'validation curves. This chart shows the same idea for our work: latency after each change we kept, '
        'measured again on one L4. Each row includes the changes above it.', 'steps',
        ['Step', 'Median', '95th percentile'],
        [(a['step'], f"{a['median']:.1f} ms", f"{a['p95']:.1f} ms") for a in d['ablation']])

    add('Throughput by batch size', 'Higher is better. We ran batches of 8 and 16 planning calls at once. '
        'Batch size is in brackets.', 'sweep', [], [])

    sweep_rows = []
    for p in d['precision']:
        quality = ['not tested' if qq is None else f"{qq[0]} reference" if p['config'] == 'baseline'
                   else f"{qq[0]} {'pass' if qq[1] else 'fail'}" for qq in p['quality']]
        sweep_rows.append((name(p['config']), p['rounds'], f"{p['median']:.1f} ms", *quality))
    add('Speed and task success together', 'Lower precision and fewer search rounds make a call faster, but the '
        'robot may solve fewer episodes. Each point is one version. Further left is faster. Higher is better. '
        'Filled points kept task success within the margin (the 95% interval of the change stays above -7.5 points). '
        'Hollow points failed it. Points are from L4 E, except the final FP32 version, which is from L4 B. '
        'TF32, FP16 and 20 rounds lost too many episodes. BF16 with 30 rounds kept task success. '
        'The table timings come from a separate one-scene run, so they differ a little from the runs table.',
        'tradeoff', ['Version', 'Rounds', 'Median latency', 'Successes on L4 A', 'Successes on L4 E'], sweep_rows)

    system = [
        ('Calls per second', f"{base_sus['sustained_req_s']:.2f}", f"{opt_sus['sustained_req_s']:.2f}"),
        ('GPU utilization (mean)', f"{base_sus['mean_gpu_util_pct']:.0f}%", f"{opt_sus['mean_gpu_util_pct']:.0f}%"),
        ('GPU memory, peak allocated', f"{base_sus['memory']['peak_allocated_mib']:.0f} MiB",
         f"{opt_sus['memory']['peak_allocated_mib']:.0f} MiB"),
        ('Board power (mean)', f"{base_sus['mean_power_w']:.0f} W", f"{opt_sus['mean_power_w']:.0f} W"),
        ('Energy per call', f"{base_sus['energy_j_per_request']:.1f} J", f"{opt_sus['energy_j_per_request']:.1f} J"),
    ]
    add('GPU system metrics', 'Measured with nvidia-smi about ten times a second while each version ran '
        'nonstop with batches of 8. The chart shows GPU utilization and board power over time in the '
        f"December 2 run ({link(SMI_RUN, 'raw samples')}). The GPU is fully busy at about the same power in "
        'both cases. The optimized version does about 12 times more work in that time, so energy per call '
        'drops. The table has the averages from the December 11 run.', 'system',
        ['Metric', 'Compiled baseline, batch', 'Final, batch'], system)

    prof_rows = [(p['label'], f"{p['total']:.1f} ms", f"{p['kernels']:,.0f}", f"{p['mean_us']:.1f} µs",
                  f"{p['idle']:.1f}%", link(p['source'])) for p in d['profile']]
    add('Where the GPU time goes', 'From Nsight Systems traces of one planning call. In the baseline, one '
        'attention kernel took 60% of the time because every round recomputed the same early steps for all '
        '300 plans. The search tree removed that repeated work. The rest is thousands of small matrix '
        'multiplies, which became the target of the later changes.', 'profile',
        ['Version', 'GPU time per call', 'Kernels per call', 'Average kernel', 'GPU idle', 'Data'], prof_rows,
        [(*r[:5], md_link(p['source'])) for r, p in zip(prof_rows, d['profile'])])

    top_rows, top_md = [], []
    for p in (d['profile'][0], d['profile'][-1]):
        for k in p['top']:
            row = (p['label'], f"<code>{html.escape(k['name'])}</code>", f"{k['calls']:,.0f}", f"{k['mean_us']:.1f} µs",
                   f"{k['ms']:.1f} ms", f"{k['share']:.0f}%")
            top_rows.append(row)
            top_md.append((p['label'], f"`{k['name']}`", *row[2:]))
    add('Top five kernels', 'The five kernels with the most GPU time in one planning call, before and after, '
        'from the Nsight Systems kernel summary. Before, one attention kernel (fmha) took 60% of the time. After, '
        'the time is spread over many small matrix multiplies, including our own narrow kernels.', None,
        ['Version', 'Kernel', 'Runs per planning call', 'Average time', 'Total per call', 'Share of GPU time'],
        top_rows, top_md)

    rf = d['roofline']
    add('Roofline', 'From Nsight Compute on one round of the search tree (548 kernels). The line shows the most '
        f"the L4 can do: {rf['peak_gbps']:.0f} GB/s from memory and {rf['peak_tflops']:g} TFLOP/s in FP32. "
        'Every kernel type reaches only about half of the memory limit and a small part of the compute limit. '
        'The kernels are short (about 9 µs) and fill only about a quarter of the GPU, so fixed costs per kernel '
        'hold them back. This is why the later changes tuned each small matrix multiply and kept weights in L2. '
        'Nsight Compute times each kernel alone, so treat the rates as approximate. We have no such counters '
        'for the final version.', 'roofline',
        ['Kernel type', 'Kernels', 'TFLOP/s', 'DRAM GB/s', 'FLOPs per byte', 'SM busy', 'Occupancy'],
        [(r['label'], r['kernels'], f"{r['tflops']:.2f}", f"{r['gbps']:.0f}", f"{r['intensity']:.1f}",
          f"{r['sm']:.0f}%", f"{r['occupancy']:.0f}%") for r in rf['rows']])

    def quality_row(label, launch, r):
        diff = float(r['difference_pp'])
        return (label, launch, f"{r['reference_successes']} ({name(r['reference_config'])})", r['candidate_successes'],
                f'{diff:+.1f}', f"{float(r['ci95_low_pp']):+.1f} to {float(r['ci95_high_pp']):+.1f}",
                'yes' if r['passed'] == 'True' else 'no')
    quality_rows = [quality_row('Cached + CUDA Graph', 'B', q[('B', 'optimized_cuda', 'baseline')]),
                    quality_row('Final, one call', 'B', fp32),
                    quality_row('Final, one call', 'D', q[('D', I45, 'baseline')]),
                    quality_row('Final, batch of 16', 'D', q[('D', T29 + '@R16', 'baseline')]),
                    quality_row('BF16 search tree, optimized', 'N', q[('N', BF16_OPT, BF16)]),
                    quality_row('BF16 search tree, optimized', 'I', q[('I', BF16_OPT, BF16)])]
    add('Task success', 'Speed only counts if the robot still solves the task. Each version ran the same '
        '288 PushT episodes. We set the rule before testing: the 95% interval of the difference must stay '
        'above -7.5 points. Letters name separate L4 machines, as in the report.', None,
        ['Version', 'L4', 'Baseline successes', 'Optimized successes', 'Difference (points)', '95% interval',
         'Within margin'], quality_rows)

    matched = [r for r in read_csv('matched_l4.csv') if r['scene'] == '12']
    add('All planners in one run', 'One process timed these planners together '
        'on one L4 on December 16 (scene 12, 30 shuffled sets). It uses the short planner in the repository root. '
        'The <a href="matched_l4.md">notes</a> have the commands, the other two scenes and the task results.',
        None, ['Planner', 'Median', '95th percentile', 'Against compiled baseline', 'Against search tree', 'First call',
               'Name in code'],
        [(name(r['planner']), f"{float(r['median_ms']):.1f} ms", f"{float(r['p95_ms']):.1f} ms",
          f"{float(r['vs_compiled']):.2f}×", f"{float(r['vs_public_tree']):.2f}×",
          f"{float(r['first_call_s']):.0f} s", f"<code>{r['planner']}</code>") for r in matched])
    out[-1] = (*out[-1][:5], [(*row[:6], f"`{m['planner']}`") for row, m in zip(out[-1][4], matched)])

    order = ['Run setup', 'Runs', 'All planners in one run', 'Latency of one planning call', 'Latency after each change',
             'Where the GPU time goes', 'Top five kernels', 'Roofline', 'Throughput by batch size',
             'GPU system metrics', 'Task success', 'Speed and task success together']
    out.sort(key=lambda sec: order.index(sec[0]))

    other = [(o['gpu'], o['precision'], o['before'], f"{o['before_ms']:,.0f} ms", o['after'], f"{o['after_ms']:,.0f} ms",
              f"{o['before_ms'] / o['after_ms']:.1f}×", link(o['source'])) for o in d['other']]
    add('Other hardware', 'Smaller checks that the main ideas carry over to other GPUs. These use one scene '
        'and are not part of the headline results.', None,
        ['GPU', 'Precision', 'Before', 'Time', 'After', 'Time', 'Speedup', 'Data'], other,
        [(*r[:7], md_link(o['source'])) for r, o in zip(other, d['other'])])
    return out


# ---------------------------------------------------------------- page

CSS = """
:root{color-scheme:light;--bg:#fff;--text:#191919;--muted:#666;--line:#e3e3e3;--card:#f6f6f6;
--base:#f47230;--opt:#257de0}
@media (prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#191919;--text:#efefef;--muted:#9c9c9c;
--line:#333;--card:#222;--base:#e76624;--opt:#338ced}}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 system-ui,sans-serif}
main{max-width:980px;margin:0 auto;padding:32px 20px 64px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:40px 0 6px}
p{margin:4px 0 12px;max-width:760px}.muted{color:var(--muted)}a{color:var(--opt)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:24px 0}
.tile{background:var(--card);border-radius:10px;padding:14px 16px}
.tile b{display:block;font-size:28px;line-height:1.2}.tile span{color:var(--muted);font-size:13px}
table{border-collapse:collapse;width:100%;margin:8px 0;font-size:14px}.scroll{overflow-x:auto}
th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:600}
.tag{border-radius:10px;padding:1px 8px;font-size:12px;color:#fff}.baseline{background:var(--base)}
.optimized{background:var(--opt)}svg{width:100%;height:auto;max-width:760px}code{font-size:13px}
"""


def build():
    d = collect()
    svg = charts(d)
    s, b = d['single'][-1], d['batch']
    tiles = [(f"{float(s['speedup']):.1f}× faster", f"One call: {float(s['reference_median_ms']):.0f} ms to "
              f"{float(s['candidate_median_ms']):.0f} ms"),
             (f"{float(b['speedup']):.1f}× more calls/s", f"Batch of 8: {8000 / float(b['reference_median_ms']):.2f} to "
              f"{8000 / float(b['candidate_median_ms']):.2f} calls per second"),
             (f"{d['sustained']['baseline_compiled_batched']['energy_j_per_request'] / d['sustained'][T29]['energy_j_per_request']:.0f}× less energy",
              f"{d['sustained']['baseline_compiled_batched']['energy_j_per_request']:.1f} J to "
              f"{d['sustained'][T29]['energy_j_per_request']:.1f} J per call"),
             (next(f"{r['candidate_successes']} vs {r['reference_successes']}" for r in d['quality']
                   if r['launch'] == 'B' and r['candidate_config'] == I45),
              'Task successes out of 288, final vs baseline')]

    page = ['<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            '<title>TreeCEM results dashboard</title>', f'<style>{CSS}</style></head><body><main>',
            '<h1>TreeCEM results</h1>',
            '<p class="muted">Tree-structured search for fast latent world-model planning. HPML Fall 2026, Team 25. Inference speedups for the PushT planner on an NVIDIA L4. '
            '<a href="https://github.com/Samarth2709/treecem">Code on GitHub</a></p>',
            '<div class="tiles">' + ''.join(f'<div class="tile"><b>{t}</b><span>{c}</span></div>' for t, c in tiles)
            + '</div>']
    readme = ['# TreeCEM results dashboard', '',
              'Open [`index.html`](index.html) in a browser for the full page. The same numbers are below.',
              'Rebuild it with `python src/build_dashboard.py` from the repository root.', '',
              '| Result | Detail |', '| --- | --- |'] + [f'| {t} | {c} |' for t, c in tiles]
    for number, (title, text, chart, head, rows, md_rows) in enumerate(sections(d), start=1):
        page.append(f'<h2>{number}. {title}</h2><p>{text}</p>')
        readme += ['', f'## {number}. {title}', '', text]
        if chart:
            (OUT / f'{chart}.svg').write_text(svg[chart] + '\n', encoding='utf-8')
            page.append(svg[chart])
            readme += ['', f'![{title}]({chart}.svg)']
        if head:
            page.append(table(head, rows))
            readme += ['', md_table(head, md_rows)]
    page.append('<h2>Raw data</h2><p>All numbers come from files in '
                '<a href="../">results/</a>. '
                '<code>python scripts/verify_report.py</code> and <code>python scripts/verify_tuning_results.py</code> '
                'recompute the tables from them.</p>')
    page.append('</main></body></html>')
    (OUT / 'index.html').write_text('\n'.join(page) + '\n', encoding='utf-8')
    (OUT / 'README.md').write_text('\n'.join(readme) + '\n', encoding='utf-8')
    print(f'Wrote {OUT.relative_to(REPO)}/index.html, README.md and {len(svg)} charts')


if __name__ == '__main__':
    build()
