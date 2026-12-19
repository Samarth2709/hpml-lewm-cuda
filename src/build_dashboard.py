"""Build the static experiment dashboard in results/dashboard/.

Run from the repository root:  python src/build_dashboard.py
It reads only recorded results, so it needs matplotlib but no GPU. It writes index.html (open it in a
browser), README.md (GitHub shows it in the folder view) and one SVG file per chart.
"""
import csv
import html
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.l4_evidence import FOLDER, read_l4  # noqa: E402

OUT = REPO / 'results' / 'dashboard'
MODAL = FOLDER / 'modal'
ROOT_LINK = '../../'  # from results/dashboard/ to the repository root

I45 = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_x_all3_skl_sn_fp_ln2_d2a_nr_ef_ms_as_rt1_p27'
T29 = 'optimized_tree_cuda_cond_enc_merge_lt_tattn2_nocopy_all3_wc4_cut_slot_skl_sn_t17_as_wa_p27r1_cd4g2'
BF16 = 'optimized_tree_bf16_safe'
BF16_OPT = BF16 + '_hoist_merge'
SMI_RUN = 'results/aws_tuning/2026-12-02_step_T29_final_throughput'  # raw nvidia-smi samples
LIVE_SITE = 'https://samarth2709.github.io/treecem/'
BLOG_URL = 'https://samarthkumbla.com/worldmodel'
HISTORY = 'docs/optimization-history.md'
# Examples of changes that did not help. The history file has all of them.
NOT_KEPT = {'I03', 'I07', 'I11', 'I12', 'I13', 'I15', 'I23', 'I29', 'I31', 'I34', 'I50', 'T06', 'T07', 'T20', 'T26'}

# Plain names for the configurations, and the short name to use on the command line.
NAMES = {
    'baseline': ('Eager baseline', 'baseline'),
    'baseline_compiled': ('Compiled baseline', 'baseline_compiled'),
    'optimized_cuda': ('Attention fixes + CUDA Graph', 'optimized_cuda'),
    'optimized_tree_cuda': ('Search tree', 'optimized_tree_cuda'),
    I45: ('Final', 'fp32_best_latency'),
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
    data['precision'] = [dict(config=config, rounds=round(r['rounds_mean']), median=r['median_ms'],
                              quality=[(q[config]['successes'], q[config]['gate_passed']) if config in q else None
                                       for q in precision_quality])
                         for config, r in precision['results'].items()]
    data['profile'] = profile()
    data['roofline'] = roofline()
    return data


def profile():
    rows = []
    for label, folder, config in [('Baseline', 'before_baseline_and_tree', 'baseline_compiled'),
                                  ('Search tree', 'before_baseline_and_tree', 'optimized_tree_cuda'),
                                  ('Final', 'after_final_latency', I45)]:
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
                 'Other': ms['reduction_norm'] + ms['pointwise'] + ms['other'] + ms['topk_sort'] + ms['copy_memset'] + ms['short_attention']}
        gaps = trace['gaps']
        top = [(short_kernel(k['name']), f"{k['calls_per_request']:,.0f}", f"{k['mean_us']:.0f} µs",
                f"{k['ms_per_request']:.1f} ms", f"{k['pct_of_kernel_time']:.0f}%") for k in table['top_kernels'][config][:5]]
        rows.append(dict(label=label, parts=parts, top=top, total=sum(parts.values()), source=path,
                         kernels=gaps['kernels'],
                         idle=100 * gaps['idle_share']))
    return rows


def short_kernel(name):
    """Kernel name as Nsight shows it, without template arguments."""
    name = name.replace('void ', '').replace('<unnamed>::', '').split('<')[0].split('(')[0]
    return f'`{name}`' + (' (our kernel)' if name.startswith('narrow_linear') else '')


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


# ---------------------------------------------------------------- charts

GRAY, BLUE, ORANGE = '#9AA0A6', '#1A73E8', '#E8710A'
plt.rcParams.update({'font.family': ['Arial', 'DejaVu Sans'], 'font.size': 11, 'axes.titlesize': 12,
                     'svg.fonttype': 'none', 'svg.hashsalt': 'treecem', 'savefig.facecolor': '#f5f5f5'})


def save(fig, filename):
    fig.savefig(OUT / f'{filename}.svg', bbox_inches='tight', metadata={'Date': None})
    plt.close(fig)


def bars(ax, labels, values, ylabel, title, fmt, baselines=1):
    """Vertical bars. The first `baselines` bars are gray."""
    colors = [GRAY] * baselines + [BLUE] * (len(values) - baselines)
    ax.bar_label(ax.bar(labels, values, color=colors, width=0.55), labels=[fmt.format(v) for v in values], padding=2)
    ax.set(ylabel=ylabel, title=title, ylim=(0, max(values) * 1.12))


def latency_chart(d):
    s, steps = d['single'], d['ablation']
    values = [float(s[0]['reference_median_ms'])] + [float(r['candidate_median_ms']) for r in s[:2]]
    values += [steps[3]['median'], steps[4]['median'], float(s[-1]['candidate_median_ms'])]
    labels = ['Baseline', 'Attention fixes\n+ CUDA Graph', '+ search tree', '+ shared work', '+ custom kernels',
              '+ weights in\nL2 cache']
    fig, ax = plt.subplots(figsize=(9, 3.6))
    bars(ax, labels, values, 'Latency (ms)', 'Latency of one planning call', '{:.0f}')
    save(fig, 'latency')


def throughput_chart(d):
    b, sus = d['batch'], d['sustained']
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    bars(axes[0], ['Baseline', 'TreeCEM'], [8000 / float(b[k]) for k in ('reference_median_ms', 'candidate_median_ms')],
         'Planning calls per second', 'Throughput, batch of 8', '{:.2f}')
    bars(axes[1], ['Baseline', 'TreeCEM'], [sus[c]['energy_j_per_request'] for c in ('baseline_compiled_batched', T29)],
         'Joules per call', 'Energy, batch of 8', '{:.1f}')
    fig.subplots_adjust(wspace=0.3)
    save(fig, 'throughput')


def profile_chart(d):
    fig, ax = plt.subplots(figsize=(9, 2.4))
    labels = [p['label'] for p in d['profile']]
    left = [0.0] * len(labels)
    for part, color in (('Attention', ORANGE), ('Matrix multiply', BLUE), ('Other', GRAY)):
        values = [p['parts'][part] for p in d['profile']]
        ax.barh(labels, values, left=left, color=color, height=0.55, label=part)
        left = [a + v for a, v in zip(left, values)]
    for i, total in enumerate(left):
        ax.text(total + 8, i, f'{total:.0f} ms', va='center')
    ax.invert_yaxis()
    ax.set(xlabel='GPU time (ms)', title='GPU time of one planning call', xlim=(0, max(left) * 1.12))
    ax.legend(loc='lower right')
    save(fig, 'profile')


def roofline_chart(d):
    rf = d['roofline']
    peak, slope = rf['peak_tflops'], rf['peak_gbps'] / 1000
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.loglog([0.1, peak / slope, 1000], [0.1 * slope, peak, peak], color='black', linewidth=1.2)
    for r in rf['rows']:
        if r['label'] != 'Whole round':
            ax.scatter(r['intensity'], r['tflops'], color=BLUE, zorder=3)
            ax.annotate(r['label'], (r['intensity'], r['tflops']), xytext=(8, -4), textcoords='offset points')
    ax.text(900, peak * 1.2, f'{peak:g} TFLOP/s', ha='right')
    ax.text(0.5, 0.5 * slope * 2, f"{rf['peak_gbps']:.0f} GB/s", ha='right')
    ax.set(xlim=(0.1, 1000), ylim=(0.01, 100), xlabel='FLOPs per byte', ylabel='TFLOP/s',
           title='Roofline of one search-tree round')
    save(fig, 'roofline')


def smi_samples(config):
    """nvidia-smi samples of one batch-of-8 run: (seconds, GPU utilization in %, board power in W)."""
    with (REPO / SMI_RUN / f'throughput_final_smi_{config}_r8.csv').open(encoding='utf-8', newline='') as source:
        rows = [(datetime.strptime(r[0], '%Y/%m/%d %H:%M:%S.%f'), float(r[1]), float(r[5])) for r in csv.reader(source)]
    return [((when - rows[0][0]).total_seconds(), util, power) for when, util, power in rows]


def system_chart():
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.8))
    for label, config, color, width in (('Baseline', 'baseline_compiled_batched', GRAY, 3.5), ('TreeCEM', T29, BLUE, 1.5)):
        seconds, util, power = zip(*smi_samples(config))
        axes[0].plot(seconds, util, color=color, linewidth=width, label=label)
        axes[1].plot(seconds, power, color=color, linewidth=width, label=label)
    axes[0].set(title='GPU utilization', ylabel='%', xlabel='Seconds', ylim=(0, 105))
    axes[1].set(title='Board power', ylabel='W', xlabel='Seconds', ylim=(0, 85))
    axes[0].legend(loc='lower right')
    fig.subplots_adjust(wspace=0.25)
    save(fig, 'system')


# ---------------------------------------------------------------- tables

def html_table(head, rows):
    def cell(value):
        if isinstance(value, tuple):  # (text, path) is a link to a recorded file
            return f'<a href="{html.escape(target(value[1]))}">{value[0]}</a>'
        return re.sub(r'`([^`]+)`', r'<code>\1</code>', html.escape(str(value)))
    head = ''.join(f'<th>{h}</th>' for h in head)
    body = ''.join('<tr>' + ''.join(f'<td>{cell(c)}</td>' for c in row) + '</tr>' for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def md_table(head, rows):
    def cell(value):
        return f'[{value[0]}]({target(value[1])})' if isinstance(value, tuple) else str(value)
    lines = ['| ' + ' | '.join(head) + ' |', '|' + ' --- |' * len(head)]
    return '\n'.join(lines + ['| ' + ' | '.join(cell(c) for c in row) + ' |' for row in rows])


def history():
    """Every change we kept and the NOT_KEPT selection, from docs/optimization-history.md."""
    kept, rejected = [], []
    for line in (REPO / HISTORY).read_text(encoding='utf-8').splitlines():
        cells = [c.strip() for c in line.strip('| ').split(' | ')]
        if not re.match(r'[IT]\d\d', cells[0]) or len(cells) != 5:
            continue
        step, change, _, result, outcome = cells
        if outcome.startswith('Yes'):
            kept.append((step, change, result))
        elif step in NOT_KEPT:
            reason = outcome.removeprefix('No').lstrip(', ') or 'Slower'
            rejected.append((step, change, result, reason[:1].upper() + reason[1:]))
    return kept, rejected


def sections(d):
    """Each section is (title, text, chart names, [(table head, rows), ...])."""
    s, b, sus = d['single'], d['batch'], d['sustained']
    quality = {(r['launch'], r['candidate_config'], r['reference_config']): r for r in d['quality']}
    final = quality[('B', I45, 'baseline')]
    base_sus, opt_sus = sus['baseline_compiled_batched'], sus[T29]
    rate = [8000 / float(b[k]) for k in ('reference_median_ms', 'candidate_median_ms')]

    results = [
        ('Latency, one call', f"{float(s[-1]['reference_median_ms']):.0f} ms", f"{float(s[-1]['candidate_median_ms']):.0f} ms",
         f"{float(s[-1]['speedup']):.1f}× faster"),
        ('Throughput, batch of 8', f'{rate[0]:.2f} calls/s', f'{rate[1]:.2f} calls/s', f"{float(b['speedup']):.1f}× more"),
        ('Energy per call, batch of 8', f"{base_sus['energy_j_per_request']:.1f} J", f"{opt_sus['energy_j_per_request']:.1f} J",
         f"{base_sus['energy_j_per_request'] / opt_sus['energy_j_per_request']:.0f}× less"),
        ('Episodes solved, of 288', final['reference_successes'], final['candidate_successes'],
         f"{float(final['difference_pp']):+.1f} points"),
    ]
    setup = [
        ('Model', 'Pretrained LeWorldModel for PushT. We did not change the weights.'),
        ('Search', 'CEM: 300 plans, 5 steps, 30 rounds. Keep the best 30 plans.'),
        ('Hardware', 'One NVIDIA L4, 24 GB'),
        ('Software', 'PyTorch 2.8, CUDA 12.8'),
        ('Baseline', 'Original planner with `torch.compile`, FP32'),
        ('Timing', 'Median of the timed calls, after 2 or 3 warm-up calls'),
    ]

    system = [
        ('GPU utilization (mean)', *(f"{r['mean_gpu_util_pct']:.0f}%" for r in (base_sus, opt_sus))),
        ('GPU memory (peak)', *(f"{r['memory']['peak_allocated_mib']:.0f} MiB" for r in (base_sus, opt_sus))),
        ('Board power (mean)', *(f"{r['mean_power_w']:.0f} W" for r in (base_sus, opt_sus))),
    ]

    def run(label, config, precision, workload, row, side, result, same):
        base = side == 'reference'
        return (label, 'baseline' if base else 'optimized', f'`{NAMES[config][1]}`', precision, workload, row['n_pairs'], result,
                '1.0×' if base else f"{float(row['speedup']):.{2 if precision == 'BF16' else 1}f}×",
                '' if base else f"{float(row['ci95_low']):.2f} to {float(row['ci95_high']):.2f}", same, ('data', row['source']))
    n12 = next(r for r in d['bf16'] if r['launch'] == 'N' and r['scenes'] == '12')
    ms = '{:.1f} ms'.format
    runs = [run('Baseline', 'baseline_compiled', 'FP32', '1 call', s[0], 'reference', ms(float(s[0]['reference_median_ms'])), 'yes')]
    runs += [run(name(r['candidate_config']), r['candidate_config'], 'FP32', '1 call', r, 'candidate',
                 ms(float(r['candidate_median_ms'])), 'yes' if r['candidate_config'] == 'optimized_cuda' else 'no') for r in s]
    runs += [run('Baseline', 'baseline_compiled_batched', 'FP32', 'Batch of 8', b, 'reference', f'{rate[0]:.2f} calls/s', 'yes'),
             run('Final', T29, 'FP32', 'Batch of 8', b, 'candidate', f'{rate[1]:.2f} calls/s', 'no'),
             run('Search tree', BF16, 'BF16', '1 call', n12, 'reference', ms(float(n12['reference_median_ms'])), 'no'),
             run('Final BF16', BF16_OPT, 'BF16', '1 call', n12, 'candidate', ms(float(n12['candidate_median_ms'])), 'no')]

    def solved(label, launch, config, reference='baseline'):
        r = quality[(launch, config, reference)]
        return (label, r['reference_successes'], r['candidate_successes'], f"{float(r['difference_pp']):+.1f}",
                f"{float(r['ci95_low_pp']):+.1f} to {float(r['ci95_high_pp']):+.1f}", 'yes' if r['passed'] == 'True' else 'no')
    solves = [solved('Attention fixes + CUDA Graph', 'B', 'optimized_cuda'), solved('Final, one call', 'B', I45),
              solved('Final, batch of 16', 'D', T29 + '@R16'),
              solved('Final BF16, first L4 (against the BF16 search tree)', 'N', BF16_OPT, BF16),
              solved('Final BF16, second L4 (against the BF16 search tree)', 'I', BF16_OPT, BF16)]
    precision = []
    for p in d['precision']:
        if p['config'] in ('optimized_tree_tf32', 'optimized_tree_fp16_safe', BF16, 'fast_search_bf16_safe'):
            cells = ['not tested' if q is None else f"{q[0].split('/')[0]}, {'pass' if q[1] else 'fail'}" for q in p['quality']]
            precision.append((name(p['config']), f"{p['median']:.0f} ms", *cells))

    kept, rejected = history()
    return [
        ('Results', '', [], [(['', 'Baseline', 'TreeCEM', 'Change'], results)]),
        ('Setup', '', [], [(['Setting', 'Value'], setup)]),
        ('Runs', 'The speedup compares each run with the first run of its group: one call, batch of 8, or BF16.', [],
         [(['Run', 'Tag', 'Name in code', 'Precision', 'Workload', 'Timed calls', 'Median', 'Speedup', '95% interval',
            'Same plans as baseline', 'Source'], runs)]),
        ('Latency', 'Each bar includes the changes before it. The shared work and custom kernel bars come from a '
         'separate run on the same type of GPU.', ['latency'], []),
        ('Profile', 'We used Nsight Systems. One attention kernel took 60% of the baseline GPU time. In the final planner, '
         'matrix multiplies take 87%.', ['profile'],
         [(['Version', 'GPU time', 'Kernels per call', 'GPU idle', 'Source'],
           [(p['label'], f"{p['total']:.0f} ms", f"{p['kernels']:,.0f}", f"{p['idle']:.1f}%", ('data', p['source']))
            for p in d['profile']]),
          (['Version', 'Top five kernels', 'Runs per call', 'Average time', 'Total', 'Share of GPU time'],
           [(p['label'], *k) for p in (d['profile'][0], d['profile'][-1]) for k in p['top']])]),
        ('Roofline', 'We used Nsight Compute on the search tree. The kernels are too small to fill the GPU. '
         'Matrix multiplies reach 16% of peak compute.', ['roofline'], []),
        ('Throughput and energy', 'GPU utilization and power are almost the same for the two planners. '
         'TreeCEM completes about 12 times more calls in that time.', ['throughput', 'system'],
         [(['Batch of 8', 'Baseline', 'TreeCEM'], system)]),
        ('Task success', 'Each version ran the same 288 PushT episodes. To pass, the 95% interval of the difference must stay '
         'above -7.5 points. We set this limit before the test.', [],
         [(['Version', 'Reference solved', 'Version solved', 'Difference (points)', '95% interval', 'Pass'], solves)]),
        ('Lower precision', 'Episodes solved, of 288, on two L4 machines. The FP32 baseline solved 198.', [],
         [(['Version', 'Latency', 'First L4', 'Second L4'], precision)]),
        ('Optimization history', 'Result is the speed against the best version at that time. I steps are for one call. '
         f'T steps are for batches. This page shows the changes we kept and {len(rejected)} examples that we did not keep. '
         f'The <a href="{ROOT_LINK}{HISTORY}">full list</a> has every change.', [],
         [(['Step', 'Kept', 'Result'], kept), (['Step', 'Not kept', 'Result', 'Reason'], rejected)]),
    ]


# ---------------------------------------------------------------- page

CSS = """
body{margin:0;background:#fff;color:#000;font:15px/1.5 Arial,sans-serif}
main{max-width:1060px;margin:0 auto;padding:32px 20px 64px}
h1{font-size:26px;font-weight:400;margin:0 0 4px}h2{font-size:20px;font-weight:400;margin:40px 0 6px}
p{margin:4px 0 12px}a{color:#1155cc}img{display:block;box-sizing:border-box;width:100%;height:auto;margin:12px 0;
padding:16px;background:#f5f5f5;border:1px solid #d5d5d5}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;margin:8px 0 16px;font-size:14px;background:#f5f5f5}
th,td{text-align:left;padding:7px 10px;border:1px solid #d5d5d5;vertical-align:top}th{background:#e6e6e6}code{font-size:13px;overflow-wrap:anywhere}
"""


def build():
    d = collect()
    latency_chart(d)
    throughput_chart(d)
    profile_chart(d)
    roofline_chart(d)
    system_chart()
    intro = 'HPML Fall 2026, Team 25. Faster robot planning with a learned world model on one NVIDIA L4.'
    bf = next(r for r in read_csv('matched_l4.csv') if r['scene'] == '12' and r['planner'] == BF16_OPT)
    comparison = (f"December 16 comparison on scene 12: BF16 replay took {float(bf['median_ms']):.2f} ms, "
                  f"{float(bf['vs_compiled']):.2f}× faster than compiled FP32 in the same run.")
    page = ['<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>TreeCEM results</title><style>{CSS}</style></head><body><main>', '<h1>TreeCEM results</h1>',
            f'<p>{intro} <a href="https://github.com/Samarth2709/treecem">Code on GitHub</a> · <a href="{BLOG_URL}">Technical blog post</a></p>']
    readme = ['# TreeCEM results', '', f'{intro} [Open the live page]({LIVE_SITE}) · [Technical blog post]({BLOG_URL}).']
    page.append(f'<p>{comparison} <a href="matched_l4.md">Timings and task success</a></p>')
    readme += ['', f'{comparison} [Timings and task success](matched_l4.md)']
    for title, text, charts, tables in sections(d):
        page.append(f'<h2>{title}</h2>' + (f'<p>{text}</p>' if text else ''))
        readme += ['', f'## {title}'] + (['', text] if text else [])
        for chart in charts:
            page.append(f'<img src="{chart}.svg" alt="{title} chart">')
            readme += ['', f'![{title} chart]({chart}.svg)']
        for head, rows in tables:
            page.append(html_table(head, rows))
            readme += ['', md_table(head, rows)]
    page.append('</main></body></html>')
    (OUT / 'index.html').write_text('\n'.join(page) + '\n', encoding='utf-8')
    (OUT / 'README.md').write_text('\n'.join(readme) + '\n', encoding='utf-8')
    print(f'Wrote {OUT.relative_to(REPO)}/index.html, README.md and 5 charts')


if __name__ == '__main__':
    build()
