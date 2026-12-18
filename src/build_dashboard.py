"""Build the static experiment dashboard in results/dashboard/.

Run from the repository root:  python3 src/build_dashboard.py
It reads only recorded results, so it needs no GPU and only the Python standard library.
It writes:
- index.html: the interactive dashboard. Open it in a browser. GitHub Pages also serves it.
- README.md: the same numbers, for the GitHub folder view.
- one SVG file per chart, which README files link to.
- .nojekyll: an empty file, so GitHub Pages serves the folder as plain static files.
"""
import csv
import html
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.l4_evidence import FOLDER, read_l4  # noqa: E402

OUT = REPO / 'results' / 'dashboard'
MODAL = FOLDER / 'modal'
ROOT_LINK = '../../'  # from results/dashboard/ to the repository root

# index.html links to GitHub, so its links work on GitHub Pages and from a local copy.
GITHUB = 'https://github.com/Samarth2709/treecem'
LIVE_SITE = 'https://samarth2709.github.io/treecem/'
REPORT_PDF = 'deliverables/Team25_HPML_Final_Report.pdf'
SLIDES = 'deliverables/Team25_HPML_Final_Presentation.pptx'
HISTORY_DOC = 'docs/optimization-history.md'
MATCHED_NOTES = 'results/dashboard/matched_l4.md'
FPGA_V1 = 'experiments/fpga_2026_11_14'
FPGA_V2 = 'experiments/fpga_2026_12_v2'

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

# The tabs of index.html, and the sections in each tab, in order.
TABS = [
    ('overview', 'Overview & Runs', ['runs', 'matched', 'setup']),
    ('latency', 'Latency & Ablation', ['latency', 'steps']),
    ('profiling', 'Profiling & Roofline', ['profile', 'kernels', 'roofline']),
    ('batching', 'Batching & System', ['sweep', 'system']),
    ('quality', 'Quality & Precision', ['quality', 'tradeoff']),
    ('history', 'Optimization History', ['history']),
    ('hardware', 'Other Hardware & FPGA', ['other', 'fpga']),
]
# The order of the numbered sections in README.md.
README_ORDER = ['setup', 'runs', 'matched', 'latency', 'steps', 'profile', 'kernels', 'roofline',
                'sweep', 'system', 'quality', 'tradeoff', 'other', 'history', 'fpga']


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


# ---------------------------------------------------------------- links

def repo_path(path):
    """Path of a recorded file in the repository. Files that are not on disk are inside measurements.zip."""
    path = Path(path)
    if (REPO / path).exists():
        return path
    return FOLDER / 'measurements.zip'


def target(path):
    """Relative link from results/dashboard/ to a repository file. README.md uses these."""
    return ROOT_LINK + repo_path(path).as_posix()


def github_url(path):
    """Absolute GitHub link to a repository file or folder. index.html uses these."""
    path = repo_path(path)
    kind = 'blob'
    if (REPO / path).is_dir():
        kind = 'tree'
    return f'{GITHUB}/{kind}/main/{path.as_posix()}'


def link(path, text='raw data'):
    url = html.escape(github_url(path))
    return f'<a href="{url}">{text}</a>'


def rel_link(path, text):
    """HTML link with a relative target, for HTML inside README.md."""
    url = html.escape(target(path))
    return f'<a href="{url}">{text}</a>'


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


def history_outcome(kept_text):
    """Sort the 'Kept?' text of one optimization step into kept, not-kept or other."""
    first_word = kept_text.split()[0]
    first_word = first_word.strip(',').lower()
    if first_word == 'yes':
        return 'kept'
    if first_word in ('no', 'not'):
        return 'not-kept'
    # Tooling and measurement-only steps.
    return 'other'


def read_history():
    """Read the I-step and T-step tables of docs/optimization-history.md."""
    path = REPO / HISTORY_DOC
    rows = []
    track = None
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.startswith('## '):
            track = None
            if '(I steps)' in line:
                track = 'latency'
            if '(T steps)' in line:
                track = 'throughput'
            continue
        if track is None:
            continue
        if not line.startswith('|'):
            continue
        cells = line.strip().strip('|').split('|')
        cells = [cell.strip() for cell in cells]
        if cells[0] == 'Step':
            continue
        if cells[0].startswith('---'):
            continue
        if len(cells) != 5:
            raise ValueError(f'{HISTORY_DOC}: expected 5 cells in table row: {line}')
        row = dict(step=cells[0], track=track, change=cells[1], why=cells[2], result=cells[3], kept=cells[4])
        row['outcome'] = history_outcome(cells[4])
        rows.append(row)
    latency_rows = [row for row in rows if row['track'] == 'latency']
    throughput_rows = [row for row in rows if row['track'] == 'throughput']
    if not latency_rows or not throughput_rows:
        raise ValueError(f'{HISTORY_DOC}: missing the I-step or the T-step table')
    return rows


def yosys_version(text):
    """'Yosys 0.71' from a tool string such as 'Yosys 0.71+post (git sha1 ...)'."""
    match = re.search(r'Yosys (\d+\.\d+)', text)
    if match is None:
        raise ValueError(f'no Yosys version in {text!r}')
    return 'Yosys ' + match.group(1)


def fpga_study():
    """The FPGA predictor RTL study: v1 (November) and three v2 builds (December), from the recorded JSON."""
    v1_folder = FPGA_V1 + '/results/'
    v2_folder = FPGA_V2 + '/results/'
    files = {
        'v1_synth': v1_folder + 'step6_f2_synth_only_L16W10.json',
        'v1_kernel': v1_folder + 'step1_kernel.json',
        'v1_budget': v1_folder + 'step3_f2_budget_W10.json',
        'v1_energy': v1_folder + 'step8_energy_L16W10.json',
        'v1_regression': v1_folder + 'step5_regression_W10.json',
        'v1_mutation': v1_folder + 'step5_mutation.json',
        'v2_synth': v2_folder + 'step6_f2_synth_v2.json',
        'v2_kernel': v2_folder + 'step1_kernel_v2.json',
        'v2_budget': v2_folder + 'step3_f2_budget_v2.json',
        'v2_energy': v2_folder + 'step8_energy_v2.json',
        'v2_regression': v2_folder + 'step5_regression_v2.json',
        'v2_mutation': v2_folder + 'step5_mutation_v2.json',
    }
    raw = {}
    for key, path in files.items():
        raw[key] = read_json(path)

    # v1: the flat engine, 16 lanes, 10-bit weights.
    v1_synth = raw['v1_synth']
    v1_projection = v1_synth['logic_limited_projection']['seconds_per_search']
    v1_runs = raw['v1_regression']['results']
    v1_passed = len([run for run in v1_runs if run['passed']])
    dram_share = raw['v1_energy']['share']['weight_stream_from_external_memory_uJ']
    v1 = dict(
        label=f"v1 flat (L={v1_synth['lanes']}, W={v1_synth['W']})",
        lanes=v1_synth['lanes'],
        luts=v1_synth['per_extra_candidate']['LUT'],
        dsp=v1_synth['per_extra_candidate']['DSP48E2'],
        candidates=v1_synth['candidates_that_fit_by_luts'],
        candidates_note=(f"LUTs allow {v1_synth['candidates_that_fit_by_luts']}, "
                         f"DSPs {v1_synth['candidates_that_fit_by_dsp']}"),
        macs=raw['v1_kernel']['mac']['native_solve_300x30x5_calls'],
        macs_note='flat: 300 plans × 30 rounds × 5 steps',
        weights=f"{raw['v1_budget']['configs'][0]['weight_megabits_resident']:g} Mbit",
        weights_note='streamed from external memory',
        s250=v1_projection['250'],
        s250_note='',
        s300=v1_projection['300'],
        energy=raw['v1_energy']['joules_per_native_search_45000_calls'],
        energy_note=f"{dram_share:.1%} from the weight stream in DRAM",
        checks=f"{v1_passed} of {len(v1_runs)} regression runs",
        checks_note=f"{raw['v1_mutation']['caught']} of {raw['v1_mutation']['mutants']} mutants caught",
    )

    # v2: three builds, each with its synthesis key and its energy key.
    builds = [('v2_W8A16_L16EW2_late', 'v2_W8A16_L16EW2', 'v2_W8A16_onchip_uram_tree_joules',
               'energy_reduction_vs_v1_w8a16'),
              ('v2_W8A9_DUALMAC_L16EW2_late', 'v2_W8A9_DUALMAC_L16EW2', 'v2_W8A9_dualmac_onchip_uram_tree_joules',
               'energy_reduction_vs_v1_w8a9'),
              ('v2_W8A9_DUALMAC_L64EW4_late', 'v2_W8A9_DUALMAC_L64EW4', 'v2_W8A9_dualmac_onchip_uram_tree_joules',
               'energy_reduction_vs_v1_w8a9')]
    budget_configs = {}
    for config in raw['v2_budget']['configs']:
        budget_configs[config['name']] = config
    tree = raw['v2_kernel']['mac_late_tree']
    tree_text = '/'.join(str(n) for n in tree['tree_layout'])
    v2_regression = raw['v2_regression']
    v2_mutation = raw['v2_mutation']
    columns = [v1]
    for budget_name, synth_key, energy_key, reduction_key in builds:
        config = budget_configs[budget_name]
        params = raw['v2_synth']['runs'][synth_key + '_C2']['params']
        marginal = raw['v2_synth']['marginal_per_candidate'][synth_key]
        if config['tree_layout'] != tree['tree_layout']:
            raise ValueError(f'{budget_name} uses a different search tree from the MAC count')
        label = f"v2 W{params['W']}A{params['A_MV']}"
        if params['DUAL_MAC']:
            label += ' dual MAC'
        label += f" (L={params['L']}, EW={params['EW_L']})"
        weights_note = 'needs external memory'
        if config['weights_fit_on_chip_uram']:
            weights_note = 'on-chip UltraRAM'
        columns.append(dict(
            label=label,
            lanes=params['L'],
            luts=marginal['LUT'],
            dsp=marginal['DSP48E2'],
            candidates=config['cands_used_per_pass'],
            candidates_note=(f"LUTs allow {config['max_cands_by_lut']}, DSPs {config['max_cands_by_dsp']}, "
                             f"memory {config['max_cands_by_mem_with_resident_weights']}"),
            macs=tree['macs_per_search_v2'],
            macs_note=f"shared-prefix tree {tree_text}, {tree['mac_reduction_vs_v1']:.1f}× fewer",
            weights=f"{config['weight_mbit_on_chip_uram']:g} Mbit",
            weights_note=weights_note,
            s250=config['seconds_per_search']['250'],
            s250_note=f"{config['speedup_vs_v1_f2_at_250mhz']:.2f}× faster than v1",
            s300=config['seconds_per_search']['300'],
            energy=raw['v2_energy'][energy_key],
            energy_note=f"{raw['v2_energy'][reduction_key]:.0f}× less than v1",
            checks=f"{v2_regression['passed_cases']} of {v2_regression['total_cases']} regression cases",
            checks_note=f"{v2_mutation['caught']} of {v2_mutation['mutants']} mutants caught, shared v2 suite",
        ))

    study = dict(columns=columns, files=files)
    study['l4_seconds'] = raw['v2_budget']['l4_fp32_seconds']
    study['part'] = raw['v2_budget']['part']['part']
    study['shell'] = raw['v2_budget']['part']['shell_factor']
    study['yosys_v1'] = yosys_version(raw['v1_synth']['kind'])
    study['yosys_v2'] = yosys_version(raw['v2_synth']['tool'])
    return study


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
            # A stacked bar names its part. A single bar only needs its label.
            if len(parts) == 1:
                tip = f'{label}: {value:,.1f} {unit}'
            else:
                tip = f'{label}, {series}: {value:,.1f} {unit}'
            out.append(f'<rect x="{x:.1f}" y="{y}" width="{w:.1f}" height="{bar}" rx="3" class="s{keys.index(series)}">'
                       f'<title>{html.escape(tip)}</title></rect>')
            x += value * scale
        total = sum(v for _, v in parts)
        out.append(f'<text x="{x + 6:.1f}" y="{y + 16}" class="muted">{total:,.1f} {unit}</text>')
    out.append('</svg>')
    return '\n'.join(out)


def scatter_chart(points, title, x_label, y_label, x_range, y_range, log_y=False, roof=None,
                  x_tip='{:,.1f}', y_tip='{:,.2f}'):
    """Points on a log x axis. Each point is (label, x, y, filled). roof=(peak_y, slope) draws a roofline.
    x_tip and y_tip format the two values in the hover text."""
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
        roof_tip = f'Roofline: DRAM {slope * 1000:.0f} GB/s, FP32 peak {peak:g} TFLOP/s'
        out.append(f'<polyline class="roof" fill="none" stroke-width="2" points="{sx(x_range[0]):.1f},'
                   f'{sy(x_range[0] * slope):.1f} {sx(knee):.1f},{sy(peak):.1f} {sx(x_range[1]):.1f},{sy(peak):.1f}">'
                   f'<title>{html.escape(roof_tip)}</title></polyline>'
                   f'<text class="muted" x="{sx(x_range[1]) - 4:.1f}" y="{sy(peak) - 6:.1f}" text-anchor="end">'
                   f'FP32 peak {peak:g} TFLOP/s</text>'
                   f'<text class="muted" x="{sx(0.12):.1f}" y="{sy(0.12 * slope) - 10:.1f}">'
                   f'DRAM {slope * 1000:.0f} GB/s</text>')
    for label, x, y, filled, *left_label in points:
        shape = 'dot' if filled else 'ring'
        tx, anchor = (sx(x) - 10, 'end') if left_label else (sx(x) + 10, 'start')
        tip = f'{label}\n{x_tip.format(x)}\n{y_tip.format(y)}'
        # A larger transparent circle on top makes the point easy to hover.
        out.append(f'<g class="pt"><circle class="{shape}" cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="6"/>'
                   f'<circle class="hit" cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="12" fill="transparent">'
                   f'<title>{html.escape(tip)}</title></circle></g>'
                   f'<text x="{tx:.1f}" y="{sy(y) + 4:.1f}" text-anchor="{anchor}">{html.escape(label)}</text>')
    out.append('</svg>')
    return '\n'.join(out)


def smi_samples(config):
    """nvidia-smi samples of one sustained batch-of-8 run: (seconds, GPU utilization in %, board power in W)."""
    rows = []
    with (REPO / SMI_RUN / f'throughput_final_smi_{config}_r8.csv').open(encoding='utf-8', newline='') as source:
        for row in csv.reader(source):
            rows.append((datetime.strptime(row[0], '%Y/%m/%d %H:%M:%S.%f'), float(row[1]), float(row[5])))
    start = rows[0][0]
    return [((when - start).total_seconds(), util, power) for when, util, power in rows]


def sample_near(points, x, limit):
    """The y value of the sample closest to x, or None if no sample is within limit."""
    best = None
    for px, py in points:
        distance = abs(px - x)
        if distance > limit:
            continue
        if best is None or distance < best[0]:
            best = (distance, py)
    if best is None:
        return None
    return best[1]


def line_chart(panels, x_max, x_label, title):
    """Stacked panels that share the x axis. Each panel is (y label, y ticks, {series: [(x, y), ...]}, unit)."""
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
    for i, (y_label, ticks, lines, unit) in enumerate(panels):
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
        # Transparent half-second slices. Hovering one shows the recorded sample of each series in it.
        step = 0.5
        for index in range(int(x_max / step)):
            start = index * step
            end = start + step
            tip_lines = []
            for series, points in lines.items():
                value = sample_near(points, start + step / 2, step / 2)
                if value is None:
                    continue
                tip_lines.append(f'{SERIES_LABEL[series]}: {value:g}{unit}')
            if not tip_lines:
                continue
            tip = f'{start:g} to {end:g} s\n' + '\n'.join(tip_lines)
            slice_x = left + width * start / x_max
            slice_width = width * step / x_max
            out.append(f'<rect class="slice" x="{slice_x:.1f}" y="{y0}" width="{slice_width:.1f}" '
                       f'height="{height}" fill="transparent"><title>{html.escape(tip)}</title></rect>')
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
    utilization = {k: [(s, u) for s, u, _ in v] for k, v in smi.items()}
    power = {k: [(s, w) for s, _, w in v] for k, v in smi.items()}
    return {
        'latency': bar_chart(latency, 'ms', 'Latency of one planning call'),
        'steps': bar_chart(steps, 'ms', 'Latency after each change'),
        'sweep': bar_chart(sweep, 'calls/s', 'Throughput by batch size'),
        'profile': bar_chart(stacked, 'ms', 'GPU time per call by kernel type', legend=list(COLORS)[2:]),
        'roofline': scatter_chart([(r['label'], r['intensity'], r['tflops'], True, *([1] if r['label'] == 'Whole round' else []))
                                   for r in d['roofline']['rows']],
                                  'Roofline of one search-tree round', 'FLOPs per byte read from DRAM (log scale)',
                                  'TFLOP/s (log scale)', (0.1, 1000), (0.01, 100), log_y=True,
                                  roof=(d['roofline']['peak_tflops'], d['roofline']['peak_gbps'] / 1000),
                                  x_tip='{:,.1f} FLOPs per byte', y_tip='{:,.2f} TFLOP/s'),
        'system': line_chart([('GPU utilization (%)', [0, 25, 50, 75, 100], utilization, '%'),
                              ('Board power (W)', [0, 20, 40, 60, 80], power, ' W')],
                             15, 'Seconds since sampling started', 'GPU utilization and power over time'),
        'tradeoff': scatter_chart(tradeoff_points(d), 'Latency and task success', 'Median latency per call in ms (log scale)',
                                  'Task successes out of 288', (10, 1000), (180, 205),
                                  x_tip='{:,.1f} ms per call', y_tip='{:.0f} of 288 episodes solved'),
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


def inline_svg(svg):
    """The chart without its own <style> block. In index.html the page styles color it, so the theme toggle works."""
    start = svg.find('<style>')
    end = svg.find('</style>')
    if start == -1 or end == -1:
        return svg
    end += len('</style>')
    return svg[:start] + svg[end:]


# ---------------------------------------------------------------- tables

def data_attributes(values):
    parts = []
    for key, value in values.items():
        parts.append(f' data-{key}="{html.escape(str(value))}"')
    return ''.join(parts)


def table(head, rows, row_data=None, table_id=None, sortable=False, nowrap=False):
    """HTML table. row_data gives the data-* attributes of each row; the filters use them.
    nowrap keeps each cell on one line; the table then scrolls sideways on small screens."""
    table_class = 'data'
    if sortable:
        table_class += ' sortable'
    if nowrap:
        table_class += ' nowrap'
    id_text = ''
    if table_id:
        id_text = f' id="{table_id}"'
    head_cells = []
    for h in head:
        if sortable:
            head_cells.append(f'<th aria-sort="none"><button type="button" class="sort">{h}</button></th>')
        else:
            head_cells.append(f'<th>{h}</th>')
    body = []
    for index, row in enumerate(rows):
        attributes = ''
        if row_data is not None:
            attributes = data_attributes(row_data[index])
        cells = ''.join(f'<td>{c}</td>' for c in row)
        body.append(f'<tr{attributes}>{cells}</tr>')
    head_html = ''.join(head_cells)
    body_html = ''.join(body)
    return (f'<div class="scroll"><table class="{table_class}"{id_text}><thead><tr>{head_html}</tr></thead>'
            f'<tbody>{body_html}</tbody></table></div>')


def md_table(head, rows):
    lines = ['| ' + ' | '.join(head) + ' |', '|' + ' --- |' * len(head)]
    return '\n'.join(lines + ['| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows])


def filter_bar(table_id, groups, search_label=None, show_count=True):
    """Buttons that filter the rows of one table. Each group is (field, label, [(value, text), ...]).
    The first choice of each group starts active."""
    parts = ['<div class="filters">']
    for field, label, choices in groups:
        parts.append(f'<div class="filter-group" role="group" aria-label="{html.escape(label)}">'
                     f'<span class="filter-label">{html.escape(label)}</span>')
        for index, (value, text) in enumerate(choices):
            chip_class = 'chip'
            pressed = 'false'
            if index == 0:
                chip_class = 'chip active'
                pressed = 'true'
            parts.append(f'<button type="button" class="{chip_class}" aria-pressed="{pressed}" '
                         f'data-table="{table_id}" data-field="{field}" data-value="{html.escape(value)}">'
                         f'{html.escape(text)}</button>')
        parts.append('</div>')
    if search_label:
        parts.append(f'<input type="search" class="search" data-table="{table_id}" '
                     f'placeholder="{html.escape(search_label)}" aria-label="{html.escape(search_label)}">')
    if show_count:
        parts.append(f'<span class="count" data-count-for="{table_id}" aria-live="polite"></span>')
    parts.append('</div>')
    return ''.join(parts)


def check_choices(rows, field, choices):
    """Stop the build if a row has a value that no filter button can select."""
    allowed = [value for value, _ in choices]
    for row in rows:
        if row[field] not in allowed:
            raise ValueError(f'no filter button for {field}={row[field]!r}')


def empty_message(table_id):
    return f'<p class="empty" data-empty-for="{table_id}" hidden>No rows match these filters.</p>'


BADGE_ICONS = {'pass': '✓', 'fail': '✗', 'kept': '✓', 'not-kept': '✗', 'other': '•', 'reference': '•'}


def badge(kind, text):
    icon = BADGE_ICONS[kind]
    return (f'<span class="badge {kind}"><span class="badge-icon" aria-hidden="true">{icon}</span>'
            f'{html.escape(text)}</span>')


def with_note(main, note):
    if not note:
        return main
    return f'{main}<span class="note">{note}</span>'


def code_spans(text):
    """Escape text from a Markdown file and show `backtick` parts as code."""
    text = html.escape(text)
    return re.sub(r'`([^`]+)`', r'<code>\1</code>', text)


# ---------------------------------------------------------------- sections

def make_section(title, text, chart=None, head=(), rows=(), md_rows=None, md_text=None, block=None):
    """One dashboard section. text and rows are HTML for index.html; md_text and md_rows are for README.md.
    block replaces the plain table in index.html when the section has filters or other controls."""
    if md_rows is None:
        md_rows = rows
    if md_text is None:
        md_text = text
    return dict(title=title, text=text, md_text=md_text, chart=chart, head=list(head), rows=list(rows),
                md_rows=list(md_rows), block=block)


def system_text(make_link):
    return ('Measured with nvidia-smi about ten times a second while each version ran '
            'nonstop with batches of 8. The chart shows GPU utilization and board power over time in the '
            f"December 2 run ({make_link(SMI_RUN, 'raw samples')}). The GPU is fully busy at about the same power in "
            'both cases. The optimized version does about 12 times more work in that time, so energy per call '
            'drops. The table has the averages from the December 11 run.')


def sections(d):
    """All dashboard sections, by key."""
    s, b = d['single'], d['batch']
    eight = 8000 / float(b['reference_median_ms']), 8000 / float(b['candidate_median_ms'])
    sus = d['sustained']
    base_sus, opt_sus = sus['baseline_compiled_batched'], sus[T29]
    final = s[-1]
    q = {(r['launch'], r['candidate_config'], r['reference_config']): r for r in d['quality']}
    fp32 = q[('B', I45, 'baseline')]
    out = {}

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
    out['setup'] = make_section('Run setup', 'Every run uses these settings.', None, ['Setting', 'Value'], config)

    out['runs'] = runs_section(d, s, b, eight)

    out['latency'] = make_section(
        'Latency of one planning call', 'Lower is better. The final version is '
        f"{float(final['speedup']):.1f}× faster than the compiled baseline.", 'latency')

    out['steps'] = make_section(
        'Latency after each change', 'This project only speeds up inference, so there are no training or '
        'validation curves. This chart shows the same idea for our work: latency after each change we kept, '
        'measured again on one L4. Each row includes the changes above it.', 'steps',
        ['Step', 'Median', '95th percentile'],
        [(a['step'], f"{a['median']:.1f} ms", f"{a['p95']:.1f} ms") for a in d['ablation']])

    out['sweep'] = make_section(
        'Throughput by batch size', 'Higher is better. We ran batches of 8 and 16 planning calls at once. '
        'Batch size is in brackets.', 'sweep')

    out['tradeoff'] = tradeoff_section(d)

    system = [
        ('Calls per second', f"{base_sus['sustained_req_s']:.2f}", f"{opt_sus['sustained_req_s']:.2f}"),
        ('GPU utilization (mean)', f"{base_sus['mean_gpu_util_pct']:.0f}%", f"{opt_sus['mean_gpu_util_pct']:.0f}%"),
        ('GPU memory, peak allocated', f"{base_sus['memory']['peak_allocated_mib']:.0f} MiB",
         f"{opt_sus['memory']['peak_allocated_mib']:.0f} MiB"),
        ('Board power (mean)', f"{base_sus['mean_power_w']:.0f} W", f"{opt_sus['mean_power_w']:.0f} W"),
        ('Energy per call', f"{base_sus['energy_j_per_request']:.1f} J", f"{opt_sus['energy_j_per_request']:.1f} J"),
    ]
    out['system'] = make_section('GPU system metrics', system_text(link), 'system',
                                 ['Metric', 'Compiled baseline, batch', 'Final, batch'], system,
                                 md_text=system_text(rel_link))

    prof_rows = [(p['label'], f"{p['total']:.1f} ms", f"{p['kernels']:,.0f}", f"{p['mean_us']:.1f} µs",
                  f"{p['idle']:.1f}%", link(p['source'])) for p in d['profile']]
    out['profile'] = make_section(
        'Where the GPU time goes', 'From Nsight Systems traces of one planning call. In the baseline, one '
        'attention kernel took 60% of the time because every round recomputed the same early steps for all '
        '300 plans. The search tree removed that repeated work. The rest is thousands of small matrix '
        'multiplies, which became the target of the later changes.', 'profile',
        ['Version', 'GPU time per call', 'Kernels per call', 'Average kernel', 'GPU idle', 'Data'], prof_rows,
        [(*r[:5], md_link(p['source'])) for r, p in zip(prof_rows, d['profile'])])

    out['kernels'] = kernels_section(d)

    rf = d['roofline']
    out['roofline'] = make_section(
        'Roofline', 'From Nsight Compute on one round of the search tree (548 kernels). The line shows the most '
        f"the L4 can do: {rf['peak_gbps']:.0f} GB/s from memory and {rf['peak_tflops']:g} TFLOP/s in FP32. "
        'Every kernel type reaches only about half of the memory limit and a small part of the compute limit. '
        'The kernels are short (about 9 µs) and fill only about a quarter of the GPU, so fixed costs per kernel '
        'hold them back. This is why the later changes tuned each small matrix multiply and kept weights in L2. '
        'Nsight Compute times each kernel alone, so treat the rates as approximate. We have no such counters '
        'for the final version.', 'roofline',
        ['Kernel type', 'Kernels', 'TFLOP/s', 'DRAM GB/s', 'FLOPs per byte', 'SM busy', 'Occupancy'],
        [(r['label'], r['kernels'], f"{r['tflops']:.2f}", f"{r['gbps']:.0f}", f"{r['intensity']:.1f}",
          f"{r['sm']:.0f}%", f"{r['occupancy']:.0f}%") for r in rf['rows']])

    out['quality'] = quality_section(q, fp32)
    out['matched'] = matched_section()

    other = [(o['gpu'], o['precision'], o['before'], f"{o['before_ms']:,.0f} ms", o['after'], f"{o['after_ms']:,.0f} ms",
              f"{o['before_ms'] / o['after_ms']:.1f}×", link(o['source'])) for o in d['other']]
    out['other'] = make_section(
        'Other hardware', 'Smaller checks that the main ideas carry over to other GPUs. These use one scene '
        'and are not part of the headline results.', None,
        ['GPU', 'Precision', 'Before', 'Time', 'After', 'Time', 'Speedup', 'Data'], other,
        [(*r[:7], md_link(o['source'])) for r, o in zip(other, d['other'])])

    out['history'] = history_section(read_history())
    out['fpga'] = fpga_section(fpga_study())
    return out


def runs_section(d, s, b, eight):
    runs = [dict(name='Compiled baseline', tag='baseline', precision='FP32', workload='One call',
                 result=f"{float(s[0]['reference_median_ms']):.1f} ms", speedup='1.0×', row=s[0])]
    for r in s:
        runs.append(dict(name=name(r['candidate_config']), tag='optimized', precision='FP32', workload='One call',
                         result=f"{float(r['candidate_median_ms']):.1f} ms", speedup=f"{float(r['speedup']):.1f}×", row=r))
    runs.append(dict(name='Compiled baseline, batch', tag='baseline', precision='FP32', workload='Batch of 8',
                     result=f'{eight[0]:.2f} calls/s', speedup='1.0×', row=b))
    runs.append(dict(name='Final, batch', tag='optimized', precision='FP32', workload='Batch of 8',
                     result=f'{eight[1]:.2f} calls/s', speedup=f"{float(b['speedup']):.1f}×", row=b))
    n12 = next(r for r in d['bf16'] if r['launch'] == 'N' and r['scenes'] == '12')
    runs.append(dict(name='BF16 search tree', tag='baseline', precision='BF16', workload='One call',
                     result=f"{float(n12['reference_median_ms']):.1f} ms", speedup='1.0×', row=n12))
    runs.append(dict(name='BF16 search tree, optimized', tag='optimized', precision='BF16', workload='One call',
                     result=f"{float(n12['candidate_median_ms']):.1f} ms", speedup=f"{float(n12['speedup']):.2f}×",
                     row=n12))
    cli = {v[0]: v[1] for v in NAMES.values()}

    html_rows = []
    md_rows = []
    for run in runs:
        row = run['row']
        # Scenes, warm-up calls (as recorded in the raw run files) and timed calls of one run.
        scenes = row['scenes'].replace(',', ', ')
        warmups = 3 if row['precision'] == 'safe BF16' else 2
        timed = row['n_pairs']
        # 95% interval of the speedup, and whether the run tries the same plans as the original planner.
        interval = ''
        if run['tag'] != 'baseline':
            interval = f"{float(row['ci95_low']):.2f}× to {float(row['ci95_high']):.2f}×"
        same = 'yes' if run['name'] in SAME_PLANS else 'no'
        common = [run['precision'], run['workload'], scenes, warmups, timed, run['result'], run['speedup'],
                  interval, same]
        tag = f'<span class="tag {run["tag"]}">{run["tag"]}</span>'
        html_rows.append([run['name'], tag, *common, f'<code>{cli[run["name"]]}</code>', link(row['source'])])
        md_rows.append([run['name'], run['tag'], *common, f'`{cli[run["name"]]}`', md_link(row['source'])])

    head = ['Run', 'Tag', 'Precision', 'Workload', 'Scenes', 'Warm-up calls', 'Timed calls', 'Result (median)',
            'Speedup', '95% interval of speedup', 'Same plans as baseline', 'Name in code', 'Data']
    groups = [('precision', 'Precision', [('all', 'All'), ('FP32', 'FP32'), ('BF16', 'BF16')]),
              ('tag', 'Tag', [('all', 'All'), ('baseline', 'Baseline'), ('optimized', 'Optimized')]),
              ('workload', 'Workload', [('all', 'All'), ('One call', 'One call'), ('Batch of 8', 'Batch of 8')])]
    for field, _, choices in groups:
        check_choices(runs, field, choices)
    row_data = [dict(precision=r['precision'], tag=r['tag'], workload=r['workload']) for r in runs]
    block = (filter_bar('runs-table', groups, search_label='Search runs')
             + table(head, html_rows, row_data, 'runs-table', sortable=True, nowrap=True)
             + empty_message('runs-table'))
    text = ('Each row is one configuration measured on the same L4. The tag column marks baseline and '
            'optimized runs. Speedup compares each row with the baseline of the same kind. Timed calls are in '
            'shuffled order after the warm-up calls. The search tree changes which plans the planner tries, '
            'so the task success section checks those versions.')
    return make_section('Runs', text, None, head, html_rows, md_rows, block=block)


def kernels_section(d):
    head = ['Version', 'Kernel', 'Runs per planning call', 'Average time', 'Total per call', 'Share of GPU time']
    top_rows, top_md, row_data = [], [], []
    versions = (d['profile'][0], d['profile'][-1])
    for p in versions:
        for k in p['top']:
            row = (p['label'], f"<code>{html.escape(k['name'])}</code>", f"{k['calls']:,.0f}", f"{k['mean_us']:.1f} µs",
                   f"{k['ms']:.1f} ms", f"{k['share']:.0f}%")
            top_rows.append(row)
            top_md.append((p['label'], f"`{k['name']}`", *row[2:]))
            row_data.append(dict(version=p['label']))
    choices = [('all', 'All')]
    for p in versions:
        choices.append((p['label'], p['label']))
    block = (filter_bar('kernels-table', [('version', 'Version', choices)])
             + table(head, top_rows, row_data, 'kernels-table', sortable=True))
    text = ('The five kernels with the most GPU time in one planning call, before and after, '
            'from the Nsight Systems kernel summary. Before, one attention kernel (fmha) took 60% of the time. After, '
            'the time is spread over many small matrix multiplies, including our own narrow kernels.')
    return make_section('Top five kernels', text, None, head, top_rows, top_md, block=block)


def quality_section(q, fp32):
    def quality_row(label, launch, r):
        diff = float(r['difference_pp'])
        return [label, launch, f"{r['reference_successes']} ({name(r['reference_config'])})", r['candidate_successes'],
                f'{diff:+.1f}', f"{float(r['ci95_low_pp']):+.1f} to {float(r['ci95_high_pp']):+.1f}",
                'yes' if r['passed'] == 'True' else 'no']
    md_rows = [quality_row('Cached + CUDA Graph', 'B', q[('B', 'optimized_cuda', 'baseline')]),
               quality_row('Final, one call', 'B', fp32),
               quality_row('Final, one call', 'D', q[('D', I45, 'baseline')]),
               quality_row('Final, batch of 16', 'D', q[('D', T29 + '@R16', 'baseline')]),
               quality_row('BF16 search tree, optimized', 'N', q[('N', BF16_OPT, BF16)]),
               quality_row('BF16 search tree, optimized', 'I', q[('I', BF16_OPT, BF16)])]
    html_rows = []
    for row in md_rows:
        status = badge('pass', 'Pass') if row[-1] == 'yes' else badge('fail', 'Fail')
        html_rows.append(row[:-1] + [status])
    text = ('Speed only counts if the robot still solves the task. Each version ran the same '
            '288 PushT episodes. We set the rule before testing: the 95% interval of the difference must stay '
            'above -7.5 points. Letters name separate L4 machines, as in the report.')
    head = ['Version', 'L4', 'Baseline successes', 'Optimized successes', 'Difference (points)', '95% interval',
            'Within margin']
    return make_section('Task success', text, None, head, html_rows, md_rows)


def tradeoff_section(d):
    html_rows = []
    md_rows = []
    for p in d['precision']:
        md_cells = []
        html_cells = []
        for result in p['quality']:
            if result is None:
                md_cells.append('not tested')
                html_cells.append('<span class="muted">not tested</span>')
            elif p['config'] == 'baseline':
                md_cells.append(f'{result[0]} reference')
                html_cells.append(f'{result[0]} ' + badge('reference', 'Reference'))
            elif result[1]:
                md_cells.append(f'{result[0]} pass')
                html_cells.append(f'{result[0]} ' + badge('pass', 'Pass'))
            else:
                md_cells.append(f'{result[0]} fail')
                html_cells.append(f'{result[0]} ' + badge('fail', 'Fail'))
        first = [name(p['config']), p['rounds'], f"{p['median']:.1f} ms"]
        md_rows.append(first + md_cells)
        html_rows.append(first + html_cells)
    text = ('Lower precision and fewer search rounds make a call faster, but the '
            'robot may solve fewer episodes. Each point is one version. Further left is faster. Higher is better. '
            'Filled points kept task success within the margin (the 95% interval of the change stays above -7.5 points). '
            'Hollow points failed it. Points are from L4 E, except the final FP32 version, which is from L4 B. '
            'TF32, FP16 and 20 rounds lost too many episodes. BF16 with 30 rounds kept task success. '
            'The table timings come from a separate one-scene run, so they differ a little from the runs table.')
    head = ['Version', 'Rounds', 'Median latency', 'Successes on L4 A', 'Successes on L4 E']
    return make_section('Speed and task success together', text, 'tradeoff', head, html_rows, md_rows)


def matched_section():
    every_scene = read_csv('matched_l4.csv')
    scene_12 = [r for r in every_scene if r['scene'] == '12']
    head = ['Planner', 'Median', '95th percentile', 'Against compiled baseline', 'Against search tree', 'First call',
            'Name in code']
    # README.md keeps the scene 12 table.
    md_rows = []
    for r in scene_12:
        md_rows.append((name(r['planner']), f"{float(r['median_ms']):.1f} ms", f"{float(r['p95_ms']):.1f} ms",
                        f"{float(r['vs_compiled']):.2f}×", f"{float(r['vs_public_tree']):.2f}×",
                        f"{float(r['first_call_s']):.0f} s", f"`{r['planner']}`"))
    md_text = ('One process timed these planners together '
               'on one L4 on December 16 (scene 12, 30 shuffled sets). It uses the short planner in the repository root. '
               'The <a href="matched_l4.md">notes</a> have the commands, the other two scenes and the task results.')

    # index.html shows every scene, with buttons to switch between them.
    scenes = []
    for r in every_scene:
        if r['scene'] not in scenes:
            scenes.append(r['scene'])
    html_rows = []
    row_data = []
    for r in every_scene:
        vs_compiled = with_note(f"{float(r['vs_compiled']):.2f}×", interval_note(r['compiled_low'], r['compiled_high']))
        vs_tree = with_note(f"{float(r['vs_public_tree']):.2f}×", interval_note(r['tree_low'], r['tree_high']))
        first_call = '<span class="muted">not recorded</span>'
        if r['first_call_s']:
            first_call = f"{float(r['first_call_s']):.0f} s"
        html_rows.append((r['scene'], name(r['planner']), f"{float(r['median_ms']):.1f} ms",
                          f"{float(r['p95_ms']):.1f} ms", vs_compiled, vs_tree, first_call,
                          f"<code>{r['planner']}</code>"))
        row_data.append(dict(scene=r['scene']))
    choices = [(scene, f'Scene {scene}') for scene in scenes]
    block = (filter_bar('planners-table', [('scene', 'Scene', choices)], show_count=False)
             + table(['Scene'] + head, html_rows, row_data, 'planners-table', sortable=True, nowrap=True))
    text = ('One process timed these planners together on one L4 on December 16 (30 shuffled sets per scene). '
            'It uses the short planner in the repository root. Pick a scene to switch the table. The small numbers '
            'are 95% intervals. The CSV records the first call, which includes compilation, only for scene 12. '
            f"The {link(MATCHED_NOTES, 'notes')} have the commands and the task results.")
    # index.html uses block for this table, so rows stays empty.
    return make_section('All planners in one run (Dec 16)', text, None, head, [], md_rows,
                        md_text=md_text, block=block)


def interval_note(low, high):
    low_text = f'{float(low):.2f}×'
    high_text = f'{float(high):.2f}×'
    if low_text == high_text:
        return ''
    return f'{low_text} to {high_text}'


def history_section(rows):
    track_names = {'latency': 'Latency', 'throughput': 'Throughput'}
    outcome_names = {'kept': 'Kept', 'not-kept': 'Not kept', 'other': 'Other'}
    head = ['Step', 'Track', 'What we changed', 'Why (the bottleneck)', 'Result', 'Kept?']
    html_rows = []
    row_data = []
    for row in rows:
        kept = badge(row['outcome'], outcome_names[row['outcome']])
        kept = with_note(kept, code_spans(row['kept']))
        html_rows.append((f"<b>{html.escape(row['step'])}</b>", track_names[row['track']], code_spans(row['change']),
                          code_spans(row['why']), code_spans(row['result']), kept))
        row_data.append(dict(track=row['track'], outcome=row['outcome']))

    # Counts for the summary cards and the README table.
    counts = {}
    for track in ['latency', 'throughput', 'all']:
        counts[track] = {'tried': 0, 'kept': 0, 'not-kept': 0, 'other': 0}
    for row in rows:
        for track in [row['track'], 'all']:
            counts[track]['tried'] += 1
            counts[track][row['outcome']] += 1
    total = counts['all']
    cards = [
        (total['tried'], 'Total tried',
         f"{counts['latency']['tried']} latency steps, {counts['throughput']['tried']} throughput steps"),
        (total['kept'], 'Kept', 'In the final configs or folded into a later step'),
        (total['not-kept'], 'Not kept', 'Slower, no gain, failed a check or not built'),
        (total['other'], 'Other', 'Tooling or measurement only'),
    ]
    stats = ['<div class="stats">']
    for value, label, detail in cards:
        stats.append(f'<div class="stat"><b>{value}</b><span class="stat-label">{label}</span>'
                     f'<span>{detail}</span></div>')
    stats.append('</div>')

    groups = [('track', 'Track', [('all', 'All'), ('latency', 'Latency (I steps)'),
                                  ('throughput', 'Throughput (T steps)')]),
              ('outcome', 'Outcome', [('all', 'All'), ('kept', 'Kept'), ('not-kept', 'Not kept'),
                                      ('other', 'Other')])]
    block = (''.join(stats)
             + filter_bar('history-table', groups, search_label='Search steps')
             + table(head, html_rows, row_data, 'history-table', sortable=True)
             + empty_message('history-table'))
    text = ('Every change we tried on the NVIDIA L4, in order, read from '
            f"{link(HISTORY_DOC, 'docs/optimization-history.md')} when this page is built. I steps speed up one "
            'planning call. T steps speed up batches of calls. Result is the speed ratio against the best config at '
            'that time, so above 1.00x is faster. Outcome comes from the first word of the Kept? column.')
    md_text = ('Every change we tried on the NVIDIA L4, counted from '
               f"[`docs/optimization-history.md`]({target(HISTORY_DOC)}), which has the full table. "
               'I steps speed up one planning call. T steps speed up batches of calls. '
               'Outcome comes from the first word of the Kept? column.')
    md_head = ['Track', 'Tried', 'Kept', 'Not kept', 'Other']
    md_rows = []
    for track, label in [('latency', 'Latency (I steps)'), ('throughput', 'Throughput (T steps)'), ('all', 'All')]:
        c = counts[track]
        md_rows.append((label, c['tried'], c['kept'], c['not-kept'], c['other']))
    return make_section('Optimization history', text, None, md_head, [], md_rows, md_text=md_text, block=block)


def plain_number(value):
    if float(value).is_integer():
        return f'{value:,.0f}'
    return f'{value:,.1f}'


def mac_count(value):
    if value >= 1e12:
        return f'{value / 1e12:.3f} T'
    return f'{value / 1e9:.1f} B'


def resource_note(column, v1, key):
    """Compare a v2 resource count with v1, but only when both use the same number of lanes."""
    if column is v1:
        return ''
    if column['lanes'] != v1['lanes']:
        return f"at {column['lanes'] // v1['lanes']}× the lanes of v1"
    return f"{v1[key] / column[key]:.2f}× fewer than v1"


def fpga_cells(column, v1, l4_seconds):
    """The cells of one FPGA build, in the order of FPGA_METRICS. Each cell is (value, note)."""
    slower = column['s300'] / l4_seconds
    return [
        (plain_number(column['luts']), resource_note(column, v1, 'luts')),
        (plain_number(column['dsp']), resource_note(column, v1, 'dsp')),
        (str(column['candidates']), column['candidates_note']),
        (mac_count(column['macs']), column['macs_note']),
        (column['weights'], column['weights_note']),
        (f"{column['s250']:g} s", column['s250_note']),
        (f"{column['s300']:g} s", f"{slower:.1f}× slower than the {l4_seconds * 1000:.0f} ms L4 FP32 call"),
        (f"{column['energy']:g} J", column['energy_note']),
        (column['checks'], column['checks_note']),
    ]


def fpga_section(study):
    columns = study['columns']
    v1 = columns[0]
    labels = ['Marginal LUTs per candidate',
              'Marginal DSP48E2 per candidate',
              f"Candidates per pass on the VU47P ({study['shell']:.0%} shell)",
              'MACs per 30-round search',
              'Weight storage',
              'Projected search time at 250 MHz (assumed clock)',
              'Projected search time at 300 MHz (assumed clock)',
              'Horowitz energy estimate per search',
              'Simulation checks']
    cells_by_column = []
    for column in columns:
        cells_by_column.append(fpga_cells(column, v1, study['l4_seconds']))

    head = ['Metric'] + [c['label'] for c in columns]
    html_rows = []
    md_rows = []
    for index, label in enumerate(labels):
        html_row = [label]
        md_row = [label]
        for cells in cells_by_column:
            main, note = cells[index]
            html_row.append(with_note(main, note))
            if note:
                md_row.append(f'{main} ({note})')
            else:
                md_row.append(main)
        html_rows.append(html_row)
        md_rows.append(md_row)

    boundary = (f"Cycle counts and arithmetic were checked bit for bit and cycle for cycle against the reference "
                f"model in Verilator simulation. LUT, DSP48E2, flip-flop and block RAM counts come from "
                f"{study['yosys_v2']} <code>synth_xilinx -family xcup</code> synthesis for Xilinx UltraScale+ "
                f"(the v1 column is from the earlier {study['yosys_v1']} run). There was no Vivado place and route, "
                f"no timing analysis, no bitstream and no run on a physical FPGA board. The 250 and 300 MHz clocks "
                f"are assumptions. The energy figures count operations with 45 nm per-operation costs (Horowitz, "
                f"ISSCC 2014). They are not measurements and cannot be compared with the measured L4 energy.")
    md_boundary = boundary.replace('<code>', '`').replace('</code>', '`')
    intro = (f"A side study: the LeWorldModel predictor written as Verilog for the {study['part']}. "
             'Version 1 is a flat engine. Version 2 splits the multiply lanes from a small elementwise unit, '
             'uses the shared-prefix search tree, keeps 8-bit weights on chip and can pack two candidates into '
             'one DSP48E2.')
    fastest = min(column['s300'] for column in columns)
    l4_seconds = study['l4_seconds']
    if fastest > l4_seconds:
        intro += (f' Even the fastest projection ({fastest:g} s per search at 300 MHz) is '
                  f'{fastest / l4_seconds:.1f}× slower than one {l4_seconds * 1000:.0f} ms FP32 planning call '
                  'on the L4.')
    note = ('The energy JSON records one value for the W8A9 dual-MAC design, so the table shows it for both lane '
            'counts, as the experiment README does.')

    source_links = []
    md_source_links = []
    for key, path in study['files'].items():
        file_name = Path(path).name
        source_links.append(link(path, file_name))
        md_source_links.append(md_link(path, file_name))
    readme_links = (f"{link(FPGA_V1 + '/README.md', 'v1 README')} and {link(FPGA_V2 + '/README.md', 'v2 README')}")
    md_readme_links = (f"{md_link(FPGA_V1 + '/README.md', 'v1 README')} and "
                       f"{md_link(FPGA_V2 + '/README.md', 'v2 README')}")

    block = (f'<div class="callout" role="note"><strong>Honest claim boundary.</strong> {boundary}</div>'
             + table(head, html_rows)
             + f'<p class="sources">{note}</p>'
             + f'<p class="sources">Details: {readme_links}. Data: {", ".join(source_links)}.</p>')
    md_text = (f'{intro}\n\n> **Honest claim boundary.** {md_boundary}')
    md_after = (f'{note}\n\nDetails: {md_readme_links}. Data: {", ".join(md_source_links)}.')
    section = make_section('FPGA predictor RTL study (simulated and synthesized)', intro, None, head, html_rows,
                           md_rows, md_text=md_text, block=block)
    section['md_after'] = md_after
    return section


# ---------------------------------------------------------------- page

LIGHT = {'--page': '#f5f5f6', '--surface': '#ffffff', '--soft': '#f2f2f3', '--text': '#191919',
         '--muted': '#666666', '--line': '#e3e3e3', '--grid': '#e3e3e3', '--link': '#1d64b8',
         '--header': 'rgba(255,255,255,0.9)', '--good-bg': 'rgba(10,172,35,0.13)',
         '--bad-bg': 'rgba(220,60,61,0.13)', '--shadow': 'rgba(0,0,0,0.14)'}
DARK = {'--page': '#101010', '--surface': '#191919', '--soft': '#242424', '--text': '#efefef',
        '--muted': '#9c9c9c', '--line': '#333333', '--grid': '#333333', '--link': '#5aa2f0',
        '--header': 'rgba(25,25,25,0.9)', '--good-bg': 'rgba(10,172,35,0.24)',
        '--bad-bg': 'rgba(220,60,61,0.26)', '--shadow': 'rgba(0,0,0,0.5)'}


def theme_css():
    """Color variables for both themes. The data-theme attribute on <html> wins over the system setting."""
    light = dict(LIGHT)
    dark = dict(DARK)
    for index, (light_color, dark_color) in enumerate(COLORS.values()):
        light[f'--s{index}'] = light_color
        dark[f'--s{index}'] = dark_color
    light_text = ';'.join(f'{k}:{v}' for k, v in light.items())
    dark_text = ';'.join(f'{k}:{v}' for k, v in dark.items())
    lines = [
        ':root{color-scheme:light;' + light_text + '}',
        '@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;' + dark_text + '}}',
        ':root[data-theme="dark"]{color-scheme:dark;' + dark_text + '}',
    ]
    # Chart marks use the same variables, so they switch with the theme.
    for index in range(len(COLORS)):
        lines.append(f'.chart .s{index}{{fill:var(--s{index})}}'
                     f'.chart .ln{index}{{fill:none;stroke-linejoin:round;stroke:var(--s{index})}}'
                     f'.chart .lg{index}{{fill:var(--s{index})}}')
    return '\n'.join(lines)


CSS = """
*{box-sizing:border-box}
html{scroll-padding-top:calc(var(--header-h,64px) + 64px)}
body{margin:0;background:var(--page);color:var(--text);font:15px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
[hidden]{display:none!important}
a{color:var(--link)}
:focus-visible{outline:2px solid var(--link);outline-offset:2px}
code{font:12.5px/1.4 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;background:var(--soft);padding:1px 5px;border-radius:5px;overflow-wrap:anywhere}
.top{position:sticky;top:0;z-index:30;background:var(--header);backdrop-filter:blur(10px);-webkit-backdrop-filter:blur(10px);border-bottom:1px solid var(--line)}
.top-inner{max-width:1180px;margin:0 auto;padding:12px 20px;display:flex;gap:12px 20px;align-items:center;justify-content:space-between;flex-wrap:wrap}
.brand h1{font-size:19px;line-height:1.25;margin:0;letter-spacing:-.01em}
.subtitle{margin:2px 0 0;color:var(--muted);font-size:13px}
.quick{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.quick a,.theme-toggle{display:inline-flex;align-items:center;padding:6px 12px;border:1px solid var(--line);border-radius:999px;background:var(--surface);color:var(--text);text-decoration:none;font:inherit;font-size:13px;font-weight:600;cursor:pointer}
.quick a:hover,.theme-toggle:hover{border-color:var(--muted)}
main{max-width:1180px;margin:0 auto;padding:22px 20px 64px}
.intro{color:var(--muted);margin:0 0 16px;max-width:860px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin:0 0 18px}
.kpi{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:14px 16px}
.kpi-label{font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);font-weight:600}
.kpi-value{font-size:28px;font-weight:700;line-height:1.2;margin:4px 0 2px;letter-spacing:-.02em}
.kpi-detail{font-size:13px;color:var(--muted)}
.tabs{position:sticky;top:var(--header-h,64px);z-index:20;display:flex;flex-wrap:wrap;gap:6px;overflow-x:auto;padding:10px 0;margin:0 0 18px;background:var(--page);border-bottom:1px solid var(--line)}
.tab-button{flex:0 0 auto;padding:7px 14px;border-radius:999px;border:1px solid var(--line);background:var(--surface);color:var(--text);font:inherit;font-size:14px;cursor:pointer;white-space:nowrap}
.tab-button:hover{border-color:var(--muted)}
.tab-button.active{background:var(--text);border-color:var(--text);color:var(--surface)}
.panel-title{font-size:22px;letter-spacing:-.01em;margin:6px 0 14px}
.panel + .panel{margin-top:34px}
.card{background:var(--surface);border:1px solid var(--line);border-radius:14px;padding:18px 20px;margin:0 0 16px}
.card h3{font-size:17px;margin:0 0 6px}
.card p{margin:0 0 12px;max-width:860px}
.chart{margin:10px 0 6px}
.chart svg{display:block;width:100%;height:auto;max-width:760px}
.chart svg text{fill:var(--text)}
.chart svg .muted{fill:var(--muted)}
.chart svg .grid{stroke:var(--grid)}
.chart svg .roof{stroke:var(--muted)}
.chart svg .dot{fill:var(--s0)}
.chart svg .ring{fill:none;stroke:var(--s1);stroke-width:2.5}
.chart rect[data-tip]:not(.slice).hovered{opacity:.75}
.chart .slice.hovered{fill:var(--text);fill-opacity:.07}
.chart .hit.hovered{fill:var(--text);fill-opacity:.1}
.chart polyline.hovered{opacity:.8}
.scroll{overflow-x:auto;margin-top:8px}
table.data{border-collapse:collapse;width:100%;font-size:13.5px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:7px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:600;font-size:12.5px;white-space:nowrap}
tbody tr:hover{background:var(--soft)}
table.nowrap td{white-space:nowrap}
.sort{font:inherit;color:inherit;background:none;border:0;padding:0;cursor:pointer;white-space:nowrap}
.sort::after{content:"\\2195";opacity:.35;margin-left:4px}
th[aria-sort="ascending"] .sort::after{content:"\\25B2";opacity:.8}
th[aria-sort="descending"] .sort::after{content:"\\25BC";opacity:.8}
.filters{display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center;margin:4px 0}
.filter-group{display:flex;gap:4px;align-items:center;flex-wrap:wrap}
.filter-label{font-size:12px;color:var(--muted);font-weight:600;margin-right:4px}
.chip{padding:4px 11px;border-radius:999px;border:1px solid var(--line);background:var(--surface);color:var(--text);font:inherit;font-size:13px;cursor:pointer}
.chip:hover{border-color:var(--muted)}
.chip.active{background:var(--text);border-color:var(--text);color:var(--surface)}
.search{padding:6px 12px;border:1px solid var(--line);border-radius:8px;background:var(--surface);color:var(--text);font:inherit;font-size:13px;min-width:200px}
.count{font-size:12.5px;color:var(--muted)}
.empty{color:var(--muted);font-style:italic;margin:10px 0 0}
.muted{color:var(--muted)}
.note{display:block;font-size:12px;color:var(--muted);margin-top:2px}
.tag{display:inline-flex;align-items:center;gap:6px;font-size:12px;padding:1px 9px 1px 7px;border-radius:999px;background:var(--soft);white-space:nowrap}
.tag::before{content:"";width:8px;height:8px;border-radius:50%}
.tag.baseline::before{background:var(--s1)}
.tag.optimized::before{background:var(--s0)}
.badge{display:inline-flex;align-items:center;gap:5px;font-size:12px;font-weight:600;padding:1px 9px;border-radius:999px;white-space:nowrap;background:var(--soft)}
.badge.pass,.badge.kept{background:var(--good-bg)}
.badge.fail,.badge.not-kept{background:var(--bad-bg)}
.badge-icon{font-weight:700}
.badge.pass .badge-icon,.badge.kept .badge-icon{color:#0aac23}
.badge.fail .badge-icon,.badge.not-kept .badge-icon{color:#dc3c3d}
.callout{border:1px solid var(--line);border-left:4px solid #fbb315;background:var(--soft);border-radius:10px;padding:12px 14px;margin:8px 0 12px;font-size:14px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:8px 0 14px}
.stat{background:var(--soft);border-radius:10px;padding:10px 12px}
.stat b{display:block;font-size:26px;line-height:1.2}
.stat span{display:block;font-size:12.5px;color:var(--muted)}
.stat .stat-label{color:var(--text);font-weight:600;font-size:13.5px}
.sources{font-size:13px;color:var(--muted)}
.foot{color:var(--muted);font-size:14px;border-top:1px solid var(--line);margin-top:28px;padding-top:16px}
.tooltip{position:fixed;z-index:50;pointer-events:none;max-width:320px;background:var(--surface);color:var(--text);border:1px solid var(--line);border-radius:8px;padding:7px 10px;font-size:12.5px;line-height:1.45;box-shadow:0 6px 20px var(--shadow)}
.tip-main{font-weight:700;font-size:13.5px}
.tip-line{color:var(--muted)}
@media (max-width:640px){.tabs{flex-wrap:nowrap}.top-inner{padding:10px 14px;gap:8px}.subtitle{font-size:12px}.quick{gap:6px}.quick a,.theme-toggle{padding:4px 10px;font-size:12px}.brand h1{font-size:17px}main{padding:16px 14px 48px}.card{padding:14px}.kpi-value{font-size:24px}}
@media print{.top,.tabs,.filters{display:none!important}.panel[hidden]{display:block!important}.card{break-inside:avoid}}
"""

# Runs before the page draws, so a saved theme shows without a flash.
THEME_SCRIPT = r"""
(function () {
  var theme = null;
  try { theme = localStorage.getItem('treecem-theme'); } catch (error) { theme = null; }
  if (theme !== 'light' && theme !== 'dark') {
    var dark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
    theme = dark ? 'dark' : 'light';
  }
  document.documentElement.setAttribute('data-theme', theme);
})();
"""

PAGE_SCRIPT = r"""
(function () {
  'use strict';
  var root = document.documentElement;
  var THEME_KEY = 'treecem-theme';

  // ---------- light and dark theme
  var toggle = document.getElementById('theme-toggle');

  function currentTheme() {
    if (root.getAttribute('data-theme') === 'dark') {
      return 'dark';
    }
    return 'light';
  }

  function updateToggle() {
    var dark = currentTheme() === 'dark';
    toggle.textContent = dark ? '☀ Light' : '☾ Dark';
    toggle.setAttribute('aria-label', dark ? 'Switch to light theme' : 'Switch to dark theme');
  }

  function savedTheme() {
    try {
      return localStorage.getItem(THEME_KEY);
    } catch (error) {
      return null;
    }
  }

  toggle.hidden = false;
  updateToggle();
  toggle.addEventListener('click', function () {
    var next = currentTheme() === 'dark' ? 'light' : 'dark';
    root.setAttribute('data-theme', next);
    try {
      localStorage.setItem(THEME_KEY, next);
    } catch (error) {
      // Storage is blocked. The theme still changes for this visit.
    }
    updateToggle();
  });

  // Follow the system setting until the reader picks a theme.
  if (window.matchMedia) {
    var media = window.matchMedia('(prefers-color-scheme: dark)');
    if (media.addEventListener) {
      media.addEventListener('change', function (event) {
        if (savedTheme()) {
          return;
        }
        root.setAttribute('data-theme', event.matches ? 'dark' : 'light');
        updateToggle();
      });
    }
  }

  // ---------- header height, so the tab bar sticks just below the header
  var header = document.querySelector('.top');
  function setHeaderHeight() {
    root.style.setProperty('--header-h', header.offsetHeight + 'px');
  }
  setHeaderHeight();
  window.addEventListener('resize', setHeaderHeight);

  // ---------- tabs
  var tabBar = document.querySelector('.tabs');
  var tabButtons = Array.prototype.slice.call(document.querySelectorAll('.tab-button'));
  var panels = Array.prototype.slice.call(document.querySelectorAll('.panel'));
  var tabNames = tabButtons.map(function (button) { return button.dataset.tab; });
  var DEFAULT_TAB = 'overview';

  function showTab(tabName) {
    if (tabNames.indexOf(tabName) === -1) {
      tabName = DEFAULT_TAB;
    }
    panels.forEach(function (panel) {
      var visible = tabName === 'all' || panel.dataset.tab === tabName;
      panel.hidden = !visible;
    });
    tabButtons.forEach(function (button) {
      var active = button.dataset.tab === tabName;
      button.classList.toggle('active', active);
      button.setAttribute('aria-selected', active ? 'true' : 'false');
      button.tabIndex = active ? 0 : -1;
      // On narrow screens the tab bar scrolls sideways. Keep the active tab in view.
      if (active && tabBar.scrollWidth > tabBar.clientWidth) {
        tabBar.scrollLeft = button.offsetLeft - 16;
      }
    });
  }

  // Scroll back up when the tab bar is stuck, so a new tab starts at its top.
  function scrollToPanels() {
    var start = document.getElementById('panels');
    var offset = header.offsetHeight + tabBar.offsetHeight + 12;
    var top = start.getBoundingClientRect().top + window.scrollY - offset;
    if (window.scrollY > top) {
      window.scrollTo(0, top);
    }
  }

  function openFromHash() {
    var hash = decodeURIComponent(window.location.hash.replace('#', ''));
    if (tabNames.indexOf(hash) !== -1) {
      showTab(hash);
      return;
    }
    // A link to one section, such as #sec-roofline, opens the tab that holds it.
    var section = hash ? document.getElementById(hash) : null;
    var panel = section ? section.closest('.panel') : null;
    if (panel) {
      showTab(panel.dataset.tab);
      section.scrollIntoView();
      return;
    }
    showTab(DEFAULT_TAB);
  }

  tabButtons.forEach(function (button, index) {
    button.addEventListener('click', function () {
      showTab(button.dataset.tab);
      if (window.history && window.history.replaceState) {
        window.history.replaceState(null, '', '#' + button.dataset.tab);
      }
      scrollToPanels();
    });
    button.addEventListener('keydown', function (event) {
      var next = null;
      if (event.key === 'ArrowRight') {
        next = tabButtons[(index + 1) % tabButtons.length];
      }
      if (event.key === 'ArrowLeft') {
        next = tabButtons[(index - 1 + tabButtons.length) % tabButtons.length];
      }
      if (next) {
        event.preventDefault();
        next.focus();
        next.click();
      }
    });
  });
  window.addEventListener('hashchange', openFromHash);
  openFromHash();

  // ---------- table filters and search
  var tableState = {};

  function stateFor(tableId) {
    if (!tableState[tableId]) {
      tableState[tableId] = { filters: {}, query: '' };
    }
    return tableState[tableId];
  }

  function rowMatches(row, state) {
    for (var field in state.filters) {
      var wanted = state.filters[field];
      if (wanted === 'all') {
        continue;
      }
      if (row.dataset[field] !== wanted) {
        return false;
      }
    }
    if (state.query) {
      var text = row.textContent.toLowerCase();
      if (text.indexOf(state.query) === -1) {
        return false;
      }
    }
    return true;
  }

  function applyFilters(tableId) {
    var tableElement = document.getElementById(tableId);
    var state = stateFor(tableId);
    var rows = tableElement.tBodies[0].rows;
    var shown = 0;
    for (var i = 0; i < rows.length; i++) {
      var visible = rowMatches(rows[i], state);
      rows[i].hidden = !visible;
      if (visible) {
        shown += 1;
      }
    }
    var count = document.querySelector('[data-count-for="' + tableId + '"]');
    if (count) {
      count.textContent = 'Showing ' + shown + ' of ' + rows.length + ' rows';
    }
    var empty = document.querySelector('[data-empty-for="' + tableId + '"]');
    if (empty) {
      empty.hidden = shown > 0;
    }
  }

  var chips = Array.prototype.slice.call(document.querySelectorAll('.chip[data-table]'));
  chips.forEach(function (chip) {
    if (chip.classList.contains('active')) {
      stateFor(chip.dataset.table).filters[chip.dataset.field] = chip.dataset.value;
    }
    chip.addEventListener('click', function () {
      var group = chip.closest('.filter-group');
      Array.prototype.forEach.call(group.querySelectorAll('.chip'), function (other) {
        other.classList.remove('active');
        other.setAttribute('aria-pressed', 'false');
      });
      chip.classList.add('active');
      chip.setAttribute('aria-pressed', 'true');
      stateFor(chip.dataset.table).filters[chip.dataset.field] = chip.dataset.value;
      applyFilters(chip.dataset.table);
    });
  });

  Array.prototype.forEach.call(document.querySelectorAll('.search[data-table]'), function (input) {
    stateFor(input.dataset.table);
    input.addEventListener('input', function () {
      stateFor(input.dataset.table).query = input.value.trim().toLowerCase();
      applyFilters(input.dataset.table);
    });
  });

  Object.keys(tableState).forEach(applyFilters);

  // ---------- table sorting
  function cellText(row, index) {
    var cell = row.cells[index];
    if (!cell) {
      return '';
    }
    return cell.textContent.trim();
  }

  function compareText(a, b) {
    var numberA = parseFloat(a.replace(/,/g, ''));
    var numberB = parseFloat(b.replace(/,/g, ''));
    var aIsNumber = !isNaN(numberA);
    var bIsNumber = !isNaN(numberB);
    if (aIsNumber && bIsNumber) {
      return numberA - numberB;
    }
    if (aIsNumber) {
      return -1;
    }
    if (bIsNumber) {
      return 1;
    }
    return a.localeCompare(b, undefined, { numeric: true, sensitivity: 'base' });
  }

  function sortTable(tableElement, index, th) {
    var ascending = th.getAttribute('aria-sort') !== 'ascending';
    Array.prototype.forEach.call(tableElement.tHead.rows[0].cells, function (cell) {
      cell.setAttribute('aria-sort', 'none');
    });
    th.setAttribute('aria-sort', ascending ? 'ascending' : 'descending');
    var body = tableElement.tBodies[0];
    var rows = Array.prototype.slice.call(body.rows);
    rows.sort(function (rowA, rowB) {
      var result = compareText(cellText(rowA, index), cellText(rowB, index));
      return ascending ? result : -result;
    });
    rows.forEach(function (row) { body.appendChild(row); });
  }

  Array.prototype.forEach.call(document.querySelectorAll('table.sortable'), function (tableElement) {
    var headers = tableElement.tHead.rows[0].cells;
    Array.prototype.forEach.call(headers, function (th, index) {
      var button = th.querySelector('.sort');
      button.addEventListener('click', function () {
        sortTable(tableElement, index, th);
      });
    });
  });

  // ---------- chart tooltips
  var tip = document.createElement('div');
  tip.className = 'tooltip';
  tip.setAttribute('role', 'tooltip');
  tip.hidden = true;
  document.body.appendChild(tip);

  // Move each <title> into data-tip, so the browser does not show its own tooltip as well.
  Array.prototype.forEach.call(document.querySelectorAll('.chart svg title'), function (title) {
    var mark = title.parentNode;
    if (mark.tagName.toLowerCase() === 'svg') {
      return;
    }
    mark.setAttribute('data-tip', title.textContent);
    mark.setAttribute('aria-label', title.textContent);
    mark.removeChild(title);
  });

  var activeMark = null;

  function fillTip(text) {
    var lines = text.split('\n');
    // One line such as "Label: 93.1 ms" shows the value first, then the label.
    if (lines.length === 1) {
      var cut = text.lastIndexOf(': ');
      if (cut > 0) {
        lines = [text.slice(cut + 2), text.slice(0, cut)];
      }
    }
    tip.textContent = '';
    lines.forEach(function (line, index) {
      var row = document.createElement('div');
      row.className = index === 0 ? 'tip-main' : 'tip-line';
      row.textContent = line;
      tip.appendChild(row);
    });
  }

  function placeTip(x, y) {
    var box = tip.getBoundingClientRect();
    var left = x + 14;
    var top = y + 14;
    if (left + box.width > window.innerWidth - 8) {
      left = x - box.width - 14;
    }
    if (top + box.height > window.innerHeight - 8) {
      top = y - box.height - 14;
    }
    tip.style.left = Math.max(8, left) + 'px';
    tip.style.top = Math.max(8, top) + 'px';
  }

  function hideTip() {
    tip.hidden = true;
    if (activeMark) {
      activeMark.classList.remove('hovered');
    }
    activeMark = null;
  }

  function handlePointer(event) {
    var mark = null;
    if (event.target && event.target.closest) {
      mark = event.target.closest('.chart [data-tip]');
    }
    if (!mark) {
      if (activeMark) {
        hideTip();
      }
      return;
    }
    if (mark !== activeMark) {
      if (activeMark) {
        activeMark.classList.remove('hovered');
      }
      activeMark = mark;
      mark.classList.add('hovered');
      fillTip(mark.getAttribute('data-tip'));
      tip.hidden = false;
    }
    placeTip(event.clientX, event.clientY);
  }

  document.addEventListener('pointermove', handlePointer);
  document.addEventListener('pointerdown', handlePointer);
  document.documentElement.addEventListener('mouseleave', hideTip);
  window.addEventListener('scroll', hideTip, { passive: true });
})();
"""


def section_card(key, sec, svg):
    parts = [f'<article class="card" id="sec-{key}"><h3>{html.escape(sec["title"])}</h3><p>{sec["text"]}</p>']
    if sec['chart']:
        parts.append(f'<figure class="chart">{inline_svg(svg[sec["chart"]])}</figure>')
    if sec['block']:
        parts.append(sec['block'])
    elif sec['head']:
        parts.append(table(sec['head'], sec['rows']))
    parts.append('</article>')
    return ''.join(parts)


def kpi_tiles(d):
    s, b = d['single'][-1], d['batch']
    base_energy = d['sustained']['baseline_compiled_batched']['energy_j_per_request']
    final_energy = d['sustained'][T29]['energy_j_per_request']
    wins = next(f"{r['candidate_successes']} vs {r['reference_successes']}" for r in d['quality']
                if r['launch'] == 'B' and r['candidate_config'] == I45)
    return [
        ('Latency', f"{float(s['speedup']):.1f}× faster",
         f"One call: {float(s['reference_median_ms']):.0f} ms to {float(s['candidate_median_ms']):.0f} ms"),
        ('Throughput', f"{float(b['speedup']):.1f}× more calls/s",
         f"Batch of 8: {8000 / float(b['reference_median_ms']):.2f} to "
         f"{8000 / float(b['candidate_median_ms']):.2f} calls per second"),
        ('Energy', f"{base_energy / final_energy:.0f}× less energy",
         f"{base_energy:.1f} J to {final_energy:.1f} J per call"),
        ('Task success', wins, 'Task successes out of 288, final vs baseline'),
    ]


def page_html(svg, secs, tiles):
    repo = html.escape(GITHUB)
    report = html.escape(github_url(REPORT_PDF))
    slides = html.escape(github_url(SLIDES))
    page = ['<!DOCTYPE html>',
            '<html lang="en"><head><meta charset="utf-8">',
            '<meta name="viewport" content="width=device-width, initial-scale=1">',
            '<meta name="description" content="TreeCEM experiment dashboard: latency, throughput, profiling, '
            'task success and the optimization history of a tree-structured CEM planner on an NVIDIA L4.">',
            '<title>TreeCEM Experimental Dashboard</title>',
            f'<script>{THEME_SCRIPT}</script>',
            f'<style>{theme_css()}{CSS}</style></head><body>',
            '<header class="top"><div class="top-inner">',
            '<div class="brand"><h1>TreeCEM Experimental Dashboard</h1>',
            '<p class="subtitle">Tree-Structured Search for Fast Latent World-Model Planning · HPML Fall 2026 · '
            'Team 25</p></div>',
            '<nav class="quick" aria-label="Project links">',
            f'<a href="{repo}">GitHub Repo</a><a href="{report}">Report PDF</a><a href="{slides}">Slides</a>',
            '<button type="button" id="theme-toggle" class="theme-toggle" hidden>Theme</button>',
            '</nav></div></header>',
            '<main>',
            '<p class="intro">Inference speedups for the PushT planner on an NVIDIA L4. All numbers on this page '
            'come from recorded files in the repository.</p>']

    page.append('<section class="kpis" aria-label="Headline results">')
    for label, value, detail in tiles:
        page.append(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>'
                    f'<div class="kpi-detail">{detail}</div></div>')
    page.append('</section>')

    page.append('<nav class="tabs" role="tablist" aria-label="Dashboard sections">')
    tab_list = [(key, title) for key, title, _ in TABS] + [('all', 'All Sections')]
    for key, title in tab_list:
        controls = ''
        if key != 'all':
            controls = f' aria-controls="panel-{key}"'
        page.append(f'<button type="button" role="tab" class="tab-button" id="tab-{key}" data-tab="{key}"{controls} '
                    f'aria-selected="false">{html.escape(title)}</button>')
    page.append('</nav>')

    page.append('<div id="panels">')
    for key, title, keys in TABS:
        page.append(f'<section class="panel" id="panel-{key}" data-tab="{key}" role="tabpanel" '
                    f'aria-labelledby="tab-{key}"><h2 class="panel-title">{html.escape(title)}</h2>')
        for section_key in keys:
            page.append(section_card(section_key, secs[section_key], svg))
        page.append('</section>')
    page.append('</div>')

    page.append('<footer class="foot"><p>All numbers come from files in '
                f"{link('results', 'results/')}, {link('docs', 'docs/')} and {link('experiments', 'experiments/')}. "
                '<code>python scripts/verify_report.py</code> and <code>python scripts/verify_tuning_results.py</code> '
                'recompute the L4 tables from them. Rebuild this page with <code>python3 src/build_dashboard.py</code> '
                f"({link('src/build_dashboard.py', 'source')}).</p></footer>")
    page.append('</main>')
    page.append(f'<script>{PAGE_SCRIPT}</script>')
    page.append('</body></html>')
    return '\n'.join(page) + '\n'


def readme_text(secs, tiles):
    readme = ['# TreeCEM results dashboard', '',
              f'**Live dashboard:** [{LIVE_SITE}]({LIVE_SITE})', '',
              'Open [`index.html`](index.html) in a browser for the full page. The same numbers are below.',
              'Rebuild it with `python src/build_dashboard.py` from the repository root.', '',
              '| Result | Detail |', '| --- | --- |']
    for _, value, detail in tiles:
        readme.append(f'| {value} | {detail} |')
    for number, key in enumerate(README_ORDER, start=1):
        sec = secs[key]
        readme += ['', f"## {number}. {sec['title']}", '', sec['md_text']]
        if sec['chart']:
            readme += ['', f"![{sec['title']}]({sec['chart']}.svg)"]
        if sec['head']:
            readme += ['', md_table(sec['head'], sec['md_rows'])]
        if sec.get('md_after'):
            readme += ['', sec['md_after']]
    return '\n'.join(readme) + '\n'


def build():
    d = collect()
    svg = charts(d)
    secs = sections(d)
    tiles = kpi_tiles(d)

    # Check that every section appears once in the tabs and once in README.md.
    tab_keys = []
    for _, _, keys in TABS:
        tab_keys += keys
    if sorted(tab_keys) != sorted(secs) or sorted(README_ORDER) != sorted(secs):
        raise ValueError('TABS, README_ORDER and sections() must list the same sections')

    for chart, text in svg.items():
        (OUT / f'{chart}.svg').write_text(text + '\n', encoding='utf-8')
    (OUT / 'index.html').write_text(page_html(svg, secs, tiles), encoding='utf-8')
    (OUT / 'README.md').write_text(readme_text(secs, tiles), encoding='utf-8')
    (OUT / '.nojekyll').write_text('', encoding='utf-8')
    print(f'Wrote {OUT.relative_to(REPO)}/index.html, README.md, .nojekyll and {len(svg)} charts')


if __name__ == '__main__':
    build()
