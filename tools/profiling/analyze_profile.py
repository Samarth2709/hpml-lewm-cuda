#!/usr/bin/env python3
"""Build a bottleneck table from one profiling results directory (standard library only).

Usage: python tools/profiling/analyze_profile.py RESULTS_DIR

Reads whatever is present in RESULTS_DIR:
  profile_components.json                 lewm/profile_request.py --mode components
  profile_stages.json                     lewm/profile_request.py --mode stages
  profile_nsys_<config>.json              lewm/profile_request.py --mode nsys (request count)
  nsys_<config>_cuda_gpu_trace.csv        nsys stats --format csv exports
  nsys_<config>_cuda_gpu_kern_sum.csv
  nsys_<config>_nvtx_sum.csv
  nsys_<config>_nvtx_pushpop_trace.csv    (CPU start/end of every NVTX range, used to correlate kernels)
  ncu_<config>_raw.csv                    ncu --import X.ncu-rep --csv --page raw --print-units base
Writes bottleneck_table.md and bottleneck_table.json into RESULTS_DIR. Missing inputs are skipped.

With --batch-size R > 1 it reads the '_r<R>' versions of these files (written by profile_request.py
--batch-size R) and writes bottleneck_table_r<R>.md / .json. A request is then one batched request, and the
tables add per-planning-request columns (divided by R).
"""
import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path

FP32_PEAK_TFLOPS = 30.3  # NVIDIA L4 dense FP32 peak
POWER_LIMIT_W = 68.0     # a little under the 72 W L4 board limit
TOP_KERNELS = 15
REQUEST_RANGE = re.compile(r'^request_(\d+)_')
# A config name found in a batched ('_r<R>') file name, and the batch size of a CSV file name.
BATCH_NAME = re.compile(r'_r\d+$')
NSYS_REPORTS = ('cuda_gpu_kern_sum', 'cuda_gpu_trace', 'nvtx_sum', 'nvtx_pushpop_trace', 'cuda_api_sum')
BATCH_CSV = re.compile(r'_r(\d+)_(' + '|'.join(NSYS_REPORTS) + r'|raw)\.csv$')


def batch_tail(batch_size):
    """'' at R = 1, else '_r<R>' (the suffix profile_request.py adds to every output file name)."""
    if batch_size == 1:
        return ''
    return f'_r{batch_size}'


def batch_file_name(file_name, batch_size):
    """'profile_components.json' -> 'profile_components_r8.json' at R = 8 (unchanged at R = 1).

    Same rule as profile_request.batch_file_name (this script uses the standard library only).
    """
    if batch_size == 1:
        return file_name
    path = Path(file_name)
    return f'{path.stem}{batch_tail(batch_size)}{path.suffix}'


def csv_batch_size(file_name):
    """Batch size of an nsys / ncu CSV file name: R for '..._r<R>_<report>.csv', else 1."""
    match = BATCH_CSV.search(file_name)
    if match is None:
        return 1
    return int(match.group(1))

CATEGORY_ORDER = ['gemm', 'short_attention', 'topk_sort', 'reduction_norm', 'pointwise', 'copy_memset', 'other']
CATEGORY_WORDS = [
    ('gemm', ('gemm', 'sgemm', 'xmma', 'cutlass', 'cublas', 'triton_tem', 'narrow_linear')),  # narrow_linear: I27
    ('topk_sort', ('topk', 'sort', 'radix', 'bitonic')),
    ('reduction_norm', ('triton_per', 'triton_red', 'layer_norm', 'softmax', 'reduce_kernel')),
    ('pointwise', ('triton_poi', 'elementwise', 'vectorized')),
]

NCU_METRICS = {
    'duration_ns': 'gpu__time_duration.sum',
    'dram_pct': 'dram__throughput.avg.pct_of_peak_sustained_elapsed',
    'sm_pct': 'sm__throughput.avg.pct_of_peak_sustained_elapsed',
    'occupancy_pct': 'sm__warps_active.avg.pct_of_peak_sustained_active',
    'l2_hit_pct': 'lts__t_sector_hit_rate.pct',
    'dram_bytes_per_s': 'dram__bytes.sum.per_second',
    'ffma': 'smsp__sass_thread_inst_executed_op_ffma_pred_on.sum',
    'fadd': 'smsp__sass_thread_inst_executed_op_fadd_pred_on.sum',
    'fmul': 'smsp__sass_thread_inst_executed_op_fmul_pred_on.sum',
}
NCU_WEIGHTED = ['dram_pct', 'sm_pct', 'occupancy_pct', 'l2_hit_pct', 'dram_bytes_per_s']
TIME_UNITS_NS = {'nsecond': 1.0, 'ns': 1.0, 'usecond': 1e3, 'us': 1e3, 'msecond': 1e6, 'ms': 1e6,
                 'second': 1e9, 's': 1e9}
RATE_UNITS_BYTES = {'byte/second': 1.0, 'byte/s': 1.0, 'kbyte/second': 1e3, 'mbyte/second': 1e6,
                    'gbyte/second': 1e9, 'tbyte/second': 1e12}

RULES = [
    ('power/clock-limited', f'mean board power >= {POWER_LIMIT_W:.0f} W or nvidia-smi clock reasons show a power cap '
     '(0x4 SW power cap or 0x80 HW power brake). Device state is sampled over the whole components run, so this '
     'is applied only to rows with >= 10% of the time.'),
    ('latency/launch-bound', 'idle share of the graph-replay span > 25%, or mean kernel duration < 10 us '
     'with SM throughput < 40% (ncu).'),
    ('memory-bandwidth-bound', 'DRAM throughput >= 60% of peak (ncu, duration-weighted).'),
    ('compute-bound', 'SM throughput >= 60% of peak (ncu, duration-weighted). For stages-mode rows, achieved '
     'dense FP32 TFLOP/s >= 60% of the 30.3 TFLOPS peak is used as the proxy.'),
    ('CPU/host-bound', 'host-minus-GPU time > 20% of the stage host time.'),
    ('sync/transfer-bound', 'h2d / d2h request stages and the copy_memset kernel category (copies by definition).'),
    ('mixed/low-utilization', 'none of the above.'),
]


# --------------------------------------------------------------------------------------------------
# Generic parsing helpers
# --------------------------------------------------------------------------------------------------

def to_float(text):
    """Number from a CSV cell, tolerating thousands separators; None for blanks and n/a."""
    if text is None:
        return None
    clean = str(text).strip().strip('"').replace(',', '')
    if clean == '' or clean.lower() in ('n/a', '[n/a]', 'nan', '-'):
        return None
    try:
        return float(clean)
    except ValueError:
        return None


def load_json(path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as error:
        print(f'WARNING: could not read {path}: {error}', file=sys.stderr)
        return None


def read_csv_dicts(path):
    """CSV rows as dicts. Skips preamble lines before the first line that looks like a CSV header."""
    try:
        lines = path.read_text(errors='replace').splitlines()
    except OSError:
        return []
    start = None
    for index, line in enumerate(lines):
        if ',' in line:
            start = index
            break
    if start is None:
        return []
    return list(csv.DictReader(lines[start:]))


def find_col(fieldnames, *keys):
    """Case-insensitive column lookup: exact match first, then prefix, then substring."""
    columns = []
    for field in fieldnames:
        if field:
            columns.append((field, field.strip().lower()))
    for key in keys:
        for field, low in columns:
            if low == key:
                return field
    for key in keys:
        for field, low in columns:
            if low.startswith(key):
                return field
    for key in keys:
        for field, low in columns:
            if key in low:
                return field
    return None


def ns_scale(column):
    """Factor to nanoseconds from a column header such as 'Start (ns)' or 'Duration (us)'."""
    low = column.lower()
    if '(us)' in low or '(usec)' in low:
        return 1e3
    if '(ms)' in low or '(msec)' in low:
        return 1e6
    if '(s)' in low or '(sec)' in low:
        return 1e9
    return 1.0


def is_copy_name(name):
    low = name.lower()
    return 'memcpy' in low or 'memset' in low


def kernel_category(name, is_copy=False):
    low = name.lower()
    if is_copy or is_copy_name(name):
        return 'copy_memset'
    if '_short_attention_kernel' in low:
        return 'short_attention'
    for category, words in CATEGORY_WORDS:
        for word in words:
            if word in low:
                return category
    return 'other'


def mean_or_none(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return sum(values) / len(values)


# --------------------------------------------------------------------------------------------------
# nsys CSV loading
# --------------------------------------------------------------------------------------------------

def load_gpu_trace(path):
    """GPU trace rows: dicts with name, start, end, dur (ns) and is_copy, sorted by start."""
    rows = read_csv_dicts(path)
    if not rows:
        return []
    fields = list(rows[0].keys())
    start_col = find_col(fields, 'start')
    dur_col = find_col(fields, 'duration')
    name_col = find_col(fields, 'name', 'kernel')
    if start_col is None or dur_col is None or name_col is None:
        print(f'WARNING: {path.name}: missing start/duration/name columns in {fields}', file=sys.stderr)
        return []
    start_scale = ns_scale(start_col)
    dur_scale = ns_scale(dur_col)
    out = []
    for row in rows:
        start = to_float(row.get(start_col))
        dur = to_float(row.get(dur_col))
        if start is None or dur is None:
            continue
        name = (row.get(name_col) or '').strip()
        start_ns = start * start_scale
        dur_ns = dur * dur_scale
        out.append(dict(name=name, start=start_ns, end=start_ns + dur_ns, dur=dur_ns, is_copy=is_copy_name(name)))
    out.sort(key=lambda k: k['start'])
    return out


def load_nvtx_ranges(path):
    """NVTX push/pop ranges: dicts with name, start, end (ns, CPU timeline), sorted by start."""
    rows = read_csv_dicts(path)
    if not rows:
        return []
    fields = list(rows[0].keys())
    start_col = find_col(fields, 'start')
    end_col = find_col(fields, 'end')
    dur_col = find_col(fields, 'duration')
    name_col = find_col(fields, 'name', 'range')
    if start_col is None or name_col is None or (end_col is None and dur_col is None):
        print(f'WARNING: {path.name}: missing start/end/name columns in {fields}', file=sys.stderr)
        return []
    out = []
    for row in rows:
        start = to_float(row.get(start_col))
        if start is None:
            continue
        start_ns = start * ns_scale(start_col)
        end_ns = None
        if end_col is not None:
            end = to_float(row.get(end_col))
            if end is not None:
                end_ns = end * ns_scale(end_col)
        if end_ns is None and dur_col is not None:
            dur = to_float(row.get(dur_col))
            if dur is not None:
                end_ns = start_ns + dur * ns_scale(dur_col)
        if end_ns is None:
            continue
        raw_name = (row.get(name_col) or '').strip()
        out.append(dict(name=nvtx_base_name(raw_name), raw_name=raw_name, start=start_ns, end=end_ns))
    out.sort(key=lambda r: r['start'])
    return out


def nvtx_base_name(name):
    """NVTX range name without its domain prefix: ':x' -> 'x', 'domain:x' -> 'x', 'x' -> 'x'.
    nsys exports default-domain ranges with a leading ':'."""
    text = name.strip()
    if ':' in text:
        text = text.split(':', 1)[1]
    return text.strip()


def load_kern_sum(path):
    """cuda_gpu_kern_sum rows: dicts with name, total_ns, instances."""
    rows = read_csv_dicts(path)
    if not rows:
        return []
    fields = list(rows[0].keys())
    total_col = find_col(fields, 'total time')
    count_col = find_col(fields, 'instances', 'count', 'calls')
    name_col = find_col(fields, 'name', 'kernel')
    if total_col is None or count_col is None or name_col is None:
        return []
    out = []
    for row in rows:
        total = to_float(row.get(total_col))
        count = to_float(row.get(count_col))
        if total is None or count is None:
            continue
        out.append(dict(name=(row.get(name_col) or '').strip(), total_ns=total * ns_scale(total_col),
                        instances=int(count)))
    return out


def rows_in_range(rows, nvtx_range):
    """GPU rows whose start falls inside a CPU NVTX range. Valid here because every profiled stage
    synchronizes inside its range, so its GPU work starts and ends within it."""
    out = []
    for row in rows:
        if nvtx_range['start'] <= row['start'] <= nvtx_range['end']:
            out.append(row)
    return out


def ranges_named(ranges, name):
    return [r for r in ranges if nvtx_base_name(r['name']) == name]


def request_ranges(ranges):
    return [r for r in ranges if REQUEST_RANGE.match(nvtx_base_name(r['name']))]


# --------------------------------------------------------------------------------------------------
# nsys analysis
# --------------------------------------------------------------------------------------------------

def gap_stats(rows):
    """Span, busy (union of intervals), kernel-sum and gaps for a set of GPU rows."""
    if not rows:
        return None
    rows = sorted(rows, key=lambda k: k['start'])
    first_start = rows[0]['start']
    last_end = max(k['end'] for k in rows)
    busy = 0.0
    block_start = rows[0]['start']
    block_end = rows[0]['end']
    gaps = []
    for row in rows[1:]:
        gaps.append(max(row['start'] - block_end, 0.0))
        if row['start'] > block_end:
            busy += block_end - block_start
            block_start = row['start']
            block_end = row['end']
        else:
            block_end = max(block_end, row['end'])
    busy += block_end - block_start
    kernels = [k for k in rows if not k['is_copy']]
    return dict(span_ns=last_end - first_start, busy_ns=busy, sum_ns=sum(k['dur'] for k in rows),
                n_kernels=len(kernels), n_copies=len(rows) - len(kernels), gaps_ns=gaps)


def analyze_gaps(rows, ranges):
    """Graph-replay gap analysis inside search_replay ranges (or search ranges, or the whole capture)."""
    scope = 'whole capture'
    chosen = []
    for range_name in ('search_replay', 'search'):
        chosen = ranges_named(ranges, range_name)
        if chosen:
            scope = range_name
            break
    per_range = []
    range_ms = []
    if chosen:
        for nvtx_range in chosen:
            stats = gap_stats(rows_in_range(rows, nvtx_range))
            if stats:
                per_range.append(stats)
                range_ms.append((nvtx_range['end'] - nvtx_range['start']) / 1e6)
    else:
        stats = gap_stats(rows)
        if stats:
            per_range.append(stats)
    if not per_range:
        return None
    gaps = []
    for stats in per_range:
        gaps.extend(stats['gaps_ns'])
    span = mean_or_none([s['span_ns'] for s in per_range])
    busy = mean_or_none([s['busy_ns'] for s in per_range])
    total = mean_or_none([s['sum_ns'] for s in per_range])
    n_kernels = mean_or_none([s['n_kernels'] for s in per_range])
    n_rows = mean_or_none([s['n_kernels'] + s['n_copies'] for s in per_range])
    idle = span - busy
    big_gaps = [g for g in gaps if g > 5e3]
    return dict(
        scope=scope,
        ranges=len(per_range),
        nvtx_range_ms=mean_or_none(range_ms),
        span_ms=span / 1e6,
        kernel_sum_ms=total / 1e6,
        busy_ms=busy / 1e6,
        idle_ms=idle / 1e6,
        idle_share=(idle / span) if span else None,
        kernels=n_kernels,
        mean_kernel_us=(total / n_rows / 1e3) if n_rows else None,
        mean_gap_us=(sum(gaps) / len(gaps) / 1e3) if gaps else None,
        share_gaps_over_5us=(len(big_gaps) / len(gaps)) if gaps else None,
    )


def analyze_categories(rows, n_requests, batch_size=1):
    """Kernel categories per (batched) request; batch_size > 1 adds ms_per_planning_request (= / R)."""
    totals = {}
    for category in CATEGORY_ORDER:
        totals[category] = dict(count=0, ns=0.0)
    for row in rows:
        category = kernel_category(row['name'], row['is_copy'])
        totals[category]['count'] += 1
        totals[category]['ns'] += row['dur']
    all_ns = sum(t['ns'] for t in totals.values())
    out = {}
    for category in CATEGORY_ORDER:
        count = totals[category]['count']
        ns = totals[category]['ns']
        out[category] = dict(
            count_per_request=count / n_requests,
            ms_per_request=ns / 1e6 / n_requests,
            pct_of_gpu_time=(100.0 * ns / all_ns) if all_ns else 0.0,
            mean_kernel_us=(ns / count / 1e3) if count else None,
        )
        if batch_size > 1:
            out[category]['ms_per_planning_request'] = out[category]['ms_per_request'] / batch_size
    return out


def top_kernels_from_rows(rows, n_requests, limit, batch_size=1):
    by_name = {}
    for row in rows:
        if row['is_copy']:
            continue
        entry = by_name.setdefault(row['name'], dict(count=0, ns=0.0))
        entry['count'] += 1
        entry['ns'] += row['dur']
    return finish_top_kernels(by_name, n_requests, limit, batch_size)


def top_kernels_from_sum(kern_rows, n_requests, limit, batch_size=1):
    by_name = {}
    for row in kern_rows:
        entry = by_name.setdefault(row['name'], dict(count=0, ns=0.0))
        entry['count'] += row['instances']
        entry['ns'] += row['total_ns']
    return finish_top_kernels(by_name, n_requests, limit, batch_size)


def finish_top_kernels(by_name, n_requests, limit, batch_size=1):
    all_ns = sum(e['ns'] for e in by_name.values())
    ordered = sorted(by_name.items(), key=lambda item: item[1]['ns'], reverse=True)
    out = []
    for name, entry in ordered[:limit]:
        rec = dict(
            name=name,
            category=kernel_category(name),
            calls_per_request=entry['count'] / n_requests,
            ms_per_request=entry['ns'] / 1e6 / n_requests,
            pct_of_kernel_time=(100.0 * entry['ns'] / all_ns) if all_ns else 0.0,
            mean_us=entry['ns'] / entry['count'] / 1e3 if entry['count'] else None,
        )
        if batch_size > 1:
            rec['ms_per_planning_request'] = rec['ms_per_request'] / batch_size
        out.append(rec)
    return out


def requests_from_json(results_dir, config, batch_size=1):
    data = load_json(results_dir / batch_file_name(f'profile_nsys_{config}.json', batch_size))
    if not data:
        return None
    if data.get('requests'):
        return int(data['requests'])
    return None


def analyze_nsys_config(results_dir, config, batch_size=1):
    """nsys analysis of one config. batch_size R > 1 reads nsys_<config>_r<R>_*.csv; a 'request' is then one
    batched request (R planning requests)."""
    prefix = f'nsys_{config}{batch_tail(batch_size)}'
    trace_path = results_dir / f'{prefix}_cuda_gpu_trace.csv'
    pushpop_path = results_dir / f'{prefix}_nvtx_pushpop_trace.csv'
    kern_path = results_dir / f'{prefix}_cuda_gpu_kern_sum.csv'
    rows = load_gpu_trace(trace_path) if trace_path.exists() else []
    ranges = load_nvtx_ranges(pushpop_path) if pushpop_path.exists() else []
    requests = request_ranges(ranges)
    if requests and rows:
        selected = []
        for nvtx_range in requests:
            selected.extend(rows_in_range(rows, nvtx_range))
        n_requests = len(requests)
        request_source = 'nvtx request ranges'
    else:
        selected = rows
        json_requests = requests_from_json(results_dir, config, batch_size)
        if json_requests:
            n_requests = json_requests
            request_source = 'profile_nsys json'
        else:
            n_requests = 1
            request_source = 'assumed 1'
    out = dict(config=config, requests=n_requests, request_source=request_source,
               nvtx_available=bool(ranges), trace_rows=len(rows), categories=None, gaps=None, top_kernels=[])
    if batch_size > 1:
        out['batch_size'] = batch_size
        out['planning_requests'] = n_requests * batch_size
    if selected:
        out['categories'] = analyze_categories(selected, n_requests, batch_size)
        out['top_kernels'] = top_kernels_from_rows(selected, n_requests, TOP_KERNELS, batch_size)
        out['gaps'] = analyze_gaps(selected, ranges)
    elif kern_path.exists():
        out['top_kernels'] = top_kernels_from_sum(load_kern_sum(kern_path), n_requests, TOP_KERNELS, batch_size)
    return out


# --------------------------------------------------------------------------------------------------
# ncu analysis
# --------------------------------------------------------------------------------------------------

def is_units_row(header, row):
    if 'ID' in header:
        cell = row[header.index('ID')].strip()
        return not cell.isdigit()
    return False


def scale_ncu(key, value, unit):
    if value is None:
        return None
    low = (unit or '').strip().lower()
    if key == 'duration_ns':
        return value * TIME_UNITS_NS.get(low, 1.0)
    if key == 'dram_bytes_per_s':
        return value * RATE_UNITS_BYTES.get(low, 1.0)
    return value


def load_ncu_raw(path):
    """ncu raw-page CSV rows: dicts with name plus NCU_METRICS keys (None when missing)."""
    try:
        lines = path.read_text(errors='replace').splitlines()
    except OSError:
        return []
    header_index = None
    for index, line in enumerate(lines):
        if 'Kernel Name' in line:
            header_index = index
            break
    if header_index is None:
        return []
    table = list(csv.reader(lines[header_index:]))
    header = table[0]
    data = table[1:]
    units = None
    if data and is_units_row(header, data[0]):
        units = data[0]
        data = data[1:]
    name_index = header.index('Kernel Name')
    out = []
    for row in data:
        if len(row) < len(header):
            continue
        rec = dict(name=row[name_index].strip())
        for key, metric in NCU_METRICS.items():
            value = None
            if metric in header:
                index = header.index(metric)
                unit = units[index] if units else ''
                value = scale_ncu(key, to_float(row[index]), unit)
            rec[key] = value
        out.append(rec)
    return out


def aggregate_ncu(rows):
    """Duration-weighted metrics over a group of ncu kernel rows."""
    durations = [r['duration_ns'] for r in rows if r['duration_ns'] is not None]
    total_ns = sum(durations)
    out = dict(kernels=len(rows), duration_ns=total_ns,
               mean_duration_us=(total_ns / len(durations) / 1e3) if durations else None)
    for key in NCU_WEIGHTED:
        weight_sum = 0.0
        value_sum = 0.0
        for row in rows:
            if row[key] is not None and row['duration_ns']:
                weight_sum += row['duration_ns']
                value_sum += row[key] * row['duration_ns']
        out[key] = (value_sum / weight_sum) if weight_sum else None
    flop_total = 0.0
    flop_time = 0.0
    for row in rows:
        parts = [row['ffma'], row['fadd'], row['fmul']]
        if None in parts or not row['duration_ns']:
            continue
        flop_total += 2.0 * row['ffma'] + row['fadd'] + row['fmul']
        flop_time += row['duration_ns']
    out['fp32_tflops'] = (flop_total / (flop_time * 1e-9) / 1e12) if flop_time else None
    out['dram_gb_per_s'] = (out['dram_bytes_per_s'] / 1e9) if out['dram_bytes_per_s'] is not None else None
    return out


def base_name(name):
    text = name.strip()
    if text.startswith('void '):
        text = text[5:]
    paren = text.find('(')
    if paren >= 0:
        text = text[:paren]
    return text.strip()


def stem_name(name):
    text = base_name(name)
    angle = text.find('<')
    if angle >= 0:
        text = text[:angle]
    return text.strip()


def function_name(name):
    """Bare function name: the stem without namespaces (at::native::gatherTopK -> gatherTopK)."""
    return stem_name(name).split('::')[-1].strip()


def group_by(rows, key_fn):
    groups = {}
    for row in rows:
        groups.setdefault(key_fn(row['name']), []).append(row)
    return {key: aggregate_ncu(group) for key, group in groups.items()}


def analyze_ncu_config(path):
    rows = load_ncu_raw(path)
    if not rows:
        return None
    by_category = {}
    for row in rows:
        by_category.setdefault(kernel_category(row['name']), []).append(row)
    return dict(
        kernels=len(rows),
        round=aggregate_ncu(rows),
        by_category={key: aggregate_ncu(group) for key, group in by_category.items()},
        exact=group_by(rows, lambda n: n.strip()),
        base=group_by(rows, base_name),
        stem=group_by(rows, stem_name),
        function=group_by(rows, function_name),
    )


def match_ncu(name, ncu):
    """ncu metrics for an nsys kernel name: exact name, then base name (no 'void ', no arguments),
    then template-free stem, then the bare function name."""
    if not ncu:
        return None, None
    keys = [('exact', name.strip()), ('base', base_name(name)), ('stem', stem_name(name)),
            ('function', function_name(name))]
    for level, key in keys:
        if key in ncu[level]:
            return ncu[level][key], level
    return None, None


# --------------------------------------------------------------------------------------------------
# Classification and the components / stages tables
# --------------------------------------------------------------------------------------------------

def classify(evidence):
    """Labels from the documented rules (all that apply), or mixed/low-utilization."""
    labels = []
    if evidence.get('power_limited'):
        labels.append('power/clock-limited')
    idle_share = evidence.get('idle_share')
    mean_us = evidence.get('mean_kernel_us')
    sm_pct = evidence.get('sm_pct')
    dram_pct = evidence.get('dram_pct')
    latency = idle_share is not None and idle_share > 0.25
    if mean_us is not None and sm_pct is not None and mean_us < 10 and sm_pct < 40:
        latency = True
    if latency:
        labels.append('latency/launch-bound')
    if dram_pct is not None and dram_pct >= 60:
        labels.append('memory-bandwidth-bound')
    if sm_pct is not None and sm_pct >= 60:
        labels.append('compute-bound')
    host_share = evidence.get('host_overhead_share')
    if host_share is not None and host_share > 0.20:
        labels.append('CPU/host-bound')
    if evidence.get('is_transfer'):
        labels.append('sync/transfer-bound')
    if not labels:
        return 'mixed/low-utilization'
    return ', '.join(labels)


def device_power_flag(components):
    """True / False from the components run's nvidia-smi summary, None when unknown."""
    if not components:
        return None
    state = components.get('device_state') or {}
    if state.get('skipped') or not state.get('columns'):
        return None
    power = (state['columns'].get('power.draw') or {}).get('mean')
    caps = state.get('power_cap_samples') or 0
    if power is None:
        return caps > 0
    return power >= POWER_LIMIT_W or caps > 0


def amdahl(name, share):
    if share is None or share >= 1:
        return None
    return dict(component=name, share=share, ceiling_x=1.0 / (1.0 - share))


def analyze_components(components, nsys_by_config, ncu_by_config, power_flag, batch_size=1):
    """Request-stage rows per config; batch_size > 1 adds gpu_median_ms_per_planning_request (= / R)."""
    out = {}
    for name, cfg in (components.get('configs') or {}).items():
        stages = cfg.get('stages') or {}
        order = cfg.get('stage_order') or list(stages)
        gaps = (nsys_by_config.get(name) or {}).get('gaps')
        ncu = ncu_by_config.get(name)
        rows = []
        for stage in order:
            st = stages.get(stage)
            if not st:
                continue
            gpu = st.get('gpu_median_ms')
            host = st.get('host_median_ms')
            host_minus_gpu = st.get('host_minus_gpu_median_ms')
            pct = st.get('pct_of_total')
            if stage == 'total':
                label = '—'
            else:
                evidence = dict(is_transfer=stage in ('h2d', 'd2h'))
                if host_minus_gpu is not None and host:
                    evidence['host_overhead_share'] = host_minus_gpu / host
                if pct is not None and pct >= 10:
                    evidence['power_limited'] = power_flag
                if stage in ('search_replay', 'search'):
                    if gaps:
                        evidence['idle_share'] = gaps.get('idle_share')
                        evidence['mean_kernel_us'] = gaps.get('mean_kernel_us')
                    if ncu:
                        evidence['sm_pct'] = ncu['round'].get('sm_pct')
                        evidence['dram_pct'] = ncu['round'].get('dram_pct')
                label = classify(evidence)
            row = dict(stage=stage, gpu_median_ms=gpu, pct_of_total=pct, host_median_ms=host,
                       host_minus_gpu_ms=host_minus_gpu, classification=label)
            if batch_size > 1:
                row['gpu_median_ms_per_planning_request'] = None if gpu is None else gpu / batch_size
                row['host_median_ms_per_planning_request'] = None if host is None else host / batch_size
            rows.append(row)
        candidates = [r for r in rows if r['stage'] != 'total' and r['pct_of_total'] is not None]
        top = None
        if candidates:
            best = max(candidates, key=lambda r: r['pct_of_total'])
            top = amdahl(best['stage'], best['pct_of_total'] / 100.0)
        out[name] = dict(cold_start_ms=cfg.get('cold_start_ms'), plan_check=cfg.get('plan_check_max_abs_diff'),
                         rows=rows, amdahl_top=top, round_replay=cfg.get('round_replay_summary'))
    return out


def classify_categories(nsys_result, ncu, power_flag):
    """Adds a classification to each kernel category and returns the Amdahl ceiling of the top one."""
    categories = nsys_result.get('categories')
    if not categories:
        return None
    for category, rec in categories.items():
        evidence = dict(is_transfer=category == 'copy_memset', mean_kernel_us=rec['mean_kernel_us'])
        if rec['pct_of_gpu_time'] >= 10:
            evidence['power_limited'] = power_flag
        if ncu and category in ncu['by_category']:
            evidence['sm_pct'] = ncu['by_category'][category].get('sm_pct')
            evidence['dram_pct'] = ncu['by_category'][category].get('dram_pct')
        rec['classification'] = classify(evidence) if rec['count_per_request'] else '—'
    best = max(categories.items(), key=lambda item: item[1]['pct_of_gpu_time'])
    return amdahl(best[0], best[1]['pct_of_gpu_time'] / 100.0)


def analyze_stages(stages_data, batch_size=1):
    """Stage rows of one CEM round; batch_size > 1 (R roots per round) adds median_ms_per_planning_request."""
    out = {}
    for name, cfg in (stages_data.get('configs') or {}).items():
        stages = cfg.get('stages') or {}
        order = cfg.get('stage_order') or list(stages)
        total = cfg.get('sum_of_stage_medians_ms')
        if not total:
            total = sum((stages[s].get('median_ms') or 0.0) for s in order if s in stages)
        rows = []
        for stage in order:
            st = stages.get(stage)
            if not st:
                continue
            median = st.get('median_ms')
            gflop = st.get('gflop')
            tflops = None
            pct_peak = None
            if median and gflop is not None:
                tflops = gflop / median  # GFLOP per ms == TFLOP per s
                pct_peak = 100.0 * tflops / FP32_PEAK_TFLOPS
            evidence = {}
            if pct_peak is not None and pct_peak >= 60:
                evidence['sm_pct'] = pct_peak
            row = dict(stage=stage, rows=st.get('rows'), median_ms=median,
                       pct_of_round=(100.0 * median / total) if (median and total) else None,
                       gflop=gflop, tflops=tflops, pct_fp32_peak=pct_peak,
                       classification=classify(evidence))
            if batch_size > 1:
                row['median_ms_per_planning_request'] = None if median is None else median / batch_size
            rows.append(row)
        top = None
        with_pct = [r for r in rows if r['pct_of_round'] is not None]
        if with_pct:
            best = max(with_pct, key=lambda r: r['pct_of_round'])
            top = amdahl(best['stage'], best['pct_of_round'] / 100.0)
        out[name] = dict(
            rows=rows,
            sum_of_stage_medians_ms=total,
            staged_chain_ms=(cfg.get('staged_chain') or {}).get('median_ms'),
            staged_one_graph_ms=(cfg.get('staged_one_graph') or {}).get('median_ms'),
            full_round_fused_ms=(cfg.get('full_round_fused') or {}).get('median_ms'),
            check=cfg.get('check'),
            amdahl_top=top,
        )
        if batch_size > 1:
            fused = out[name]['full_round_fused_ms']
            out[name]['full_round_fused_ms_per_planning_request'] = None if fused is None else fused / batch_size
    return out


def top_kernels_with_ncu(top_kernels, ncu):
    out = []
    for kernel in top_kernels:
        metrics, match = match_ncu(kernel['name'], ncu)
        rec = dict(kernel)
        rec['ncu_match'] = match
        rec['ncu'] = metrics
        out.append(rec)
    return out


# --------------------------------------------------------------------------------------------------
# Markdown output
# --------------------------------------------------------------------------------------------------

def fmt(value, digits=2):
    if value is None:
        return '—'
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    return f'{value:.{digits}f}'


def md_table(headers, rows):
    lines = ['| ' + ' | '.join(headers) + ' |', '|' + '|'.join(['---'] * len(headers)) + '|']
    for row in rows:
        cells = [str(cell).replace('|', '\\|') for cell in row]
        lines.append('| ' + ' | '.join(cells) + ' |')
    return lines


def short_name(name, limit=70):
    if len(name) <= limit:
        return name
    return name[:limit - 3] + '...'


def config_names(*dicts):
    names = []
    for data in dicts:
        for name in data or {}:
            if name not in names:
                names.append(name)
    return names


def render_markdown(report):
    r = report.get('batch_size', 1)
    batched = r > 1
    title = '# Bottleneck table'
    if batched:
        title = f'# Bottleneck table (batch size R = {r})'
    lines = [title, '', f"Results directory: `{report['results_dir']}`", '',
             'Inputs found: ' + (', '.join(f'`{name}`' for name in report['inputs']) or 'none'), '']
    if batched:
        lines.append(f'One batched request serves R = {r} planning requests. "Request" columns are per batched '
                     f'request; "per planning request" columns divide by R = {r}.')
        lines.append('')

    if batched:
        lines += [f'## Batched request stages (components mode, R = {r})', '']
    else:
        lines += ['## B3 request stages (components mode)', '']
    if report['components']:
        lines.append('Every stage synchronizes inside its range, so host minus GPU estimates host overhead; '
                     'the instrumented total is slightly above an uninstrumented request.')
        lines.append('')
        for name, rec in report['components'].items():
            lines.append(f"### {name} (cold start {fmt(rec['cold_start_ms'], 1)} ms)")
            lines.append('')
            table = []
            for row in rec['rows']:
                cells = [row['stage'], fmt(row['gpu_median_ms'], 3)]
                if batched:
                    cells.append(fmt(row.get('gpu_median_ms_per_planning_request'), 3))
                cells += [fmt(row['pct_of_total'], 1), fmt(row['host_median_ms'], 3), fmt(row['host_minus_gpu_ms'], 3),
                          row['classification']]
                table.append(cells)
            headers = ['Stage', 'GPU median ms']
            if batched:
                headers = ['Stage', 'GPU median ms / batched request', 'GPU ms / planning request']
            headers += ['% of total', 'Host median ms', 'Host − GPU ms', 'Classification']
            lines += md_table(headers, table)
            top = rec['amdahl_top']
            request_word = 'batched request' if batched else 'request'
            if top:
                lines.append('')
                lines.append(f"Amdahl: top component `{top['component']}` = {100 * top['share']:.1f}% of the "
                             f"{request_word}; removing it entirely caps the speedup at {top['ceiling_x']:.2f}x.")
            replay = rec.get('round_replay')
            if replay:
                lines.append('')
                lines.append(f"Per-round graph replay: median {fmt(replay['per_round']['median_ms'], 3)} ms "
                             f"x {replay['rounds_per_request']} rounds; sum per request median "
                             f"{fmt(replay['per_request_sum']['median_ms'], 3)} ms.")
            lines.append('')
    else:
        lines += [f"_{batch_file_name('profile_components.json', r)} not found._", '']

    lines += ['## Kernel categories (nsys GPU trace)', '']
    if report['nsys']:
        for name, rec in report['nsys'].items():
            requests_text = f"{rec['requests']} requests"
            if batched:
                requests_text = f"{rec['requests']} batched requests of R = {r}"
            lines.append(f"### {name} ({requests_text}, from {rec['request_source']}; "
                         f"NVTX ranges: {'yes' if rec['nvtx_available'] else 'no'})")
            lines.append('')
            if not rec['categories']:
                lines += ['_No GPU trace rows._', '']
                continue
            table = []
            for category in CATEGORY_ORDER:
                cat = rec['categories'][category]
                cells = [category, fmt(cat['count_per_request'], 1), fmt(cat['ms_per_request'], 3)]
                if batched:
                    cells.append(fmt(cat.get('ms_per_planning_request'), 3))
                cells += [fmt(cat['pct_of_gpu_time'], 1), fmt(cat['mean_kernel_us'], 2),
                          cat.get('classification', '—')]
                table.append(cells)
            headers = ['Category', 'Kernels/request', 'GPU ms/request']
            if batched:
                headers = ['Category', 'Kernels/batched request', 'GPU ms/batched request', 'GPU ms/planning request']
            headers += ['% of GPU time', 'Mean kernel µs', 'Classification']
            lines += md_table(headers, table)
            top = rec.get('amdahl_top_category')
            if top:
                lines.append('')
                lines.append(f"Amdahl: top category `{top['component']}` = {100 * top['share']:.1f}% of GPU "
                             f"time; ceiling {top['ceiling_x']:.2f}x if it cost nothing.")
            lines.append('')

        lines += ['## Graph-replay gaps (nsys)', '']
        table = []
        for name, rec in report['nsys'].items():
            gaps = rec.get('gaps')
            if not gaps:
                continue
            idle_pct = 100 * gaps['idle_share'] if gaps['idle_share'] is not None else None
            big_pct = 100 * gaps['share_gaps_over_5us'] if gaps['share_gaps_over_5us'] is not None else None
            table.append([name, gaps['scope'], gaps['ranges'], fmt(gaps['span_ms'], 3),
                          fmt(gaps['kernel_sum_ms'], 3), fmt(gaps['busy_ms'], 3), fmt(gaps['idle_ms'], 3),
                          fmt(idle_pct, 1), fmt(gaps['kernels'], 0), fmt(gaps['mean_gap_us'], 2), fmt(big_pct, 1)])
        if table:
            lines += md_table(['Config', 'Scope', 'Ranges', 'Span ms', 'Kernel sum ms', 'Busy ms', 'Idle ms',
                               'Idle %', 'Kernels', 'Mean gap µs', 'Gaps > 5 µs %'], table)
        lines.append('')
    else:
        lines += ['_No nsys CSV exports found._', '']

    if batched:
        lines += [f'## One CEM round of R = {r} roots split into stages (stages mode)', '']
    else:
        lines += ['## One CEM round split into stages (stages mode)', '']
    if report['stages']:
        for name, rec in report['stages'].items():
            lines.append(f'### {name}')
            lines.append('')
            table = []
            for row in rec['rows']:
                cells = [row['stage'], row['rows'], fmt(row['median_ms'], 4)]
                if batched:
                    cells.append(fmt(row.get('median_ms_per_planning_request'), 4))
                cells += [fmt(row['pct_of_round'], 1), fmt(row['gflop'], 3), fmt(row['tflops'], 2),
                          fmt(row['pct_fp32_peak'], 1), row['classification']]
                table.append(cells)
            headers = ['Stage', 'Rows', 'Median ms']
            if batched:
                headers = ['Stage', 'Rows (all roots)', 'Median ms (all roots)', 'Median ms / planning request']
            headers += ['% of round', 'GFLOP', 'TFLOP/s', f'% of {FP32_PEAK_TFLOPS} TFLOPS', 'Classification']
            lines += md_table(headers, table)
            lines.append('')
            lines.append(f"Sum of stage medians {fmt(rec['sum_of_stage_medians_ms'], 4)} ms; 7 stage graphs back "
                         f"to back {fmt(rec['staged_chain_ms'], 4)} ms; 7 stages in one graph "
                         f"{fmt(rec['staged_one_graph_ms'], 4)} ms; production fused round "
                         f"{fmt(rec['full_round_fused_ms'], 4)} ms.")
            if batched:
                lines.append(f"Production fused round per planning request (/ R = {r}): "
                             f"{fmt(rec.get('full_round_fused_ms_per_planning_request'), 4)} ms.")
            check = rec.get('check') or {}
            if check:
                vals_rel = check.get('staged_chain_vs_full_round_fused_vals_max_rel')
                rel_text = ''
                if vals_rel is not None:
                    rel_text = f"vals relative {vals_rel:.3g} "
                lines.append(f"Output check (staged chain vs fused round, tolerance {check.get('tolerance')}): "
                             f"{check.get('staged_chain_vs_full_round_fused_max_abs')} {rel_text}"
                             f"within tolerance: {check.get('staged_chain_within_tolerance')}.")
            top = rec.get('amdahl_top')
            if top:
                lines.append(f"Amdahl: top stage `{top['component']}` = {100 * top['share']:.1f}% of the round; "
                             f"ceiling {top['ceiling_x']:.2f}x.")
            lines.append('')
    else:
        lines += [f"_{batch_file_name('profile_stages.json', r)} not found._", '']

    lines += [f'## Top-{TOP_KERNELS} kernels by GPU time', '']
    any_top = False
    for name, rec in report['nsys'].items():
        kernels = report['top_kernels'].get(name) or []
        if not kernels:
            continue
        any_top = True
        has_ncu = name in report['ncu_configs']
        lines.append(f"### {name} (ncu metrics: {'yes' if has_ncu else 'no'})")
        lines.append('')
        table = []
        for index, kernel in enumerate(kernels, 1):
            ncu = kernel.get('ncu') or {}
            cells = [index, short_name(kernel['name']), kernel['category'],
                     fmt(kernel['calls_per_request'], 1), fmt(kernel['ms_per_request'], 3)]
            if batched:
                cells.append(fmt(kernel.get('ms_per_planning_request'), 3))
            cells += [fmt(kernel['pct_of_kernel_time'], 1), fmt(kernel['mean_us'], 2),
                      fmt(ncu.get('dram_pct'), 1), fmt(ncu.get('sm_pct'), 1), fmt(ncu.get('occupancy_pct'), 1),
                      fmt(ncu.get('l2_hit_pct'), 1), fmt(ncu.get('dram_gb_per_s'), 1),
                      fmt(ncu.get('fp32_tflops'), 2)]
            table.append(cells)
        headers = ['#', 'Kernel', 'Category', 'Calls/req', 'ms/req']
        if batched:
            headers = ['#', 'Kernel', 'Category', 'Calls/batched req', 'ms/batched req', 'ms/planning req']
        headers += ['%', 'Mean µs', 'DRAM %', 'SM %', 'Occupancy %', 'L2 hit %', 'DRAM GB/s', 'FP32 TFLOP/s']
        lines += md_table(headers, table)
        lines.append('')
    if not any_top:
        lines += ['_No kernel data._', '']

    if report['ncu_configs']:
        lines += ['## ncu round summary (duration-weighted)', '']
        table = []
        for name, rec in report['ncu_round'].items():
            table.append([name, rec['kernels'], fmt(rec['duration_ns'] / 1e3 if rec['duration_ns'] else None, 1),
                          fmt(rec['dram_pct'], 1), fmt(rec['sm_pct'], 1), fmt(rec['occupancy_pct'], 1),
                          fmt(rec['l2_hit_pct'], 1), fmt(rec['dram_gb_per_s'], 1), fmt(rec['fp32_tflops'], 2)])
        lines += md_table(['Config', 'Kernels', 'Sum µs', 'DRAM %', 'SM %', 'Occupancy %', 'L2 hit %',
                           'DRAM GB/s', 'FP32 TFLOP/s'], table)
        lines.append('')

    lines += ['## Device state during the components run', '']
    state = report['device_state']
    if state and not state.get('skipped'):
        table = []
        for column, values in (state.get('columns') or {}).items():
            if values:
                table.append([column, fmt(values['mean'], 1), fmt(values['min'], 1), fmt(values['max'], 1)])
        lines += md_table(['Field', 'Mean', 'Min', 'Max'], table)
        lines.append('')
        lines.append(f"Samples: {state.get('samples')}; power-cap samples (0x4 or 0x80): "
                     f"{state.get('power_cap_samples')}.")
        reasons = state.get('clock_reasons') or {}
        if reasons:
            parts = []
            for value, info in reasons.items():
                decoded = ', '.join(info.get('decoded') or []) or 'none'
                parts.append(f"`{value}` x{info.get('count')} ({decoded})")
            lines.append('Clock event reasons: ' + '; '.join(parts) + '.')
        lines.append('')
    elif state:
        lines += [f"_Skipped: {state.get('reason')}._", '']
    else:
        lines += ['_No device-state data._', '']

    lines += ['## CPU during the components run', '']
    cpu = report['cpu']
    if cpu:
        per_core = cpu.get('per_core_mean_busy_pct')
        per_core_text = ', '.join(fmt(v, 1) for v in per_core) if per_core else '—'
        lines.append(f"Process CPU time / wall time: {fmt(cpu.get('process_cpu_over_wall'), 2)} cores; "
                     f"per-core mean busy %: {per_core_text}; busiest core mean: "
                     f"{fmt(cpu.get('max_core_mean_busy_pct'), 1)}%; samples: {cpu.get('sample_count')}.")
        lines.append('')
    else:
        lines += ['_No CPU data._', '']

    lines += ['## Classification rules', '']
    lines.append('A row lists every rule that matches; rows without evidence for a rule are not labeled by it.')
    lines.append('')
    for label, text in RULES:
        lines.append(f'- **{label}**: {text}')
    lines.append('- Amdahl ceiling for the top component: 1 / (1 − share).')
    lines.append('')
    lines.append('Kernel categories (case-insensitive name match, first match wins): copy_memset = memcpy/memset '
                 'rows; short_attention = `_short_attention_kernel`; '
                 + '; '.join(f"{category} = {', '.join(words)}" for category, words in CATEGORY_WORDS)
                 + '; everything else = other.')
    lines.append('')
    return '\n'.join(lines)


# --------------------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------------------

def discover_configs(results_dir, prefix, suffixes, batch_size=1):
    """Config names of `prefix`<config>`suffix` files. batch_size R > 1: only '<config>_r<R>' files (the
    '_r<R>' is removed from the name); R = 1: '_r<number>' files are left out."""
    names = []
    tail = batch_tail(batch_size)
    for suffix in suffixes:
        for path in sorted(results_dir.glob(f'{prefix}*{suffix}')):
            name = path.name[len(prefix):-len(suffix)]
            if batch_size == 1:
                if BATCH_NAME.search(name):
                    continue
            else:
                if not name.endswith(tail):
                    continue
                name = name[:-len(tail)]
            if name and name not in names:
                names.append(name)
    return names


def analyze(results_dir, batch_size=1):
    """Analyze one results directory; batch_size R > 1 reads the '_r<R>' files and writes
    bottleneck_table_r<R>.md / .json."""
    results_dir = Path(results_dir)
    inputs = []
    tail = batch_tail(batch_size)
    components_name = batch_file_name('profile_components.json', batch_size)
    stages_name = batch_file_name('profile_stages.json', batch_size)
    components = load_json(results_dir / components_name)
    stages_data = load_json(results_dir / stages_name)
    if components:
        inputs.append(components_name)
    if stages_data:
        inputs.append(stages_name)
    nsys_suffixes = ['_cuda_gpu_trace.csv', '_cuda_gpu_kern_sum.csv', '_nvtx_sum.csv', '_nvtx_pushpop_trace.csv']
    nsys_configs = discover_configs(results_dir, 'nsys_', nsys_suffixes, batch_size)
    ncu_configs = discover_configs(results_dir, 'ncu_', ['_raw.csv'], batch_size)
    for path in sorted(results_dir.glob('nsys_*.csv')) + sorted(results_dir.glob('ncu_*_raw.csv')):
        if csv_batch_size(path.name) == batch_size:
            inputs.append(path.name)

    power_flag = device_power_flag(components)
    ncu_by_config = {}
    for name in ncu_configs:
        result = analyze_ncu_config(results_dir / f'ncu_{name}{tail}_raw.csv')
        if result:
            ncu_by_config[name] = result

    nsys_by_config = {}
    top_kernels = {}
    for name in nsys_configs:
        result = analyze_nsys_config(results_dir, name, batch_size)
        result['amdahl_top_category'] = classify_categories(result, ncu_by_config.get(name), power_flag)
        top_kernels[name] = top_kernels_with_ncu(result.pop('top_kernels'), ncu_by_config.get(name))
        nsys_by_config[name] = result

    components_rows = {}
    if components:
        components_rows = analyze_components(components, nsys_by_config, ncu_by_config, power_flag, batch_size)
    stages_rows = {}
    if stages_data:
        stages_rows = analyze_stages(stages_data, batch_size)
    report = dict(
        results_dir=str(results_dir),
        inputs=inputs,
        power_limited=power_flag,
        components=components_rows,
        nsys=nsys_by_config,
        stages=stages_rows,
        top_kernels=top_kernels,
        ncu_configs=list(ncu_by_config),
        ncu_round={name: rec['round'] for name, rec in ncu_by_config.items()},
        ncu_by_category={name: rec['by_category'] for name, rec in ncu_by_config.items()},
        device_state=(components or {}).get('device_state'),
        cpu=summarize_cpu((components or {}).get('cpu')),
        rules=[dict(label=label, rule=text) for label, text in RULES],
        fp32_peak_tflops=FP32_PEAK_TFLOPS,
        power_limit_w=POWER_LIMIT_W,
    )
    if batch_size > 1:
        report['batch_size'] = batch_size
        report['batch_note'] = (f'One batched request serves R = {batch_size} planning requests: *_per_request and '
                                'request-level numbers are per batched request; *_per_planning_request = / R.')
    (results_dir / f'bottleneck_table{tail}.json').write_text(json.dumps(report, indent=2) + '\n')
    (results_dir / f'bottleneck_table{tail}.md').write_text(render_markdown(report))
    return report


def summarize_cpu(cpu):
    """CPU summary without the raw per-sample lists (those stay in profile_components.json)."""
    if not cpu:
        return None
    out = {}
    for key, value in cpu.items():
        if key != 'samples':
            out[key] = value
    out['sample_count'] = len(cpu.get('samples') or [])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('results_dir', type=Path, help='Iteration results directory.')
    parser.add_argument('--batch-size', type=int, default=1,
                        help="Batch size R of profile_request.py --batch-size R: read the '_r<R>' files and write "
                             'bottleneck_table_r<R>.md / .json (default 1: the single-request files).')
    args = parser.parse_args()
    if not args.results_dir.is_dir():
        parser.error(f'not a directory: {args.results_dir}')
    if args.batch_size < 1:
        parser.error('--batch-size must be >= 1')
    report = analyze(args.results_dir, args.batch_size)
    tail = batch_tail(args.batch_size)
    print(f"Wrote {args.results_dir / f'bottleneck_table{tail}.md'} and bottleneck_table{tail}.json "
          f"(inputs: {', '.join(report['inputs']) or 'none'})")
    return 0


if __name__ == '__main__':
    sys.exit(main())
