"""Replace some tuned GEMM decisions with choices from a JSON override file (I42).

A runner built with `choice_overrides=<path>` (or 'env' to read $LEWM_CHOICE_OVERRIDES) tunes as
usual, then replaces the decisions named in the file before torch.compile traces the round.
The file holds choices that won when timed inside the real CEM round rather than in isolation.

File format: a JSON list (or a dict with an 'overrides' list) of entries
    {"family": <family>, "key": {...}, "choice": {...}}
    'lt'       key {m, n, k, has_bias}                   (plain GEMM shape; lt_gemm._CHOICES)
               choice {"backend": "torch"}                (F.linear)
                      {"backend": "cublaslt", "config": {algo_id, tile, stages, splitk, reduction, swizzle, custom}}
                      {"backend": "cublaslt", "index": <exhaustive table index>[, "config": {...}]}
                      {"backend": "cutlass", "kernel": <CUTLASS kernel index>}
    'narrow'   key {m, n, k, has_bias, gelu}             (narrow SIMT site; narrow_gemm._CHOICES)
               choice {"variant": <name>, "splits": S}    (S = 0: the direct kernel)
                      {"variant": null}                   (keep the existing path)
    'partials' key {m, n, k}                             (K-slice partials shape; lt_gemm._PARTIALS)
               choice {"splits": S, "config": {...}}
                      {"splits": 0}                       (keep the existing lt_gemm path)

Overrides cannot bring in anything that would not pass strict FP32 checks:
- The choice must be in this process's candidate list for a shape the runner tuned, and pass the
  tuner's numerical check on both of its random problems (async and w192 variants must also match
  their reference kernel bitwise).
- A narrow variant must be one the narrow tuner marked correct. A site the narrow tuner did not
  tune only accepts the direct kernel of a fitting variant, and only if the dispatch reached it.
- A partials choice must be one of the partials tuner's finalists.
Anything else is ignored with a warning. Overrides are scoped to one build: restore() puts the
original decisions back after graph capture, so later runners in the process never see them.
"""
import json
import os
import warnings

import lt_gemm as LT
import narrow_gemm as NG

ENV = 'LEWM_CHOICE_OVERRIDES'
ENV_OPTION = 'env'
FAMILIES = ('lt', 'narrow', 'partials')
LT_BACKENDS = ('torch', 'cublaslt', 'cutlass')
CHECK_SEEDS = (0, 1)   # the tuners' two random problems
MISSING = object()     # undo value of a decision that did not exist before (restore removes it)


# --------------------------------------------------------------------------------------------------
# Option and file
# --------------------------------------------------------------------------------------------------

def check_option(option):
    """choice_overrides must be None, 'env' or a non-empty path string."""
    if option is None:
        return
    if not isinstance(option, str) or option == '':
        raise ValueError(f"choice_overrides must be None, 'env' or a file path, got {option!r}")


def resolve_path(option):
    """Override file path for an option: None -> None, 'env' -> $LEWM_CHOICE_OVERRIDES, else the option."""
    check_option(option)
    if option is None:
        return None
    if option == ENV_OPTION:
        path = os.environ.get(ENV, '')
        if path == '':
            return None
        return path
    return option


def warn(message):
    """Print the warning (for run logs) and also emit a Python warning (for tests)."""
    print(f'[overrides] WARNING: {message}', flush=True)
    warnings.warn(message, stacklevel=2)


def read_raw_entries(path):
    """The raw entry list of an override file, or ([], reason) when it cannot be used. Returns (entries, reason)."""
    if path is None:
        return [], None
    if not os.path.exists(path):
        return [], f'override file {path} does not exist'
    try:
        with open(path) as handle:
            data = json.load(handle)
    except (OSError, ValueError) as error:
        return [], f'override file {path} is not readable JSON: {error}'
    if isinstance(data, dict):
        data = data.get('overrides')
    if not isinstance(data, list):
        return [], f'override file {path} has no list of overrides'
    return data, None


def as_int(value, name):
    """int(value) for an int (not a bool), else a ValueError naming the field."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f'{name} must be an integer, got {value!r}')
    return value


def as_bool(value, name):
    if not isinstance(value, bool):
        raise ValueError(f'{name} must be true or false, got {value!r}')
    return value


def parse_config(config):
    """A cuBLASLt configuration dict with exactly the lt_gemm.CONFIG_FIELDS (ints)."""
    if not isinstance(config, dict):
        raise ValueError(f'config must be a dict, got {config!r}')
    if sorted(config) != sorted(LT.CONFIG_FIELDS):
        raise ValueError(f'config must have the fields {LT.CONFIG_FIELDS}, got {sorted(config)}')
    out = {}
    for field in LT.CONFIG_FIELDS:
        out[field] = as_int(config[field], f'config.{field}')
    return out


def parse_shape_key(key, with_gelu):
    """{m, n, k, has_bias[, gelu]} with positive ints and bools."""
    if not isinstance(key, dict):
        raise ValueError(f'key must be a dict, got {key!r}')
    out = {}
    for name in ('m', 'n', 'k'):
        value = as_int(key.get(name), f'key.{name}')
        if value <= 0:
            raise ValueError(f'key.{name} must be positive, got {value}')
        out[name] = value
    out['has_bias'] = as_bool(key.get('has_bias'), 'key.has_bias')
    if with_gelu:
        out['gelu'] = as_bool(key.get('gelu', False), 'key.gelu')
        if out['gelu'] and not out['has_bias']:
            raise ValueError('a GELU shape needs a bias')
    elif key.get('gelu', False):
        raise ValueError('lt overrides are for plain shapes (no GELU)')
    return out


def parse_lt(key, choice):
    key = parse_shape_key(key, with_gelu=False)
    backend = choice.get('backend')
    if backend not in LT_BACKENDS:
        raise ValueError(f'choice.backend must be one of {LT_BACKENDS}, got {backend!r}')
    out = dict(backend=backend)
    if backend == 'cublaslt':
        has_config = choice.get('config') is not None
        has_index = choice.get('index') is not None
        if not has_config and not has_index:
            raise ValueError('a cuBLASLt choice needs a config or an exhaustive table index')
        if has_config:
            out['config'] = parse_config(choice.get('config'))
        if has_index:
            index = as_int(choice.get('index'), 'choice.index')
            if index < 0:
                raise ValueError(f'choice.index must be >= 0, got {index}')
            out['index'] = index
    if backend == 'cutlass':
        kernel = as_int(choice.get('kernel'), 'choice.kernel')
        if kernel < 0:
            raise ValueError(f'choice.kernel must be >= 0, got {kernel}')
        out['kernel'] = kernel
    return key, out


def parse_narrow(key, choice):
    key = parse_shape_key(key, with_gelu=True)
    variant = choice.get('variant')
    if variant is None:
        return key, dict(variant=None, splits=0)
    if variant not in NG.FULL_INDEX_VARIANT_NAMES:
        raise ValueError(f'choice.variant {variant!r} is not a narrow_gemm variant')
    splits = as_int(choice.get('splits', 0), 'choice.splits')
    if splits != 0 and splits not in NG.PARTIAL_SPLITS:
        raise ValueError(f'choice.splits must be 0 or one of {NG.PARTIAL_SPLITS}, got {splits}')
    return key, dict(variant=variant, splits=splits)


def parse_partials(key, choice):
    if not isinstance(key, dict):
        raise ValueError(f'key must be a dict, got {key!r}')
    out_key = {}
    for name in ('m', 'n', 'k'):
        value = as_int(key.get(name), f'key.{name}')
        if value <= 0:
            raise ValueError(f'key.{name} must be positive, got {value}')
        out_key[name] = value
    splits = as_int(choice.get('splits'), 'choice.splits')
    if splits == 0:
        return out_key, dict(splits=0)
    if splits not in LT.PARTIALS_SPLITS:
        raise ValueError(f'choice.splits must be 0 or one of {LT.PARTIALS_SPLITS}, got {splits}')
    return out_key, dict(splits=splits, config=parse_config(choice.get('config')))


def parse_entry(raw):
    """A normalized entry dict(family, key, choice) of a raw file entry; ValueError when it is malformed."""
    if not isinstance(raw, dict):
        raise ValueError(f'an override must be a dict, got {raw!r}')
    family = raw.get('family')
    if family not in FAMILIES:
        raise ValueError(f'family must be one of {FAMILIES}, got {family!r}')
    choice = raw.get('choice')
    if not isinstance(choice, dict):
        raise ValueError(f'choice must be a dict, got {choice!r}')
    if family == 'lt':
        key, choice = parse_lt(raw.get('key'), choice)
    elif family == 'narrow':
        key, choice = parse_narrow(raw.get('key'), choice)
    else:
        key, choice = parse_partials(raw.get('key'), choice)
    return dict(family=family, key=key, choice=choice)


def entry_id(entry):
    """(family, key items): two entries with the same id override the same decision."""
    return entry['family'], tuple(sorted(entry['key'].items()))


def key_label(family, key):
    label = f"M{key['m']}_N{key['n']}_K{key['k']}"
    if family == 'partials':
        return label
    if key['has_bias']:
        label += '_bias'
    else:
        label += '_nobias'
    if key.get('gelu'):
        label += '_gelu'
    return label


def choice_label(family, choice):
    if family == 'lt':
        backend = choice['backend']
        if backend == 'torch':
            return 'F.linear'
        if backend == 'cutlass':
            return f"CUTLASS kernel {choice['kernel']}"
        if 'config' not in choice:
            return f"cuBLASLt #{choice['index']}"
        label = f"cuBLASLt [{LT.config_label(choice['config'])}]"
        if 'index' in choice:
            label += f" #{choice['index']}"
        return label
    if family == 'narrow':
        if choice['variant'] is None:
            return 'existing path (no SIMT kernel)'
        text = choice['variant']
        if choice['splits']:
            text += f" S={choice['splits']}"
        return text
    if choice['splits'] == 0:
        return 'existing lt_gemm path (no partials)'
    return f"partials S={choice['splits']} [{LT.config_label(choice['config'])}]"


def entry_label(entry):
    family = entry['family']
    return f"{family} {key_label(family, entry['key'])} -> {choice_label(family, entry['choice'])}"


def parse_entries(raw_entries):
    """(entries, warnings): the well-formed entries (first one wins on a repeat) and why others were dropped."""
    entries = []
    problems = []
    seen = set()
    for position, raw in enumerate(raw_entries):
        try:
            entry = parse_entry(raw)
        except ValueError as error:
            problems.append(f'override #{position} ignored: {error}')
            continue
        ident = entry_id(entry)
        if ident in seen:
            problems.append(f'override #{position} ignored: {entry_label(entry)} repeats an earlier override')
            continue
        seen.add(ident)
        entries.append(entry)
    return entries, problems


def load_overrides(path):
    """(entries, warnings) of an override file. path None gives no entries and no warning."""
    raw_entries, reason = read_raw_entries(path)
    problems = []
    if reason is not None:
        problems.append(reason)
    entries, parse_problems = parse_entries(raw_entries)
    problems.extend(parse_problems)
    for problem in problems:
        warn(problem)
    return entries, problems


def write_overrides(path, entries, note=None):
    """Write an override file: a dict with 'overrides' (family / key / choice only) and an optional 'note'."""
    rows = []
    for entry in entries:
        rows.append(dict(family=entry['family'], key=dict(entry['key']), choice=dict(entry['choice'])))
    data = dict(overrides=rows)
    if note is not None:
        data['note'] = note
    directory = os.path.dirname(str(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, 'w') as handle:
        json.dump(data, handle, indent=2)
        handle.write('\n')


# --------------------------------------------------------------------------------------------------
# Validation and application (CUDA, inside the runner build's tune / search / backend / async contexts)
# --------------------------------------------------------------------------------------------------

class Refused(Exception):
    """An override that is well formed but not allowed in this runner (the message says why)."""


def lt_shape(key):
    return LT.GemmShape(key['m'], key['n'], key['k'], key['has_bias'], False)


def lt_descriptions(shape, device):
    """The candidate list of the active search mode (what the runner's tuning chose from)."""
    search = LT.active_search()
    if search in LT.EXHAUSTIVE_SEARCHES:
        params = LT.search_params(search, shape)
        descriptions, _, _ = LT.exhaustive_candidates(shape, device, params['max_candidates'], params['max_checks'],
                                                      params['even'])
        return descriptions
    return list(LT.candidates(shape, device))


def checked_on_both_problems(check, shape, device):
    """True when check(problem) holds on the tuners' two random problems."""
    for seed in CHECK_SEEDS:
        problem = LT.check_problem(shape, device, seed)
        if not check(problem):
            return False
    return True


def lt_index(descriptions, choice):
    """Table index of a cuBLASLt choice in this process's search list, or Refused.

    Uses 'index' when given (and checks it matches 'config' if both are given), else looks up 'config'.
    """
    if 'index' in choice:
        description = LT.description_of(descriptions, choice['index'])
        if description is None:
            raise Refused('the exhaustive table index is not in the search list of this process')
        if 'config' in choice and LT.config_of(description) != choice['config']:
            raise Refused('the exhaustive table index has another configuration in this process')
        return choice['index']
    index = LT.find_config(descriptions, choice['config'])
    if index is None:
        raise Refused('the cuBLASLt configuration is not in the search list of this process')
    return index


def lt_target(entry, device):
    """(store, key, value) of an lt override, or Refused."""
    shape = lt_shape(entry['key'])
    key = LT.shape_key(device, shape)
    if key not in LT._CHOICES:
        raise Refused('not a GEMM shape this runner tuned (search / backend set / tune mode)')
    choice = entry['choice']
    if choice['backend'] == 'torch':
        return LT._CHOICES, key, LT.TORCH_DEFAULT
    if choice['backend'] == 'cutlass':
        if 'cutlass' not in LT.active_gemm_backends():
            raise Refused('a CUTLASS kernel, but the runner has no CUTLASS backend')
        index = LT.cutlass_choice_index(choice['kernel'])
        if not checked_on_both_problems(lambda problem: LT.cutlass_passes_check(index, problem), shape, device):
            raise Refused('the CUTLASS kernel fails the numerical check')
        return LT._CHOICES, key, index
    descriptions = lt_descriptions(shape, device)
    index = lt_index(descriptions, choice)
    if not checked_on_both_problems(lambda problem: LT.passes_check(index, problem), shape, device):
        raise Refused('the cuBLASLt configuration fails the numerical check')
    return LT._CHOICES, key, index


def tuned_rows(*decisions):
    """The candidate rows of narrow decisions (dicts with an 'entry' or None)."""
    rows = []
    for decision in decisions:
        if decision is None:
            continue
        entry = decision.get('entry')
        if not isinstance(entry, dict):
            continue
        rows.extend(entry.get('candidates') or [])
    return rows


def tuner_validated(rows, variant, splits):
    """True when a tuner row of this variant and split count passed its checks (ok=True)."""
    for row in rows:
        if row.get('variant') != variant:
            continue
        if int(row.get('splits') or 0) != splits:
            continue
        if row.get('ok'):
            return True
    return False


def narrow_passes(shape, problem, variant, splits):
    """The narrow tuner's check of one candidate on one problem.

    Async variants must also match their sync twin bitwise, and w192 variants their reference kernel.
    """
    error = NG.candidate_error(problem, shape.gelu, variant, splits)
    if not error <= problem[4]:
        return False
    if NG.is_w192_name(variant):
        return NG.w192_bitwise(problem, shape.gelu, variant)
    if NG.variant_by_name(variant) in NG.ASYNC_VARIANTS + NG.DEEP_VARIANTS:
        return NG.twin_bitwise(problem, shape.gelu, variant, splits)
    return True


def shape_tuple(shape):
    """(m, n, k, has_bias, gelu) of a GemmShape."""
    shape = LT.GemmShape(*shape)
    return int(shape.m), int(shape.n), int(shape.k), bool(shape.has_bias), bool(shape.gelu)


def recorded_shapes(sites):
    """Set of shape_tuple for every site in a narrow_gemm.recording() list, tuned or not."""
    shapes = set()
    for shape, _ in sites:
        shapes.add(shape_tuple(shape))
    return shapes


def dispatch_can_run(shape, max_rows):
    """True when the narrow dispatch would ask for a decision of this shape with this narrow_max_rows.

    The shape must be narrow_gemm.eligible. In p4 mode, shapes above WIDE_MAX_ROWS only take tuned
    partials sites, so they are excluded.
    """
    shape = LT.GemmShape(*shape)
    if not NG.eligible(shape, max_rows):
        return False
    if max_rows == NG.P4_MAX_ROWS and shape.m > NG.WIDE_MAX_ROWS:
        return False
    return True


def untuned_simt_candidates(shape, use_async):
    """[(variant name, 0)] allowed at a site the narrow tuner did not tune.

    The direct kernel of every base variant that fits, plus (with use_async) their async twins.
    No partials, wide or deep variants.
    """
    shape = LT.GemmShape(*shape)
    rows = []
    names = []
    for variant in NG.VARIANTS:
        if NG.variant_fits(variant, shape, 1):
            rows.append((variant.name, 0))
            names.append(variant.name)
    if use_async:
        for variant in NG.ASYNC_VARIANTS:
            if NG.async_twin(variant).name in names:
                rows.append((variant.name, 0))
    return rows


def has_lt_decision(shape, device):
    """True when lt_gemm tuned the plain shape (the bias twin of a GELU shape) in the active modes."""
    plain = LT.GemmShape(shape.m, shape.n, shape.k, shape.has_bias, False)
    return LT.shape_key(device, plain) in LT._CHOICES


def untuned_narrow_target(entry, device, max_rows, narrow_sites, shape, key):
    """(store, key, value) of a SIMT kernel for a site the narrow tuner did not tune, or Refused."""
    if narrow_sites is None or shape_tuple(shape) not in narrow_sites:
        raise Refused('not a narrow site this runner tuned')
    choice = entry['choice']
    if choice['variant'] is None:
        # No effect, but accepted so a file can switch off a SIMT kernel an earlier override gave this site.
        return NG._CHOICES, key, dict(variant=None, splits=0, chosen=False, entry=None)
    if not has_lt_decision(shape, device):
        raise Refused('a SIMT kernel for an untuned narrow site needs an lt_gemm site')
    if not dispatch_can_run(shape, max_rows):
        raise Refused('the narrow dispatch cannot run this shape')
    wanted = (choice['variant'], choice['splits'])
    if wanted not in untuned_simt_candidates(shape, NG.active_async()):
        raise Refused('not a direct SIMT kernel that fits this untuned site')
    NG.load_extension()
    for seed in CHECK_SEEDS:
        problem = NG.check_problem(shape, device, seed)
        if not narrow_passes(shape, problem, choice['variant'], choice['splits']):
            raise Refused('the narrow kernel fails the numerical check')
    value = dict(variant=choice['variant'], splits=0, chosen=True, entry=None)
    return NG._CHOICES, key, value


def narrow_target(entry, device, baseline, max_rows, narrow_sites=None):
    """(store, key, value) of a narrow override, or Refused.

    narrow_sites: recorded_shapes of the build's narrow recording (None refuses untuned sites).
    """
    if baseline is None:
        raise Refused('the runner has no narrow SIMT sites (narrow_gemm is off)')
    key_fields = entry['key']
    shape = LT.GemmShape(key_fields['m'], key_fields['n'], key_fields['k'], key_fields['has_bias'],
                         key_fields['gelu'])
    key = NG.choice_key(device, shape, baseline, max_rows=max_rows)
    known = NG._CHOICES.get(key)
    if known is None:
        return untuned_narrow_target(entry, device, max_rows, narrow_sites, shape, key)
    choice = entry['choice']
    if choice['variant'] is None:
        return NG._CHOICES, key, dict(variant=None, splits=0, chosen=False, entry=known.get('entry'))
    # A w192 site keeps its sync and async tuner rows under the usual keys (use_w192=False);
    # its own entry (known) holds the w192 rows.
    sync_key = NG.choice_key(device, shape, baseline, max_rows=max_rows, use_async=False, use_w192=False)
    async_key = NG.choice_key(device, shape, baseline, max_rows=max_rows, use_async=True, use_prefer=False,
                              cold0_site=False, use_w192=False)
    rows = tuned_rows(known, NG._CHOICES.get(sync_key), NG._CHOICES.get(async_key))
    if not tuner_validated(rows, choice['variant'], choice['splits']):
        raise Refused('not a candidate the narrow tuner validated for this site')
    NG.load_extension()

    def check(problem):
        return narrow_passes(shape, problem, choice['variant'], choice['splits'])

    for seed in CHECK_SEEDS:
        problem = NG.check_problem(shape, device, seed)
        if not check(problem):
            raise Refused('the narrow kernel fails the numerical check')
    value = dict(variant=choice['variant'], splits=choice['splits'], chosen=True, entry=known.get('entry'))
    return NG._CHOICES, key, value


def partials_finalist(known, splits, config):
    """True when the partials tuner's entry has this (splits, config) among its finalists."""
    entry = known.get('entry')
    if not isinstance(entry, dict):
        return False
    for row in entry.get('finalists') or []:
        if int(row.get('splits') or 0) != splits:
            continue
        if row.get('config') == config:
            return True
    return False


def partials_target(entry, device):
    """(store, key, value) of a partials override, or Refused."""
    key_fields = entry['key']
    m = key_fields['m']
    n = key_fields['n']
    k = key_fields['k']
    key = LT.partials_key(device, m, n, k)
    known = LT._PARTIALS.get(key)
    if known is None:
        raise Refused('not a partials shape this runner tuned')
    choice = entry['choice']
    if choice['splits'] == 0:
        return LT._PARTIALS, key, dict(splits=0, index=-1, chosen=False, entry=known.get('entry'))
    splits = choice['splits']
    if not partials_finalist(known, splits, choice['config']):
        raise Refused('not one of the partials tuner finalists of this shape')
    tuned = known.get('entry') or {}
    max_candidates = tuned.get('max_candidates', LT.PARTIALS_MAX_CANDIDATES)
    max_checks = tuned.get('max_checks', LT.PARTIALS_MAX_CHECKS)
    shape = LT.GemmShape(m, n, k, True)
    descriptions, _, _ = LT.partials_candidates(shape, splits, device, max_candidates, max_checks)
    index = LT.find_config(descriptions, choice['config'])
    if index is None:
        raise Refused('the partials configuration is not in the partials list of this process')

    def check(problem):
        return LT.partials_check(splits, index, problem)[0]

    if not checked_on_both_problems(check, shape, device):
        raise Refused('the partials configuration fails the numerical check')
    value = dict(splits=splits, index=index, chosen=True, entry=known.get('entry'))
    return LT._PARTIALS, key, value


def target_of(entry, device, baseline, max_rows, narrow_sites=None):
    family = entry['family']
    if family == 'lt':
        return lt_target(entry, device)
    if family == 'narrow':
        return narrow_target(entry, device, baseline, max_rows, narrow_sites)
    return partials_target(entry, device)


def apply_overrides(entries, device, baseline=None, max_rows=NG.MAX_ROWS, narrow_sites=None):
    """Validate and apply every entry in order. Returns (report, undo).

    report = dict(applied=[labels], ignored=[dict(override, reason)]);
    undo = [(store, key, previous value)] for restore().
    baseline / max_rows: the runner's narrow baseline and narrow_max_rows (baseline None: no narrow
    sites). Must run after tuning, inside the runner build's mode contexts, so the keys match.
    """
    applied = []
    ignored = []
    undo = []
    for entry in entries:
        label = entry_label(entry)
        try:
            store, key, value = target_of(entry, device, baseline, max_rows, narrow_sites)
        except Refused as error:
            ignored.append(dict(override=label, reason=str(error)))
            warn(f'{label} ignored: {error}')
            continue
        undo.append((store, key, store.get(key, MISSING)))
        store[key] = value
        applied.append(label)
        print(f'[overrides] applied {label}', flush=True)
    report = dict(applied=applied, ignored=ignored)
    return report, undo


def restore(undo):
    """Undo apply_overrides, last change first. Decisions that did not exist before are removed."""
    for store, key, previous in reversed(undo):
        if previous is MISSING:
            store.pop(key, None)
        else:
            store[key] = previous
