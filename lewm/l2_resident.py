"""Pack predictor weights into one contiguous FP32 buffer so an L2 access policy window can cover them.

A window covers a single address range. The packers copy the exact FP32 values into one buffer and
make the parameters views into it (param.data = view), so results stay bitwise equal and only the
addresses change. Every group starts at a 256-byte boundary so the views stay aligned for cuBLASLt.

Pack before any CUDA graph captures these parameters: re-pointing a parameter frees its old storage.
cuda_planner packs a private deep copy of the model, so other runners keep the original tensors.

pack_predictor_weights packs all predictor weights (I12). pack_depth0 packs only the Linears depth 0
reads first, up to a MiB budget (I45, I48).
"""
import torch
from torch import nn

KINDS = ('to_qkv', 'mlp1', 'mlp2', 'to_out', 'pred_proj', 'adaln')
DEFAULT_ORDER = KINDS
ALIGN_FLOATS = 64  # 256 bytes


def check_order(order):
    """`order` must name every kind of KINDS exactly once."""
    if sorted(order) != sorted(KINDS):
        raise ValueError(f'l2_resident: order must be a permutation of {KINDS}, got {tuple(order)}')


def align(offset):
    """Round `offset` (floats) up to a multiple of ALIGN_FLOATS."""
    remainder = offset % ALIGN_FLOATS
    if remainder == 0:
        return offset
    return offset + ALIGN_FLOATS - remainder


def require_linear(module, where):
    if not isinstance(module, nn.Linear):
        raise TypeError(f'l2_resident: {where} must be an nn.Linear, got {type(module).__name__}')
    return module


def linear_groups(prefix, linear):
    """[(name, [weight]), (name, [bias])] of one Linear layer (no bias group when it has none)."""
    groups = [(f'{prefix}.weight', [linear.weight])]
    if linear.bias is not None:
        groups.append((f'{prefix}.bias', [linear.bias]))
    return groups


def kind_groups(model, kind):
    """The groups of one kind: (group name, list of parameters placed back to back)."""
    layers = model.predictor.transformer.layers
    groups = []
    if kind == 'to_qkv':
        for i, block in enumerate(layers):
            linear = require_linear(block.attn.to_qkv, f'layer {i} to_qkv')
            groups += linear_groups(f'layers.{i}.attn.to_qkv', linear)
    elif kind == 'mlp1':
        for i, block in enumerate(layers):
            linear = require_linear(block.mlp.net[1], f'layer {i} mlp.net[1]')
            groups += linear_groups(f'layers.{i}.mlp.net.1', linear)
    elif kind == 'mlp2':
        for i, block in enumerate(layers):
            linear = require_linear(block.mlp.net[4], f'layer {i} mlp.net[4]')
            groups += linear_groups(f'layers.{i}.mlp.net.4', linear)
    elif kind == 'to_out':
        for i, block in enumerate(layers):
            linear = require_linear(block.attn.to_out[0], f'layer {i} to_out[0]')
            groups += linear_groups(f'layers.{i}.attn.to_out.0', linear)
    elif kind == 'pred_proj':
        first = require_linear(model.pred_proj.net[0], 'pred_proj.net[0]')
        second = require_linear(model.pred_proj.net[3], 'pred_proj.net[3]')
        groups += linear_groups('pred_proj.net.0', first)
        groups += linear_groups('pred_proj.net.3', second)
    elif kind == 'adaln':
        weights = []
        biases = []
        for i, block in enumerate(layers):
            linear = require_linear(block.adaLN_modulation[1], f'layer {i} adaLN_modulation[1]')
            weights.append(linear.weight)
            biases.append(linear.bias)
        groups.append(('adaln.weight', weights))
        groups.append(('adaln.bias', biases))
    else:
        raise ValueError(f'l2_resident: unknown kind {kind!r}')
    return groups


def plan_layout(model, order=DEFAULT_ORDER):
    """(layout, total floats, parameters): one dict per parameter, in buffer order.

    A layout row: kind, group, name, offset (floats), numel, shape, offset_bytes.
    `parameters` is the matching list of parameter tensors. Nothing is copied here.
    """
    check_order(order)
    layout = []
    parameters = []
    offset = 0
    for kind in order:
        offset = add_groups(layout, parameters, offset, kind, kind_groups(model, kind))
    total = align(offset)
    return layout, total, parameters


def add_groups(layout, parameters, offset, kind, groups):
    """Append the rows of `groups` ((group name, [params]) pairs) starting at `offset` (floats).

    Every group starts at an aligned offset. Returns the offset after the last parameter.
    """
    for group, params in groups:
        offset = align(offset)
        for index, param in enumerate(params):
            name = group
            if len(params) > 1:
                name = f'{group}[{index}]'
            numel = param.numel()
            layout.append(dict(kind=kind, group=group, name=name, offset=offset, numel=numel,
                               shape=list(param.shape), offset_bytes=offset * 4))
            parameters.append(param)
            offset += numel
    return offset


def check_parameters(parameters):
    device = parameters[0].device
    for param in parameters:
        if param.dtype != torch.float32:
            raise TypeError(f'l2_resident: every packed parameter must be FP32, got {param.dtype}')
        if param.device != device:
            raise ValueError(f'l2_resident: parameters on {param.device} and {device}')
    return device


def group_view(buffer, layout, group, rows_width=None):
    """View of a whole group (e.g. 'adaln.weight') of the buffer; [rows, rows_width] if rows_width is given."""
    rows = [row for row in layout if row['group'] == group]
    if not rows:
        raise KeyError(f'l2_resident: no group {group!r} in the layout')
    start = rows[0]['offset']
    numel = 0
    for row in rows:
        numel += row['numel']
    view = buffer[start:start + numel]
    if rows_width is not None:
        view = view.view(numel // rows_width, rows_width)
    return view


def point_tables(tables, buffer, layout):
    """ConditioningTables weight / bias -> views of the packed adaLN groups (bitwise-equal values only)."""
    width = tables.weight.shape[1]
    weight = group_view(buffer, layout, 'adaln.weight', rows_width=width)
    bias = group_view(buffer, layout, 'adaln.bias')
    if not torch.equal(weight, tables.weight) or not torch.equal(bias, tables.bias):
        raise ValueError('l2_resident: the tables do not hold the same adaLN values as the model')
    tables.weight = weight
    tables.bias = bias


def pack_predictor_weights(model, order=DEFAULT_ORDER, tables=None):
    """Copy the predictor weights into one FP32 buffer and make the parameters views into it.

    The buffer is laid out kind by kind in `order`, most re-read weights first, so a window that
    covers only the start of the buffer still holds the most useful weights. The 6 adaLN weights are
    placed back to back, so the concatenated [6*1152, 192] weight of `tables` (an optional
    fast_rollout.ConditioningTables) is one view too. Returns (buffer, layout); see plan_layout.
    """
    layout, total, parameters = plan_layout(model, order)
    buffer = copy_into_buffer(layout, total, parameters)
    if tables is not None:
        point_tables(tables, buffer, layout)
    return buffer, layout


def copy_into_buffer(layout, total, parameters):
    """Return a new zero FP32 buffer of `total` floats with every parameter copied in and re-pointed to it."""
    device = check_parameters(parameters)
    buffer = torch.zeros(total, dtype=torch.float32, device=device)
    with torch.no_grad():
        for row, param in zip(layout, parameters):
            start = row['offset']
            view = buffer[start:start + row['numel']].view(param.shape)
            view.copy_(param.detach())
            param.data = view
    return buffer


def layout_summary(buffer, layout):
    """JSON-ready summary: total bytes, bytes per kind and the first byte of each kind."""
    per_kind = {}
    first_byte = {}
    for row in layout:
        kind = row['kind']
        per_kind[kind] = per_kind.get(kind, 0) + row['numel'] * 4
        if kind not in first_byte:
            first_byte[kind] = row['offset_bytes']
    return dict(buffer_bytes=buffer.numel() * buffer.element_size(), parameters=len(layout),
                bytes_per_kind=per_kind, first_byte_per_kind=first_byte)


# --------------------------------------------------------------------------------------------------
# I45: only the weights depth 0 reads first (a budgeted persisting window)
# --------------------------------------------------------------------------------------------------
#
# Depth 0 starts each round with a cold L2. Keeping only its first-read weights in a small persisting
# budget leaves most of L2 as normal cache for everything else.
#
# Items follow depth-0 program order: per layer to_qkv, to_out, MLP up, MLP down. Each item is a whole
# nn.Linear. The window starts at layer 0's K/V rows (depth 0 skips the Q rows, I20); from layer 1 on
# the Q rows sit inside the window and count against the budget. Items are taken in order until the
# first one that does not fit.

DEPTH0_KINDS = ('to_qkv', 'to_out', 'mlp1', 'mlp2')   # program order inside one layer at depth 0
MIB = 1024 * 1024


def depth0_linears(model):
    """[(kind, layer, name, nn.Linear)] of every predictor layer, in depth-0 program order."""
    layers = model.predictor.transformer.layers
    out = []
    for i, block in enumerate(layers):
        out.append(('to_qkv', i, f'layers.{i}.attn.to_qkv', require_linear(block.attn.to_qkv, f'layer {i} to_qkv')))
        out.append(('to_out', i, f'layers.{i}.attn.to_out.0',
                    require_linear(block.attn.to_out[0], f'layer {i} to_out[0]')))
        out.append(('mlp1', i, f'layers.{i}.mlp.net.1', require_linear(block.mlp.net[1], f'layer {i} mlp.net[1]')))
        out.append(('mlp2', i, f'layers.{i}.mlp.net.4', require_linear(block.mlp.net[4], f'layer {i} mlp.net[4]')))
    return out


def plan_depth0_layout(model):
    """(layout, parameters, items, window_start_bytes) for all depth-0 items. Nothing is copied.

    items: one dict per Linear with kind, layer, name, rows (layout rows up to and including it),
    end_bytes (its aligned end) and window_bytes (what it adds to the window).
    window_start_bytes: the first byte of layer 0's to_qkv K/V rows.
    """
    layout = []
    parameters = []
    items = []
    offset = 0
    for kind, layer, name, linear in depth0_linears(model):
        offset = add_groups(layout, parameters, offset, kind, linear_groups(name, linear))
        end = align(offset)
        items.append(dict(kind=kind, layer=layer, name=name, rows=len(layout), end_bytes=end * 4))
    first = layout[0]   # layer 0's to_qkv weight [3 * inner, dim]
    rows, columns = first['shape']
    if rows % 3 != 0:
        raise ValueError(f'l2_resident: to_qkv must have 3 * inner rows, got {rows}')
    inner = rows // 3
    window_start = first['offset_bytes'] + inner * columns * 4
    previous_end = window_start
    for item in items:
        item['window_bytes'] = item['end_bytes'] - previous_end
        previous_end = item['end_bytes']
    return layout, parameters, items, window_start


def select_by_budget(items, budget_bytes):
    """How many leading items fit in budget_bytes. Stops at the first item that does not fit."""
    total = 0
    count = 0
    for item in items:
        if total + item['window_bytes'] > budget_bytes:
            break
        total += item['window_bytes']
        count += 1
    return count


def budget_bytes(megabytes):
    """l2_persist0's budget in bytes (the L4's persisting maximum is 33 MiB)."""
    return int(megabytes) * MIB


def pack_depth0_weights(model, megabytes):
    """Copy the depth-0 items that fit in `megabytes` MiB into one FP32 buffer (I45).

    Their parameters become views; every other parameter keeps its own storage.
    Returns (buffer, layout, report).
    """
    budget = budget_bytes(megabytes)
    layout, parameters, items, window_start = plan_depth0_layout(model)
    count = select_by_budget(items, budget)
    if count == 0:
        raise ValueError(f'l2_resident: a budget of {megabytes} MiB does not hold the first depth-0 item '
                         f"({items[0]['name']}, {items[0]['window_bytes']} B)")
    last = items[count - 1]
    rows = last['rows']
    total = last['end_bytes'] // 4
    buffer = copy_into_buffer(layout[:rows], total, parameters[:rows])
    selected = []
    for item in items[:count]:
        selected.append(item['name'])
    next_item = None
    if count < len(items):
        next_item = items[count]['name']
    report = dict(budget_bytes=budget, window_start_bytes=window_start, window_bytes=last['end_bytes'] - window_start,
                  buffer_bytes=total * 4, items=count, total_items=len(items), selected=selected,
                  next_item=next_item)
    return buffer, layout[:rows], report


# --------------------------------------------------------------------------------------------------
# I48: the same budget, packed by measured value per MiB (l2_persist0_order='value')
# --------------------------------------------------------------------------------------------------
#
# Linears save different amounts of time per MiB when held in L2. This packing sorts the 24 predictor
# Linears plus pred_proj's two by descending saving per MiB (ties keep program order), then greedily
# takes every item that still fits, skipping ones that do not. The window is the whole new buffer.

DEPTH0_ORDERS = ('program', 'value')
DEFAULT_DEPTH0_ORDER = 'program'

# Measured saving per MiB of window (us per round per MiB) of each depth-0 Linear, by kind and layer.
# Values come from nsys traces with and without each Linear in the window. pred_proj runs once per
# depth, so its kinds have one entry. mlp2 is MLP down, mlp1 is MLP up; pred_proj2 is pred_proj down.
DEPTH0_VALUE_US_PER_MIB = {
    'to_out': (4.8, 4.8, 4.8, 4.8, 4.8, 4.8),
    'mlp2': (4.2, 4.2, 4.2, 4.2, 4.2, 4.2),
    'pred_proj2': (4.1,),
    'to_qkv': (2.5, 2.5, 2.5, 2.5, 2.5, 3.0),
    'pred_proj1': (2.5,),
    'mlp1': (2.1, 2.1, 2.1, 2.1, 2.1, 2.1),
}


def check_depth0_order(order):
    """l2_persist0_order's value: 'program' (I45) or 'value' (I48)."""
    if order not in DEPTH0_ORDERS:
        raise ValueError(f'l2_persist0_order must be one of {DEPTH0_ORDERS}, got {order!r}')


def value_per_mib(kind, layer):
    """The table's saving per MiB (us) of the Linear `kind` of layer `layer`."""
    if kind not in DEPTH0_VALUE_US_PER_MIB:
        raise KeyError(f'l2_resident: no value per MiB for kind {kind!r}')
    values = DEPTH0_VALUE_US_PER_MIB[kind]
    if layer < 0 or layer >= len(values):
        raise KeyError(f'l2_resident: no value per MiB for {kind!r} layer {layer} (the table has {len(values)})')
    return values[layer]


def depth0_value_linears(model):
    """[(kind, layer, name, nn.Linear)]: the 24 predictor Linears, then pred_proj up and down."""
    out = depth0_linears(model)
    first = require_linear(model.pred_proj.net[0], 'pred_proj.net[0]')
    second = require_linear(model.pred_proj.net[3], 'pred_proj.net[3]')
    out.append(('pred_proj1', 0, 'pred_proj.net.0', first))
    out.append(('pred_proj2', 0, 'pred_proj.net.3', second))
    return out


def item_bytes(kind, name, linear):
    """Bytes one Linear (weight and bias, each aligned) takes in the buffer."""
    layout = []
    parameters = []
    end = add_groups(layout, parameters, 0, kind, linear_groups(name, linear))
    return align(end) * 4


def value_sort_key(item):
    """Descending value per MiB; equal values keep depth-0 program order."""
    return (-item['value'], item['program_index'])


def depth0_value_items(model):
    """I48's items sorted by descending value per MiB, one dict per Linear."""
    items = []
    linears = depth0_value_linears(model)
    for index, (kind, layer, name, linear) in enumerate(linears):
        item = dict(kind=kind, layer=layer, name=name, linear=linear, program_index=index)
        item['value'] = value_per_mib(kind, layer)
        item['window_bytes'] = item_bytes(kind, name, linear)
        items.append(item)
    items.sort(key=value_sort_key)
    return items


def select_fitting(items, budget_bytes):
    """Indices of the items taken greedily: items that do not fit are skipped, later ones may still fit."""
    taken = []
    total = 0
    for index, item in enumerate(items):
        if total + item['window_bytes'] > budget_bytes:
            continue
        total += item['window_bytes']
        taken.append(index)
    return taken


def pack_depth0_weights_by_value(model, megabytes):
    """Copy the depth-0 Linears that fit in `megabytes` MiB, by descending value per MiB (I48).

    Returns (buffer, layout, report). The report has pack_depth0_weights' keys plus order, skipped
    and estimated_saving_us. window_start_bytes is 0 because the window is the whole buffer.
    """
    budget = budget_bytes(megabytes)
    items = depth0_value_items(model)
    taken = select_fitting(items, budget)
    if len(taken) == 0:
        raise ValueError(f'l2_resident: a budget of {megabytes} MiB does not hold the most valuable depth-0 item '
                         f"({items[0]['name']}, {items[0]['window_bytes']} B)")
    layout = []
    parameters = []
    offset = 0
    selected = []
    saving = 0.0
    for index in taken:
        item = items[index]
        groups = linear_groups(item['name'], item['linear'])
        offset = add_groups(layout, parameters, offset, item['kind'], groups)
        offset = align(offset)
        selected.append(item['name'])
        saving += item['value'] * item['window_bytes'] / MIB
    skipped = []
    for index, item in enumerate(items):
        if index not in taken:
            skipped.append(item['name'])
    next_item = None
    if skipped:
        next_item = skipped[0]
    total = offset
    buffer = copy_into_buffer(layout, total, parameters)
    report = dict(budget_bytes=budget, window_start_bytes=0, window_bytes=total * 4, buffer_bytes=total * 4,
                  items=len(taken), total_items=len(items), selected=selected, next_item=next_item,
                  order='value', skipped=skipped, estimated_saving_us=saving)
    return buffer, layout, report


def pack_depth0(model, megabytes, order=DEFAULT_DEPTH0_ORDER):
    """Depth-0 packing for l2_persist0: 'program' order (I45) or 'value' order (I48)."""
    check_depth0_order(order)
    if order == 'value':
        return pack_depth0_weights_by_value(model, megabytes)
    return pack_depth0_weights(model, megabytes)
