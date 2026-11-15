"""Step 3: architecture numbers on paper - cycles per predictor call, memory bits, weight traffic."""
import json, sys
from collections import defaultdict
import kernel as K, fixed as F, emit as E, run_sim as S

W = int(sys.argv[1]) if len(sys.argv) > 1 else 10
P, pr, z, a = S.setup(W)
rep = {'W': W, 'ops': len(pr.ops), 'by_lanes': {}}
for L in (8, 16, 32, 64):
    if L * W < 46: continue
    lay = E.Layout(pr, L); cyc = defaultdict(int)
    for o in pr.ops: cyc[o['op']] += E.op_cycles(o, L)
    total = sum(cyc.values()); ws = sum(o['n'] * (-(-o['k'] // L) + 1) for o in pr.ops if o['op'] == 'MATVEC')
    rep['by_lanes'][L] = {
        'multipliers_lanes_x_rows': L * F.R, 'cycles_per_call': total, 'cycles_by_op': dict(cyc),
        'matvec_share': round(cyc['MATVEC'] / total, 4),
        'ms_per_call_at_50MHz': round(total / 50e3, 3),
        'native_solve_seconds_at_50MHz_45000_calls': round(total * 45000 / 50e6, 1),
        'row_memory_words': lay.words, 'row_memory_depth': lay.depth,
        'row_memory_bits_used_all_rows': lay.words * L * 16 * F.R, 'row_memory_bits_allocated': lay.depth * L * 16 * F.R,
        'program_rom_bits': 1024 * 128, 'activation_table_bits': 4 * 2048 * 32,
        'weight_stream_words_per_call': ws, 'weight_stream_megabytes_per_call': round(ws * L * W / 8 / 2 ** 20, 2)}
json.dump(rep, open(K.HERE / f'results/step3_budget_W{W}.json', 'w'), indent=1)
for L, v in rep['by_lanes'].items():
    print(L, {k: v[k] for k in ('multipliers_lanes_x_rows', 'cycles_per_call', 'matvec_share', 'ms_per_call_at_50MHz',
                                'native_solve_seconds_at_50MHz_45000_calls', 'row_memory_bits_allocated', 'weight_stream_megabytes_per_call')})
