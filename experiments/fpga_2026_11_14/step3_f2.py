"""Step 3 for the candidate-batched engine on the AWS F2 part (AMD VU47P): cycles, time and memory on paper.

Nothing here is a hardware result. Cycle counts are exact (the simulation confirms the formula at small C); the clock
is an ASSUMPTION, swept over a range, because no place and route for this part was run.
Part figures: 9,024 DSP slices, 70.9 Mb block RAM, 270 Mb UltraRAM, 16 GiB HBM; AWS small shell leaves about 88%.
"""
import json, sys
import kernel as K, fixed as F, emit as E, run_sim as S

W = int(sys.argv[1]) if len(sys.argv) > 1 else 10
P, pr, z, a = S.setup(W)
DSP, SHELL, BRAM_MB, URAM_MB = 9024, 0.88, 70.9, 270.0
CANDS, ROUNDS, HORIZON, GPU_S = 300, 30, 5, 0.793
rep = {'W': W, 'part': 'AMD Virtex UltraScale+ HBM VU47P (AWS F2)', 'dsp_usable_after_shell': int(DSP * SHELL),
       'kind': 'paper budget; clock is assumed, not measured', 'gpu_reference_seconds': GPU_S, 'configs': []}
for C, L in ((300, 8), (150, 16), (100, 24), (75, 32), (330, 8)):
    if 64 % L and L != 24: continue
    if L == 24: continue                                   # lanes must divide 64 in this engine
    lay = E.Layout(pr, L)
    cyc = sum(E.op_cycles(o, L, C) for o in pr.ops); mv = sum(E.op_cycles(o, L, C) for o in pr.ops if o['op'] == 'MATVEC')
    passes = -(-CANDS // C); calls = ROUNDS * HORIZON * passes
    ws_bits = sum(o['n'] * (-(-o['k'] // L) + 1) for o in pr.ops if o['op'] == 'MATVEC') * L * W
    row = {'candidates_per_pass': C, 'lanes': L, 'multipliers': C * F.R * L, 'fits_dsp_after_shell': C * F.R * L <= DSP * SHELL,
           'cycles_per_batched_call': cyc, 'matvec_share': round(mv / cyc, 4), 'passes_per_step': passes, 'batched_calls_per_search': calls,
           'cycles_per_search': cyc * calls,
           'activation_memory_megabits_used': round(lay.words * L * 16 * F.R * C / 1e6, 1),
           'activation_memory_megabits_power_of_two_depth': round(lay.depth * L * 16 * F.R * C / 1e6, 1),
           'on_chip_memory_megabits_bram_plus_uram': BRAM_MB + URAM_MB,
           'weight_megabits_resident': round(sum(w.size for w, _, _ in pr.mats.values()) * W / 1e6, 1),
           'weight_stream_gigabytes_per_search': round(ws_bits * calls / 8 / 2 ** 30, 2), 'seconds_per_search': {}, 'vs_gpu': {},
           'weight_stream_gigabytes_per_second': {}}
    for mhz in (150, 200, 250, 300):
        t = cyc * calls / (mhz * 1e6)
        row['seconds_per_search'][mhz] = round(t, 3); row['vs_gpu'][mhz] = round(GPU_S / t, 2)
        row['weight_stream_gigabytes_per_second'][mhz] = round(ws_bits * calls / 8 / 2 ** 30 / t, 2)
    rep['configs'].append(row)
json.dump(rep, open(K.HERE / f'results/step3_f2_budget_W{W}.json', 'w'), indent=1)
for r in rep['configs']:
    print({k: r[k] for k in ('candidates_per_pass', 'lanes', 'multipliers', 'fits_dsp_after_shell', 'cycles_per_batched_call', 'batched_calls_per_search',
                             'activation_memory_megabits_used', 'weight_megabits_resident', 'weight_stream_gigabytes_per_search', 'seconds_per_search', 'vs_gpu')})
