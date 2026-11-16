"""Step 8: energy ESTIMATE per predictor call from verified operation counts and published per-operation figures.

Nothing here is a measurement. Per-operation energies are the rough 45 nm figures in Horowitz, "Computing's energy
problem (and what we can do about it)", ISSCC 2014: 8-bit add 0.03 pJ, 32-bit add 0.1 pJ, 8-bit multiply 0.2 pJ,
32-bit multiply 3.1 pJ, on-chip cache access about 10 pJ, external DRAM above 20 pJ per bit. They describe custom
silicon, not an FPGA, whose logic costs several times more and whose static power is not counted here at all.
"""
import json, sys
import kernel as K, fixed as F, emit as E, run_sim as S

W = int(sys.argv[1]) if len(sys.argv) > 1 else 10
L = int(sys.argv[2]) if len(sys.argv) > 2 else 16
P, pr, z, a = S.setup(W)
PJ_MUL8, PJ_MUL32, PJ_ADD32, PJ_SRAM, PJ_DRAM_BIT = 0.2, 3.1, 0.1, 10.0, 20.0
# multiplier energy scaled by partial-product count between the 8x8 and 32x32 figures
mul_pj = lambda a_bits, b_bits: PJ_MUL8 + (PJ_MUL32 - PJ_MUL8) * (a_bits * b_bits - 64) / (1024 - 64)
mv = sum(E.op_macs(o, L) for o in pr.ops if o['op'] == 'MATVEC')
other = sum(E.op_macs(o, L) for o in pr.ops if o['op'] != 'MATVEC')
ws_words = sum(o['n'] * (-(-o['k'] // L) + 1) for o in pr.ops if o['op'] == 'MATVEC')
ws_bits = ws_words * L * W
nw = lambda n: -(-n // L)
reads = sum(nw(o['n']) * (1 + (o['b'][0] == 'vm') + (o['c'] is not None)) for o in pr.ops if o['op'] == 'EW') \
      + sum(nw(o['n']) * (2 if o['op'] == 'DOT' else 1) for o in pr.ops if o['op'] in ('SUM', 'SUMSQ', 'DOT')) \
      + sum(o['n'] * nw(o['k']) for o in pr.ops if o['op'] == 'MATVEC')      # the input vector is re-read for every output row
writes = sum(nw(o['n']) for o in pr.ops if o['op'] in ('EW', 'MATVEC', 'LOAD'))
row_acc = (reads + writes) * F.R
e = {'matvec_multiply_add_uJ': mv * (mul_pj(16, W) + PJ_ADD32) * 1e-6,
     'other_multiply_add_uJ': other * (mul_pj(17, 18) + PJ_ADD32) * 1e-6,
     'row_memory_access_uJ': row_acc * PJ_SRAM * (L * 16 / 32) * 1e-6,      # one 10 pJ access per 32 bits of word
     'weight_stream_from_external_memory_uJ': ws_bits * PJ_DRAM_BIT * 1e-6}
tot = sum(e.values())
rep = {'W': W, 'L': L, 'kind': 'ESTIMATE from published 45 nm per-operation figures; not a measurement; no FPGA static power',
       'source': 'Horowitz, ISSCC 2014, Computing\'s energy problem (and what we can do about it)',
       'counts_per_call': {'matvec_multiplies': mv, 'other_multiplies': other, 'row_memory_word_accesses': row_acc, 'weight_stream_bits': ws_bits},
       'microjoules_per_call': {k: round(v, 1) for k, v in e.items()}, 'total_millijoules_per_call': round(tot / 1e3, 3),
       'share': {k: round(v / tot, 4) for k, v in e.items()},
       'joules_per_native_search_45000_calls': round(tot * 45000 / 1e6, 1)}
json.dump(rep, open(K.HERE / f'results/step8_energy_L{L}W{W}.json', 'w'), indent=1); print(json.dumps(rep, indent=1))
