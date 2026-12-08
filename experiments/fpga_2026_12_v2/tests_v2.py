"""FPGA v2 Step 5a: comprehensive Verilator regression suite. Every case must match bit-for-bit and cycle-for-cycle."""
import copy
import json
import sys
import numpy as np
import kernel_v2 as K
import fixed_v2 as F
import emit_v2 as E
import run_sim_v2 as S

q = lambda v, fr: F.sat(np.round(v * (1 << fr)).astype(np.int64))


def make_kv(rng, C, k_len):
    if k_len <= 1:
        return None
    return [rng.integers(-6000, 6000, size=(C, 1024), dtype=np.int64) for _ in range(F.DEPTH * 2 * (k_len - 1))]


def main():
    P, ranges, pr1, z, a = S.setup(W=8, k_len=1, mantissa_scale=True, a_mv_bits=16)
    pr2 = F.compile_step_model(P, ranges, W=8, k_len=2, mantissa_scale=True, a_mv_bits=16)
    pr3 = F.compile_step_model(P, ranges, W=8, k_len=3, mantissa_scale=True, a_mv_bits=16)
    pr3_nopp = F.compile_step_model(P, ranges, W=8, k_len=3, with_pred_proj=False, mantissa_scale=True, a_mv_bits=16)
    pr3_dm = F.compile_step_model(P, ranges, W=8, k_len=3, mantissa_scale=True, a_mv_bits=9)
    pr1_w10 = F.compile_step_model(P, ranges, W=10, k_len=1, mantissa_scale=True, a_mv_bits=16)
    rng = np.random.default_rng(202612)
    full = lambda *s: rng.integers(-32768, 32768, size=s, dtype=np.int64)

    # Random EW shifts case to exercise barrel shifter overflow detector
    pr_ew = copy.copy(pr1)
    pr_ew.ops = [dict(o) for o in pr1.ops]
    for o in pr_ew.ops:
        if o['op'] == 'EW' and o['sh'] != 'dyn':
            o['sh'] = int(rng.integers(0, 16))

    # Random full-range weights, biases, shifts, mantissas
    pr_rw = copy.copy(pr1)
    pr_rw.mats = {}
    for name, (wi, bi, sh, mr) in pr1.mats.items():
        pr_rw.mats[name] = (
            rng.integers(-127, 128, size=wi.shape, dtype=np.int64),
            rng.integers(-2 ** 37, 2 ** 37, size=bi.shape, dtype=np.int64),
            rng.integers(15, 45, size=sh.shape, dtype=np.int64),
            rng.integers(32768, 65536, size=mr.shape, dtype=np.int64),
        )

    real1 = lambda s, C=1: (np.stack([q(z[s + i, 0], pr1.f['x']) for i in range(C)]),
                            np.stack([q(a[s + i, 0], pr1.f['act']) for i in range(C)]))

    suite = [
        ('real_dev_k1_C1', pr1, 16, 2, [real1(0, 1) + (None,), real1(1, 1) + (None,)], 0, 0),
        ('real_heldout_k1_C1_stall', pr1, 16, 2, [real1(12, 1) + (None,), real1(15, 1) + (None,)], 1, 0),
        ('real_k2_C2_stall', pr2, 16, 2, [real1(12, 2) + (make_kv(rng, 2, 2),)], 1, 0),
        ('real_k3_C2_stall', pr3, 16, 2, [real1(14, 2) + (make_kv(rng, 2, 3),)], 1, 0),
        ('no_pred_proj_k3_C1', pr3_nopp, 16, 2, [real1(16, 1) + (make_kv(rng, 1, 3),)], 0, 0),
        ('candidates_4_k3_stall', pr3, 16, 2, [real1(18, 4) + (make_kv(rng, 4, 3),)], 1, 0),
        ('dual_mac_C2_k3_stall', pr3_dm, 16, 2, [real1(12, 2) + (make_kv(rng, 2, 3),)], 1, 1),
        ('dual_mac_C4_k3_stall', pr3_dm, 16, 2, [real1(16, 4) + (make_kv(rng, 4, 3),)], 1, 1),
        ('corner_zero_sat', pr1, 16, 2, [
            (np.zeros((1, 192), dtype=np.int64), np.zeros((1, 10), dtype=np.int64), None),
            (np.full((1, 192), 32767, dtype=np.int64), np.full((1, 10), 32767, dtype=np.int64), None),
            (np.full((1, 192), -32768, dtype=np.int64), np.full((1, 10), -32768, dtype=np.int64), None),
        ], 0, 0),
        ('random_full_states_C2', pr1, 16, 2, [(full(2, 192), full(2, 10), None)], 1, 0),
        ('random_ew_shifts', pr_ew, 16, 2, [(full(1, 192), full(1, 10), None)], 0, 0),
        ('random_weights_mantissa_stall', pr_rw, 16, 2, [(full(1, 192), full(1, 10), None)], 1, 0),
        ('w10_L16_EW4_C1', pr1_w10, 16, 4, [real1(13, 1) + (None,)], 0, 0),
        ('L8_EW2_C2_k1', pr1, 8, 2, [real1(14, 2) + (None,)], 0, 0),
        ('L64_EW4_DUALMAC_C2_k3_stall', pr3_dm, 64, 4, [real1(12, 2) + (make_kv(rng, 2, 3),)], 1, 1),
    ]

    results = []
    for name, prog, L, EW_L, calls, stall, dm in suite:
        res, _ = S.run_case(P, prog, L, calls, EW_L=EW_L, stall=stall,
                            tag=f'reg_{name}', dual_mac=dm)
        res['case'] = name
        results.append(res)
        print(f"{name:32s} {'PASS' if res['passed'] else 'FAIL'}  cyc={res['cycles_per_call']}  sim={res['sim_seconds']}s  {res['first_mismatch'] or ''}", flush=True)

    all_ok = all(r['passed'] for r in results)
    out = {'all_passed': all_ok, 'total_cases': len(results), 'passed_cases': sum(r['passed'] for r in results), 'results': results}
    (K.HERE / 'results/step5_regression_v2.json').write_text(json.dumps(out, indent=2) + '\n')
    print(f"\nREGRESSION SUMMARY: {out['passed_cases']}/{out['total_cases']} PASSED")
    sys.exit(0 if all_ok else 1)


if __name__ == '__main__':
    main()
