"""FPGA v2 Step 5b: targeted mutation testing on wm_engine_v2.v — every injected bug must be caught."""
import copy
import json
import sys
import numpy as np
import kernel_v2 as K
import fixed_v2 as F
import run_sim_v2 as S

MUTANTS = [
    ('ew_no_rounding', " + $signed({19'd0, x5[0]});", ";"),
    ('ew_overflow_ignored', "wire        big = |((prod[33:17] ^ {17{p_sg}}) & ew_m);", "wire        big = 1'b0;"),
    ('ew_overflow_mask_off_by_one', "ew_m[mk] = ew_sh <= mk[4:0];", "ew_m[mk] = ew_sh < mk[4:0];"),
    ('ew_shift_stage_dropped', "wire [25:0] x2 = ew_sh[3] ? x1[33:8] : x1[25:0];", "wire [25:0] x2 = x1[25:0];"),
    ('ew_sub_index_wrong', "ew_wd[ew_sub1 * EW_L * 16 +: EW_L * 16] <= ew_y_slice;", "ew_wd[0 +: EW_L * 16] <= ew_y_slice;"),
    ('matvec_no_rounding', "(rs1 >>> 1) + $signed({64'd0, rs1[0]})", "(rs1 >>> 1)"),
    ('matvec_mantissa_dropped', "MANTISSA_SCALE ? (res_ext * mr_ext) : res_ext;", "res_ext;"),
    ('matvec_bias_unsigned', "$signed({{8{h6[39]}}, h6[39:0]})", "$signed({8'd0, h6[39:0]})"),
    ('matvec_pos_sat_dropped', "(yfull > 65'sd32767) ? 16'sd32767 : (yfull", "(yfull"),
    ('matvec_neg_sat_dropped', "(yfull < -65'sd32768) ? -16'sd32768 : yfull[15:0]", "yfull[15:0]"),
    ('ln_presub_dropped', "a_l - (i_presub ? sc_mean : 16'sd0)", "a_l"),
    ('ln_mean_no_round', "mprod_r + 44'sd8388608", "mprod_r + 44'sd0"),
    ('ln_sqrt_short', "it <= 6'd24; st <= SQRT;", "it <= 6'd23; st <= SQRT;"),
    ('softmax_remainder_off', "18'd32768 - psum;", "18'd32767 - psum;"),
    ('softmax_klen_ignored', "(kl_r >= 2'd3 && s2 > m01) ? s2 : m01;", "m01;"),
    ('stall_ignores_w_valid', "assign en      = !((iss_needw && !w_valid) ||", "assign en      = !((1'b0) ||"),
    ('dual_mac_borrow_dropped', "+ $signed({17'd0, p_dsp[17]});", ";"),
    ('candidate_store_mixed', "assign o_data  = rq_c[t1cand];", "assign o_data  = rq_c[0];"),
]


def main():
    P, ranges, pr3, z, a = S.setup(W=8, k_len=3, mantissa_scale=True, a_mv_bits=16)
    pr3_dm = F.compile_step_model(P, ranges, W=8, k_len=3, mantissa_scale=True, a_mv_bits=9)
    pr_ew = copy.copy(pr3)
    pr_ew.ops = [dict(o) for o in pr3.ops]
    rng = np.random.default_rng(77)
    for o in pr_ew.ops:
        if o['op'] == 'EW' and o['sh'] != 'dyn':
            o['sh'] = int(rng.integers(0, 16))
    q = lambda v, fr: F.sat(np.round(v * (1 << fr)).astype(np.int64))
    kv2 = [rng.integers(-5000, 5000, size=(2, 1024), dtype=np.int64) for _ in range(F.DEPTH * 4)]
    kv1 = [arr[:1] for arr in kv2]
    x2 = np.stack([q(z[12, 0], pr3.f['x']), q(z[13, 0], pr3.f['x'])])
    a2 = np.stack([q(a[12, 0], pr3.f['act']), q(a[13, 0], pr3.f['act'])])
    full1 = (rng.integers(-32768, 32768, size=(1, 192), dtype=np.int64),
             rng.integers(-32768, 32768, size=(1, 10), dtype=np.int64), kv1)

    checks = [
        ('k3_C2_stall', pr3, [(x2, a2, kv2)], 1, 0),
        ('dual_mac_C2', pr3_dm, [(x2, a2, kv2)], 0, 1),
        ('random_ew', pr_ew, [full1], 0, 0),
    ]
    src = (K.HERE / 'rtl/wm_engine_v2.v').read_text()
    mdir = K.HERE / 'build/mut_v2'
    mdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, old, new in MUTANTS:
        assert src.count(old) == 1, (name, src.count(old))
        mpath = mdir / 'mutant.v'
        mpath.write_text(src.replace(old, new))
        killed_by = None
        for cname, prog, calls, stall, dm in checks:
            try:
                res, _ = S.run_case(P, prog, 16, calls, EW_L=2, stall=stall, rtl=mpath, tag=f'mut_v2_{cname}', dual_mac=dm)
                ok = res['passed']
            except Exception:
                ok = False
            if not ok:
                killed_by = cname
                break
        rows.append({'mutant': name, 'caught': killed_by is not None, 'caught_by': killed_by})
        print(f"{name:30s} {'CAUGHT by ' + killed_by if killed_by else 'SURVIVED'}", flush=True)
    caught = sum(r['caught'] for r in rows)
    out = {'mutants': len(rows), 'caught': caught, 'all_caught': caught == len(rows), 'rows': rows}
    (K.HERE / 'results/step5_mutation_v2.json').write_text(json.dumps(out, indent=2) + '\n')
    print(f"\nMUTATION SUMMARY: {caught}/{len(rows)} CAUGHT")
    sys.exit(0 if caught == len(rows) else 1)


if __name__ == '__main__':
    main()
