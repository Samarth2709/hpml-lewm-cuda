"""Step 5b: test the tests. Each mutant is one deliberate bug; the suite must fail on every one."""
import json, sys
import numpy as np
import kernel as K, fixed as F, run_sim as S, tests as T

MUTANTS = [
    ('ew_no_rounding', " + $signed({19'd0, x5[0]});", ";"),
    ('ew_overflow_flag_ignored', "wire        big = |((prod[gl][33:17] ^ {17{p_sg}}) & ew_m);", "wire        big = 1'b0;"),
    ('ew_overflow_mask_off_by_one', "ew_m[mk] = ew_sh <= mk;", "ew_m[mk] = ew_sh < mk;"),
    ('ew_shift_stage_dropped', "wire [25:0] x2 = ew_sh[3] ? x1[33:8] : x1[25:0];", "wire [25:0] x2 = x1[25:0];"),
    ('ew_top_shift_no_sign_extension', "{{14{p_sg}}, x0[35:16]}", "{14'd0, x0[35:16]}"),
    ('matvec_no_rounding', "(rs1 >>> 1) + $signed({48'd0, rs1[0]})", "(rs1 >>> 1)"),
    ('ew_no_positive_saturation', "y_hi ? 16'sd32767 : y_lo", "y_lo"),
    ('matvec_no_positive_saturation', "(yfull > 49'sd32767) ? 16'sd32767 : (yfull", "(yfull"),
    ('matvec_no_negative_saturation', "(yfull < -49'sd32768) ? -16'sd32768 : yfull[15:0]", "yfull[15:0]"),
    ('bias_sign_extension', "$signed({{8{h6[39]}}, h6[39:0]})", "$signed({8'd0, h6[39:0]})"),
    ('header_shift_field', "hsh_cur <= h6[45:40]", "hsh_cur <= {1'b0, h6[44:40]}"),
    ('drop_presubtract', "a_l - (i_presub ? mean_r : 16'sd0)", "a_l"),
    ('mean_rounding', "mprod_r + 44'sd8388608", "mprod_r + 44'sd0"),
    ('sqrt_one_iteration_short', "it <= 6'd24; st <= SQRT", "it <= 6'd23; st <= SQRT"),
    ('divide_one_iteration_short', "it <= 6'd40; ret <= INV3", "it <= 6'd39; ret <= INV3"),
    ('layernorm_shift_off_by_one', "wire [6:0] shc = KSH - {2'b00, e2};", "wire [6:0] shc = KSH - {2'b00, e2} + 7'd1;"),
    ('softmax_max_ignores_third', "(r >= 2'd2 && s2 > m01) ? s2 : m01", "m01"),
    ('softmax_remainder', "18'd32768 - psum", "18'd32767 - psum"),
    ('softmax_clamp', "(dj < -33'sd32768) ? -16'sd32768 : dj[15:0]", "dj[15:0]"),
    ('activation_interp_rounding', "+ 23'sd32;", "+ 23'sd0;"),
    ('activation_high_region', "hi <= idx >= 12'sd512", "hi <= idx >= 12'sd511"),
    ('activation_low_region', "lo <= idx < 0", "lo <= 1'b0"),
    ('accumulator_first_word', "(tfirst[6] ? 48'sd0 : acc) + total", "acc + total"),
    ('drain_too_short_matvec', "parameter integer DR_MV = 13", "parameter integer DR_MV = 8"),
    ('drain_too_short_elementwise', "parameter integer DR_EW = 6", "parameter integer DR_EW = 2"),
    ('broadcast_row_ignored', "if (t1A) ra <= i_abc ? rq_a : rq[gr];", "if (t1A) ra <= rq[gr];"),
    ('dot_uses_own_row', "if (t1B) rb <= is_dot ? rq_j : rq[gr];", "if (t1B) rb <= rq[gr];"),
    ('c_operand_not_delayed', "wire signed [15:0] c_l = rcb[gl*A +: A];", "wire signed [15:0] c_l = rc[gl*A +: A];"),
    ('load_ignores_input_valid', "(iss_needd && !d_valid) ||", "(1'b0) ||"),
    ('packer_word_index', "if (pk_we) pk_widx <= pk_widx + 10'd1;", "if (pk_we) pk_widx <= pk_widx + 10'd2;"),
    ('stall_ignores_weight_valid', "assign en = !((iss_needw && !w_valid) ||", "assign en = !((1'b0) ||"),
    ('stall_ignores_output_ready', "|| (o_valid && !o_ready));", "|| 1'b0);"),
    ('weight_lane_sign', "wire signed [W-1:0] w_l = wq1[gl*W +: W];", "wire [W-1:0] w_l = wq1[gl*W +: W];"),
    ('tree_drops_last_group', "for (ti = 0; ti < L/4; ti = ti + 1) tot_c", "for (ti = 0; ti < L/4 - 1; ti = ti + 1) tot_c"),
    ('exp_table_offset', "fn == 2'd3 ? 12'sd512 : 12'sd256", "fn == 2'd3 ? 12'sd511 : 12'sd256"),
    ('softmax_exp_sum', "esum <= esum + {1'b0, act_out};", "esum <= {1'b0, act_out};"),
    ('score_written_to_wrong_slot', "score_r[i_jrow] <= yfull[31:0];", "score_r[0] <= yfull[31:0];"),
    ('mac_counter', "mac_count <= mac_count + L * R * C;", "mac_count <= mac_count + L * C;"),
    ('mac_counter_ignores_candidates', "mac_count <= mac_count + L * R * C;", "mac_count <= mac_count + L * R;"),
    ('load_ignores_candidate', "&& row == gr && cand == gc;", "&& row == gr;"),
    ('store_always_first_candidate', "assign o_data = rqj_c[t1cand];", "assign o_data = rqj_c[0];"),
    ('store_candidate_not_delayed', "assign o_data = rqj_c[t1cand];", "assign o_data = rqj_c[cand];"),
    ('load_skips_last_candidate', "if (cand_last) begin drain <= 5'd1; st <= S_DRAIN; end", "if (cand == C - 2 || cand_last) begin drain <= 5'd1; st <= S_DRAIN; end"),
]

if __name__ == '__main__':
    W, L = 10, 16
    P, pr, z, a = S.setup(W)
    cs, _ = T.cases(P, pr, z, a, W)
    src = (K.HERE / 'rtl/wm_engine.v').read_text()
    subset = ['real_scenes_dev', 'rollouts_real_and_random_actions', 'random_full_range_weights', 'corner_zero_and_saturated',
              'random_elementwise_shifts', 'candidates_2']
    only = sys.argv[1].split(',') if len(sys.argv) > 1 else None
    rows = []
    for name, old, new in MUTANTS:
        if only and name not in only: continue
        assert src.count(old) == 1, (name, src.count(old))
        mdir = K.HERE / 'build/mut'; mdir.mkdir(parents=True, exist_ok=True)
        (mdir / 'mutant.v').write_text(src.replace(old, new))
        killed_by = None
        for cname in subset:
            prog, calls = cs[cname]
            for stall in (0, 1):
                try:
                    res, _ = S.run_case(P, prog, L, calls[:2] if cname != 'rollouts_real_and_random_actions' else calls[:5], stall=stall, rtl=mdir / 'mutant.v', tag='mut')
                    ok = res['passed']
                except Exception as ex:                      # hang or crash also counts as detected
                    ok = False
                if not ok: killed_by = f"{cname}{'+stall' if stall else ''}"; break
            if killed_by: break
        rows.append({'mutant': name, 'caught': killed_by is not None, 'caught_by': killed_by})
        print(name, 'CAUGHT by ' + killed_by if killed_by else 'SURVIVED', flush=True)
    json.dump({'mutants': len(rows), 'caught': sum(r['caught'] for r in rows), 'rows': rows},
              open(K.HERE / ('results/step5_mutation.json' if not only else 'build/mut_partial.json'), 'w'), indent=1)
    print(sum(r['caught'] for r in rows), 'of', len(rows), 'caught')
