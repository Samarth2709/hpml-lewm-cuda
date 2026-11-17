"""Step 5: regression suite. Every case must match the reference bit for bit, cycle for cycle."""
import copy, json, sys, time
import numpy as np
import kernel as K, fixed as F, emit as E, run_sim as S

q = lambda v, fr: F.sat(np.round(v * (1 << fr)).astype(np.int64))


def rollout_calls(P, pr, z0, actions):
    """The exact integer inputs of the 5 predictor calls of one planning rollout (history 1,2,3,3,3)."""
    calls, mach = [], F.Machine(pr)
    base = F.int_call(P, pr, mach)

    def rec(P_, x, a):
        xi = np.zeros((F.R, F.D), dtype=np.int64); ai = np.zeros((F.R, 10), dtype=np.int64)
        xi[:x.shape[1]] = q(x[0], pr.f['x']); ai[:a.shape[1]] = q(a[0], pr.f['act'])
        calls.append((xi, ai))
        return base(P_, x, a)
    final = K.rollout(P, z0[None], actions[None], call=rec)
    return calls, q(final[0], pr.f['out'])


def cases(P, pr, z, a, W):
    rng = np.random.default_rng(2026)
    full = lambda *s: rng.integers(-32768, 32768, size=s, dtype=np.int64)
    out = {}
    out['real_scenes_dev'] = (pr, S.real_calls(P, pr, z, a, 0, 4))
    out['real_scenes_heldout'] = (pr, S.real_calls(P, pr, z, a, 12, 12))            # formats never saw these
    c1, f1 = rollout_calls(P, pr, z[13, 0], a[13]); c2, f2 = rollout_calls(P, pr, z[20, 0], rng.standard_normal((5, 10)))
    out['rollouts_real_and_random_actions'] = (pr, c1 + c2)
    out['random_full_range_states'] = (pr, [(full(F.R, F.D), full(F.R, 10)) for _ in range(4)])
    corner = [(np.zeros((F.R, F.D), dtype=np.int64), np.zeros((F.R, 10), dtype=np.int64)),
              (np.full((F.R, F.D), 32767), np.full((F.R, 10), 32767)),
              (np.full((F.R, F.D), -32768), np.full((F.R, 10), -32768)),
              (np.where(np.arange(F.D) % 2, 32767, -32768)[None].repeat(F.R, 0), np.where(np.arange(10) % 2, -32768, 32767)[None].repeat(F.R, 0))]
    out['corner_zero_and_saturated'] = (pr, corner)
    # random weights over the full signed range, random biases and shifts
    prw = copy.copy(pr); prw.mats = {}
    lim = 1 << (W - 1)
    for name, (wi, bi, sh) in pr.mats.items():
        prw.mats[name] = (rng.integers(-lim, lim, size=wi.shape, dtype=np.int64),
                          rng.integers(-2 ** 38, 2 ** 38, size=bi.shape, dtype=np.int64), rng.integers(0, 41, size=sh.shape, dtype=np.int64))
    out['random_full_range_weights'] = (prw, [(full(F.R, F.D), full(F.R, 10)), S.real_calls(P, pr, z, a, 15, 1)[0]])
    pre = copy.copy(pr); pre.mats = {}
    for name, (wi, bi, sh) in pr.mats.items():                                      # every weight at an extreme
        pre.mats[name] = (np.where(rng.random(wi.shape) < 0.5, -lim, lim - 1), np.where(rng.random(bi.shape) < 0.5, -2 ** 39, 2 ** 39 - 1), sh)
    out['extreme_weights_saturated_inputs'] = (pre, corner[1:3])
    # random elementwise shifts: the real program never pushes an elementwise product past the shifter's 19-bit window,
    # so its overflow flag would otherwise go untested
    prs = copy.copy(pr); prs.ops = [dict(o) for o in pr.ops]
    for o in prs.ops:
        if o['op'] == 'EW' and o['sh'] != 'dyn': o['sh'] = int(rng.integers(0, 16))
    out['random_elementwise_shifts'] = (prs, [(full(F.R, F.D), full(F.R, 10)), S.real_calls(P, pr, z, a, 16, 1)[0]])
    # several candidates sharing every weight read; each candidate gets different inputs
    for C, s0 in ((2, 18), (4, 20)):
        rc = S.real_calls(P, pr, z, a, s0, C)
        out[f'candidates_{C}'] = (pr, [(np.stack([x for x, _ in rc]), np.stack([t for _, t in rc])), (full(C, F.R, F.D), full(C, F.R, 10))])
    return out, (c1, f1)


if __name__ == '__main__':
    W = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    Ls = [int(x) for x in sys.argv[2].split(',')] if len(sys.argv) > 2 else [16]
    P, pr, z, a = S.setup(W)
    cs, (c1, f1) = cases(P, pr, z, a, W)
    results = []
    for L in Ls:
        for name, (prog, calls) in cs.items():
            for stall in ((0, 1) if name in ('real_scenes_dev', 'rollouts_real_and_random_actions', 'random_full_range_weights', 'candidates_2', 'candidates_4') else (0,)):
                res, exp_out = S.run_case(P, prog, L, calls, stall=stall, tag=f'test_L{L}W{W}')
                res['case'] = name
                if name == 'rollouts_real_and_random_actions':
                    # hardware keeps junk in unused rows between calls; the stateless reference must still agree on row T-1
                    res['rollout_final_latent_matches_stateless_model'] = bool(np.array_equal(exp_out[4][0][2], q(exp_out[4][0][2] / 1.0, 0)) and
                                                                               np.array_equal(exp_out[4][0][2], f1))
                results.append(res)
                print(L, name, 'stall' if stall else '', 'PASS' if res['passed'] else 'FAIL', res['first_mismatch'] or '', flush=True)
    ok = all(r['passed'] and r.get('rollout_final_latent_matches_stateless_model', True) for r in results)
    json.dump({'W': W, 'all_passed': ok, 'results': results}, open(K.HERE / f'results/step5_regression_W{W}.json', 'w'), indent=1)
    print('ALL PASSED' if ok else 'FAILURES', len(results), 'runs')
