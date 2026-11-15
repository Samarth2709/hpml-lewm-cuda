"""Step 2 task check: full native-budget CEM (300 candidates, 30 elites, 30 rounds, horizon 5) with the
integer model against the float model, same random numbers. Plans are scored by the float model."""
import json, sys, time
import numpy as np
import kernel as K, fixed as F

W = int(sys.argv[1]); scenes = [int(s) for s in sys.argv[2].split(',')]
d = np.load(K.HERE / 'real_latents.npz'); z, a = d['z'].astype(np.float64), d['actions'].astype(np.float64)
_, model = K.load_torch_model()
P = K.fold({k: v.double().numpy() for k, v in model.state_dict().items()})
pr = F.compile_model(P, F.calibrate(P, z[:12], a[:12]), W=W)
icall = F.int_call(P, pr, F.Machine(pr))


def solve(z0, goal, call, seed, n=300, k=30, rounds=30):
    rng = np.random.default_rng(seed)
    mean, std = np.zeros((5, 10)), np.ones((5, 10)); first = None
    for r in range(rounds):
        c = rng.standard_normal((n, 5, 10)) * std + mean; c[0] = mean
        cost = ((K.rollout(P, np.repeat(z0[None], n, 0), c, call=call) - goal) ** 2).sum(-1)
        idx = np.argsort(cost, kind='stable')[:k]
        if first is None: first = set(idx.tolist())
        mean, std = c[idx].mean(0), c[idx].std(0, ddof=1)
    return mean, first, float(cost[idx].mean())


rows = []
for s in scenes:
    t = time.time()
    pf, ef, cf = solve(z[s, 0], z[s, 2], K.predictor_call, 42)
    pi, ei, ci = solve(z[s, 0], z[s, 2], icall, 42)
    both = np.stack((pf, pi)); z0 = np.repeat(z[s:s + 1, 0], 2, 0)
    cost_f = ((K.rollout(P, z0, both) - z[s, 2]) ** 2).sum(-1)            # both plans judged by the float model
    start = float(((z[s, 0] - z[s, 2]) ** 2).sum())
    rows.append({'scene': s, 'start_cost': start, 'float_plan_cost': float(cost_f[0]), 'integer_plan_cost': float(cost_f[1]),
                 'integer_minus_float_as_fraction_of_start': float((cost_f[1] - cost_f[0]) / start),
                 'plan_max_abs_diff': float(np.abs(pf - pi).max()), 'round0_elite_overlap': len(ef & ei) / 30, 'seconds': round(time.time() - t)})
    print(rows[-1], flush=True)
    json.dump({'W': W, 'budget': 'N300 K30 rounds30 horizon5', 'rows': rows}, open(K.HERE / f'results/step2_cem_W{W}.json', 'w'), indent=1)
