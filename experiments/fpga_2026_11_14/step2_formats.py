"""Step 2: sweep weight width and scaling, scored on planning quantities rather than raw values."""
import json, sys, time
import numpy as np
import kernel as K, fixed as F

d = np.load(K.HERE / 'real_latents.npz'); z, a = d['z'].astype(np.float64), d['actions'].astype(np.float64)
_, model = K.load_torch_model()
P = K.fold({k: v.double().numpy() for k, v in model.state_dict().items()})
ranges = F.calibrate(P, z[:12], a[:12])                  # formats tuned on scenes 0-11 only
goal = z[:, 2]
rng = np.random.default_rng(7)
cands = rng.standard_normal((300, 5, 10)); cands[0] = 0  # one CEM round-0 candidate bank
scenes = list(range(12, 24))                              # scored on scenes the formats never saw


REF = {s: K.rollout(P, np.repeat(z[s:s + 1, 0], 300, 0), cands) for s in scenes}


def score(call):
    out = {'rel_l2': [], 'elite_overlap': [], 'top1_same': [], 'cost_rel_err': [], 'regret': []}
    for s in scenes:
        z0 = np.repeat(z[s:s + 1, 0], 300, 0)
        ref = REF[s]; got = K.rollout(P, z0, cands, call=call)
        cr, cg = ((ref - goal[s]) ** 2).sum(-1), ((got - goal[s]) ** 2).sum(-1)
        er, eg = set(np.argsort(cr)[:30]), set(np.argsort(cg)[:30])
        out['rel_l2'].append(float(np.linalg.norm(got - ref) / np.linalg.norm(ref)))
        out['elite_overlap'].append(len(er & eg) / 30)
        out['top1_same'].append(int(np.argmin(cr) == np.argmin(cg)))
        out['cost_rel_err'].append(float(np.abs(cg - cr).max() / cr.mean()))
        out['regret'].append(float(cr[np.argmin(cg)] / cr.min() - 1))
    return {k: (float(np.mean(v)), float(np.min(v)), float(np.max(v))) for k, v in out.items()}


rows = []
for W in (6, 8, 10, 12):
    for per_row in (True, False):
        pr = F.compile_model(P, ranges, W=W, per_row=per_row)
        t = time.time(); r = score(F.int_call(P, pr, F.Machine(pr)))
        rows.append({'W': W, 'per_row_scale': per_row, **r, 'seconds': round(time.time() - t, 1)})
        print(W, per_row, {k: tuple(round(x, 5) for x in v) for k, v in r.items()}, flush=True)
json.dump({'ranges': ranges, 'formats_W8': F.compile_model(P, ranges, 8).f, 'metric_fields': '(mean, min, max) over 12 held-out scenes, 300 candidates',
           'sweep': rows}, open(K.HERE / 'results/step2_width_sweep.json', 'w'), indent=1)
