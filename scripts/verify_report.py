"""Recompute the December 16 comparison from the saved measurements. It needs NumPy only, no GPU."""
import csv
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.measurements import outcomes, quality, timing

DATA = ROOT / 'results/dashboard'
cfg = json.loads((ROOT / 'configs/l4.json').read_bytes())
eager, compiled, tree, fp, bf = cfg['configs']
with ZipFile(DATA / 'measurements.zip') as z:
    job = json.loads(z.read('matched.json'))
    records = []
    for filename in ('eager.json', 'quality.json'):
        run = json.loads(z.read(filename))
        np.testing.assert_equal([run['set'], run['episodes'], run['seeds'], run['margin']],
                                ['eval96', cfg['episodes'], cfg['quality_seeds'], cfg['margin']])
        records.extend(run['records'])
    profile = {r['Range']: float(r['Avg (ns)']) for r in csv.DictReader(z.read('nvtx.csv').decode().splitlines())}

for field in ('configs', 'seed', 'warmups', 'repeats'):
    np.testing.assert_equal(job[field], cfg[field])
np.testing.assert_equal(list(job['scenes']), list(map(str, cfg['scenes'])))
with (DATA / 'matched_l4.csv').open(newline='') as f:
    rows = list(csv.DictReader(f))
np.testing.assert_equal([(r['scene'], r['planner']) for r in rows],
                        [(s, name) for s in job['scenes'] for name in cfg['configs']])
for row in rows:
    scene = job['scenes'][row['scene']]
    name, n = row['planner'], cfg['repeats']
    x = {k: np.asarray(v) for k, v in scene['samples_ms'].items()}
    if any(v.shape != (n,) or not np.all(np.isfinite(v) & (v > 0)) for v in x.values()):
        raise ValueError('Invalid sample count or latency')
    idx = np.random.default_rng(20261109).integers(n, size=(10000, n))
    values = [*np.quantile(x[name], [.5, .95]), *timing(x[compiled], x[name], idx),
              *timing(x[tree], x[name], idx)]
    if row['scene'] == '12':
        values.append(scene['cold_start_ms'][name] / 1000)
    np.testing.assert_allclose([float(v) for v in list(row.values())[2:] if v], values, rtol=1e-10)
    if name == bf:
        print(f"Scene {row['scene']}: {values[0]:.2f} ms, {values[2]:.2f}x compiled, {values[5]:.2f}x tree")

scores = {k: outcomes(records, k, cfg) for k in (eager, tree, fp, bf)}
for ref, policy, expected in [
    (eager, fp, [198, 196, 28, 30, -5.90, 4.17]), (tree, fp, [196, 196, 0, 0, 0, 0]),
    (eager, bf, [198, 200, 32, 30, -4.51, 5.56]), (tree, bf, [196, 200, 15, 11, -1.74, 4.51]),
]:
    a, b, gain, loss, low, high = quality(scores[ref], scores[policy])
    np.testing.assert_allclose([a, b, gain, loss, low*100, high*100], expected, atol=.005)
    if low <= -cfg['margin']:
        raise ValueError(f'{policy} missed the quality margin against {ref}')
share = profile[':search'] / profile[':total']
np.testing.assert_equal(round(100 * share, 1), 98.3)
print(f'{len(rows)} timings, 4 paired quality comparisons and {share:.1%} search time verified.')
