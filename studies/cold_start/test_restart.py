"""Tests for the cold-start experiment (restart.py): reusing a saved Inductor / Triton compile cache in a fresh process.

Run from the repo root: python -m unittest discover -s studies/cold_start -p test_restart.py
"""
import json
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import restart


class CacheReplayTest(unittest.TestCase):
    @staticmethod
    def record(pid, first_ms, warm_ms, action):
        fields = {}
        for field in restart.FIELDS:
            value = action if field == 'actions' else 0.0
            fields[field] = dict(values=[value], shape=[1], dtype='float32', sha256=str(value))
        return dict(pid=pid, first_ms=first_ms, outputs={'12': fields}, warm_ms={'12': [warm_ms]},
                    max_abs_diff_across_repetitions={f: 0.0 for f in restart.FIELDS})

    def test_full_report_and_changed_clean_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            stages = {}
            for index, arm in enumerate(restart.ARMS):
                stages[arm] = {'status': 'completed'}
                first = 1000.0 if 'restored' in arm else 4000.0
                restart.save(folder/(arm+'.json'), self.record(index+1, first, 57.0, 1.0))
            restart.save(folder/'progress.json', {'stages': stages})
            self.assertTrue(restart.summarize(folder)['met_all_prespecified_checks'])
            record = self.record(5, 4000, 60, 0.5)
            restart.save(folder/'clean_2.json', record)
            report = restart.summarize(folder)
            self.assertTrue(report['checks']['unchanged_outputs_vs_cache_producer'])
            self.assertFalse(report['checks']['unchanged_outputs_vs_clean'])
            self.assertFalse(report['checks']['warm_medians_within_three_percent'])
            self.assertAlmostEqual(report['candidate_paired_restarts']['2']['scenes']['12']['output_max_abs_diff']['actions'], .5)
            self.assertFalse(json.loads((folder/'summary.json').read_text())['met_all_prespecified_checks'])

    def test_partial_report_has_no_success_claim(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            restart.save(folder/'progress.json', {'stages': {'primer': {'status': 'running'}}})
            self.assertNotIn('met_all_prespecified_checks', restart.summarize(folder))

    def test_readme_invocation_parses(self):
        readme = Path(__file__).with_name('README.md').read_text(encoding='utf8')
        command = next(line for line in readme.splitlines() if line.startswith('python ') and ' run ' in line)
        with patch.object(sys, 'argv', shlex.split(command)[1:]), patch.object(restart, 'run', return_value=0) as run:
            self.assertEqual(restart.main(), 0)
        self.assertEqual(run.call_args.args[2:], (1680, 25, 420))

    def test_independent_children_receive_a_pristine_snapshot_at_one_path(self):
        child_script = """
import json, os, pathlib, sys
cache, out = pathlib.Path(os.environ['TORCHINDUCTOR_CACHE_DIR']), pathlib.Path(sys.argv[1])
previous = (cache/'marker').read_text() if (cache/'marker').exists() else None
(cache/'marker').write_text(out.stem)
record = json.loads(sys.argv[2])
record.update(pid=os.getpid(), cache=str(cache), previous=previous)
out.write_text(json.dumps(record))
"""
        real_run = subprocess.run
        def run_child(command, **kwargs):
            target = command[command.index('--output') + 1]
            record = self.record(0, 1000 if 'restored' in target else 4000, 57, 1)
            return real_run([sys.executable, '-c', child_script, target, json.dumps(record)], **kwargs)
        with tempfile.TemporaryDirectory() as tmp, patch.object(restart.subprocess, 'run', side_effect=run_child):
            directory, caches = Path(tmp)/'results', Path(tmp)/'cache'
            self.assertEqual(restart.run(directory, caches, seconds=120, repetitions=1, parent_if_seconds=0), 0)
            records = [json.loads((directory/(arm+'.json')).read_text()) for arm in restart.ARMS]
            self.assertEqual([r['previous'] for r in records], [None, None, 'primer', 'primer', None])
            self.assertEqual(len({r['cache'] for r in records}), 1)
            self.assertEqual(len({r['pid'] for r in records}), len(restart.ARMS))
            self.assertEqual(list(caches.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
