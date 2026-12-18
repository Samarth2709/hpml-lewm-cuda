"""Regression checks for false acceptance of incomplete or unmatched evidence.

Run from the repo root: python -m pytest -q tools/test_audit_fresh_l4.py
"""
import unittest
from pathlib import Path
from unittest.mock import patch

import audit_fresh_l4 as audit
from audit_fresh_l4 import compare_quality, read, timing
from src.l4_evidence import FOLDER, read_l4


REPO = Path(__file__).resolve().parents[1]


class QualityGateTests(unittest.TestCase):
    def test_published_gate_reproduces_from_measurements(self):
        summary = REPO / FOLDER / "bf16_two_launches.json"
        self.assertEqual(audit.analyze(REPO), read(summary))

    def test_changed_evidence_prevents_certification(self):
        def remove_strict(data):
            data["records"] = [row for row in data["records"] if row["policy"] != "baseline"]

        def reduce_budget(data):
            data["results"][audit.CANDIDATE]["rounds_mean"] = 20

        def change_checkpoint(data):
            data["asset_sha256"]["weights.pt"] = "other checkpoint"

        cases = (
            ("i/hoist_confirmation_quality.json", remove_strict, "Missing same-device"),
            ("n/hoist_development.json", reduce_budget, "30-round"),
            ("i/hoist_confirmation_latency_6.json", lambda d: d.update(seed=47), "seed"),
            ("i/environment.json", change_checkpoint, "identical inputs"),
        )
        for suffix, mutate, message in cases:
            def load(repo, path):
                data = read_l4(repo, path)
                if path.as_posix().endswith(suffix):
                    mutate(data)
                return data

            with self.subTest(file=suffix), patch.object(audit, "read_l4", load):
                with self.assertRaisesRegex(ValueError, message):
                    audit.analyze(REPO)

    def test_duplicate_episode_does_not_replace_missing_case(self):
        ref = [dict(row=r, seed=s, success=True) for r in range(96) for s in (42, 43, 44)]
        with self.assertRaisesRegex(ValueError, "unique"):
            compare_quality(ref, ref[:-1] + ref[:1])

    def test_impossible_reference_latencies_are_rejected(self):
        for samples in ([], [-1.0], [0.0], [float("nan")], [[1.0]]):
            with self.subTest(samples=samples), self.assertRaises(ValueError):
                timing(samples, samples)
        with self.assertRaises(ValueError):
            timing([0.0], [1.0])


if __name__ == "__main__":
    unittest.main()
