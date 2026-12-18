"""Tests for the CEM round-budget and FP16 experiment (run.py): candidate options, the quality gate and selection.

Run from the repo root: python -m pytest -q studies/precision_budget/test_budget.py
"""
import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest

spec = importlib.util.spec_from_file_location("budget_experiment", Path(__file__).with_name("run.py"))
budget = importlib.util.module_from_spec(spec)
spec.loader.exec_module(budget)


def test_all_candidates_preserve_heads_layout_and_fixed_rounds():
    with patch.dict(budget.B.CONFIGS):
        budget.register_candidates()
        for name, (precision, rounds) in budget.CANDIDATES.items():
            kind, config, layout, _ = budget.B.CONFIGS[name]
            assert kind == "precision_track" and layout == "late"
            assert config["precision"] == precision and config["keep_head_fp32"]
            assert config["min_rounds"] == config["max_rounds"] == rounds
        assert budget.PT.PRECISION_CONFIGS[budget.INCUMBENT]["max_rounds"] == 20


def test_quality_gate_requires_each_episode_seed_once():
    raw = [{"row": r, "seed": s, "policy": p, "success": True}
           for r in range(24) for s in (42, 43) for p in ("before", "after")]
    assert budget.paired_gate(raw, "dev24", "before", "after")["paired_cases"] == 48
    for invalid in (raw[:-1], raw[:-2]+raw[:2]):
        with pytest.raises(ValueError, match="Incomplete or duplicated"):
            budget.paired_gate(invalid, "dev24", "before", "after")


def test_all_scenes_must_improve_with_no_tail_regression():
    base = budget.INCUMBENT
    good = {base:[100.0]*30, "candidate":[80.0]*30}
    bad_tail = {base:[100.0]*30, "candidate":[75.0]*27+[130.0]*3}
    assert budget.timing_gate({"1":good}, "candidate")["passed"]
    assert not budget.timing_gate({"1":good, "5":bad_tail}, "candidate")["passed"]


def test_selection_rejects_lower_success_or_failed_timing():
    def entry(speed, successes, passed):
        return {"timing":{"passed":passed, "scenes":{"1":{"ratio":speed}}},
                "quality":{"variant_successes":successes,"reference_successes":30}}
    rejected = {"fast":entry(2.0,29,True),"slow":entry(1.1,32,False)}
    assert budget.choose(rejected) is None
    assert budget.choose({**rejected,"ok":entry(1.3,30,True)}) == "ok"
