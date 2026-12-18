"""Tests for the goal-encoding reuse experiment (run.py): cached goal latents, episode boundaries and selection.

Run from the repo root: python -m pytest -q studies/goal_encoder_reuse/test_search.py
"""
import unittest
from unittest import mock

import torch
import run


class CountingModel:
    def __init__(self):
        self.calls = []

    def encode(self, info):
        x = info["pixels"]
        self.calls.append(len(x))
        return {"emb": x.mean(dim=(2, 3, 4)).unsqueeze(-1)}


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.model = CountingModel()
        self.device = torch.device("cpu")
        self.buffer = torch.empty(2, 1, 3, 2, 2)
        self.frame = torch.ones_like(self.buffer[:1])

    def test_two_updates_and_episode_boundary(self):
        goal = self.frame * 8
        for config in (run.BASE, *run.EDITS, run.COMBINED):
            self.model.calls.clear()
            for scene in range(2):
                goal.fill_(8 + scene)
                episode = run.EpisodeEncoder(self.model, self.device, goal, config, self.buffer)
                for i in range(2):
                    z, target = episode(self.frame * (3 + i))
                    self.assertEqual(z.item(), 3 + i)
                    self.assertEqual(target.item(), 8 + scene)
            self.assertEqual(self.model.calls, [2, 1, 2, 1] if "reuse_goal" in config else [2] * 4)

    def test_combo_must_beat_immediate_parent(self):
        times = {"samples_ms": {run.BASE: [10] * 5, "reuse_goal": [6] * 5, run.COMBINED: [7] * 5}}
        checks = {run.COMBINED: {"passed": True}}
        self.assertTrue(run.gate(times, run.BASE, run.COMBINED, checks)["passed"])
        self.assertFalse(run.gate(times, "reuse_goal", run.COMBINED, checks)["passed"])
        checks[run.COMBINED]["passed"] = False
        self.assertFalse(run.gate(times, run.BASE, run.COMBINED, checks)["passed"])

    def test_stale_goal_rejected(self):
        worker = run.ResidentWorker(self.model, self.device)
        cases = {0: (self.frame, self.frame * 2, self.frame * 3),
                 1: (self.frame, self.frame * 2, self.frame * 9)}
        original = worker.replay
        stale = torch.tensor([[3.]])
        with mock.patch.object(worker, "replay", side_effect=lambda config, frames:
                               [(obs, stale) for obs, _ in original(config, frames)]):
            self.assertFalse(worker.operator_check("reuse_goal", cases)["passed"])

    def test_image_request_delegates_original_latents_and_seed(self):
        model = torch.nn.Linear(1, 1)
        model.encode = self.model.encode
        planner = run.PT.CompiledPrecisionCUDARunner(model, precision="fp32")
        with mock.patch.object(planner, "request_latents", return_value="plan") as search:
            self.assertEqual(planner.request(self.frame * 2, self.frame * 9, 47), "plan")
        z, target, seed = search.call_args.args
        self.assertEqual((z.shape, z.item()), ((1, 1, 1), 2.0))
        self.assertEqual((target.shape, target.item()), ((1, 1), 9.0))
        self.assertEqual(seed, 47)


if __name__ == "__main__":
    unittest.main()
