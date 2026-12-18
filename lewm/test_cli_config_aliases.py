"""Exercise the documented config aliases through each CLI's actual argument parser.

Run: cd lewm && python -m pytest test_cli_config_aliases.py -q
"""
import unittest

import evaluate
import benchmark
import profile_request
import throughput


class ConfigAliasTest(unittest.TestCase):
    def test_workflow_resolves_named_configs_before_validating_choices(self):
        ibest = benchmark.resolve_config("fp32_best_latency")
        tbest = benchmark.resolve_config("fp32_best_throughput")
        timing = benchmark.build_parser().parse_args([
            "--configs", "baseline", "fp32_best_latency", "--reference", "fp32_best_latency",
            "--batch-configs", "fp32_best_throughput"])
        self.assertEqual(timing.configs, ["baseline", ibest])
        self.assertEqual(timing.reference, [ibest])
        self.assertEqual(timing.batch_configs, [tbest])
        quality = evaluate.parse_args([
            "--device", "cuda", "--policies", "baseline", "fp32_best_latency", "--batch-size", "8",
            "--batch-policies", "fp32_best_throughput", "--output", "result.json"])
        self.assertEqual(quality.policies, ["baseline", ibest])
        self.assertEqual(quality.batch_policies, [tbest])
        batch = throughput.build_parser().parse_args([
            "--configs", "fp32_best_throughput", "--single-truth", "fp32_best_latency",
            "--output", "result.json"])
        self.assertEqual(batch.configs, [tbest])
        self.assertEqual(batch.single_truth, ibest)
        profile = profile_request.build_parser().parse_args([
            "--configs", "fp32_best_latency", "--output-dir", "profile"])
        self.assertEqual(profile.configs, [ibest])
