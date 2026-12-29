#!/usr/bin/env python3
"""Black-box tests for check-jmh-regression.py using only the Python stdlib."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("check-jmh-regression.py")


def entry(name="example.Benchmark.run", score=100.0, mode="thrpt", unit="ops/s", params=None):
    result = {
        "benchmark": name,
        "mode": mode,
        "primaryMetric": {"score": score, "scoreUnit": unit},
    }
    if params is not None:
        result["params"] = params
    return result


class JmhRegressionCheckerTest(unittest.TestCase):
    def run_checker(self, baseline, current, *args):
        with tempfile.TemporaryDirectory() as directory:
            baseline_path = Path(directory) / "baseline.json"
            current_path = Path(directory) / "current.json"
            baseline_path.write_text(json.dumps(baseline), encoding="utf-8")
            current_path.write_text(json.dumps(current), encoding="utf-8")
            return subprocess.run(
                [sys.executable, str(SCRIPT), str(baseline_path), str(current_path), *args],
                text=True,
                capture_output=True,
                check=False,
            )

    def test_throughput_regression_over_threshold_fails(self):
        result = self.run_checker([entry(score=100)], [entry(score=80)])
        self.assertEqual(result.returncode, 1)
        self.assertIn("REGRESSION", result.stdout)

    def test_latency_regression_over_threshold_fails(self):
        baseline = [entry(score=10, mode="avgt", unit="ms/op")]
        current = [entry(score=12, mode="avgt", unit="ms/op")]
        result = self.run_checker(baseline, current)
        self.assertEqual(result.returncode, 1)
        self.assertIn("+20.00%", result.stdout)

    def test_improvement_and_within_threshold_pass(self):
        result = self.run_checker([entry(score=100)], [entry(score=92)])
        self.assertEqual(result.returncode, 0)

    def test_missing_baseline_benchmark_fails_closed(self):
        result = self.run_checker(
            [entry(), entry(name="example.Other.run")], [entry()]
        )
        self.assertEqual(result.returncode, 1)
        self.assertIn("MISSING", result.stderr)

    def test_new_benchmark_is_reported_without_failing(self):
        result = self.run_checker(
            [entry()], [entry(), entry(name="example.New.run")]
        )
        self.assertEqual(result.returncode, 0)
        self.assertIn("[NEW]", result.stdout)

    def test_parameter_sets_are_matched_independent_of_order(self):
        baseline = [entry(params={"size": 128, "shape": "square"})]
        current = [entry(score=99, params={"shape": "square", "size": 128})]
        result = self.run_checker(baseline, current)
        self.assertEqual(result.returncode, 0)

    def test_mode_or_unit_change_is_invalid(self):
        mode_change = self.run_checker(
            [entry(mode="thrpt")], [entry(mode="avgt", unit="ops/s")]
        )
        self.assertEqual(mode_change.returncode, 2)
        unit_change = self.run_checker(
            [entry()], [entry(unit="items/s")]
        )
        self.assertEqual(unit_change.returncode, 2)

    def test_missing_or_malformed_mode_is_rejected(self):
        for mode in (None, [], "unknown"):
            with self.subTest(mode=mode):
                result = self.run_checker(
                    [entry(mode=mode)], [entry()]
                )
                self.assertEqual(result.returncode, 2)

    def test_duplicate_results_are_rejected(self):
        result = self.run_checker([entry(), entry()], [entry()])
        self.assertEqual(result.returncode, 2)
        self.assertIn("duplicate", result.stderr)

    def test_non_finite_and_non_positive_scores_are_rejected(self):
        for score in (0, -1, float("nan"), float("inf")):
            with self.subTest(score=score):
                result = self.run_checker([entry(score=score)], [entry()])
                self.assertEqual(result.returncode, 2)

    def test_invalid_threshold_is_rejected(self):
        for threshold in ("-0.1", "1", "nan", "inf"):
            with self.subTest(threshold=threshold):
                result = self.run_checker(
                    [entry()], [entry()], "--max-regression", threshold
                )
                self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
