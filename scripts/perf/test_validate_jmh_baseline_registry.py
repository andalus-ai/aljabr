"""Tests for the versioned JMH baseline registry validator."""
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

MODULE_PATH = Path(__file__).with_name("validate-jmh-baseline-registry.py")
SPEC = importlib.util.spec_from_file_location("validate_jmh_baseline_registry", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class BaselineRegistryValidationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.result_path = self.root / "sample.json"
        self.metadata_path = self.root / "sample.metadata.json"
        self.registry_path = self.root / "registry.json"
        self.result = [{
            "benchmark": "sample.factor",
            "mode": "avgt",
            "threads": 1,
            "forks": 1,
            "warmupIterations": 2,
            "measurementIterations": 3,
            "params": {"dimension": "8"},
            "primaryMetric": {
                "score": 1.25,
                "scoreError": 0.1,
                "scoreConfidence": [1.15, 1.35],
                "scoreUnit": "ms/op"
            }
        }]
        self.result_bytes = (json.dumps(self.result, indent=2) + "\n").encode()
        self.result_path.write_bytes(self.result_bytes)
        self.metadata = {
            "schemaVersion": 1,
            "capturedAt": "2026-12-29T00:00:00+00:00",
            "execution": {
                "backend": "cpu",
                "device": "test-cpu",
                "benchmarks": [{
                    "benchmark": "sample.factor",
                    "mode": "avgt",
                    "params": {"dimension": "8"},
                    "threads": 1,
                    "forks": 1
                }]
            },
            "result": {
                "benchmarkCount": 1,
                "sha256": hashlib.sha256(self.result_bytes).hexdigest()
            },
            "source": {"commit": "abc123", "workingTreeClean": True}
        }
        self.metadata_path.write_text(json.dumps(self.metadata, indent=2) + "\n", encoding="utf-8")
        self.registry = {
            "schemaVersion": 1,
            "baselines": [{
                "id": "sample-cpu",
                "status": "accepted",
                "result": "sample.json",
                "metadata": "sample.metadata.json",
                "benchmark": "sample.factor",
                "mode": "avgt",
                "parameters": {"dimension": "8"},
                "measurement": {
                    "score": 1.25,
                    "scoreError": 0.1,
                    "confidenceInterval": [1.15, 1.35],
                    "unit": "ms/op",
                    "threads": 1,
                    "forks": 1,
                    "warmupIterations": 2,
                    "measurementIterations": 3
                },
                "environment": {"backend": "cpu", "device": "test-cpu"},
                "capturedAt": "2026-12-29T00:00:00+00:00",
                "sourceCommit": "abc123",
                "sourceWorkingTreeClean": True,
                "resultSha256": hashlib.sha256(self.result_bytes).hexdigest()
            }]
        }
        self._write_registry()

    def tearDown(self):
        self.temp.cleanup()

    def _write_registry(self):
        self.registry_path.write_text(json.dumps(self.registry, indent=2) + "\n", encoding="utf-8")

    def test_valid_registry_passes(self):
        self.assertEqual(MODULE.validate_registry(self.registry_path), [])

    def test_result_hash_mismatch_fails(self):
        self.result[0]["primaryMetric"]["score"] = 1.26
        self.result_path.write_text(json.dumps(self.result, indent=2) + "\n", encoding="utf-8")
        self.assertTrue(any("SHA-256" in error for error in MODULE.validate_registry(self.registry_path)))

    def test_dirty_source_must_be_provisional(self):
        self.metadata["source"]["workingTreeClean"] = False
        self.registry["baselines"][0]["sourceWorkingTreeClean"] = False
        self.registry["baselines"][0]["status"] = "accepted"
        self.metadata_path.write_text(json.dumps(self.metadata, indent=2) + "\n", encoding="utf-8")
        self._write_registry()
        errors = MODULE.validate_registry(self.registry_path)
        self.assertTrue(any("must remain provisional" in error for error in errors))

    def test_parameter_mismatch_fails(self):
        self.registry["baselines"][0]["parameters"]["dimension"] = "16"
        self._write_registry()
        self.assertTrue(any("parameters do not match" in error for error in MODULE.validate_registry(self.registry_path)))

    def test_registry_path_traversal_fails(self):
        self.registry["baselines"][0]["result"] = "../outside.json"
        self._write_registry()
        self.assertTrue(any("escapes the registry directory" in error for error in MODULE.validate_registry(self.registry_path)))


if __name__ == "__main__":
    unittest.main()
