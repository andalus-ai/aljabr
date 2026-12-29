#!/usr/bin/env python3
"""Unit tests for JMH provenance capture."""
import hashlib, importlib.util, json, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
MODULE_PATH = Path(__file__).with_name("capture-jmh-metadata.py")
SPEC = importlib.util.spec_from_file_location("capture_jmh_metadata", MODULE_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)
benchmark_configuration = MODULE.benchmark_configuration
capture = MODULE.capture
java_properties = MODULE.java_properties

class JmhProvenanceTest(unittest.TestCase):
    def test_benchmark_configuration_preserves_settings(self):
        result = benchmark_configuration([{"benchmark":"sample.run","mode":"avgt","threads":2,"forks":3,"jvmArgs":["-Xmx2g"],"ignored":1}])
        self.assertEqual(result[0]["threads"], 2); self.assertEqual(result[0]["jvmArgs"], ["-Xmx2g"])
        self.assertNotIn("ignored", result[0])
    def test_malformed_benchmark_entry_is_rejected(self):
        with self.assertRaises(ValueError): benchmark_configuration([{"mode":"thrpt"}])
    def test_empty_configuration_is_valid(self):
        self.assertEqual(benchmark_configuration([]), [])
    def test_java_properties_extracts_runtime_identity(self):
        output = "    java.version = 25.0.1\n    java.vendor = Eclipse Adoptium\n    java.vm.name = OpenJDK"
        with patch("capture_jmh_metadata.command_output", return_value=output):
            props = java_properties()
        self.assertEqual(props["java.version"], "25.0.1"); self.assertEqual(props["java.vendor"], "Eclipse Adoptium")
    def test_java_properties_fails_when_java_is_unavailable(self):
        with patch("capture_jmh_metadata.command_output", return_value=None):
            with self.assertRaises(RuntimeError): java_properties()
    def test_capture_records_hash_source_and_execution_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory); result=root/"run.json"
            raw=json.dumps([{"benchmark":"sample.run","mode":"thrpt","threads":1,"forks":2}]).encode()
            result.write_bytes(raw)
            with patch("capture_jmh_metadata.git_metadata", return_value={"commit":"abc123","workingTreeClean":True}), patch("capture_jmh_metadata.java_properties", return_value={"java.version":"25"}), patch("capture_jmh_metadata.command_output", return_value="Gradle 9.4"):
                metadata=capture(result,"cpu","Apple M4",root)
            self.assertEqual(metadata["result"]["sha256"],hashlib.sha256(raw).hexdigest())
            self.assertEqual(metadata["source"]["commit"],"abc123")
            self.assertEqual(metadata["execution"]["backend"],"cpu")
            self.assertEqual(metadata["execution"]["device"],"Apple M4")
            self.assertEqual(metadata["execution"]["benchmarks"][0]["forks"],2)
    def test_empty_jmh_result_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            result=Path(directory)/"empty.json"; result.write_text("[]",encoding="utf-8")
            with self.assertRaises(ValueError): capture(result,"cpu","host",Path(directory))

if __name__ == "__main__": unittest.main()
