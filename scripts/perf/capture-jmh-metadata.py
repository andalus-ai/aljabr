#!/usr/bin/env python3
"""Capture reproducibility metadata beside a JMH JSON result."""
import argparse, hashlib, json, os, platform, re, subprocess, sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

def command_output(command: list[str], cwd: Path | None = None) -> str | None:
    try:
        completed = subprocess.run(command, cwd=cwd, text=True, capture_output=True, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    return (completed.stdout + chr(10) + completed.stderr).strip() if completed.returncode == 0 else None

def java_properties() -> dict[str, str]:
    output = command_output(["java", "-XshowSettings:properties", "-version"]) or ""
    properties: dict[str, str] = {}
    for line in output.splitlines():
        match = re.match(r"\s*([\w.]+)\s*=\s*(.*?)\s*$", line)
        if match: properties[match.group(1)] = match.group(2)
    if not properties.get("java.version"):
        raise RuntimeError("Unable to determine Java runtime; ensure java is on PATH")
    keys = ("java.version", "java.vendor", "java.vm.name", "java.vm.version", "os.arch")
    return {key: properties[key] for key in keys if key in properties}

def git_metadata(root: Path) -> dict[str, Any]:
    commit = command_output(["git", "rev-parse", "HEAD"], cwd=root)
    if not commit: raise RuntimeError("Unable to determine Git commit; run from a Git checkout")
    status = command_output(["git", "status", "--porcelain"], cwd=root)
    return {"commit": commit, "workingTreeClean": status == ""}

def benchmark_configuration(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = ("benchmark", "mode", "params", "threads", "forks", "warmupIterations",
              "warmupTime", "warmupBatchSize", "measurementIterations",
              "measurementTime", "measurementBatchSize", "jvm", "jvmArgs",
              "jdkVersion", "vmName", "vmVersion")
    result = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict) or not isinstance(entry.get("benchmark"), str):
            raise ValueError(f"JMH result entry {index} is malformed")
        result.append({key: entry[key] for key in fields if key in entry})
    return result

def capture(result_path: Path, backend: str, device: str, root: Path) -> dict[str, Any]:
    raw = result_path.read_bytes()
    entries = json.loads(raw)
    if not isinstance(entries, list) or not entries: raise ValueError("JMH result must be a non-empty JSON array")
    return {
        "schemaVersion": 1,
        "capturedAt": datetime.now(timezone.utc).isoformat(),
        "result": {"file": result_path.name, "sha256": hashlib.sha256(raw).hexdigest(), "benchmarkCount": len(entries)},
        "source": git_metadata(root),
        "host": {"hostname": platform.node(), "system": platform.system(), "release": platform.release(),
                 "version": platform.version(), "machine": platform.machine(),
                 "processor": platform.processor() or None, "logicalCpuCount": os.cpu_count()},
        "java": java_properties(),
        "gradle": command_output(["./gradlew", "--version"], cwd=root),
        "execution": {"backend": backend, "device": device, "benchmarks": benchmark_configuration(entries)},
    }

def main() -> int:
    parser = argparse.ArgumentParser(description="Write a provenance sidecar for a JMH JSON result.")
    parser.add_argument("result", type=Path, help="JMH JSON result file")
    parser.add_argument("--backend", required=True, help="Backend under test, e.g. cpu or metal")
    parser.add_argument("--device", required=True, help="Device identity, e.g. Apple M4")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Aljabr Git checkout")
    parser.add_argument("--output", type=Path, help="Sidecar path (default: RESULT.metadata.json)")
    args = parser.parse_args()
    if not args.backend.strip() or not args.device.strip(): parser.error("--backend and --device must not be blank")
    if not args.result.is_file(): parser.error(f"JMH result does not exist: {args.result}")
    output = args.output or args.result.with_name(args.result.stem + ".metadata.json")
    try:
        metadata = capture(args.result, args.backend.strip(), args.device.strip(), args.root)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except (OSError, json.JSONDecodeError, ValueError, RuntimeError) as exc:
        print(f"Cannot capture JMH provenance: {exc}", file=sys.stderr); return 2
    print(f"JMH provenance written to: {output}")
    return 0

if __name__ == "__main__": raise SystemExit(main())
