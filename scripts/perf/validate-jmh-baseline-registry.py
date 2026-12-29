#!/usr/bin/env python3
"""Validate registered JMH baselines against their raw results and provenance."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def _load_json(path: Path, label: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label}: cannot read valid JSON at {path}: {exc}") from exc


def _same_params(left: Any, right: Any) -> bool:
    return isinstance(left, dict) and isinstance(right, dict) and left == right


def validate_registry(registry_path: Path) -> list[str]:
    errors: list[str] = []
    registry_path = registry_path.resolve()
    base = registry_path.parent
    try:
        registry = _load_json(registry_path, "registry")
    except ValueError as exc:
        return [str(exc)]

    if not isinstance(registry, dict) or registry.get("schemaVersion") != 1:
        return ["registry: expected an object with schemaVersion=1"]
    entries = registry.get("baselines")
    if not isinstance(entries, list) or not entries:
        return ["registry: baselines must be a non-empty array"]

    seen_ids: set[str] = set()
    for index, entry in enumerate(entries):
        label = f"baselines[{index}]"
        if not isinstance(entry, dict):
            errors.append(f"{label}: expected an object")
            continue

        baseline_id = entry.get("id")
        if not isinstance(baseline_id, str) or not baseline_id.strip():
            errors.append(f"{label}: id must be a non-empty string")
        elif baseline_id in seen_ids:
            errors.append(f"{label}: duplicate id {baseline_id!r}")
        else:
            seen_ids.add(baseline_id)

        resolved: dict[str, Path] = {}
        for key in ("result", "metadata"):
            relative = entry.get(key)
            if not isinstance(relative, str) or not relative.strip():
                errors.append(f"{label}: {key} must be a non-empty relative path")
                continue
            candidate = (base / relative).resolve()
            if base not in candidate.parents:
                errors.append(f"{label}: {key} escapes the registry directory")
                continue
            resolved[key] = candidate

        if len(resolved) != 2:
            continue
        try:
            result_bytes = resolved["result"].read_bytes()
            result = json.loads(result_bytes)
            metadata = _load_json(resolved["metadata"], f"{label} metadata")
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            errors.append(f"{label}: cannot load baseline artifacts: {exc}")
            continue

        if not isinstance(result, list) or len(result) != 1 or not isinstance(result[0], dict):
            errors.append(f"{label}: each registry entry must reference exactly one JMH result")
            continue
        if not isinstance(metadata, dict):
            errors.append(f"{label}: metadata must be an object")
            continue

        jmh = result[0]
        execution = metadata.get("execution", {})
        provenance_entries = execution.get("benchmarks", []) if isinstance(execution, dict) else []
        source = metadata.get("source", {})
        recorded_sha = hashlib.sha256(result_bytes).hexdigest()

        checks = [
            (metadata.get("schemaVersion") == 1, "metadata schemaVersion must be 1"),
            (metadata.get("result", {}).get("sha256") == recorded_sha, "metadata result SHA-256 does not match the JMH result"),
            (metadata.get("result", {}).get("benchmarkCount") == 1, "metadata benchmarkCount must be 1"),
            (len(provenance_entries) == 1, "metadata must contain exactly one benchmark configuration"),
            (entry.get("resultSha256") == recorded_sha, "registry resultSha256 does not match the JMH result"),
            (entry.get("benchmark") == jmh.get("benchmark"), "registry benchmark does not match JMH result"),
            (entry.get("mode") == jmh.get("mode"), "registry mode does not match JMH result"),
            (_same_params(entry.get("parameters"), jmh.get("params")), "registry parameters do not match JMH result"),
        ]
        metric = jmh.get("primaryMetric", {})
        measurement = entry.get("measurement", {})
        checks.extend([
            (measurement.get("score") == metric.get("score"), "registry score does not match JMH result"),
            (measurement.get("scoreError") == metric.get("scoreError"), "registry scoreError does not match JMH result"),
            (measurement.get("confidenceInterval") == metric.get("scoreConfidence"), "registry confidence interval does not match JMH result"),
            (measurement.get("unit") == metric.get("scoreUnit"), "registry score unit does not match JMH result"),
            (measurement.get("threads") == jmh.get("threads"), "registry thread count does not match JMH result"),
            (measurement.get("forks") == jmh.get("forks"), "registry fork count does not match JMH result"),
            (measurement.get("warmupIterations") == jmh.get("warmupIterations"), "registry warmup iterations do not match JMH result"),
            (measurement.get("measurementIterations") == jmh.get("measurementIterations"), "registry measurement iterations do not match JMH result"),
            (entry.get("environment", {}).get("backend") == execution.get("backend"), "registry backend does not match provenance"),
            (entry.get("environment", {}).get("device") == execution.get("device"), "registry device does not match provenance"),
            (entry.get("capturedAt") == metadata.get("capturedAt"), "registry capture timestamp does not match provenance"),
            (entry.get("sourceCommit") == source.get("commit"), "registry source commit does not match provenance"),
            (entry.get("sourceWorkingTreeClean") == source.get("workingTreeClean"), "registry source cleanliness does not match provenance"),
        ])
        if len(provenance_entries) == 1:
            p = provenance_entries[0]
            checks.extend([
                (p.get("benchmark") == jmh.get("benchmark"), "provenance benchmark does not match JMH result"),
                (p.get("mode") == jmh.get("mode"), "provenance mode does not match JMH result"),
                (_same_params(p.get("params"), jmh.get("params")), "provenance parameters do not match JMH result"),
                (p.get("threads") == jmh.get("threads"), "provenance thread count does not match JMH result"),
                (p.get("forks") == jmh.get("forks"), "provenance fork count does not match JMH result"),
            ])
        for passed, message in checks:
            if not passed:
                errors.append(f"{label}: {message}")

        if source.get("workingTreeClean") is False and entry.get("status") != "provisional":
            errors.append(f"{label}: dirty-source baselines must remain provisional")
        if entry.get("status") not in {"provisional", "accepted", "retired"}:
            errors.append(f"{label}: unsupported status {entry.get('status')!r}")

    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "registry",
        nargs="?",
        type=Path,
        default=Path("benchmarks/baselines/registry.json"),
        help="registry JSON path (default: benchmarks/baselines/registry.json)",
    )
    args = parser.parse_args()
    errors = validate_registry(args.registry)
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1
    registry = _load_json(args.registry, "registry")
    print(f"Validated {len(registry['baselines'])} JMH baseline(s): {args.registry}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
