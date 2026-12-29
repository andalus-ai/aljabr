#!/usr/bin/env python3
"""Compare JMH JSON results and fail closed on incomplete or invalid comparisons."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

# JMH modes where a lower score is better.
LOWER_IS_BETTER = {"avgt", "sample", "ss"}
SUPPORTED_MODES = LOWER_IS_BETTER | {"thrpt"}


class BenchmarkDataError(ValueError):
    """Raised when a JMH result file cannot support a trustworthy comparison."""


def _benchmark_key(entry: dict[str, Any], index: int, path: str) -> str:
    if not isinstance(entry, dict):
        raise BenchmarkDataError(f"{path}: entry {index} must be an object")
    benchmark = entry.get("benchmark")
    if not isinstance(benchmark, str) or not benchmark.strip():
        raise BenchmarkDataError(f"{path}: entry {index} has no valid 'benchmark' name")
    params = entry.get("params", {})
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise BenchmarkDataError(f"{path}: entry {index} params must be an object")
    suffix = ",".join(
        f"{key}={json.dumps(params[key], sort_keys=True, separators=(',', ':'))}"
        for key in sorted(params)
    )
    return f"{benchmark}[{suffix}]" if suffix else benchmark


def load_benchmarks(path: str) -> dict[str, dict[str, Any]]:
    """Load JMH's top-level result array, rejecting ambiguous entries."""
    try:
        with Path(path).open("r", encoding="utf-8") as handle:
            entries = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise BenchmarkDataError(f"{path}: cannot read valid JSON: {exc}") from exc

    if not isinstance(entries, list) or not entries:
        raise BenchmarkDataError(f"{path}: expected a non-empty JMH JSON array")

    result: dict[str, dict[str, Any]] = {}
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise BenchmarkDataError(f"{path}: entry {index} must be an object")
        key = _benchmark_key(entry, index, path)
        if key in result:
            raise BenchmarkDataError(f"{path}: duplicate benchmark result: {key}")
        mode = entry.get("mode")
        if not isinstance(mode, str) or mode not in SUPPORTED_MODES:
            raise BenchmarkDataError(
                f"{path}: {key} has unsupported or missing JMH mode {mode!r}"
            )
        metric = entry.get("primaryMetric")
        if not isinstance(metric, dict) or "score" not in metric:
            raise BenchmarkDataError(f"{path}: {key} has no primaryMetric.score")
        if isinstance(metric["score"], bool):
            raise BenchmarkDataError(f"{path}: {key} score must be numeric, not boolean")
        try:
            score = float(metric["score"])
        except (TypeError, ValueError) as exc:
            raise BenchmarkDataError(f"{path}: {key} score is not numeric") from exc
        if not math.isfinite(score) or score <= 0:
            raise BenchmarkDataError(f"{path}: {key} score must be finite and > 0")
        unit = metric.get("scoreUnit", "")
        if not isinstance(unit, str):
            raise BenchmarkDataError(f"{path}: {key} scoreUnit must be a string")
        normalized = dict(entry)
        normalized["_validated_score"] = score
        normalized["_validated_unit"] = unit
        result[key] = normalized
    return result


def _load_provenance(meta_path: Path, result_path: Path) -> dict[str, Any]:
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BenchmarkDataError(f"{meta_path}: cannot read provenance JSON: {exc}") from exc
    if (
        not isinstance(meta, dict)
        or isinstance(meta.get("schemaVersion"), bool)
        or meta.get("schemaVersion") != 1
    ):
        raise BenchmarkDataError(f"{meta_path}: unsupported or missing provenance schemaVersion")
    result_info = meta.get("result")
    if not isinstance(result_info, dict) or not isinstance(result_info.get("sha256"), str):
        raise BenchmarkDataError(f"{meta_path}: missing result.sha256")
    try:
        result_bytes = result_path.read_bytes()
    except OSError as exc:
        raise BenchmarkDataError(f"{result_path}: cannot read JMH result for provenance: {exc}") from exc
    actual_sha = hashlib.sha256(result_bytes).hexdigest()
    if result_info["sha256"] != actual_sha:
        raise BenchmarkDataError(
            f"{meta_path}: result.sha256 mismatch for {result_path.name} "
            f"(metadata={result_info['sha256']}, actual={actual_sha})"
        )
    return meta


def _benchmark_config_map(meta: dict[str, Any], meta_path: Path) -> dict[str, dict[str, Any]]:
    execution = meta.get("execution")
    if not isinstance(execution, dict) or not isinstance(execution.get("benchmarks"), list):
        raise BenchmarkDataError(f"{meta_path}: missing execution.benchmarks")
    configs: dict[str, dict[str, Any]] = {}
    for index, entry in enumerate(execution["benchmarks"]):
        if not isinstance(entry, dict):
            raise BenchmarkDataError(f"{meta_path}: execution.benchmarks[{index}] must be an object")
        key = _benchmark_key(entry, index, str(meta_path))
        if key in configs:
            raise BenchmarkDataError(f"{meta_path}: duplicate provenance benchmark config: {key}")
        configs[key] = entry
    return configs


def validate_provenance(
    baseline_path: Path,
    current_path: Path,
    baseline_meta_path: Path,
    current_meta_path: Path,
) -> None:
    """Validate that baseline and current JMH results share compatible provenance."""
    base_meta = _load_provenance(baseline_meta_path, baseline_path)
    cur_meta = _load_provenance(current_meta_path, current_path)

    base_exec = base_meta.get("execution")
    cur_exec = cur_meta.get("execution")
    if not isinstance(base_exec, dict) or not isinstance(cur_exec, dict):
        raise BenchmarkDataError("Provenance metadata must contain execution objects")
    for field in ("backend", "device"):
        if not isinstance(base_exec.get(field), str) or not base_exec[field].strip():
            raise BenchmarkDataError(f"Baseline provenance is missing execution.{field}")
        if not isinstance(cur_exec.get(field), str) or not cur_exec[field].strip():
            raise BenchmarkDataError(f"Current provenance is missing execution.{field}")
        if base_exec.get(field) != cur_exec.get(field):
            raise BenchmarkDataError(
                f"Provenance mismatch for execution.{field}: "
                f"baseline={base_exec.get(field)!r}, current={cur_exec.get(field)!r}"
            )

    base_host = base_meta.get("host")
    cur_host = cur_meta.get("host")
    if not isinstance(base_host, dict) or not isinstance(cur_host, dict):
        raise BenchmarkDataError("Provenance metadata must contain host objects")
    for field in ("system", "machine"):
        if not isinstance(base_host.get(field), str) or not base_host[field].strip():
            raise BenchmarkDataError(f"Baseline provenance is missing host.{field}")
        if not isinstance(cur_host.get(field), str) or not cur_host[field].strip():
            raise BenchmarkDataError(f"Current provenance is missing host.{field}")
        if base_host.get(field) != cur_host.get(field):
            raise BenchmarkDataError(
                f"Provenance mismatch for host.{field}: "
                f"baseline={base_host.get(field)!r}, current={cur_host.get(field)!r}"
            )

    base_java = base_meta.get("java")
    cur_java = cur_meta.get("java")
    if not isinstance(base_java, dict) or not isinstance(cur_java, dict):
        raise BenchmarkDataError("Provenance metadata must contain java objects")
    if not isinstance(base_java.get("java.version"), str) or not base_java["java.version"].strip():
        raise BenchmarkDataError("Baseline provenance is missing java.java.version")
    if not isinstance(cur_java.get("java.version"), str) or not cur_java["java.version"].strip():
        raise BenchmarkDataError("Current provenance is missing java.java.version")
    if base_java.get("java.version") != cur_java.get("java.version"):
        raise BenchmarkDataError(
            f"Provenance mismatch for java.version: "
            f"baseline={base_java.get('java.version')!r}, current={cur_java.get('java.version')!r}"
        )

    base_configs = _benchmark_config_map(base_meta, baseline_meta_path)
    cur_configs = _benchmark_config_map(cur_meta, current_meta_path)
    base_results = load_benchmarks(str(baseline_path))
    cur_results = load_benchmarks(str(current_path))
    for label, configs, results in (
        ("baseline", base_configs, base_results),
        ("current", cur_configs, cur_results),
    ):
        if set(configs) != set(results):
            missing = sorted(set(results) - set(configs))
            extra = sorted(set(configs) - set(results))
            raise BenchmarkDataError(
                f"{label} provenance benchmark inventory does not match JMH results "
                f"(missing configs={missing}, extra configs={extra})"
            )
    for label, meta, configs in (
        ("baseline", base_meta, base_configs),
        ("current", cur_meta, cur_configs),
    ):
        result_info = meta.get("result")
        count = result_info.get("benchmarkCount") if isinstance(result_info, dict) else None
        if isinstance(count, bool) or not isinstance(count, int) or count != len(configs):
            raise BenchmarkDataError(
                f"{label} provenance benchmarkCount={count!r} "
                f"does not match {len(configs)} benchmark configs"
            )
    required_fields = ("threads", "forks", "warmupIterations", "measurementIterations")
    for name in sorted(base_configs):
        for field in required_fields:
            base_value = base_configs[name].get(field)
            cur_value = cur_configs[name].get(field)
            if base_value is None or cur_value is None:
                raise BenchmarkDataError(
                    f"Missing required benchmark provenance field {field!r} for {name}"
                )
            if base_value != cur_value:
                raise BenchmarkDataError(
                    f"Provenance mismatch for {name} ({field}): "
                    f"baseline={base_value!r}, current={cur_value!r}"
                )


def compare(baseline: dict[str, dict], current: dict[str, dict], threshold: float) -> int:
    missing = sorted(set(baseline) - set(current))
    if missing:
        print("MISSING current benchmark(s):", file=sys.stderr)
        for name in missing:
            print(f"  {name}", file=sys.stderr)

    regressions: list[tuple[str, float]] = []
    compared = 0
    for name in sorted(set(baseline) & set(current)):
        base_entry, cur_entry = baseline[name], current[name]
        base_mode, cur_mode = base_entry["mode"], cur_entry["mode"]
        if base_mode != cur_mode:
            print(
                f"INVALID {name}: mode changed from {base_mode} to {cur_mode}",
                file=sys.stderr,
            )
            return 2
        base_unit = base_entry["_validated_unit"]
        cur_unit = cur_entry["_validated_unit"]
        if base_unit != cur_unit:
            print(
                f"INVALID {name}: score unit changed from {base_unit!r} to {cur_unit!r}",
                file=sys.stderr,
            )
            return 2

        base_score = base_entry["_validated_score"]
        cur_score = cur_entry["_validated_score"]
        # Throughput is better when higher; latency/sample/single-shot are better lower.
        delta = (
            (base_score - cur_score) / base_score
            if cur_mode == "thrpt"
            else (cur_score - base_score) / base_score
        )
        status = "REGRESSION" if delta > threshold else "OK"
        print(
            f"[{status}] {name}: baseline={base_score:.6g} {cur_unit}, "
            f"current={cur_score:.6g} {cur_unit}, delta={delta * 100:+.2f}%"
        )
        compared += 1
        if delta > threshold:
            regressions.append((name, delta))

    extras = sorted(set(current) - set(baseline))
    for name in extras:
        print(f"[NEW] {name}: no baseline; not compared")

    if compared == 0:
        print("No matching benchmark results to compare.", file=sys.stderr)
        return 2
    if missing:
        print(f"Missing {len(missing)} baseline benchmark(s) from current results.", file=sys.stderr)
    if regressions:
        print(
            f"Detected {len(regressions)} regression(s) exceeding "
            f"{threshold * 100:.2f}%.",
            file=sys.stderr,
        )
    return 1 if missing or regressions else 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check JMH JSON results for missing benchmarks and regressions."
    )
    parser.add_argument("baseline", help="Path to baseline JMH JSON file")
    parser.add_argument("current", help="Path to current JMH JSON file")
    parser.add_argument(
        "--max-regression",
        type=float,
        default=0.10,
        help="Maximum allowed relative regression (default: 0.10 = 10%%)",
    )
    parser.add_argument(
        "--baseline-meta",
        type=Path,
        help="Optional provenance sidecar for baseline (default: BASELINE.metadata.json if present)",
    )
    parser.add_argument(
        "--current-meta",
        type=Path,
        help="Optional provenance sidecar for current (default: CURRENT.metadata.json if present)",
    )
    parser.add_argument(
        "--require-provenance",
        action="store_true",
        help="Fail if provenance sidecar files are missing or incompatible",
    )
    args = parser.parse_args()
    if not math.isfinite(args.max_regression) or not 0 <= args.max_regression < 1:
        parser.error("--max-regression must be finite and in [0, 1)")

    baseline_path = Path(args.baseline)
    current_path = Path(args.current)
    base_meta = args.baseline_meta or baseline_path.with_name(baseline_path.stem + ".metadata.json")
    cur_meta = args.current_meta or current_path.with_name(current_path.stem + ".metadata.json")

    try:
        if args.require_provenance:
            if not base_meta.is_file():
                raise BenchmarkDataError(f"Missing baseline provenance sidecar: {base_meta}")
            if not cur_meta.is_file():
                raise BenchmarkDataError(f"Missing current provenance sidecar: {cur_meta}")
            validate_provenance(baseline_path, current_path, base_meta, cur_meta)
        elif args.baseline_meta or args.current_meta or (base_meta.is_file() and cur_meta.is_file()):
            if not base_meta.is_file():
                raise BenchmarkDataError(f"Missing baseline provenance sidecar: {base_meta}")
            if not cur_meta.is_file():
                raise BenchmarkDataError(f"Missing current provenance sidecar: {cur_meta}")
            validate_provenance(baseline_path, current_path, base_meta, cur_meta)

        baseline = load_benchmarks(args.baseline)
        current = load_benchmarks(args.current)
    except BenchmarkDataError as exc:
        print(f"Invalid benchmark data: {exc}", file=sys.stderr)
        return 2
    return compare(baseline, current, args.max_regression)


if __name__ == "__main__":
    raise SystemExit(main())
