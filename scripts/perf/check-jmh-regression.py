#!/usr/bin/env python3
"""Compare JMH JSON results and fail closed on incomplete or invalid comparisons."""

import argparse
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
    benchmark = entry.get("benchmark")
    if not isinstance(benchmark, str) or not benchmark.strip():
        raise BenchmarkDataError(f"{path}: entry {index} has no valid 'benchmark' name")
    params = entry.get("params") or {}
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
    args = parser.parse_args()
    if not math.isfinite(args.max_regression) or not 0 <= args.max_regression < 1:
        parser.error("--max-regression must be finite and in [0, 1)")

    try:
        baseline = load_benchmarks(args.baseline)
        current = load_benchmarks(args.current)
    except BenchmarkDataError as exc:
        print(f"Invalid benchmark data: {exc}", file=sys.stderr)
        return 2
    return compare(baseline, current, args.max_regression)


if __name__ == "__main__":
    raise SystemExit(main())
