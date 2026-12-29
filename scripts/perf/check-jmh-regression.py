#!/usr/bin/env python3
"""Compare two JMH JSON result files and fail on throughput/latency regressions."""

import argparse
import json
import sys


def load_benchmarks(path: str) -> dict[str, dict]:
    with open(path, "r", encoding="utf-8") as handle:
        entries = json.load(handle)
    result = {}
    for entry in entries:
        key = entry["benchmark"]
        params = entry.get("params") or {}
        if params:
            suffix = ",".join(f"{k}={params[k]}" for k in sorted(params))
            key = f"{key}[{suffix}]"
        result[key] = entry
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Check JMH JSON results for regressions.")
    parser.add_argument("baseline", help="Path to baseline JMH JSON file")
    parser.add_argument("current", help="Path to current JMH JSON file")
    parser.add_argument(
        "--max-regression",
        type=float,
        default=0.10,
        help="Maximum allowed relative regression (default: 0.10 = 10%%)",
    )
    args = parser.parse_args()

    baseline = load_benchmarks(args.baseline)
    current = load_benchmarks(args.current)
    regressions = []

    for name, base_entry in sorted(baseline.items()):
        if name not in current:
            continue
        cur_entry = current[name]
        mode = cur_entry.get("mode", "thrpt")
        base_score = float(base_entry["primaryMetric"]["score"])
        cur_score = float(cur_entry["primaryMetric"]["score"])
        if base_score <= 0.0:
            continue

        if mode == "thrpt":
            delta = (base_score - cur_score) / base_score
        else:
            delta = (cur_score - base_score) / base_score

        unit = cur_entry["primaryMetric"].get("scoreUnit", "")
        status = "REGRESSION" if delta > args.max_regression else "OK"
        print(f"[{status}] {name}: baseline={base_score:.4f} {unit}, current={cur_score:.4f} {unit}, delta={delta * 100:+.2f}%")
        if delta > args.max_regression:
            regressions.append((name, delta))

    if regressions:
        print(f"\nDetected {len(regressions)} benchmark regression(s) exceeding {args.max_regression * 100:.1f}%.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
