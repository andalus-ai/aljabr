#!/usr/bin/env bash
#
# Capture comparable SVD JFR profiles for random and ill-conditioned inputs.
#
# Usage:
#   bash scripts/profile-svd.sh [dimension] [shape] [output-directory]
#
# Defaults:
#   dimension=256, shape=tall, output-directory=build/svd-jfr
#
# Requires a full JDK (Gradle, jfr) and the repository Gradle wrapper.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

DIMENSION="${1:-256}"
SHAPE="${2:-tall}"
OUTPUT_DIR="${3:-build/svd-jfr}"
GRADLEW="${GRADLEW:-./gradlew}"
JFR_BIN="${JFR_BIN:-jfr}"

if ! command -v "$JFR_BIN" >/dev/null 2>&1; then
  echo "ERROR: '$JFR_BIN' was not found. Run this script with a full JDK on PATH." >&2
  exit 1
fi

if [[ ! -x "$GRADLEW" ]]; then
  echo "ERROR: Gradle wrapper '$GRADLEW' is not executable or does not exist." >&2
  exit 1
fi

if ! [[ "$DIMENSION" =~ ^[1-9][0-9]*$ ]]; then
  echo "ERROR: dimension must be a positive integer (received '$DIMENSION')." >&2
  exit 1
fi

case "$SHAPE" in
  tall|wide|square) ;;
  *)
    echo "ERROR: shape must be tall, wide, or square (received '$SHAPE')." >&2
    exit 1
    ;;
esac

if [[ "$OUTPUT_DIR" != /* ]]; then
  OUTPUT_DIR="$ROOT_DIR/$OUTPUT_DIR"
fi
mkdir -p "$OUTPUT_DIR"

METADATA="$OUTPUT_DIR/run-metadata.txt"
{
  echo "SVD JFR profiling run"
  echo "Date: $(date -Iseconds 2>/dev/null || date)"
  echo "Repository: $ROOT_DIR"
  echo "Git commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "Git worktree: $(git status --short 2>/dev/null | tr '\n' ' ' || true)"
  echo "Java:"
  java -version 2>&1 || true
  echo "Gradle wrapper: $GRADLEW"
  echo "Shape: $SHAPE"
  echo "Dimension: $DIMENSION"
  echo "Spectra: random, ill-conditioned"
  echo
} > "$METADATA"

profile_one() {
  local spectrum="$1"
  local profile_dir="$OUTPUT_DIR/$spectrum"
  local run_log="$OUTPUT_DIR/$spectrum-benchmark.log"

  mkdir -p "$profile_dir"
  echo
  echo "==> Profiling shape=$SHAPE dimension=$DIMENSION spectrum=$spectrum"
  echo "    JFR output: $profile_dir"

  "$GRADLEW" :plugins:ml:aljabr-linear-algebra:jmh \
    "-Pjmh.include=.*SingularValueDecompositionBenchmark.factor" \
    "-Pjmh.params=shape=$SHAPE,dimension=$DIMENSION,spectrum=$spectrum" \
    "-Pjmh.prof=jfr:dir=$profile_dir;configName=profile" \
    2>&1 | tee "$run_log"

  local recording
  recording="$(find "$profile_dir" -type f -name '*.jfr' -print | sort | tail -n 1)"
  if [[ -z "$recording" ]]; then
    echo "ERROR: JMH completed but no .jfr recording was found under $profile_dir." >&2
    return 1
  fi

  local report_dir="$OUTPUT_DIR/reports/$spectrum"
  mkdir -p "$report_dir"

  echo "Summarizing $recording"
  "$JFR_BIN" summary "$recording" > "$report_dir/summary.txt"
  "$JFR_BIN" print \
    --events jdk.ExecutionSample,jdk.ObjectAllocationSample \
    "$recording" > "$report_dir/cpu-and-allocation-events.txt"

  {
    echo "Spectrum: $spectrum"
    echo "Recording: $recording"
    echo "Benchmark log: $run_log"
    echo "Summary: $report_dir/summary.txt"
    echo "CPU/allocation events: $report_dir/cpu-and-allocation-events.txt"
  } | tee "$report_dir/README.txt"
}

profile_one random
profile_one ill-conditioned

cat <<EOF

SVD profiling complete.

Compare:
  $OUTPUT_DIR/reports/random/summary.txt
  $OUTPUT_DIR/reports/ill-conditioned/summary.txt

Inspect sampled CPU and allocation events:
  $OUTPUT_DIR/reports/random/cpu-and-allocation-events.txt
  $OUTPUT_DIR/reports/ill-conditioned/cpu-and-allocation-events.txt

Open the corresponding .jfr files in Java Mission Control for flame graphs
and allocation-stack analysis. Share the two .jfr files (or the reports
directory) to continue hotspot analysis.
EOF
