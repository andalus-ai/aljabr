#!/usr/bin/env bash
#
# Run the SVD Jacobi diagnostics benchmark for comparable matrix spectra.
#
# Usage:
#   bash scripts/benchmark-svd-diagnostics.sh [dimension] [shape] [output-directory]
#
# Defaults:
#   dimension=256, shape=tall, output-directory=build/svd-diagnostics
#
# Requires the repository Gradle wrapper and a full JDK.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

DIMENSION="${1:-256}"
SHAPE="${2:-tall}"
OUTPUT_DIR="${3:-build/svd-diagnostics}"
GRADLEW="${GRADLEW:-./gradlew}"
BENCHMARK='.*SingularValueDecompositionBenchmark.factorWithDiagnostics'
SPECTRA=(random ill-conditioned rank-deficient)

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
  echo "SVD Jacobi diagnostics benchmark"
  echo "Date: $(date -Iseconds 2>/dev/null || date)"
  echo "Repository: $ROOT_DIR"
  echo "Git commit: $(git rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "Git worktree: $(git status --short 2>/dev/null | tr '\n' ' ' || true)"
  echo "Dimension: $DIMENSION"
  echo "Shape: $SHAPE"
  echo "Spectra: ${SPECTRA[*]}"
  echo "Benchmark: $BENCHMARK"
  echo
  java -version 2>&1 || true
} > "$METADATA"

for spectrum in "${SPECTRA[@]}"; do
  # Profile the production factor() benchmark separately from the diagnostic
  # companion. JMH's GC profiler reports allocation/op and GC activity without
  # mixing the auxiliary-counter benchmark into the allocation measurement.
  gc_log="$OUTPUT_DIR/$spectrum-gc.log"
  gc_result="$OUTPUT_DIR/$spectrum-gc.json"
  echo
  echo "==> SVD allocation profile: shape=$SHAPE dimension=$DIMENSION spectrum=$spectrum"
  echo "    Log: $gc_log"
  echo "    Result: $gc_result"

  "$GRADLEW" :plugins:ml:aljabr-linear-algebra:jmh \
    "-Pjmh.include=.*SingularValueDecompositionBenchmark.factor$" \
    "-Pjmh.prof=gc" \
    "-Pjmh.result=JSON" \
    "-Pjmh.output=$gc_result" \
    "-Pjmh.params=shape=$SHAPE,dimension=$DIMENSION,spectrum=$spectrum" \
    2>&1 | tee "$gc_log"

  if [[ ! -s "$gc_result" ]]; then
    echo "ERROR: expected JMH GC result was not created: $gc_result" >&2
    exit 1
  fi

  log="$OUTPUT_DIR/$spectrum.log"
  echo
  echo "==> SVD diagnostics: shape=$SHAPE dimension=$DIMENSION spectrum=$spectrum"
  echo "    Log: $log"

  "$GRADLEW" :plugins:ml:aljabr-linear-algebra:jmh \
    "-Pjmh.include=$BENCHMARK" \
    "-Pjmh.params=shape=$SHAPE,dimension=$DIMENSION,spectrum=$spectrum" \
    2>&1 | tee "$log"

  if ! grep -q 'factorWithDiagnostics' "$log"; then
    echo "ERROR: expected benchmark result was not found in $log." >&2
    exit 1
  fi
done

cat <<EOF

SVD diagnostics complete.

JMH GC-profiler JSON (production factor() benchmark):
  $OUTPUT_DIR/random-gc.json
  $OUTPUT_DIR/ill-conditioned-gc.json
  $OUTPUT_DIR/rank-deficient-gc.json

Diagnostic benchmark logs:
  $OUTPUT_DIR/random.log
  $OUTPUT_DIR/ill-conditioned.log
  $OUTPUT_DIR/rank-deficient.log

Compare allocation profiles using gc.alloc.rate.norm (bytes/op), and retain
gc.count / gc.time as supporting context. Compare these values only across
runs with the same JDK, VM flags, hardware, shape, and dimension.

Compare the auxiliary metrics for each spectrum:
  - factorization count
  - Jacobi sweep count
  - accumulated final maximum column correlation

Use the reported counters as JMH emits them; do not compare wall-clock
measurements from this diagnostic benchmark with the primary factor benchmark.
If the output reports accumulated counts, derive average sweeps per
factorization as total sweeps / total factorizations. If JMH reports normalized
auxiliary metrics, compare those normalized values directly.

The benchmark uses the same deterministic matrix construction and JMH
warmup/measurement settings for all three runs. For additional matrix shapes
or dimensions, rerun this script with explicit arguments.
EOF