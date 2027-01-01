#!/usr/bin/env bash
set -euo pipefail

# Run the reproducible tall/wide SVD JMH profile matrix.
# Override DIMENSION, PROFILE_GC, OUT_DIR, or GRADLE through the environment.

GRADLE=${GRADLE:-./gradlew}
DIMENSION=${DIMENSION:-256}
PROFILE_GC=${PROFILE_GC:-true}
OUT_DIR=${OUT_DIR:-plugins/ml/aljabr-linear-algebra/build/reports/jmh/svd}
BACKEND=${BACKEND:-cpu}
DEVICE=${DEVICE:-}

if [[ "$DIMENSION" != "64" && "$DIMENSION" != "256" ]]; then
  echo "DIMENSION must be 64 or 256 (received: $DIMENSION)" >&2
  exit 2
fi

if [[ "$PROFILE_GC" != "true" && "$PROFILE_GC" != "false" ]]; then
  echo "PROFILE_GC must be true or false (received: $PROFILE_GC)" >&2
  exit 2
fi

mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"

profiler_args=()
if [[ "$PROFILE_GC" == "true" ]]; then
  profiler_args=(-Pjmh.prof=gc)
fi

for shape in tall wide; do
  for spectrum in random ill-conditioned rank-deficient; do
    output="$OUT_DIR/svd-${shape}-${spectrum}.json"
    echo "=== SVD: shape=$shape dimension=$DIMENSION spectrum=$spectrum ==="
    "$GRADLE" --no-daemon --stacktrace \
      :plugins:ml:aljabr-linear-algebra:jmh \
      '-Pjmh.include=.*SingularValueDecompositionBenchmark.factorWithDiagnostics$' \
      "-Pjmh.params=shape=${shape},dimension=${DIMENSION},spectrum=${spectrum}" \
      -Pjmh.result=json \
      "-Pjmh.output=$output" \
      "${profiler_args[@]}"
    if [[ -n "$DEVICE" ]]; then
      python3 scripts/perf/capture-jmh-metadata.py "$output" \
        --backend "$BACKEND" \
        --device "$DEVICE"
    fi
  done
done

echo "SVD profile matrix written to: $OUT_DIR"
