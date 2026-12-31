#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'USAGE'
Usage:
  scripts/perf/run-jmh-baseline.sh --task :gradle:task --backend cpu|metal --device LABEL --output FILE [--gradle PATH] [--root DIR] [--jmh-arg ARG ...]

Runs a JMH task with an explicit configuration, writes JSON, then captures
its SHA-256 and environment provenance sidecar. The task must expose the
shared -PjmhArgs Gradle property (CPU and linear-algebra JMH tasks do).

Each --jmh-arg is one JMH argument. Arguments and output paths may not contain
whitespace because the current Gradle task adapter tokenizes jmhArgs on spaces.
USAGE
}

GRADLE=${GRADLE:-./gradlew}
ROOT="$(pwd)"
TASK=""
BACKEND=""
DEVICE=""
OUTPUT=""
JMH_ARGS=()

while (($#)); do
  case "$1" in
    --task) (($# >= 2)) || { echo "Missing value for --task" >&2; exit 2; }; TASK="$2"; shift 2 ;;
    --backend) (($# >= 2)) || { echo "Missing value for --backend" >&2; exit 2; }; BACKEND="$2"; shift 2 ;;
    --device) (($# >= 2)) || { echo "Missing value for --device" >&2; exit 2; }; DEVICE="$2"; shift 2 ;;
    --output) (($# >= 2)) || { echo "Missing value for --output" >&2; exit 2; }; OUTPUT="$2"; shift 2 ;;
    --gradle) (($# >= 2)) || { echo "Missing value for --gradle" >&2; exit 2; }; GRADLE="$2"; shift 2 ;;
    --root) (($# >= 2)) || { echo "Missing value for --root" >&2; exit 2; }; ROOT="$2"; shift 2 ;;
    --jmh-arg) (($# >= 2)) || { echo "Missing value for --jmh-arg" >&2; exit 2; }; JMH_ARGS+=("$2"); shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -n "$TASK" && "$TASK" == :* && "$TASK" != *[[:space:]]* ]] || { echo "--task must be a Gradle task path" >&2; exit 2; }
[[ -n "$BACKEND" && -n "$DEVICE" && -n "$OUTPUT" ]] || { echo "--backend, --device, and --output are required" >&2; exit 2; }
[[ "$OUTPUT" != *[[:space:]]* ]] || { echo "--output must not contain whitespace" >&2; exit 2; }
for arg in "${JMH_ARGS[@]}"; do
  [[ "$arg" != *[[:space:]]* ]] || { echo "JMH arguments must not contain whitespace: $arg" >&2; exit 2; }
done

cd "$ROOT"
[[ -x "$GRADLE" ]] || { echo "Gradle wrapper is not executable: $GRADLE" >&2; exit 2; }
[[ "$OUTPUT" = /* ]] || OUTPUT="$ROOT/$OUTPUT"
mkdir -p "$(dirname "$OUTPUT")"

if (("${#JMH_ARGS[@]}" == 0)); then
  JMH_ARGS=(-f 1 -wi 3 -i 5 -w 1s -r 1s)
fi
JMH_ARGS+=(-rf json -rff "$OUTPUT")
JMH_ARGS_STRING="${JMH_ARGS[*]}"

echo "=== JMH baseline: task=$TASK backend=$BACKEND device=$DEVICE ==="
"$GRADLE" --no-daemon --stacktrace "$TASK" "-PjmhArgs=$JMH_ARGS_STRING"

python3 scripts/perf/capture-jmh-metadata.py "$OUTPUT" \
  --backend "$BACKEND" \
  --device "$DEVICE" \
  --root "$ROOT"

echo "JMH baseline and provenance sidecar captured:"
echo "  $OUTPUT"
echo "  ${OUTPUT%.*}.metadata.json"
