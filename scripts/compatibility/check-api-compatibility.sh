#!/usr/bin/env bash
# Compare the current public Java APIs with the published compatibility baseline.
# Requires curl, Java 25+, and GitHub Packages read access.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
baseline_version="${1:-0.2.0-alpha.1}"
current_version="${2:-${ALJABR_CURRENT_VERSION:-0.1.0-SNAPSHOT}}"
mode="${ALJABR_API_COMPATIBILITY_MODE:-report}"
repository="${ALJABR_MAVEN_REPOSITORY_URL:-https://maven.pkg.github.com/${GITHUB_REPOSITORY:-andalus-ai/aljabr}}"
japicmp_version="0.27.0"
japicmp_url="https://repo.maven.apache.org/maven2/com/github/siom79/japicmp/japicmp/${japicmp_version}/japicmp-${japicmp_version}-jar-with-dependencies.jar"

if [[ "$mode" != "report" && "$mode" != "fail" ]]; then
  echo "ALJABR_API_COMPATIBILITY_MODE must be 'report' or 'fail' (got: $mode)" >&2
  exit 2
fi
if [[ -z "${GITHUB_ACTOR:-}" || -z "${GITHUB_TOKEN:-}" ]]; then
  echo "Set GITHUB_ACTOR and GITHUB_TOKEN with GitHub Packages read:packages access." >&2
  exit 2
fi
command -v curl >/dev/null || { echo "curl is required" >&2; exit 2; }
command -v java >/dev/null || { echo "Java is required" >&2; exit 2; }

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
netrc="$work/netrc"
registry_host="${repository#https://}"
registry_host="${registry_host%%/*}"
printf 'machine %s login %s password %s\n' "$registry_host" "$GITHUB_ACTOR" "$GITHUB_TOKEN" > "$netrc"
chmod 600 "$netrc"

reports="$root/build/reports/api-compatibility"
mkdir -p "$reports"

japicmp_jar="$work/japicmp.jar"
echo "Downloading japicmp ${japicmp_version} from $japicmp_url"
curl --fail --silent --show-error --location "$japicmp_url" --output "$japicmp_jar"

# Project path and Maven artifactId pairs. Keep this list focused on the stable,
# foundational APIs first; extend it when additional modules become release contracts.
modules=(
  "plugins:ml:aljabr-tensor|aljabr-tensor"
  "backend:cpu:aljabr-backend-cpu|aljabr-backend-cpu"
  "plugins:ml:aljabr-nn|aljabr-nn"
  "plugins:ml:aljabr-optim|aljabr-optim"
  "plugins:ml:aljabr-numerics|aljabr-numerics"
  "plugins:ml:aljabr-linear-algebra|aljabr-linear-algebra"
  "core:aljabr-core|aljabr-core"
  "spi:aljabr-spi-core|aljabr-spi-core"
)

tasks=()
for entry in "${modules[@]}"; do
  project_path="${entry%%|*}"
  tasks+=(":${project_path}:jar")
done

(
  cd "$root"
  ./gradlew --no-daemon --stacktrace "-PaljabrVersion=$current_version" "${tasks[@]}"
)

compatibility_failures=0
infrastructure_failures=0
checked=0
summary="$reports/summary.md"
{
  echo "# Public API compatibility"
  echo
  echo "- Baseline: \`$baseline_version\`"
  echo "- Candidate: \`$current_version\`"
  echo "- Mode: \`$mode\`"
  echo
} > "$summary"

for entry in "${modules[@]}"; do
  project_path="${entry%%|*}"
  artifact="${entry##*|}"
  project_dir="$root/${project_path//://}"
  old_jar="$work/$artifact-$baseline_version.jar"
  new_jar="$project_dir/build/libs/$artifact-$current_version.jar"
  report="$reports/$artifact.md"
  html_report="$reports/$artifact.html"
  artifact_path="tech/kayys/aljabr/$artifact/$baseline_version/$artifact-$baseline_version.jar"

  if [[ ! -f "$new_jar" ]]; then
    echo "Missing candidate JAR: $new_jar" >&2
    infrastructure_failures=$((infrastructure_failures + 1))
    printf -- '- `%s`: missing candidate JAR.\n' "$artifact" >> "$summary"
    continue
  fi

  if ! curl --fail --silent --show-error --location --netrc-file "$netrc" \
      "$repository/$artifact_path" --output "$old_jar"; then
    echo "Unable to resolve baseline artifact $artifact:$baseline_version" >&2
    infrastructure_failures=$((infrastructure_failures + 1))
    printf -- '- `%s`: unable to resolve baseline artifact.\n' "$artifact" >> "$summary"
    continue
  fi

  args=(--old "$old_jar" --new "$new_jar" --access-modifier public
        --only-modified --ignore-missing-classes --markdown
        --html-file "$html_report")
  if [[ -n "${ALJABR_API_COMPATIBILITY_EXCLUDES:-}" ]]; then
    args+=(--exclude "$ALJABR_API_COMPATIBILITY_EXCLUDES")
  fi
  if [[ "$mode" == "fail" ]]; then
    args+=(--error-on-binary-incompatibility --error-on-source-incompatibility)
  fi

  set +e
  java -jar "$japicmp_jar" "${args[@]}" > "$report" 2>&1
  result=$?
  set -e

  checked=$((checked + 1))
  if [[ $result -eq 0 ]]; then
    printf -- '- `%s`: no reported incompatibilities. [Report](%s)\n' "$artifact" "$artifact.html" >> "$summary"
  else
    compatibility_failures=$((compatibility_failures + 1))
    printf -- '- `%s`: incompatibilities or comparison error (exit %s). [Report](%s)\n' "$artifact" "$result" "$artifact.html" >> "$summary"
  fi
done

echo >> "$summary"
echo "Compared $checked artifact(s); $compatibility_failures compatibility failure(s); $infrastructure_failures infrastructure failure(s)."
cat "$summary"

if [[ $checked -eq 0 ]]; then
  echo "No baseline artifacts were compared; refusing to pass an empty compatibility check." >&2
  exit 1
fi
if [[ $infrastructure_failures -gt 0 ]]; then
  exit 1
fi
if [[ "$mode" == "fail" && $compatibility_failures -gt 0 ]]; then
  exit 1
fi
