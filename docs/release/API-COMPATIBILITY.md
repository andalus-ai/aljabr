# Public API compatibility

Aljabr uses the published `0.2.0-alpha.1` artifacts as its first compatibility baseline.

## Policy

- Public binary and source compatibility are checked for the foundational release modules.
- Existing public APIs remain available during the compatibility window, including APIs annotated `@Deprecated` or `forRemoval = true`. Deprecation is a migration signal, not permission to break consumers immediately.
- New APIs may be added compatibly. Do not remove or change public signatures merely to eliminate deprecation warnings.
- A removal or incompatible signature change requires an explicitly planned breaking release, migration guidance, and a reviewed compatibility report.
- Exclusions are exceptional. Every exclusion supplied through `ALJABR_API_COMPATIBILITY_EXCLUDES` must have a written rationale in the PR; do not exclude entire packages to make a check pass.
- The initial module set is intentionally focused on tensor, CPU backend, NN/autograd/optimizers, numerics/linear algebra, core, and core SPI. Extend it as more artifacts become stable public contracts.

## Run

Requires JDK 25+, curl, and a GitHub token with `read:packages`.

```bash
export GITHUB_ACTOR="<github-username>"
export GITHUB_TOKEN="<token-with-read:packages>"

# Audit and produce reports without failing on existing baseline drift.
bash scripts/compatibility/check-api-compatibility.sh

# Enforce binary and source compatibility after the baseline audit is clean.
ALJABR_API_COMPATIBILITY_MODE=fail \
  bash scripts/compatibility/check-api-compatibility.sh 0.2.0-alpha.1 0.2.1-SNAPSHOT
```

Arguments are baseline version and candidate version. The candidate defaults to the root build's current `0.1.0-SNAPSHOT`; override it explicitly when needed. Reports are written under `build/reports/api-compatibility/`.

The audit mode is deliberately non-blocking while the first released baseline is assessed. Switch CI to enforcement only after reviewing and resolving any pre-existing incompatibilities. A missing baseline artifact or a module that cannot be compared is always reported as an error; an empty comparison cannot pass silently.
