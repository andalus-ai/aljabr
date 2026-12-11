# SDK and Scientific Module Inventory

**Audit basis:** repository `main` at commit `a314e0ab1135f1c8defd5b36479ae58565117cc4` (2026-12-06).

This document records the source-backed baseline for the SDK facade and pandas-inspired DataFrame work. It is an inventory and decision record, not a claim that a new facade or DataFrame implementation exists.

## 1. Existing build and publication conventions

- Root project name is `aljabr`; root Gradle configuration sets group `tech.kayys.aljabr` and version from `aljabrVersion` (default `0.1.0-SNAPSHOT`).
- Subprojects apply Java and Maven Publish conventions. Each subproject is published from its Java component.
- Java toolchain is JDK 25.
- Gradle modules are discovered from directories containing their own `build.gradle.kts` or `build.gradle`; the repository does not use Java module descriptors (`module-info.java`) in the audited tree.
- Optional storage and legacy integrations are already excluded from the default project graph through explicit Gradle properties. This is a useful existing pattern for capability-level dependency minimization.

## 2. Existing reusable foundations

| Capability | Gradle project | Existing package/API | Dependency observations |
|---|---|---|---|
| Numerical contracts | `:plugins:ml:aljabr-numerics` | `tech.kayys.aljabr.numerics` | Dependency-light; current build applies `java`, not `java-library`. |
| Dense linear algebra | `:plugins:ml:aljabr-linear-algebra` | `tech.kayys.aljabr.linalg` | Applies `java-library`; exports Numerics with `api(project(...))` because public signatures expose `Tolerance`. |
| Tensor | `:plugins:ml:aljabr-tensor` | `tech.kayys.aljabr.core.tensor`, memory/backend packages | Applies `java-library`; exports diagnostics; CPU backend is test-only in the inspected build file. |
| Neural network | `:plugins:ml:aljabr-nn` | Existing NN implementation | Separate selectable module. |
| Autograd | `:plugins:ml:aljabr-autograd` | Existing autograd implementation | Separate selectable module. |
| Optimizers | `:plugins:ml:aljabr-optim` | Existing optimizer implementation | Separate selectable module. |
| Clustering API | `:engine:clustering:aljabr-clustering-api` | `tech.kayys.aljabr.clustering.api` | Already has a separate API artifact and dataset abstraction. |
| Forecasting API | `:engine:forecasting:aljabr-forecasting-api` | `tech.kayys.aljabr.forecasting.api` | Already has request/result/task/model contracts and a `SeriesForecast` type. |
| Time-series API | `:engine:timeseries:aljabr-timeseries-api` | `tech.kayys.aljabr.timeseries.api` | Existing `TimeSeries`, `CovariateSeries`, and related types. |

The linear algebra README lists LU, QR, pivoted QR, Cholesky (with rank-one update/downdate), Bunch-Kaufman LDL^T for symmetric indefinite matrices, thin SVD, symmetric eigen decomposition, general eigen decomposition with real/complex eigenvectors, Hessenberg reduction, real Schur, matrix exponential, matrix-free Krylov solvers (conjugate gradients and restarted GMRES), condition-number diagnostics, and least-squares APIs. These are CPU reference algorithms; the README explicitly distinguishes them from optimized BLAS/LAPACK implementations.

The Numerics module currently supplies precision/tolerance contracts, finite-value checks, non-finite policy, deterministic random sources, and stable norm support. Its README explicitly says it is not yet a statistical algorithm implementation.

## 3. SDK facade and DataFrame gap check

The audited source tree contains no dedicated SDK/facade Gradle module and no Java source paths or code-search matches for `DataFrame` or a general-purpose `Series` API.

This does **not** mean Aljabr has no dataset-like types: clustering, forecasting, and time-series already define domain-specific dataset/series contracts. The missing piece is a reusable, typed, column-oriented tabular abstraction that is independent of those domain modules.

No dedicated general statistics/probability module was identified in the audited Gradle module inventory. Statistical operations should therefore not be placed into the existing Numerics contracts module by assumption; a separate capability boundary should be designed.

## 4. Facade implementation decisions

1. Keep existing modules and algorithms authoritative. A facade must delegate to these APIs and must not reimplement numerical operations.
2. Do not introduce a single all-capabilities runtime facade that makes Tensor, NN, model formats, or providers mandatory.
3. First facade increment should be a small, dependency-light SDK entry point with capability-specific accessors or factories. Optional capabilities must be independently selectable and absent capabilities must fail with a clear, actionable diagnostic rather than triggering hidden classpath scanning.
4. Preserve the existing project coordinates and names. Any new artifact must be justified by an actual public dependency boundary and validated from an external Gradle and Maven consumer.
5. Make Numerics a proper Java library only when required for published API/variant behavior; verify the generated Gradle module metadata and Maven POM rather than changing the plugin mechanically.

## 5. DataFrame implementation decisions

1. Add a dedicated, independently selectable DataFrame project; do not put tabular types into Tensor, NN, or model modules.
2. Reuse the existing Numerics contracts where appropriate, but do not make dense linear algebra or Tensor a mandatory dependency for ordinary DataFrame operations.
3. Keep domain-specific `TimeSeries` and clustering datasets interoperable through adapters rather than replacing them.
4. Define dtype, null/missing-value, row/column ordering, ownership, view/copy, and mutation semantics before adding a broad pandas-like method surface.
5. Start with in-memory typed columns and a small set of core operations. CSV, Arrow, Parquet, Tensor interop, and streaming/chunked storage should remain optional adapters.

## 6. Next implementation sequence

- [ ] Add a minimal SDK facade module against the current project graph; no algorithms moved or duplicated.
- [ ] Add tests proving that the base SDK artifact does not pull Tensor, NN, model, or hardware-provider modules.
- [ ] Add capability registration/selection tests for present and absent optional modules.
- [ ] Add a standalone DataFrame module with schema, typed columns, Series, null semantics, and explicit ownership rules.
- [ ] Add external Gradle and Maven consumer fixtures and inspect resolved dependency graphs.
- [ ] Add style-conformance tests/examples (traditional Java, fluent API, facade, and JShell/JBang) that exercise the same canonical operations.

## 7. Scope and limitations

This inventory is based on the committed Gradle settings, root build configuration, module build files, README contracts, and repository tree at the audit commit above. It is not a full semantic audit of every public class or every transitive dependency. Dependency minimization must be verified from resolved consumer graphs and published metadata before it is described as complete.
