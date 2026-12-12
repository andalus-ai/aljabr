# Aljabr Computational Capability Inventory

**Refresh date:** 2026-12-02  
**Repository:** `andalus-ai/aljabr`  
**Branch audited:** `main`  
**Source baseline:** `00adb922b8bfd73cb31a9aa8bc4f9f6656626bbc` (latest main commit observed during this refresh)  
**Method:** Current `settings.gradle.kts`, root `build.gradle.kts`, current unified architecture, previous source inventory and training-readiness audit, plus recent main-branch commit metadata.  
**Validation:** Static repository inspection only. No Gradle command, resolved dependency report, source compilation, or test task was executed in this review.

> This refresh corrects the repository/build-graph picture from the 2026-11-01 inventory. It does not claim that every included project compiles, that every source capability is complete, or that the runtime/build graph has been validated. Historical source findings below remain historical until rechecked against current source.

## 1. Executive findings

Aljabr's architectural direction is coherent: one Aljabr-owned Java programming model, independently consumable capability modules, optional execution providers, and downstream product integrations. The current repository layout has evolved materially since the previous inventory. In particular, numerical/ML projects are now mapped under `:plugins:ml`, reusable engines are discovered under `:engine`, and several legacy integrations are explicitly excluded from the default project graph.

The immediate task is therefore **not** to add another layer of modules or begin a broad DataFrame/statistics implementation. First establish the current source and build truth for the projects that already exist, then define stable contracts and conformance tests around those projects.

Key findings from the current build files:

1. `settings.gradle.kts` directly discovers projects under `core` and `spi`, recursively discovers projects under `engine`, `tools`, and `integration`, and separately discovers backend and model-family projects.
2. Numerical and ML artifact coordinates currently map to `:plugins:ml:aljabr-numerics`, `:plugins:ml:aljabr-linear-algebra`, `:plugins:ml:aljabr-tensor`, and related projects. Do not use the old `:core:aljabr-*` paths from the November inventory as current Gradle paths.
3. Autograd is still opt-in, now through `-PwithAutograd=true`; the current excluded path is `plugins/ml/autograd`. The older audit's `:core:autograd` path is stale.
4. Storage providers, the legacy plugin-core implementation, legacy CUDA/ROCm integrations, Blackwell and HAT have explicit opt-in/exclusion rules. Diffusion has its own nested model namespace.
5. The root build now scopes Vector API compiler/runtime flags to a set of projects and makes Jandex generation opt-in. However, preview/native-access flags, publication setup, repositories and dependency resolution policy still need a clean consumer/build audit.

## 2. Current project and build topology

The following is confirmed by the current `settings.gradle.kts` and root `build.gradle.kts`; it is a project-discovery map, not proof that every project is buildable.

| Area | Current inclusion mechanism | Interpretation |
|---|---|---|
| Core | Direct child projects under `core` | Foundational runtime, shared contracts and infrastructure |
| SPI | Direct child projects under `spi` | Public extension and integration contracts |
| Engines | Recursive discovery under `engine` | Independently installable computational and format/domain engines |
| Tools | Recursive discovery under `tools` | Developer-facing tools; reusable logic should remain in library contracts |
| Integrations | Recursive discovery under `integration` | Cross-module adapters and integrations |
| ML plugins | Recursive discovery under `plugins`; legacy autograd subtree excluded unless enabled | ML capability implementations and optional training primitives |
| Backends | Recursive discovery under `backend`, with legacy/experimental paths excluded | CPU and supported hardware providers; HAT requires a separate Babylon JDK |
| Diffusion | Recursive discovery under `models/diffusion` | Separately installable diffusion model subsystem |
| Model families | Direct `models/aljabr-model-*` projects | Model-specific implementations; inclusion is not model validation |

### 2.1 Current opt-in properties

| Property | Effect |
|---|---|
| `withLegacyPluginCore` | Includes the legacy plugin-core implementation |
| `withRocksDb` | Includes the RocksDB storage provider |
| `withOffHeapStore` | Includes the FFM off-heap storage provider |
| `withHelixDb` | Includes the deprecated HelixDB-named adapter |
| `withAutograd` | Includes the legacy autograd integration |
| `withBlackwell` | Includes the Blackwell runner while it is being ported |
| `withLegacyCudaKernelPlugin` | Includes the older CUDA kernel-plugin integration |
| `withLegacyRocmKernel` | Includes legacy ROCm runner/plugin integrations |
| `withHat` | Includes HAT; requires `babylonJdkPath` or `BABYLON_JDK_HOME` |
| `aljabr.generateJandexIndex=true` | Enables optional Jandex index generation |

Storage providers are explicitly optional; the HelixDB-named module is described in settings as a deprecated adapter, while the off-heap provider is an ephemeral in-process FFM memory implementation. Do not treat either as a foundational numerical dependency.

### 2.2 Important current module-coordinate mapping

The root build's project substitutions currently map these public coordinates to the following Gradle projects:

| Artifact coordinate | Gradle project |
|---|---|
| `aljabr-numerics` | `:plugins:ml:aljabr-numerics` |
| `aljabr-linear-algebra` | `:plugins:ml:aljabr-linear-algebra` |
| `aljabr-signal` | `:plugins:ml:aljabr-signal` |
| `aljabr-tensor` | `:plugins:ml:aljabr-tensor` |
| `aljabr-nn` | `:plugins:ml:aljabr-nn` |
| `aljabr-autograd` | `:plugins:ml:aljabr-autograd` |
| `aljabr-autograd-nn` | `:plugins:ml:aljabr-autograd-nn` |

These substitutions establish intended in-repository coordinates and dependency wiring; they do not prove that the modules are included in the default build, compile, publish correctly, or resolve externally. In particular, autograd remains opt-in.


### 2.3 Numerical foundation: current dependency and consumer map

A static review of the ten Gradle build files directly under `plugins/ml` found one declared dependency edge between the numerical-foundation projects:

| Consumer project | Declared dependency | Why it exists | Interpretation |
|---|---|---|---|
| `:plugins:ml:aljabr-linear-algebra` | `api(project(":plugins:ml:aljabr-numerics"))` | `Tolerance` is part of public decomposition signatures | Correct foundation-to-capability dependency; consumers of the linear-algebra artifact also need the numerical contract on their compile classpath |

The inspected build files for `aljabr-tensor`, `aljabr-nn`, `aljabr-optim`, `aljabr-autograd` and `aljabr-autograd-nn` do not currently declare a direct dependency on either numerical-foundation project. This is an observation about declared Gradle edges, not proof that no source code uses equivalent concepts or receives types transitively.

Use the following ownership and reuse rules when extending these modules:

- **Numerics** owns small, dependency-light contracts: precision profiles, tolerances, finite-value checks, non-finite policies and deterministic random sources. It should remain usable without tensors, neural networks, models or hardware providers.
- **Linear algebra** owns reusable dense matrix/vector algorithms and decomposition/solver semantics. It depends on Numerics because numerical tolerances are part of its public API.
- **Tensor and backends** own tensor shape/dtype/layout, storage, memory lifetime and tensor-kernel execution. Do not route ordinary tensor operations through dense `Matrix`/`Vector` objects or add a linear-algebra dependency merely to reuse a dot product or matrix multiplication.
- **Neural-network and autograd modules** should use tensor operations for tensor-shaped computation. They may consume Numerics directly when they need a shared numerical contract (for example, a tolerance or deterministic random-source contract) that is not already owned by Tensor.
- **Optimizers** should continue to express parameter updates through their tensor/parameter abstraction. A direct Linear Algebra dependency is justified only for an algorithm that genuinely solves or decomposes a general linear system; it is not a default optimizer dependency.
- **Future statistics, classical-ML and scientific-computing capabilities** should consume Linear Algebra for operations such as least-squares fitting, PCA/SVD, covariance eigensolvers and numerical linear solves, rather than copying those algorithms. Their own domain semantics remain in their respective capability modules.

The first safe integration opportunities are algorithm-level consumers with a real decomposition requirement (for example, PCA or least-squares regression), not low-level tensor kernels. Before adding any dependency, identify the concrete algorithm, its shape/precision requirements, and whether the operation belongs in a tensor backend or a reusable CPU-reference algorithm.

**Evidence boundary:** this is a static review of current module build files and selected module documentation. It does not include a source-wide import/use scan, resolved Gradle dependency report, compilation or tests. Re-run those checks before treating this map as a complete dependency audit.

## 3. Capability status: what is and is not established

Use the following maturity states in all inventories and release claims:

- **Located:** a project or source implementation exists.
- **Build-visible:** included in the selected Gradle build.
- **Build-validated:** compiles in the declared supported build profile.
- **Test-validated:** focused correctness tests pass.
- **Conformance-validated:** behavior is checked against Aljabr reference semantics and supported providers.
- **Stable:** public API and compatibility policy are established.
- **Optimized:** repeatable workload benchmarks demonstrate an improvement.

A module being present or included does not imply any later state.

| Capability family | Current assessment | Evidence / next verification |
|---|---|---|
| Numerical primitives | Project coordinate exists under `:plugins:ml`; implementation maturity not revalidated | Inspect public API, algorithms, tests, and downstream dependency graph |
| Linear algebra | Project coordinate exists under `:plugins:ml`; API/algorithm coverage not revalidated | Inspect decomposition, solver, sparse and least-squares coverage; establish reference fixtures |
| Tensor and array computation | Project coordinate exists under `:plugins:ml`; implementation maturity not revalidated | Recheck dtype/shape, broadcasting, indexing, views/copies, reductions, layouts, ownership and operation coverage |
| CPU execution | CPU backend is part of the current backend discovery model and is listed in Vector API configuration | Recheck supported operators, scalar/reference path, numerical parity, edge cases and fallback semantics |
| Neural-network primitives | Project coordinate exists under `:plugins:ml` | Recheck parameter/state ownership, layer contracts, loss semantics and CPU reference tests |
| Autograd and optimizers | Opt-in integration, not part of the default plugin discovery profile | Resolve legacy dependencies, build visibility, gradient coverage, optimizer update semantics and deterministic convergence |
| Probability and statistics | No current source-level coverage claim made by this refresh | Locate actual distributions, estimators, inference tests, resampling and diagnostic APIs before deciding whether to extend or create a module |
| Classical ML | Engine/plugin layout exists, but complete estimator coverage is not established | Inventory preprocessing, regression/classification, clustering, dimensionality reduction, model selection and leakage-aware evaluation |
| Scientific computing | Architecture target only until concrete source and test evidence is collected | Inventory ODE/PDE, optimization, signal, simulation, numerical integration and domain solvers individually |
| Tabular data / DataFrame | Architectural extension direction only | Find existing consumers and source before choosing an Aljabr-owned API or adapter |
| NLP foundations | Tokenizer/model integrations exist in the repository architecture; general-purpose NLP algorithms not established by model catalogue size | Recheck tokenizer contracts, vectorizers, text features and evaluation separately |
| Multimodal/audio/diffusion | Independently scoped model/engine areas exist | Validate each modality/model family independently; a frontend or descriptor is not proof of executable inference |
| GPU/native providers | Optional and profile-dependent | Validate each operator, dtype, shape and platform; do not advertise provider-wide parity |
| Distributed computation | Architectural direction only | No capability claim until partition, aggregation, consistency and failure semantics have conformance tests |

### 3.1 Historical source findings requiring revalidation

The 2026-11-01 inventory and 2026-10-29 training-readiness audit recorded the following observations. They are retained as investigation leads, **not asserted as current defects**:

- Tensor APIs and CPU Vector API kernels existed, but complete general-purpose linear algebra was not established by tensor matrix multiplication/einsum alone.
- Neural-network layers existed; this did not prove an end-to-end training workflow.
- The legacy autograd integration was excluded from the default build and referred to snapshot trainer/IR artifacts.
- Collection-based SGD/AdamW update paths were reported as unsupported/no-op, while named-map overloads replaced tensor values.
- Autograd gradient capability signaling and the duplicate `NNModule` / legacy `Module` abstractions required review.
- Probability, statistical inference, broad classical ML and scientific solver families were not established by that source inspection.

The legacy paths and current Gradle layout have changed. Re-open the current files and tests before carrying any of these findings into an implementation PR.

## 4. Current build-integrity observations

The root build file has already changed relative to the November 1 audit:

| Concern | Current static observation | Remaining verification |
|---|---|---|
| Java baseline | Java toolchain 25 is applied to subprojects | Confirm supported consumer JDK policy and compile profiles |
| Preview flags | `--enable-preview` is still added to all Java compile tasks and test/JavaExec JVMs | Determine which modules actually require preview features and scope flags |
| Vector API | `jdk.incubator.vector` is added only for a configured set of projects | Verify the list against actual imports and runtime test paths |
| Native access | `--enable-native-access=ALL-UNNAMED` remains on all test/JavaExec tasks | Scope to modules/tests using FFM/native access |
| Jandex | Index generation is now opt-in through `aljabr.generateJandexIndex` | Verify no required consumer silently depends on generated index |
| Publication | `maven-publish` and a `mavenJava` publication are configured for subprojects | Define/verify a supported publication allowlist and clean consumer metadata |
| POM identity | Current generated metadata is configured for Andalus AI and MIT | Generate and inspect actual POM/module metadata |
| Repositories | Google Maven, Maven Central and Maven Local are configured broadly | Keep Maven Local out of clean release/consumer verification |
| Dependency substitutions | Root configuration still installs project substitutions and broad missing-version fallbacks | Scope integration-specific substitutions and inspect resolved dependency graphs |

The current build no longer matches the November audit in several important areas. In particular, Jandex is opt-in, Vector API flags are scoped, and POM identity/license metadata now names Andalus AI/MIT. Do not repeat the older audit's stale Wayang/Apache metadata finding as a current defect.

The remaining global preview/native-access flags, broad repository configuration, publication configuration and resolution rules deserve a separate build-integrity PR backed by Gradle execution and generated metadata.

## 5. Ecosystem ownership and dependency direction

The current unified architecture remains the source of truth for product boundaries:

- **Aljabr:** numerical and mathematical semantics, tensor/array and memory contracts, reusable algorithms, computational APIs, provider SPI, conformance and diagnostics.
- **AQLI:** serving-time model/session lifecycle, inference requests, scheduling, generation policy, streaming, serving APIs and deployment operations.
- **Tafkir:** training/adaptation workflows, training-specific dataset pipelines, experiment orchestration and fine-tuning policy.
- **Farabi:** research/analytics product workflows, provenance, interpretation and presentation.
- **Toba:** data/lakehouse connectivity and source adapters.
- **Batik/Tenun:** visualization and presentation.

The dependency direction is inward: AQLI, Tafkir and other products consume Aljabr; Aljabr must not depend on those products. Aljabr may own reusable tensor/autograd/optimizer/training primitives, but Tafkir owns orchestration and adaptation workflows. AQLI must be able to consume inference-capable Aljabr artifacts without pulling in training-only modules.

## 6. Implementation sequence and acceptance gates

### Phase 0 — finish the current source audit

1. Run `./gradlew projects` and archive the actual project graph for the default and opt-in profiles.
2. Inspect the current source and tests behind the `:plugins:ml:aljabr-numerics`, `:plugins:ml:aljabr-linear-algebra`, `:plugins:ml:aljabr-tensor`, `:plugins:ml:aljabr-nn` and CPU backend projects.
3. Inspect the current autograd/optimizer projects with `-PwithAutograd=true`; record unresolved external artifacts and supported tasks.
4. Build a source-to-capability map with maturity, API entry point, dependencies, test evidence, provider support and known limitations.
5. Inspect AQLI/Tafkir consumer dependencies and prove the intended direction through resolved Gradle reports.

**Gate:** a reviewed inventory and dependency map with no unverified “supported” claims.

### Phase 1 — public computational contracts

Stabilize Aljabr-owned contracts before expanding domain breadth:

- numerical precision, tolerances, deterministic random sources and error semantics;
- dtype, shape, layout, broadcasting and indexing semantics;
- tensor/array ownership, borrowing, aliasing, mutation, view/copy and lifetime;
- linear-algebra operation contracts and solver/decomposition result semantics;
- execution/provider capability descriptors, selection diagnostics and conformance tests.

Do not add a separate `NDArray` abstraction until current tensor/array consumers demonstrate a distinct semantic need. Avoid parallel public types that duplicate shape, dtype, memory or execution contracts.

**Gate:** API specification, compatibility policy, CPU reference tests and consumer examples.

### Phase 2 — correctness of existing ML foundations

Reconcile the autograd and optimizer integration with the current module graph. Require numerical gradient checks for supported operators, explicit errors for unsupported gradients, defined parameter mutation/replacement semantics, deterministic optimizer tests and a small CPU linear-regression convergence example.

**Gate:** opt-in training profile builds and tests independently; default inference-only consumers do not pull in Tafkir or training-only modules.

### Phase 3 — statistics and scientific computing

Only after the foundation contracts are stable, add or extend cohesive independently consumable capabilities:

1. Probability and distributions.
2. Descriptive statistics and statistical inference.
3. Numerical optimization and scientific solvers.
4. Classical ML estimators and preprocessing.
5. Time-series and domain-specific methods where a real consumer exists.

Use reference datasets, published algorithm fixtures, assumptions, numerical tolerances and edge-case tests. Keep statistics independent of deep learning and GPU dependencies.

### Phase 4 — structured data and interoperability

Treat DataFrame/Series as a separately selectable tabular capability, not part of the minimal tensor/numerics core. Define explicit conversion rules between columns and tensors, including null handling, dtype, layout, copying/aliasing and ownership. Evaluate Arrow, Parquet and existing JVM libraries behind optional adapters.

Interop candidates such as EJML, Hipparchus, Apache Commons Math, Smile, Tribuo and Arrow must be evaluated for licensing, maintenance, JDK compatibility, semantics, dependency footprint and adapter cost. Public signatures, errors, configuration and lifecycle remain Aljabr-owned. Python bridges remain optional and must never be required by a Java-only consumer.

### Phase 5 — providers and performance

Keep a pure-Java reference path as the correctness baseline. Add Vector API, FFM/native, Metal, CUDA, Vulkan, OpenCL, HAT or distributed providers only for demonstrated operations and workloads. Track support per operation/dtype/shape/platform, and require conformance parity before benchmarking.

**Gate:** repeatable benchmark results include JDK, OS, hardware, dtype, shape, warmup, repetitions and measurement method.

## 7. Required validation commands

Run these in a clean JDK 25 checkout; they were **not** executed during this static refresh:

```bash
./gradlew projects
./gradlew tasks --all
./gradlew :plugins:ml:aljabr-numerics:build
./gradlew :plugins:ml:aljabr-linear-algebra:build
./gradlew :plugins:ml:aljabr-tensor:build
./gradlew :plugins:ml:aljabr-nn:build
./gradlew :backend:cpu:aljabr-backend-cpu:build
./gradlew -PwithAutograd=true :plugins:ml:aljabr-autograd:build
```

Then capture `runtimeClasspath` dependency reports for each supported public artifact, inspect outgoing variants, generate POM/module metadata and build a minimal external consumer without Maven Local or composite-build substitution. Adapt task paths to the actual `./gradlew projects` output if the graph changes.

## 8. Decision summary

- Do not create a new repository or a Gradle project just to mirror NumPy, Pandas, SciPy or scikit-learn.
- Do not assume the previous `:core:aljabr-*` paths or `:core:autograd` path remain current.
- Do not treat source presence, Gradle inclusion, model catalogue size or provider descriptors as proof of validated capability.
- Do not move product workflows into Aljabr or make Tafkir mandatory for inference.
- Do not introduce third-party public types into Aljabr's stable API.
- First refresh source and build evidence; then stabilize contracts; then implement the highest-value correctness gaps.
