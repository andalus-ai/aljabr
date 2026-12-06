# Aljabr Computational Capability Inventory

<<<<<<< HEAD
**Snapshot:** 2026-11-01  
**Branch audited:** `main`  
**Method:** GitHub recursive source-tree inspection, Gradle settings/build-file inspection and targeted source review  
**Status:** Source-level inventory; no Gradle build or test task was executed for this review.

> This inventory records observable repository structure and representative source evidence. A class or module existing in the tree does not prove production readiness, broad numerical correctness, or support on every backend.

## 1. Executive findings

Aljabr already has meaningful computational foundations: a public tensor abstraction, tensor operations, a CPU SIMD backend, neural-network layers, tokenizer algorithms/contracts, model-family modules, and legacy autograd/training code.

However, the current repository structure is still strongly oriented around tensor/model execution and LLM/model-format integration. The inspected tree does **not** show dedicated first-class modules for general-purpose linear algebra, probability/distributions, statistical inference, classical ML algorithms, time-series analysis, or scientific computing.

The immediate recommendation is **not** to add a large set of new Gradle modules yet. First stabilize the tensor/numerical contracts, extract and validate the reusable statistics and ML capability surface, and separate model-runtime concerns from the computational foundation.

## 2. Repository shape observed

The recursive tree returned 6,408 entries (not truncated). At this snapshot it contains:

| Area | Observed structure | Interpretation |
|---|---:|---|
| Core Gradle build files | 24 under `core/*` | Tensor, NN, SPI, model-format, storage and legacy autograd areas |
| Backend Gradle build files | 11 | CPU and several accelerator/native integration projects |
| Model Gradle build files | 259 | Very broad model-family integration surface |
| Dedicated statistics/math/ML/NLP top-level directories | None found | No clearly separated domain-computation module family yet |

The 259 model build files are dynamically included by `settings.gradle.kts` when the model directory contains a Gradle build file. This is a large model integration catalogue; it should not be mistaken for 259 independently validated algorithms or fully supported model execution paths.

## 3. Existing capabilities and evidence

### 3.1 Tensor and numerical execution — present

Primary module: [core/aljabr-tensor](../../core/aljabr-tensor)

Evidence:
- `Tensor` exposes arithmetic, scalar operations, matrix multiplication, reshape, slicing, reductions, transpose, softmax/log-softmax, common activations, normalization, convolution, pooling, attention and embedding operations.
- `Shape` validates non-negative dimensions and detects element-count overflow.
- `TensorOps.einsum` provides an explicit-equation F32 CPU reference implementation for supported einsum cases. Its own documentation states that it enumerates the full index space and is not an optimized large-contraction kernel.
- Tensor factory, default tensor, lazy graph and memory/buffer abstractions exist.
- Tests cover tensor shape, dtype, tensor operations, lazy execution, memory pools and a tensor research quickstart.

Representative sources:
- [Tensor.java](../../core/aljabr-tensor/src/main/java/tech/kayys/aljabr/core/tensor/Tensor.java)
- [TensorOps.java](../../core/aljabr-tensor/src/main/java/tech/kayys/aljabr/core/tensor/TensorOps.java)
- [Shape.java](../../core/aljabr-tensor/src/main/java/tech/kayys/aljabr/core/tensor/Shape.java)
- [TensorResearchQuickstartTest.java](../../core/aljabr-tensor/src/test/java/tech/kayys/aljabr/core/tensor/TensorResearchQuickstartTest.java)

**Assessment:** good low-level starting point. A general linear-algebra API is not yet established by the existence of tensor `matmul` or einsum. The reviewed public tensor interface does not expose a complete solver/decomposition surface (for example LU/QR/SVD/eigenvalue/least-squares APIs).

### 3.2 CPU compute backend — present

Primary module: [backend/cpu/aljabr-backend-cpu](../../backend/cpu/aljabr-backend-cpu)

Evidence:
- CPU operations use the Java Vector API for pointwise operations and activations.
- Dedicated matrix multiplication, normalization and quantize/dequantize operation classes exist.
- The CPU backend has focused tests for selected operations.

Representative sources:
- [CpuOps.java](../../backend/cpu/aljabr-backend-cpu/src/main/java/tech/kayys/aljabr/backend/cpu/ops/CpuOps.java)
- [MatmulCpu.java](../../backend/cpu/aljabr-backend-cpu/src/main/java/tech/kayys/aljabr/backend/cpu/ops/MatmulCpu.java)

**Assessment:** a useful CPU execution path exists, but operator coverage, numerical tolerances, concurrency, edge cases and parity must be tracked per operation. Do not infer complete scientific-computing coverage from a backend implementation.

### 3.3 Neural-network building blocks — present

Primary module: [core/aljabr-nn](../../core/aljabr-nn)

The inspected source includes:
- Linear, convolution, pooling and embedding layers.
- Activations, normalization, dropout and transformer/attention components.
- Loss functions including regression, classification and divergence/ranking families.
- `NNModule` parameter, buffer, child-module and state-dictionary abstractions.

Representative sources:
- [NNModule.java](../../core/aljabr-nn/src/main/java/tech/kayys/aljabr/core/nn/NNModule.java)
- [Loss.java](../../core/aljabr-nn/src/main/java/tech/kayys/aljabr/core/nn/Loss.java)

**Assessment:** neural-network construction primitives are present. This is not equivalent to a validated end-to-end training framework; autograd, optimizer semantics, parameter ownership and backend gradient coverage remain separate gates.

### 3.4 Autograd, training utilities and ML metrics — present but opt-in / legacy

Primary source area: [core/autograd](../../core/autograd)

The source tree contains:
- Gradient-function implementations and an autograd engine.
- SGD and AdamW optimizer classes, optimizer state and gradient utilities.
- Dataset, batch and data-loader abstractions.
- Trainer/training-loop, checkpoint, precision and scheduler utilities.
- Regression and classification metrics, NLP metrics, cross-validation and randomized search utilities.

Important build facts:
- `settings.gradle.kts` excludes `:core:autograd` from the default build; it is included only with `-PwithLegacyAutograd=true`.
- `core/autograd/build.gradle.kts` references `aljabr-ir:0.1.0-SNAPSHOT` and `aljabr-trainer-api:0.1.0-SNAPSHOT`, in addition to local tensor/core projects.
- The reviewed SGD and AdamW collection-based `step(Collection<Tensor>)` APIs explicitly throw `UnsupportedOperationException`, because the tensor API does not provide mutable parameter assignment. The named-map overload replaces map entries with new tensor values.
- The source audit [Research and Training Readiness](RESEARCH_TRAINING_READINESS.md) records additional graph/gradient and API canonicalization gaps.

Representative sources:
- [settings.gradle.kts](../../settings.gradle.kts)
- [SGD.java](../../core/autograd/src/main/java/tech/kayys/aljabr/train/SGD.java)
- [AdamW.java](../../core/autograd/src/main/java/tech/kayys/aljabr/train/AdamW.java)
- [RegressionMetrics.java](../../core/autograd/src/main/java/tech/kayys/aljabr/metrics/RegressionMetrics.java)
- [ClassificationMetrics.java](../../core/autograd/src/main/java/tech/kayys/aljabr/metrics/ClassificationMetrics.java)

**Assessment:** there is a useful but non-default legacy ML/training codebase. Do not advertise general training or classical ML support until the module is build-visible through a supported path and the documented acceptance tests pass. Metrics are not statistical inference.

### 3.5 NLP tokenizer foundations — present

Primary module: [core/aljabr-spi-tokenizer](../../core/aljabr-spi-tokenizer)

The source tree includes tokenizer interfaces and implementations/contracts for BPE, GPT-2 pre-tokenization, Hugging Face BPE loading, chat templates and streaming decode.

Representative source:
- [Tokenizer.java](../../core/aljabr-spi-tokenizer/src/main/java/tech/kayys/aljabr/spi/tokenizer/Tokenizer.java)

The model catalogue includes many language and multimodal model-family projects (259 Gradle model builds across the catalogue).

**Assessment:** tokenizer and model-specific NLP integration foundations exist. General-purpose NLP feature engineering (e.g. TF-IDF/vectorizers), classical text classification/clustering and broad NLP evaluation should be separately inventoried and validated. Model-family directories alone do not establish those capabilities.

### 3.6 Model formats, storage and inference-oriented integrations — present

The core tree includes GGUF, Safetensors, RocksDB and HelixDB-related modules, alongside model/inference/plugin SPIs. These are important framework capabilities but are not substitutes for statistical or mathematical algorithm families.

## 4. Capability gap matrix

Status labels below describe this source inspection, not release readiness.

| Capability family | Inventory status | Evidence / gap |
|---|---|---|
| Tensor abstraction and core arithmetic | Present | Public tensor API and tests; operation semantics/coverage need a capability matrix |
| CPU numerical kernels | Present | SIMD operations and matmul; operator-level numerical parity remains to be established |
| General linear algebra | Partial foundation | Tensor matmul/einsum; no reviewed public decomposition/solver API |
| Probability and distributions | Not located as a dedicated capability | No dedicated module or reviewed distribution/sampling API family |
| Descriptive statistics | Not located as a dedicated capability | Some model metrics exist in legacy autograd, but not a reusable statistics API |
| Statistical inference and tests | Not located | No dedicated inference/test/CI/power API family observed |
| Regression algorithms | Partial / legacy evidence | Regression evaluation metrics exist; metrics do not implement regression estimators |
| Classical ML algorithms | Partial / legacy evidence | Cross-validation/search and metrics exist in opt-in legacy tree; core estimator catalog not established |
| Deep-learning layers | Present | NN module and layers exist |
| Autograd and optimizers | Present but gated / not fully validated | Legacy module opt-in; optimizer collection API explicitly unsupported |
| NLP tokenization | Present | Tokenizer contracts and BPE implementations |
| NLP vectorization / classical NLP | Not located as a dedicated capability | No reviewed TF-IDF/vectorizer/feature pipeline module |
| Time-series / survival / Bayesian / causal methods | Not located | No dedicated module or reviewed implementation family |
| Scientific simulation / numerical solvers | Not located | No dedicated module or reviewed API family |
| Hardware backends | Present, unevenly gated | CPU/CUDA/Metal included in settings; HAT requires special JDK 26; some backend projects commented/optional |
| Reproducible experiment system | Partial / legacy evidence | Trainer/checkpoint/metrics sources exist in opt-in legacy tree; supported integrated workflow not verified |

## 5. Recommended module direction

Do not make one Gradle module per algorithm. Keep modules cohesive and dependencies shallow. Proposed future boundaries, subject to ADRs and source-level dependency analysis:

| Proposed module family | Responsibility | Dependency direction |
|---|---|---|
| `aljabr-numerics` (or equivalent) | Stable scalar functions, tolerances, precision, random generators and numerical helpers | Depends on minimal core; no NN/agent/runtime dependencies |
| `aljabr-linear-algebra` | Decompositions, solvers, sparse structures and matrix algorithms | Depends on tensor/numerics contracts |
| `aljabr-statistics` | Descriptive statistics, distributions, estimation, tests, intervals, resampling and diagnostics | Depends on numerical/linear-algebra APIs; no deep-learning dependency |
| `aljabr-ml-classical` | Estimators, preprocessing, feature pipelines, model selection and evaluation | Depends on statistics/linear algebra; no GPU requirement |
| `aljabr-autograd` / NN training surface | Canonical gradient and optimizer APIs, parameter ownership and differentiable operations | Depends on tensor and NN; replace legacy integration only after parity tests |
| `aljabr-nlp` | General NLP preprocessing/vectorization/embeddings and evaluation primitives | Depends on tokenizer and classical ML contracts where appropriate |
| Optional scientific extensions | Time-series, Bayesian, survival, simulation, signal/spatial methods | Separate optional modules only when each has a real consumer and acceptance suite |

These are candidate names only. Before creating them, map current packages and external dependencies, especially the legacy autograd package and any math functionality hidden in existing model/backend modules.

## 6. Priority implementation sequence

1. **Capability registry and inventory:** record algorithm IDs, module, source location, maturity, test evidence, backend support and known limitations.
2. **Numerical contract baseline:** define precision/tolerance conventions, deterministic random sources, shape/dtype semantics and reference-test utilities.
3. **Linear algebra:** inventory and implement only the needed decomposition/solver primitives with CPU reference tests.
4. **Statistical core:** distributions, descriptive summaries, estimation, confidence intervals, hypothesis tests, resampling and effect sizes.
5. **Classical ML:** preprocessing, regression/classification estimators, clustering, dimensionality reduction and leakage-aware evaluation.
6. **Training readiness:** reconcile autograd/NN APIs and prove deterministic tiny-model convergence in CI.
7. **NLP foundation:** vectorization and reusable text features beyond tokenizer/model loading.
8. **Advanced domains:** time-series, Bayesian, survival, causal and scientific simulation as independently accepted extensions.

## 7. Immediate blockers and cautions

- **Build visibility:** `:core:autograd` is excluded by default and depends on snapshot artifacts not defined in this repository's inspected tree.
- **API ownership:** `Tensor` is documented as immutable for mathematical properties and lacks a public assignment/parameter mutation contract; optimizer APIs must be explicit about replacement versus mutation.
- **Numerical semantics:** public APIs need documented dtype/device support, edge-case behavior and tolerance policies before broad algorithm additions.
- **Module sprawl:** the model catalogue is already very large. Avoid adding hundreds of algorithm/model modules without stable shared contracts and meaningful independent test suites.
- **Backend parity:** a class in CPU/CUDA/Metal source is not evidence that the same operator is supported and numerically equivalent across devices.
- **JDK baseline:** Aljabr documents JDK 25; downstream consumers must align or use a process/service boundary.

## 8. Recommended next engineering decision

Approve a small foundational milestone before expanding algorithm breadth:

- Define `Numerics` and `LinearAlgebra` public API boundaries.
- Decide whether to adopt an established Java math library behind Aljabr-owned adapters or implement a small CPU reference subset first.
- Establish reference fixtures and tolerance policy.
- Publish one clean, minimal consumer example that resolves only tensor + CPU + numerical foundation.
- Keep statistics independent from deep learning, GPU, model formats and agent frameworks.

This creates the substrate Farabi needs without making Farabi's runtime depend on all of Aljabr.

## 9. Related documents

- [Computational Framework Scope](COMPUTATIONAL_FRAMEWORK_SCOPE.md)
- [Framework Architecture](FRAMEWORK_ARCHITECTURE.md)
- [Research and Training Readiness](RESEARCH_TRAINING_READINESS.md)
- [Tensor Research Quickstart](../examples/TENSOR_RESEARCH_QUICKSTART.md)
- [Farabi Statistical Intelligence](https://github.com/andalus-ai/farabi/blob/main/docs/STATISTICAL_INTELLIGENCE.md)
=======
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
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
