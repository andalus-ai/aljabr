# Aljabr Unified Computational Architecture

**Status:** Architecture direction and repository consolidation  
**Baseline:** 2026-11-03  
**Repository snapshot:** `main`, tree `017583d2441f0a3b890a8de94bd503df06d5f565`  
**Java baseline:** JDK 25, subject to per-module compatibility policy

> This document is the architectural source of truth for Aljabr's mission, ownership boundaries, layering and growth constraints. It reconciles the more focused scope, capability-inventory, framework, distribution and Gradle-audit documents linked below. It does not claim that every target capability is implemented, validated, optimized or published.

## 1. Decision

Aljabr is the **shared, Java-native computational framework** for the Andalus ecosystem. It owns a coherent programming model for reusable numerical, mathematical, statistical, scientific and machine-learning computation.

Aljabr is intentionally broad in the *capabilities it can host*, but must remain narrow in the *dependencies and runtime capabilities required by any one consumer*.

The governing principle is:

> One Aljabr-owned public programming model; cohesive capability modules; interchangeable execution providers; independently selectable distributions.

Aljabr is not a universal application framework, an inference server, a data platform, an agent runtime or a workflow product. It must not become a monolithic dependency that every consumer has to load.

## 2. Ecosystem ownership

| Project | Owns | Explicit boundary |
|---|---|---|
| **Aljabr** | Numerical and mathematical semantics, tensor/array and memory contracts, reusable algorithms, computational APIs, provider SPI, conformance and diagnostics | No product workflows, serving control plane, tenant governance or agent orchestration |
| **AQLI** | Serving-time model/session lifecycle and loading orchestration, inference requests, request scheduling, generation policy, client-facing streaming, serving APIs and deployment operations | Consumes Aljabr model/format loading primitives and computation; does not own general-purpose tensor/math algorithms |
| **Tafkir** | Training and adaptation workflows, dataset pipelines, experiment orchestration and fine-tuning policy | Consumes Aljabr primitives; must remain optional to Aljabr and ordinary AQLI inference |
| **Farabi** | Research/analytics product, data access, semantic layer, query/research planning, governance, provenance, interpretation and presentation | Selects and invokes computational methods; does not fork canonical algorithms |
| **NumU** | Shared platform foundation and infrastructure | Does not replace Aljabr's computational semantics |
| **Andalus / Andalus Framework** | General-purpose agent runtime, tools, planning and workflow orchestration | Does not become the numerical execution authority |
| **Toba** | Data/lakehouse connectivity, source adapters and query integration | Does not become a statistical-computation engine |
| **Batik / Tenun** | UI, visualization and presentation | Does not own algorithm execution or numerical interpretation |

Dependency direction is inward: products and runtimes consume Aljabr; Aljabr does not depend on them. Farabi can choose a statistical method and govern the research workflow, while Aljabr supplies the reusable algorithm and its diagnostics. If runtime or JDK compatibility prevents safe in-process use, the integration boundary belongs in a separately designed worker/service contract—not inverting dependencies.

## 3. The AQLI relationship: engine, not serving product

Aljabr began as a computational engine for AQLI, and that remains a first-class use case. The relationship should be:

- Aljabr supplies tensors, numerical kernels, memory/resource contracts, reusable model construction and format/weight-loading primitives, model computation and execution-provider abstractions.
- AQLI owns serving-time model/session lifecycle and loading orchestration, request batching and scheduling, token generation policy, client-facing streaming, cancellation policy, service APIs, deployment and operational controls.
- Aljabr owns provider descriptors, capability discovery, compatibility checks, provider initialization and explainable execution mechanisms. AQLI owns the production policy that chooses providers for serving profiles; standalone Aljabr applications choose policy through Aljabr's public contracts.
- AQLI may define requirements that motivate reusable Aljabr capabilities, but those requirements do not automatically make AQLI-specific orchestration part of Aljabr.
- Aljabr must be usable without AQLI. A numerics-only or statistics-only consumer must not load inference, model-format, tokenizer, GPU or serving dependencies.

This keeps Aljabr useful to AQLI without turning it into AQLI's control plane.

## 4. Layered architecture

The logical layers are:

```text
Products and applications
  Farabi | AQLI | Tafkir | Andalus applications
                  |
          Aljabr public APIs
                  |
     Cohesive capability modules
  Statistics | Scientific | Classical ML | Neural | NLP
                  |
       Computational foundations
  Numerics | Linear algebra | Tensor | Probability | Optimization
                  |
       Execution contracts / SPI
                  |
       Execution providers
  Pure Java | Vector API | Native/FFM | GPU | Distributed
```

### 4.1 Foundation

The foundation owns stable primitives and semantics: numerical precision/tolerances, shapes and dtypes, array/tensor and matrix/vector abstractions, memory ownership/lifetime, deterministic random-source contracts, common errors and diagnostics, and execution context/device contracts where justified.

Keep this layer small. It must not depend on domain algorithms, model catalogues, file-format integrations, accelerator SDKs, serving runtimes or products.

### 4.2 Capability modules

Domain capabilities are independently consumable modules built on the foundation. Candidate areas include linear algebra, probability/distributions, statistics, optimization, scientific computing, structured/tabular data, classical ML, autograd, neural primitives and NLP foundations.

These are capability areas, **not instructions to create one Gradle project per topic or algorithm**. Reuse existing projects and packages. Create or split a module only when it has:
- a coherent public API and ownership boundary;
- a useful independent consumer/dependency boundary;
- focused tests and a clear validation strategy;
- manageable dependencies and a lifecycle that can be versioned;
- a demonstrated use case.

Do not create a new module merely to mirror a Python package or to increase the module count.

### 4.3 Execution providers

The public API and mathematical semantics must be provider-independent. Providers implement existing Aljabr contracts; they do not redefine the public programming model.

- **Pure Java reference path:** always available and suitable as a correctness baseline.
- **Java Vector API:** optional SIMD implementation, isolated to modules that actually use it.
- **Native/FFM:** optional integration for libraries such as BLAS/LAPACK or FFT implementations, with explicit ABI, memory and resource-lifecycle validation.
- **GPU and specialized hardware:** optional, capability- and platform-gated.
- **Distributed:** optional execution strategy with explicit partitioning, aggregation, consistency and failure semantics.

A provider declaration is not proof of availability or correctness. Capability status must distinguish defined, implemented, installed, available, validated, stable and optimized. Automatic dispatch must be explainable; unsupported operations must fail clearly rather than silently claiming acceleration or falling back to an incompatible semantic path.

## 5. Aljabr owns its public programming model

This is a non-negotiable architectural constraint.

Consumers program against Aljabr-owned types, contracts, lifecycle rules, errors, diagnostics and semantics. Third-party projects—including Apache Commons Math, Hipparchus, EJML, Smile, Tribuo, OpenBLAS and other native libraries—may be evaluated as implementation dependencies behind internal adapters. They must not become the public API or define Aljabr's behavior.

In particular:
- Do not expose third-party matrix/tensor/model types in Aljabr public signatures.
- Do not leak third-party exceptions, lifecycle or configuration objects as the stable contract.
- Translate implementation-specific errors into Aljabr-owned error/result semantics.
- Preserve provider-independent numerical meaning; document tolerances where operation ordering or hardware precision changes results.
- Keep adapters replaceable and optional. A third-party implementation can accelerate or fill a validated capability, but it does not become the architecture.
- Do not add a dependency solely because a library has a feature; assess licensing, maintenance, compatibility, performance, semantics and adapter cost.

The same rule applies to native libraries: Aljabr's public API remains Java-native and stable even when an internal provider delegates to BLAS/LAPACK or another native implementation.

## 6. Anti-monolith and dependency rules

1. **Small foundation:** no all-capabilities facade as the required entry point.
2. **Opt-in domains:** consumers select only the capability artifacts they need.
3. **Opt-in providers:** no mandatory GPU SDK, native library, model catalogue or hardware runtime.
4. **No product dependencies:** Aljabr does not depend on AQLI, Tafkir, Farabi, NumU or Andalus application/runtime modules.
5. **No accidental re-exports:** use Gradle `api` only when a dependency's types are genuinely part of the module's public contract; otherwise use `implementation`.
6. **No premature module explosion:** prefer cohesive modules and preserve existing coordinates unless a migration is justified.
7. **No false tree-shaking promise:** first keep unwanted artifacts out of the dependency graph. JPMS/jlink, GraalVM Native Image and shrinking are later deployment optimizations with explicit compatibility tests.
8. **No premature BOM:** a BOM aligns versions of dependencies the consumer already selected; it does not add modules, remove classes or guarantee provider availability. Publish it only after artifact coordinates and release policy are reliable.
9. **No hidden build coupling:** compiler flags, native access, Jandex, substitutions and external composite builds must be scoped to modules that require them.
10. **No unverified capability claims:** source presence, project inclusion or a provider class does not prove correctness, production readiness or performance.

## 7. Distribution and developer workflows

Distribution should support three complementary mechanisms:

- **Feature artifacts:** the primary way to select capabilities.
- **BOM:** version alignment only, after publication metadata and release compatibility are established.
- **Starter bundles:** optional curated convenience sets (for example numerics, scientific, statistics, ML or research); they must not be mandatory and must not pull in heavyweight providers by default.

Gradle/Maven dependency selection is the first and most reliable form of modularity. JPMS and jlink can be adopted where module boundaries and runtime requirements justify them. Native-image/shrinking must be evaluated against reflection, ServiceLoader, FFM, resources and provider discovery.

Research workflows should reuse the same APIs:
- JBang for lightweight Java experimentation and promotion to a regular project.
- Jupyter through an established Java kernel (for example IJava), with Aljabr examples and reproducibility guidance; do not build a custom notebook kernel as a prerequisite.
- Gradle/Maven for production projects.
- An optional CLI may generate project configuration, inspect capabilities and help with setup; it must not become a second algorithm runtime.

## 8. Current repository baseline and interpretation

The live recursive Git tree inspected for this consolidation contains **6,484 entries** and is not marked truncated. It includes existing `aljabr-numerics`, `aljabr-linear-algebra`, `aljabr-tensor`, `aljabr-nn`, model/SPI/format projects and CPU/accelerator backend projects. The exact Gradle project graph remains `./gradlew projects`, not directory naming.

Existing evidence includes:
- Numerics contracts for precision/tolerance, validation and deterministic random sources.
- Dense CPU reference linear algebra implementations including LU, QR, Cholesky, SVD and eigen/Schur-related routines.
- Tensor abstractions and operations, memory/buffer code and lazy execution components.
- Neural-network building blocks and CPU/accelerator backend implementations.
- Existing model, tokenizer, format and storage integrations.

This evidence must be interpreted narrowly. It does not prove broad statistics, classical ML, scientific-computing or backend-parity coverage. In particular, a tensor matrix-multiply operation is not a complete linear-algebra API; a model catalogue is not a catalogue of validated general-purpose algorithms; and source presence is not proof of a passing build or production readiness.

The existing `COMPUTATIONAL_CAPABILITY_INVENTORY.md` and `GRADLE_DISTRIBUTION_AUDIT.md` are explicitly dated source/build-script snapshots and state that no Gradle build or test task was executed for those audits. Their findings are useful evidence, not fresh runtime validation. Refresh those audits before implementation decisions that depend on current source or resolved dependencies.

## 9. Delivery sequence and gates

| Phase | Focus | Required evidence before advancing |
|---|---|---|
| 0. Source of truth | Reconcile architecture documents, inspect source/build graph, map implemented vs planned capabilities and ownership | Reviewed inventory, dependency map, known limitations and prioritized backlog |
| 1. Build/release integrity | Publication allowlist and metadata, scoped compiler/build flags and substitutions, clean consumer fixtures | Generated POM/module metadata and minimal external consumers resolve without local/composite artifacts |
| 2. Public semantics | Stabilize numerics, tensor/array, linear-algebra, memory, errors and execution contracts | API specification, compatibility policy and conformance tests |
| 3. Provider architecture | Provider SPI, discovery, capability states, selection/fallback and validation | Pure Java reference path and provider conformance suite |
| 4. Computational foundations | Extend validated numerical, linear-algebra, probability/statistics, optimization and scientific capabilities | Algorithm-specific reference tests, assumptions, diagnostics and reproducibility |
| 5. Performance | Optimize Java kernels; add Vector API and selective FFM/native providers | Correctness parity plus repeatable, workload-scoped benchmarks |
| 6. ML/AI foundations | Classical ML, autograd, neural primitives and NLP foundations | Independent capability tests and explicit training/inference ownership |
| 7. Distribution/DX | Feature artifacts, BOM, starters, JPMS, JBang, Jupyter guidance and optional CLI | Clean consumer profiles and tested onboarding workflows |
| 8. Distributed computation | Partitioning, aggregation, scheduling and fault/consistency contracts | Distributed conformance and failure-injection evidence |
| 9. Ecosystem integration | AQLI, Tafkir, Farabi, NumU and Toba integrations; deployment profiles | Cross-repository compatibility tests and documented runtime boundaries |

Phases may overlap when dependencies are clear, but later convenience work must not conceal unresolved public API, build or correctness problems.

## 10. Immediate engineering priorities

The next implementation slice should be evidence-led and should not add a broad new domain surface yet:

1. Refresh the source inventory against the current tree and inspect representative public APIs, tests and module build files.
2. Run the Gradle project/configuration and dependency reports in a clean JDK 25 environment; this review has not executed them.
3. Fix build/release integrity issues identified by the Gradle audit, with scoped changes and focused consumer fixtures.
4. Define the Aljabr-owned public contracts and provider conformance model before adding more third-party adapters or accelerator paths.
5. Add statistical/scientific capabilities only after selecting a cohesive API and validation plan; keep each independently consumable.
6. Keep AQLI integration focused on engine contracts and execution primitives, not serving orchestration.

## 11. Existing architecture documents

This document consolidates direction; the following documents remain the detailed evidence and implementation references:

- [Computational Framework Scope](COMPUTATIONAL_FRAMEWORK_SCOPE.md) — domain taxonomy and ecosystem ownership.
- [Computational Capability Inventory](COMPUTATIONAL_CAPABILITY_INVENTORY.md) — source-level capability evidence and gaps.
- [Numerical Foundation Usage](NUMERICAL_FOUNDATION_USAGE.md) — current Numerics/Linear Algebra/Tensor/NN/Optimizer dependency edges, consumer guidance and adapter boundaries.
- [Framework Architecture](FRAMEWORK_ARCHITECTURE.md) — existing framework layers and execution design.
- [Modular Distribution Architecture](MODULAR_DISTRIBUTION.md) — artifact selection, BOM, providers and packaging.
- [Gradle Distribution Audit](GRADLE_DISTRIBUTION_AUDIT.md) — static build/publication configuration findings.
- [Implementation Boundary Audit](PHASE_0_2_IMPLEMENTATION_BOUNDARY_AUDIT.md) — current static findings for inference SPI ownership, format API placement, legacy integrations and build conventions.
<<<<<<< HEAD
=======
- [Implementation Cohesion Audit](IMPLEMENTATION_COHESION_AUDIT.md) — source-level triage of large execution, backend, model-configuration and accelerator integration classes.
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
- [Research and Training Readiness](RESEARCH_TRAINING_READINESS.md) — autograd and training readiness limitations.
- [Tafkir–Aljabr Dependency Direction](TAFKIR_ALJABR_DEPENDENCY_DIRECTION.md) — training integration boundary.
- [Quantized Tensor Interoperability](QUANTIZED_TENSOR_INTEROPERABILITY.md) — quantized tensor interoperability.

The README remains the entry point for users; this document is the architectural decision and roadmap reference. Detailed audit documents should retain their snapshot dates and evidence limitations until explicitly refreshed.


## External Extension and Plugin Architecture

Aljabr owns the public programming model and extension contracts. Implementations may live in this repository or in independently versioned external repositories. A consumer opts into an extension by adding its artifact and configuring or discovering its provider; installing Aljabr alone must not pull every extension or provider into the runtime.

### Extension layers

1. **Core contracts** — minimal Java-native identifiers, semantic versions, capability descriptors, provider interfaces, compatibility metadata, diagnostics, and lifecycle contracts. This layer must not require inference-serving APIs, CDI, Mutiny, a logging implementation, native SDKs, or domain-specific model catalogues.
2. **Capability SPIs** — focused contracts owned by Aljabr for cohesive extension points such as linear algebra, statistics, optimization, tensor execution, random generation, or scientific computing. Each SPI depends only on the smallest Aljabr API surface it needs.
3. **Provider implementations** — optional artifacts that implement one or more Aljabr SPIs. These may live in Aljabr's repository or in third-party repositories and may depend internally on EJML, Commons Math, BLAS/LAPACK, CUDA, Metal, or other implementation libraries. Such dependencies and types must not leak through public Aljabr signatures.
4. **Discovery and runtime integration** — explicit provider registration/discovery, capability negotiation, selection policy, lifecycle management, and diagnostics. Discovery must be separable from execution so applications can use explicit wiring in restricted environments.

### Required contract properties

- Stable, namespaced provider IDs; semantic versions; declared Aljabr API compatibility range; and machine-readable capability descriptors.
- Explicit distinction between a capability being declared, implemented, installed, available on the current host, validated, stable, and optimized.
- Deterministic provider compatibility and selection mechanisms with explainable reasons. The consuming application/runtime owns product-specific policy; no silent fallback may change numerical semantics or hide provider failures.
- Aljabr-owned value types, configuration contracts, errors, diagnostics, and lifecycle semantics. Translate provider-specific failures at the adapter boundary.
- Resource ownership and lifecycle rules for initialization, execution, cancellation, shutdown, native handles, threads, and memory.
- Thread-safety, concurrency, determinism, precision/tolerance, device constraints, and supported-shape guarantees documented per capability.
- Compatibility and conformance tests that external providers can run independently against a published Aljabr SPI test kit.
- No arbitrary class loading or automatic downloading of executable plugins. Applications explicitly choose dependencies and trust boundaries; isolated processes are required for untrusted extensions.

### Discovery model

Use Java `ServiceLoader` as the lightweight default discovery mechanism for classpath/module-path providers, with explicit programmatic registration as a first-class alternative. Do not require a heavyweight plugin framework or CDI in the core contract. If a deployment needs dynamic loading, hot reload, isolation, or remote providers, provide those as optional integration modules with their own security and lifecycle guarantees.

### Existing repository assessment

The repository already contains several extension patterns: `aljabr-spi-plugin` defines a general plugin lifecycle, `aljabr-spi-model` defines model-family plugins and a registry, and backend artifacts register `ComputeBackend` implementations through `META-INF/services`. This is useful prior art, but it is not yet one coherent general computational-provider architecture.

In particular, the current `AljabrPlugin` contract imports Mutiny and its module exposes inference/model SPIs plus CDI and logging dependencies. It is therefore inference-oriented and heavier than the minimal extension contract described above. The model-family registry is domain-specific and should remain so; it is not a universal provider registry. The CUDA plugin artifact's service descriptor for `ComputeBackend` demonstrates externalizable provider discovery, while its implementation dependencies remain provider-specific.

The next implementation step is not to replace all existing plugin systems at once. First define a small, stable computational provider contract and conformance kit; then adapt one existing provider (preferably the pure Java CPU/reference provider) and one optional accelerated provider. Migrate model-family and inference plugins only if a concrete benefit justifies it, preserving compatibility during any transition.

## 12. DataFrame and data-science extension direction

A Pandas-like DataFrame/Series capability belongs in the Aljabr ecosystem as an independently selectable tabular-data extension, not in the minimal tensor/numerics core.

The extension may own typed columns, indexes/schema, filtering, projection, sorting, grouping, aggregation, joins, concatenation, pivot/reshape, missing-value handling and window operations. CSV/JSON readers may be lightweight optional modules; Parquet, Arrow, SQL and large data-engine integrations remain opt-in.

Boundary rules:
- DataFrame owns tabular semantics; Aljabr tensor owns N-dimensional numerical computation.
- Conversion between DataFrame columns and tensors is explicit and documents copying/aliasing, dtype, layout, null handling and resource ownership.
- Statistics owns probability, distributions, estimation and inference tests; do not duplicate these inside DataFrame.
- Classical ML owns feature transforms, preprocessing pipelines and estimators.
- Arrow may provide an interoperability/low-copy boundary but must not become a mandatory core dependency.

Do not create a separate repository or Gradle project solely to imitate Pandas. First establish a real consumer, cohesive API, independent tests and minimal dependency graph. Existing Java data libraries may be adapted after license, JDK, semantic and dependency review.

## 13. Java-native performance policy

Java Vector API and FFM are strategic implementation technologies, not mandatory dependencies of the Aljabr programming model.

- Keep scalar/reference CPU implementations available as portable correctness baselines.
- Isolate Vector API implementation classes and JDK 25 incubator flags to modules that actually use them. Use SIMD for operations where correctness tests and representative benchmarks demonstrate benefit.
- Use FFM behind narrow adapters for native libraries, memory and ABI integration. Define arena/scope ownership, alignment, lifetime, thread access, native error translation and cleanup.
- Do not let native access or optional accelerator SDKs enter minimal numerics, statistics or DataFrame consumers.
- Metal, CUDA, HAT, Vulkan, OpenCL and future accelerators remain optional capability providers; support and parity are operator-, dtype-, shape- and platform-specific.
- Benchmark only after correctness conformance, and report JDK, OS, hardware, dtype, shapes, warmup, repetitions and measurement method.

## 14. Research, education and developer experience

Aljabr should offer a progressive Java learning and research path: numerical computing and linear algebra; statistics and data analysis; classical ML; autograd and neural networks; reusable model execution; and scientific/domain extensions.

Ordinary Java applications and Gradle/Maven projects are first-class. JBang should make small experiments easy to run and promote into projects. JShell should use the same published APIs. Jupyter integration should reuse those APIs through an established Java kernel where practical; a custom notebook-only runtime is not a prerequisite.

Examples and tutorials must contain tested dependency coordinates, prerequisites, deterministic fixtures, expected output and limitations. The Java API is primary; Python interoperability is optional rather than required.

## 15. Contributor and extension-author guidance

See [Developer Guide](../DEVELOPER_GUIDE.md) for source inspection, dependency direction, API design, numerical correctness, Vector API/FFM policy, extension criteria, examples and validation/reporting requirements. Root AGENTS.md remains the authoritative coding-agent instruction file.

## 16. Unified Java-native scientific and AI programming model

The framework should feel integrated to its consumers even though its capabilities are modular. Aljabr spans mathematics, numerical computing, statistics, scientific computing, structured data, dataset abstractions and AI/ML. Tensor computation is a first-class foundation for AI/ML and other numerical workloads, not a mandatory dependency for statistics-only or domain-science consumers.

The goal is not to reproduce Python's package-by-package fragmentation in Java. Aljabr should own coherent contracts and semantics, then interoperate with the existing Java scientific ecosystem through optional adapters. Public signatures, errors, diagnostics, resource ownership and configuration remain Aljabr-owned.

### 16.1 Multiple idiomatic Java styles, one semantic core

The same capability should be usable through:
- Traditional object-oriented Java with explicit types and control flow.
- Fluent builders and compositional APIs for configuration, tensors, models and pipelines.
- Declarative and annotation-assisted APIs for metadata, discovery, validation and generated adapters.
- Functional composition for typed transformations and reusable operators.

These are ergonomic entry points over the same contracts. No style is mandatory; annotations must not be required for ordinary use; generated metadata is preferred to reflection in hot paths; and convenience APIs must retain explicit low-level escape hatches.

### 16.2 Memory and data movement are public semantics

Specify ownership, borrowing, aliasing, mutation, view/copy behavior, lifetime, thread access, cancellation and cleanup for heap, off-heap, mapped, native and device memory. Make copies, materialization and host/device transfers inspectable and profileable. Provide safe defaults and advanced scoped allocation, pooling, pinned memory, memory mapping and asynchronous transfer facilities where supported. Zero-copy must be described as a capability with explicit conditions, never as an unconditional guarantee.

### 16.3 Model and algorithm extension experience

External developers should be able to add model families, operators, algorithms, format adapters, dataset sources and compute providers without forking core or depending on product runtimes. Contracts need stable identifiers, compatibility metadata, lifecycle semantics, capability descriptors, actionable diagnostics and conformance test kits.

A library-level model runner may compose model loading, input/output contracts, preprocessing/postprocessing, execution configuration, inspection and resource lifecycle. It must remain distinct from AQLI's serving runtime: no request admission, server endpoints, tenant policy, production scheduling or service lifecycle in Aljabr.

### 16.4 Multimodal and generative models, including diffusion

Model composition must accommodate text, image, audio, video, spatial/3D and cross-modal architectures. Reusable primitives include modality encoders, projection, fusion, cross-attention, temporal/spatial representations and preprocessing contracts.

Diffusion is a first-class generative model family alongside autoregressive, embedding, classification and other model families. Its reusable computational building blocks may include noise schedules, timestep/conditioning contracts, samplers/solvers and latent tensor workflows. Do not make diffusion-specific behavior part of the generic tensor contract or assume diffusion is a token-serving concern. Model-family and sampler modules remain opt-in and capability-validated.

### 16.5 Dataset, mathematical and scientific computing breadth

Aljabr's scope includes mathematical foundations, numerical methods, linear algebra, probability, statistics, optimization, scientific algorithms, dataset/source/transform abstractions, structured/tabular data extensions, classical ML, autograd and neural/generative models. Keep DataFrame and external data-engine integrations independently selectable. Aljabr provides reusable dataset contracts and transformations where they are computationally general; Tafkir owns training-specific dataset pipelines, experiment orchestration and adaptation workflows.

### 16.6 Developer tooling and diagnostics

First-class tools should include model/algorithm inspection, parameter and state summaries, graph/shape inspection, numerical assertions, gradient checking, NaN/Inf detection, backend-selection explanations, memory/copy/transfer tracing, operation profiling and JFR integration. Errors should identify the operation, relevant shapes/dtypes/layouts, violated constraints and remediation.

### 16.7 One API across Java development environments

Ordinary Java, Gradle/Maven, JShell, JBang and Jupyter through established Java kernels must use the same published APIs and lifecycle contracts. Provide tested examples and a path from notebook/script exploration to a maintained Java application. Notebook support is an integration/documentation concern, not a separate execution runtime.

## 17. Profiles, artifacts and distribution

Feature artifacts are the primary modularity mechanism. A BOM aligns versions of selected artifacts; it does not add/remove capabilities. Optional starter bundles and documented consumer profiles may curate combinations such as numerics, scientific, statistics/data, tensor, ML, multimodal, training-primitives, CPU, accelerator, research and embedded/minimal. Profiles must not silently pull unrelated domains, native SDKs, model catalogues or serving infrastructure.

First minimize the resolved dependency graph. JPMS/jlink, GraalVM Native Image and shrinking are subsequent packaging optimizations subject to tests for reflection, ServiceLoader, FFM, resources and provider discovery. Publish clean external Gradle/Maven consumer fixtures for supported profiles and inspect generated POM/module metadata. AQLI and Tafkir remain downstream consumers, never Aljabr dependencies.

## 18. Updated competitive principle

Aljabr's differentiation is not a claim that Java universally replaces Python. It is a coherent Java-native computational platform: one set of Aljabr-owned semantics across scientific and AI workloads, strong static typing and IDE support, explicit resource ownership, optional high-performance providers, integrated diagnostics, modular distribution and interoperability with the JVM ecosystem. Evaluate this through comparable developer tasks, correctness, performance, memory behavior, portability and deployment complexity.
<<<<<<< HEAD
=======


## Audio and speech capability boundary

Audio and speech are optional, independently consumable Aljabr capabilities. Their public data and model contracts live in Aljabr-owned SPIs; reusable reference implementations and audio processing live in cohesive engine modules; model-specific architectures remain in their respective model-family modules.

ASR/STT and TTS are distinct capabilities. Audio formats, buffer ownership, and sample semantics are shared foundations, but recognition and synthesis do not share a forced universal model interface. Audio preprocessing, codecs, resampling, VAD, feature extraction and tokenization must be reusable without pulling in a speech model.

Aljabr does not own HTTP audio endpoints, serving request scheduling, deployment, or client-facing serving policy. AQLI adapts the reusable capabilities to its serving contracts. The presence of an audio frontend, checkpoint inspector, model-family descriptor or tokenizer is not evidence of executable or validated speech inference; capability maturity must be documented explicitly.

The initial module contracts are documented in [Audio and Speech Foundation](../speech/AUDIO_AND_SPEECH_FOUNDATION.md). Existing Whisper, SpeechT5, Bark, Qwen-Audio and EmbeddingGemma2 implementations remain authoritative until a consumer- and test-backed extraction is completed.


## Reusable audio processing

Generic PCM operations belong in `:engine:audio:aljabr-audio-core`, behind the model-neutral audio SPI. The initial reusable operations are channel downmixing and windowed-sinc sample-rate conversion. They return independently owned buffers and never close or mutate caller-owned input. Model-specific feature extraction remains in model modules: Whisper's 128-bin large-v3 log-Mel geometry, FFT and normalization are not generic audio semantics. Extend shared processing only after auditing multiple real consumers and adding numerical conformance tests. See [Audio and Speech Foundation](../speech/AUDIO_AND_SPEECH_FOUNDATION.md).


## Model-specific PCM reference semantics

The audio engine supports explicit channel-mixing clipping policies and named windowed-sinc resampler options. This allows model frontends to reuse common PCM mechanics without silently changing amplitude handling or numerical filtering choices. EmbeddingGemma2 uses amplitude-preserving channel averaging and its Blackman-window reference settings; Whisper retains its own selected resampler settings. Model-specific feature extraction, masks and token-budget rules remain model-owned. Every extraction requires numerical reference fixtures, including edge samples.


## External audio codec integration

Aljabr's audio engine owns model-facing PCM contracts and reusable computational transforms, not media containers or codec implementations. Suling is an independent Java codec/media project and may be integrated through an optional adapter once its published artifact and compatibility policy are stable. Keep codec/container dependencies out of Aljabr's audio SPI, audio core and model modules. Provider PCM must cross an explicit ownership boundary; model code must also accept caller-supplied PCM without a codec provider.
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
