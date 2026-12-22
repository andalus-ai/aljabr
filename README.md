# Aljabr — Java Machine-Learning Framework

[![Aljabr CI](https://github.com/andalus-ai/aljabr/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/andalus-ai/aljabr/actions/workflows/ci.yml)
[![Java 25](https://img.shields.io/badge/Java-25-orange.svg)](https://openjdk.org/projects/jdk/25/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE.md)
[![GitHub Packages](https://img.shields.io/badge/GitHub%20Packages-Maven-8A2BE2.svg)](https://github.com/andalus-ai/aljabr/packages)

Aljabr is a Java-native computational framework for research, development, education and production: numerical computing, linear algebra, statistics, scientific computing, machine learning, deep learning and reusable model execution. It provides stable Java APIs and optional execution providers. Tabular data, domain algorithms and specialized integrations are independently selectable extensions, not mandatory core dependencies.

If you are familiar with the Python ecosystem, Aljabr is **inspired by the framework role of PyTorch and the model/configuration ecosystem of Hugging Face Transformers**. It is not a drop-in replacement for their APIs, and the capabilities of each model, backend and module must be checked individually.

## Where Aljabr fits

- **Aljabr — engine/framework:** tensors, operators, memory, reusable model execution, autograd and optimizer primitives, format/tokenizer contracts and compute backends. Training primitives must be enabled and validated as described in the research-readiness audit.
- **[AQLI](https://github.com/andalus-ai/aqli) — inference runtime:** request handling, generation policy, scheduling, streaming, serving APIs, deployment and runtime lifecycle.
- **[Tafkir](https://github.com/andalus-ai/tafkir) — training/adaptation workflows:** dataset pipelines, higher-level training orchestration, fine-tuning and adaptation built on Aljabr's reusable computation and optimization primitives.
- **[Andalus](https://github.com/andalus-ai/andalus) / [Wayang](https://github.com/bhangun/wayang) — application layer:** agent, tool, RAG and enterprise workflow orchestration.

Aljabr must not depend on AQLI. Tafkir integration is optional and must not be required for foundational Aljabr development or ordinary AQLI inference.

## Contents

- [Design goals](#design-goals)
- [Computational framework scope](docs/architecture/COMPUTATIONAL_FRAMEWORK_SCOPE.md)
- [Architecture](#architecture)
- [Requirements](#requirements)
- [Build from source](#build-from-source)
- [Using Aljabr from a Java project](#using-aljabr-from-a-java-project)
- [Formats and backends](#formats-and-backends)
- [Repository layout](#repository-layout)
- [Documentation](#documentation)
- [Contributing and validation](#contributing-and-validation)
- [License](#license)

## Design goals

- **Java-first APIs:** JDK 25 is the documented baseline; ordinary Java, Gradle/Maven, JBang and JShell are first-class entry points.
- **Modular framework:** tensor, operator, model, format and backend capabilities are split into modules.
- **Explicit capabilities:** model/backend compatibility should be discoverable and fail with actionable errors when unsupported.
- **Resource safety:** memory, mapped files, native handles and device allocations need explicit ownership and lifecycle rules.
- **Native interoperability:** use Java Vector API for optional, measured CPU SIMD kernels and FFM for optional native integration. Isolate incubator/native flags and dependencies; do not require them for scalar/core consumers. Do not add JNI dependencies without an explicit architectural decision.
- **Optional integrations:** native runtimes, accelerator backends, quantization integrations and training-related modules must not make unrelated core capabilities unusable.
- **Reproducible engineering:** focused tests, clean dependency boundaries, published-artifact checks and performance evidence for optimizations.

## Engineering principles

Aljabr applies seven practical engineering principles across code, modules, documentation and user workflows:

1. **Separation of concerns:** SDK/API, CLI, model and format loading, execution, providers, and product workflows have explicit owners. CLI tools are thin adapters; AQLI owns inference serving and request scheduling; Tafkir owns training workflow orchestration.
2. **Pragmatic SOLID:** use cohesive responsibilities, narrow contracts and dependency inversion where they reduce coupling. Do not add interfaces or layers without a real substitution, extension or testing need.
3. **Single source of truth:** each public concept, configuration value, default, capability identifier and semantic rule has one authoritative owner. Adapters translate; they do not fork behavior.
4. **Correct placement:** APIs, implementations, provider integrations, resources, tests and documentation live with the module and audience that own them.
5. **Reusable code:** prefer composable components and shared implementations over god classes, utility dumping grounds and framework-specific copies.
6. **Developer experience:** APIs and modules are discoverable, names and conventions are consistent, examples are runnable, and diagnostics are actionable.
7. **User experience:** commands and configuration are predictable; execution is observable; errors, fallback, cancellation, resource cleanup and streaming behavior are explicit.

These principles are applied proportionally. See [AGENTS.md](AGENTS.md) for contributor/review rules and the [Developer Guide](docs/DEVELOPER_GUIDE.md) for the implementation workflow.

## Architecture

```mermaid
flowchart TD
  APP["Applications / Andalus / Wayang"]
  AQLI["AQLI — inference and serving"]
  TAFKIR["Tafkir — training and adaptation"]
  subgraph ALJABR["Aljabr framework"]
    MODEL["Model configuration and execution"]
    FORMAT["GGUF / Safetensors / tokenizer APIs"]
    TENSOR["Tensor, operators, memory and compute"]
    BACKEND["Backend SPI and implementations"]
    NATIVE["Optional FFM/native integrations"]
  end

  APP --> AQLI
  APP --> MODEL
  AQLI --> MODEL
  TAFKIR --> MODEL
  MODEL --> FORMAT
  MODEL --> TENSOR
  TENSOR --> BACKEND
  BACKEND --> NATIVE
```

### Responsibility boundaries

| Area | Responsibility |
|---|---|
| Tensor and compute | Shapes, dtypes, storage, operators, kernels and backend dispatch |
| Model framework | Reusable model configuration, topology and execution contracts |
| Model formats | Parsing, metadata/weight loading and validation for supported formats |
| Native integration | FFM declarations, ABI/layout handling and native resource lifecycle |
| Inference runtime | AQLI owns request scheduling, sampling/stopping policy, streaming and service operations |
| Training | Aljabr provides reusable autograd/optimizer primitives where implemented and validated; Tafkir owns workflow orchestration, dataset pipelines and adaptation policy |

The architecture is being consolidated across repositories. Existing code is migrated only after behavior, API compatibility, resource lifecycle and tests establish parity. A loader existing in Aljabr does not automatically mean a full AQLI execution path can be removed.

See the [Framework Architecture](docs/architecture/FRAMEWORK_ARCHITECTURE.md) for detailed sequences, module rules and validation criteria.

## Requirements

- JDK 25. See the [Java compatibility and JDK readiness policy](docs/JDK_COMPATIBILITY.md).

- Git.
- The Gradle Wrapper included in the repository.
- Additional platform toolchains and native libraries only for the specific optional backend being built.

CPU/core development should remain possible without a local accelerator. Metal, CUDA, ROCm and other hardware-specific paths require platform-appropriate build and runtime validation.

## Build from source

```bash
git clone https://github.com/andalus-ai/aljabr.git
cd aljabr
./gradlew projects
```

Run the relevant tests for your change. For a broad baseline, the repository provides the Gradle test task:

```bash
./gradlew test
```

A multi-module repository can include platform-specific or optional modules with additional prerequisites. If a broad build fails, use `./gradlew projects` to identify the exact module and run its focused compile/test tasks; do not assume an optional native backend is required for every core change.

### Optional Tafkir integration

The foundational Aljabr build must not require a sibling Tafkir checkout. Where the repository exposes a Tafkir integration profile, use it only when intentionally validating that cross-project integration. The profile and its required sibling checkout are described in the Gradle settings/build configuration; a profile name alone does not guarantee that the external project currently builds.

## Using Aljabr from a Java project

Aljabr modules are published as Maven artifacts through GitHub Packages when a release publishes them. Configure credentials in your user-level Gradle properties; never commit a token:

```properties
gpr.user=YOUR_GITHUB_USERNAME
gpr.key=YOUR_GITHUB_TOKEN
```

Example repository configuration:

```kotlin
repositories {
    maven {
        url = uri("https://maven.pkg.github.com/andalus-ai/aljabr")
        credentials {
            username = providers.gradleProperty("gpr.user").orNull
            password = providers.gradleProperty("gpr.key").orNull
        }
    }
}
```

The group is `tech.kayys.aljabr`; artifact IDs and versions are module- and release-specific. Check the [published packages](https://github.com/andalus-ai/aljabr/packages) and the selected module's build metadata before copying a dependency declaration. For private packages, authentication and visibility follow GitHub's package settings.

## Formats and backends

The repository contains modules for several formats and backend integrations. **Availability is module-, model-, platform- and version-specific.** A parser or loader does not imply that every model can execute, and a backend module does not imply complete operator coverage.

- **GGUF:** reusable format and weight support; native llama.cpp/ggml paths require the matching native library and ABI.
- **Safetensors:** header/metadata and tensor-weight loading, with execution capabilities depending on the selected model and backend.
- **ONNX and LiteRT:** integration depends on the selected runtime, supported operators and model compatibility.
- **CPU / Metal / CUDA / ROCm:** use only on supported platforms and validate the corresponding backend tests.
- **Quantization:** support depends on the format, quantizer, kernel and integration. Do not infer production support from a type or CLI option alone.

The intended direction is Java/FFM-first where feasible. LibTorch may exist as an optional compatibility/fallback path during migration; it should not become a mandatory dependency of the future Java Safetensors runner.

## Repository layout

```text
core/       Tensor, model, format, tokenizer, memory and shared framework modules
backend/    Compute backend implementations and hardware-specific kernels
models/     Model-family implementations and shared model components
docs/       Architecture, design and developer documentation
scripts/    Development, benchmark and build tooling
```

Use `./gradlew projects` as the source of truth for the exact current Gradle module names and nesting.

## Documentation

- [Developer Guide](docs/DEVELOPER_GUIDE.md) — contributor and extension-author guidance.
- [Research and Training Readiness](docs/architecture/RESEARCH_TRAINING_READINESS.md) — audit of autograd build visibility, optimizer behavior, and the executable Java training milestone.
- [Framework Architecture](docs/architecture/FRAMEWORK_ARCHITECTURE.md) — module layers, tensor/model execution sequences and validation.
- [jitNN Comparison and Aljabr Execution Direction](docs/architecture/JITNN_COMPARISON_AND_ALJABR_DIRECTION.md) — selective execution-engine lessons, existing Aljabr graph boundaries, and evidence gates.
- [ADR-0001: Backend Discovery, Configuration, and Profiling Ownership](docs/architecture/ADR-0001-BACKEND-OWNERSHIP.md) — Aljabr/AQLI responsibilities, provider readiness, fallback, profiling and packaging boundaries.
- [Unified Computational Architecture](docs/architecture/ALJABR_UNIFIED_ARCHITECTURE.md) — authoritative mission, ecosystem boundaries, modularity constraints, public API principles and delivery roadmap.
- [Computational Framework Scope](docs/architecture/COMPUTATIONAL_FRAMEWORK_SCOPE.md) — target mathematical, statistical, scientific-computing, ML and NLP capability map and ecosystem ownership boundaries.
- [Computational Capability Inventory](docs/architecture/COMPUTATIONAL_CAPABILITY_INVENTORY.md) — source-level snapshot of existing modules, implementation evidence, gaps and recommended module boundaries.
- [Modular Distribution Architecture](docs/architecture/MODULAR_DISTRIBUTION.md) — artifact selection, BOM semantics, provider boundaries, runtime packaging and consumer profiles.
- [Gradle Distribution Audit](docs/architecture/GRADLE_DISTRIBUTION_AUDIT.md) — static audit of project inclusion, compiler flags, Jandex, publication metadata and dependency-resolution policy.
- [Aljabr Numerics](core/aljabr-numerics/README.md) — precision, tolerances, validation and reproducible random-source contracts.
- [Aljabr Linear Algebra](core/aljabr-linear-algebra/README.md) — initial dense CPU matrix/vector and pivoted LU reference APIs.
- [Aljabr Signal](plugins/ml/aljabr-signal/README.md) — optional dependency-free FFT, real FFT and window functions.
- [Java Tensor Research Quickstart](docs/examples/TENSOR_RESEARCH_QUICKSTART.md) — current tensor API example, scope and research workflow milestones.
- [Metal Performance Benchmarking](docs/metal-performance-benchmarking.md) — repeatable profiling protocol, dispatch measurements and performance interpretation.
- [Metal Q4_K Dispatch Status](docs/performance/metal-q4k-dispatch-status.md) — implemented kernels, measured B4/MR4 results, production policy and remaining validation.
- [AQLI System Architecture](https://github.com/andalus-ai/aqli/blob/main/docs/architecture/SYSTEM_ARCHITECTURE.md) — serving/framework boundary.
- [AQLI Sequence Flows](https://github.com/andalus-ai/aqli/blob/main/docs/architecture/SEQUENCE_FLOWS.md) — request, generation and lifecycle flows.
- [Aljabr–AQLI Consolidation Roadmap](https://github.com/andalus-ai/aqli/blob/main/docs/architecture/ALJABR_AQLI_CONSOLIDATION_ROADMAP.md) — migration order and acceptance gates.
- [GitHub Packages](https://github.com/andalus-ai/aljabr/packages) — published artifacts.
- [Issues](https://github.com/andalus-ai/aljabr/issues) — defects and feature requests.

## Contributing and validation

For changes to APIs, model execution, formats or backends:

1. Identify the canonical owner and keep dependency direction one-way.
2. Add focused tests for success, unsupported inputs and resource cleanup.
3. For native/FFM changes, validate ABI layouts, symbol lookup, JDK compatibility and memory lifetime.
4. For cross-repository API changes, verify both composite-build and published-artifact resolution.
5. For performance changes, record the model, prompt, hardware, warm-up, token count and before/after results.
6. Update architecture docs when ownership, lifecycle or sequence behavior changes.
7. Report CI status honestly; do not mark a capability verified until required tests and workflows pass.

Avoid model-name-specific branches when a general runtime capability can represent the behavior. Add capabilities to stable model/backend contracts and test their semantics.

## License

MIT. See [LICENSE.md](LICENSE.md).


## The Java AI/ML ecosystem

Aljabr is the independently usable framework and computational foundation of the **AQLI + Aljabr + Tafkir** ecosystem. The strategic goal is practical Java capability coverage across workflows commonly assembled from PyTorch, Hugging Face Transformers, scikit-learn, training toolkits, and inference servers—not a claim of complete or drop-in API parity.

- **Aljabr:** reusable tensors, numerical/ML computation, model foundations, formats, tokenizers, and execution providers.
- **Tafkir:** training, fine-tuning, adaptation, and evaluation workflows built on Aljabr.
- **AQLI:** inference runtime, model lifecycle, deployment, scheduling, SDK/CLI/APIs, and production serving built on Aljabr.

Aljabr must remain usable directly as an embedded Java library and from Java applications, SDKs, JBang/scripts, JShell/Jupyter workflows, and other JVM tooling. It does not require an AQLI process, and it must not depend on Tafkir. See the [Triad Ecosystem Vision](https://github.com/andalus-ai/aqli/blob/main/docs/architecture/TRIAD_ECOSYSTEM_VISION.md) for shared ownership, interoperability, developer-experience, and capability-maturity principles.
