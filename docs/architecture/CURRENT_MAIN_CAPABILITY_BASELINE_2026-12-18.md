# Current-main computational capability baseline

**Audit date:** 2026-12-18  
**Repository:** `andalus-ai/aljabr`  
**Branch inspected:** `main`  
**Source commit:** `d09198236aab18b6dbbcb77e9a7ec5175a5b40f7`  
**Method:** Git tree inventory, current build inclusion rules, selected current architecture/contract documents, module READMEs, and source/test file counts.  
**Validation:** Static inspection only. No Gradle build, compilation, test task, dependency resolution, benchmark, or runtime experiment was executed.

> This document establishes a repository-structure baseline. File counts and project declarations are inventory signals, not evidence that a capability compiles, passes tests, is complete, or is production-ready. Model-family module presence is not equivalent to model execution support.

## 1. Executive summary

The repository is substantially broader than a tensor-only library. At the audited commit it contains 360 Gradle project build files and 4,250 tracked files. The largest concentration is model-family modules, while reusable computation is spread across core, SPI, engine, ML, backend, and integration projects.

The main risk is not simply missing features. It is the gap between:
- a project or API being present;
- an implementation being complete;
- tests exercising the contract;
- independent correctness and provider conformance evidence;
- a documented stability guarantee; and
- representative performance evidence.

The next work should therefore be evidence-led hardening, not a broad expansion of module count.

## 2. Repository inventory snapshot

Counts below are derived from the recursive Git tree at the source commit. “Java” excludes paths under `src/test`; “tests” counts Java files under `src/test`. These counts do not include Kotlin, resources, native source, generated code, or test quality.

| Repository area | Gradle projects | Main Java files | Java test files |
|---|---:|---:|---:|
| `core` | 8 | 113 | 54 |
| `spi` | 9 | 268 | 39 |
| `engine` | 31 | 536 | 327 |
| `plugins/ml` | 15 | 277 | 138 |
| `backend` | 11 | 107 | 65 |
| `models` | 279 | 599 | 204 |
| `integration` | 2 | 5 | 3 |
| `tools` | 1 | 1 | 1 |
| **Total** | **360** | **1,906** | **831** |

There are 66 Markdown documents under `docs/architecture`. The documentation corpus is rich, but its size creates a source-of-truth risk: overlapping audits must be reconciled, dated, and clearly labeled as current, historical, proposed, or superseded.

### 2.1 ML foundation projects currently present

The `plugins/ml` tree contains these 15 Gradle projects:

- `aljabr-3d`
- `aljabr-autograd`
- `aljabr-autograd-nn`
- `aljabr-classical-ml`
- `aljabr-linear-algebra`
- `aljabr-nn`
- `aljabr-numerics`
- `aljabr-optim`
- `aljabr-sdk`
- `aljabr-sdk-linear-algebra`
- `aljabr-sdk-numerics`
- `aljabr-signal`
- `aljabr-tensor`
- `autograd`
- `kv-cache-tensor`

The simultaneous presence of `aljabr-autograd` and `autograd`, plus multiple SDK/facade projects, warrants a dependency and public-type ownership audit. Do not merge or delete them based on names alone: inspect consumers, publication coordinates, package/API overlap, and migration status first.

The current `aljabr-autograd` README describes it as an optional context-scoped facade over the eager reverse-mode engine in `aljabr-tensor`; it explicitly says graph recording, VJP rules, and gradient accumulation belong to the Tensor engine. The separate `aljabr-autograd-nn` README describes a deliberately limited differentiable Linear adapter, not general NNModule autograd. These boundaries should be preserved and verified against source and tests.

### 2.2 Model-family inventory caution

The `models` tree contains 279 Gradle projects, including 265 top-level `aljabr-model-*` family directories and nested diffusion projects. Many model families have little or no Java test coverage in their own module. A family directory, build file, configuration class, or partial implementation must not be presented as end-to-end model support.

Every model capability should be classified by actual evidence:
1. configuration/metadata only;
2. tokenizer/processor support;
3. weight loading and mapping;
4. executable forward path;
5. task-level integration test with a real or deterministic fixture;
6. backend coverage and performance evidence.

The model inventory should be consolidated into a capability matrix rather than using the raw module count as a maturity indicator.

## 3. Build graph and opt-in modules

The current `settings.gradle.kts` discovers projects by directory and build-file presence, with explicit opt-in exclusions. The default build graph therefore differs from the set of directories visible in the repository.

The following integrations are explicitly gated or excluded unless enabled:

| Area | Current gate | Audit interpretation |
|---|---|---|
| Legacy plugin core | `withLegacyPluginCore` | Porting to current plugin metadata/node APIs |
| RocksDB | `withRocksDb` | Optional durable storage adapter |
| Off-heap store | `withOffHeapStore` | Optional ephemeral FFM-backed storage |
| HelixDB compatibility adapter | `withHelixDb` | Deprecated compatibility adapter |
| Legacy autograd integration | `withAutograd` | Depends on unpublished/out-of-tree IR/trainer snapshots |
| Blackwell | `withBlackwell` | Legacy runner/extension contract migration |
| Legacy CUDA kernel plugin | `withLegacyCudaKernelPlugin` | Retired backend/plugin lifecycle migration |
| Legacy ROCm integrations | `withLegacyRocmKernel` | Retired runner/plugin contract migration |
| Babylon HAT | `withHat` | Requires a separately installed Babylon JDK |

The newer CUDA backend project is distinct from the excluded legacy CUDA kernel-plugin integration. Likewise, the excluded `plugins/ml/autograd` path is not the same as the current `plugins/ml/aljabr-autograd` facade.

**Required follow-up:** generate and retain two separate inventories:
- repository projects and source trees;
- projects actually included by the default Gradle build and each supported opt-in profile.

Do not call excluded source “supported” solely because it remains in the repository. Do not call it obsolete solely because it is excluded.

## 4. Evidence-backed architectural observations

### 4.1 Good existing direction

The current `AGENTS.md` establishes several valuable constraints:
- Aljabr owns computational semantics, public Java APIs, capability identity, provider contracts, and reusable math/ML primitives.
- AQLI owns inference serving and serving orchestration.
- Tafkir owns training workflow orchestration while Aljabr owns reusable algorithms, tensors, optimizers, and primitives.
- Third-party numerical/ML libraries may be adapted internally but their types must not leak into public APIs.
- Pure Java reference implementations should remain available as portability and correctness oracles.
- Preview/incubator APIs and native runtimes must remain optional.
- Provider declaration, installation, availability, compatibility, validation, stability, and optimization are distinct states.
- BOM alignment must not pull every module transitively.

These rules should remain the architectural source of truth.

### 4.2 Tensor contract work already documented

The current architecture corpus includes separate audits for:
- tensor memory ownership;
- tensor indexing;
- tensor view/aliasing;
- asynchronous execution lifecycle;
- cancellation;
- lazy graph materialization lifetime;
- backend/provider conformance;
- quantized tensor interoperability.

These are useful focused artifacts. The next step is to map each finding to current source, tests, issue/PR, and status. Do not create competing generic lifecycle abstractions when a canonical contract already exists.

### 4.3 Numerical foundation

The current JDK 28 numerical-readiness audit describes `aljabr-numerics` as dependency-light and `aljabr-linear-algebra` as a dense double-precision CPU reference implementation. It also records that those modules are not currently Vector API or FFM consumers. This is a sound portability boundary: keep numerical contracts independent of incubator APIs and place future acceleration behind optional providers.

The existence of QR, SVD, eigen, Cholesky, iterative solvers, and diagnostics in the source tree must still be paired with algorithm-specific residual, conditioning, rank-deficiency, convergence, and adversarial-input validation.

### 4.4 JDK 28 planning

JDK 28 must be handled as a compatibility program, not a blanket source-level upgrade. At this audit date, JEP 401 Value Objects is a preview feature and JEP 548 Vector API is a thirteenth incubator. Gradle's published compatibility matrix lists support for running Gradle through JDK 27, not JDK 28.

Therefore:
- retain the currently supported build baseline until the complete toolchain is validated;
- test JDK 28 in an isolated compatibility lane when Gradle support permits;
- keep preview/incubator flags out of ordinary consumers and published core artifacts;
- benchmark any Valhalla/Vector API experiment against stable scalar Java;
- use value objects only for identity-free values where semantics and measured benefit justify them;
- never apply value-object conversion to resource-owning tensors, buffers, arenas, devices, or lifecycle handles.

## 5. Priority gap register

This register is a prioritization proposal based on repository structure and the existing contracts. It is not a claim that every listed issue is a confirmed defect.

| Priority | Workstream | Required evidence / deliverable |
|---|---|---|
| P0 | Tensor semantics and lifecycle | One canonical matrix for shape, stride, offset, views, aliasing, dtype, device, ownership, close, concurrency, and failure cleanup; tests mapped to each rule |
| P0 | Default build truth | CI-generated included-project graph, optional profile graph, dependency resolution and compile/test status |
| P0 | Public API ownership | Duplicate package/type/API map across tensor, autograd, NN, SDK facades and legacy modules |
| P1 | Numerical correctness | Independent reference checks, residuals, tolerances, ill-conditioned/rank-deficient and non-finite cases |
| P1 | Backend conformance | Capability matrix by operation × dtype × shape × layout × device × precision × determinism; validated status from tests |
| P1 | Autograd and optimizer correctness | Finite-difference VJP tests, graph fan-out, broadcast reductions, gradient accumulation, optimizer state and convergence tests |
| P1 | Model execution maturity | Model-by-model status from config through real task execution; distinguish module presence from executable support |
| P2 | Scientific/statistical breadth | Gap analysis against practical NumPy/pandas/scikit-learn workflows, with dependency-light public APIs |
| P2 | Quantization and mixed precision | Shared dtype/scale/block metadata, conversion and kernel conformance, accumulation precision |
| P2 | Graph execution/compiler | Separate autograd graph from execution IR, lowering, fusion, shape specialization and compiled artifact lifecycle |
| P2 | Distributed computation | Define tensor placement, collectives, sharding and failure semantics only after local semantics stabilize |
| P2 | Packaging and DX | Minimal dependency profiles, BOM behavior, external consumer smoke tests, JShell/JBang examples, publication verification |

## 6. Required audit methodology

For every capability, record the following fields:

| Field | Meaning |
|---|---|
| Capability | Stable, user-facing operation or feature |
| Owning module | Single source of truth |
| Public contract | API/SPI type and documented semantics |
| Implementation | Concrete implementation(s) |
| Provider coverage | CPU/Metal/CUDA/other and explicit unsupported cases |
| Tests | Unit, property, reference, integration, conformance |
| Build status | Included by default or opt-in; compile/test result |
| Maturity | Declared, implemented, tested, validated, stable, optimized |
| Evidence | Source paths, test paths, benchmark IDs, CI run/PR |
| Decision | Keep, harden, complete, refactor, consolidate, replace, remove, defer |

Maturity states are not interchangeable:
- **Declared:** contract or provider claims the capability.
- **Implemented:** executable implementation exists.
- **Tested:** automated tests exercise it.
- **Validated:** independent correctness/conformance evidence passes.
- **Stable:** Aljabr explicitly commits to the public contract.
- **Optimized:** representative, reproducible benchmarks show improvement.

A capability may satisfy some states and not others. Never infer a later state from an earlier one.

## 7. Next implementation increments

1. **Complete the source-to-contract map.** Start with Tensor, TensorStorage, TensorLayout, ComputeBackend, CPU and Metal implementations, and all current ownership/indexing/aliasing contract tests.
2. **Reconcile autograd ownership.** Compare `aljabr-autograd`, `aljabr-autograd-nn`, `aljabr-nn`, `aljabr-optim`, and the excluded legacy `autograd` project. Identify duplicate public types and actual consumers before changing module boundaries.
3. **Generate default and opt-in build graphs.** Resolve dependencies and run compile/test tasks in supported CI environments. Record failures by module and cause.
4. **Create the numerical validation matrix.** Map every public decomposition/solver to independent residual and adversarial tests; connect existing JMH/JFR benchmarks to correctness fixtures without conflating performance and correctness.
5. **Build the provider conformance matrix.** Make declared support and validated support visibly different.
6. **Audit model families by executable path.** Prioritize model families required by current AQLI/Tafkir work and representative architectures rather than attempting to validate hundreds of families simultaneously.
7. **Reconcile architecture documents.** Keep one current capability inventory and link focused contract audits; mark stale proposals and historical snapshots clearly.

## 8. Non-goals for this increment

- No wholesale rewrite or new computational abstraction layer.
- No automatic enablement of currently excluded legacy modules.
- No claim that all model-family modules are executable.
- No new mandatory Python, libtorch, JNI, GPU, database, or preview-JDK dependency.
- No blanket JDK 28 baseline change before Gradle and the complete build toolchain support it.
- No distributed-training implementation before local tensor, memory, numerical, and execution contracts are validated.
- No performance claims based only on module presence or microbenchmarks.

## 9. Acceptance criteria for the audit series

The source audit is complete when:
- every default-build project has an owner, purpose, dependency summary, and validation status;
- every optional/excluded project has a documented reason, owner, and migration/removal decision;
- public computational capabilities map to concrete implementations and tests;
- duplicate/overlapping APIs have an explicit keep/consolidate/replace/remove decision;
- backend claims distinguish declared, implemented, tested and validated support;
- model-family counts are not used as a proxy for model support;
- CI/build/test/benchmark evidence is linked where it exists and explicitly marked absent where it does not;
- the next hardening PR is selected from verified P0 findings rather than assumptions.

## 10. Sources inspected

- `AGENTS.md`
- `settings.gradle.kts`
- `gradle.properties`
- `docs/architecture/COMPUTATIONAL_CAPABILITY_INVENTORY.md`
- `docs/architecture/SDK_CAPABILITY_GAP_AUDIT.md`
- `docs/architecture/TENSOR_MEMORY_CONTRACT_AUDIT.md`
- `docs/architecture/TENSOR_INDEXING_CONTRACT_AUDIT.md`
- `docs/architecture/JDK28_NUMERICAL_READINESS_AUDIT.md`
- `plugins/ml/aljabr-autograd/README.md`
- `plugins/ml/aljabr-autograd-nn/README.md`
- Recursive Git tree at `d09198236aab18b6dbbcb77e9a7ec5175a5b40f7`

External compatibility references:
- [JDK 28 and JEP 548 status](https://www.infoq.com/news/2026/12/java-news-roundup-nov30-2026/)
- [Gradle Java compatibility matrix](https://docs.gradle.org/current/userguide/compatibility.html)
- [JEP 401 Value Objects preview](https://www.infoq.com/news/2026/08/jep401-value-objects-preview/)
