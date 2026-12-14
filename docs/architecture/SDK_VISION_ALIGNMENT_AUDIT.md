# Aljabr SDK Vision Alignment Audit

**Audit date:** 2026-11-28  
**Baseline:** `main` source as inspected on this date  
**Method:** targeted inspection of Gradle settings/root conventions, tensor API and implementation, storage contract, diagnostics API, existing capability inventory, distribution audit, research-readiness audit and tensor quickstart.  
**Validation:** source inspection only. No Gradle build, dependency report or tests were executed in this audit.

> This document is a current targeted audit, not a complete recursive source-tree inventory. Findings distinguish directly inspected behavior from hypotheses that require broader call-site or runtime validation.

## 1. Executive summary

Aljabr already has several important pieces of the intended developer experience:

- A public tensor abstraction with shape, dtype, device, layout and backend concepts.
- Explicit storage ownership documentation, retain/release semantics, views/layout metadata and idempotent release in the default eager tensor implementation.
- A dependency-free diagnostics artifact and structured diagnostic records.
- Independently selectable numerics, linear-algebra, tensor, NN and backend modules.
- Optional/experimental build switches for legacy autograd, HAT, storage providers and selected integrations.
- A Java research quickstart that demonstrates explicit compute-runtime and tensor resource lifecycles.

The principal gap is not absence of all foundations. It is that the foundations are not yet consistently surfaced as one coherent, tested SDK experience. Existing architecture and readiness documents also describe different repository snapshots and module paths; the source tree must remain the authority.

## 2. Evidence-backed current state

### 2.1 Tensor API and resource lifecycle — meaningful foundation

Inspected:
- `plugins/ml/aljabr-tensor/.../Tensor.java`
- `plugins/ml/aljabr-tensor/.../DefaultTensor.java`
- `plugins/ml/aljabr-tensor/.../Shape.java`
- `plugins/ml/aljabr-tensor/.../TensorStorage.java`
- `plugins/ml/aljabr-tensor/.../DefaultTensorTest.java`

Confirmed:
- `Tensor` is `AutoCloseable`; it exposes shape, dtype, device, backend and immutable layout metadata.
- `eval()` is documented as returning a borrowed tensor; `contiguous()` is documented as returning a newly owned independent copy.
- `storage()` is documented as returning borrowed storage; callers must retain before extending its lifetime.
- `TensorStorage` defines explicit retain/release ownership references independent of heap, FFM, host or device representation.
- `DefaultTensor` accepts a diagnostic sink for construction validation and uses an atomic release guard. It releases its owned gradient and storage once.
- Tests cover layout validation, storage capacity, ownership transfer on successful construction, ownership retention on failed construction, strided reads and resource release.

Risks / follow-up:
- The interface-level default `Tensor.release()` is a no-op. This preserves compatibility for implementations without owned resources, but a custom implementation that owns resources and forgets to override it can silently leak. Audit every implementation and decide whether to add an explicit lifecycle capability/contract or make release mandatory in a compatibility-aware major-version plan.
- Ownership rules are documented, but must be audited consistently across all operations: which return owned tensors, borrowed views, aliases or copies; whether view storage is retained; and what happens on backend failure.
- The current quickstart uses manual `finally` cleanup. Add examples for try-with-resources and scoped resource composition where the API supports it.
- Do not claim end-to-end zero-copy merely because storage is off-heap or a view is created. Instrument and document each conversion/transfer boundary.

### 2.2 Diagnostics — reusable base exists

Inspected:
- `core/aljabr-diagnostics/build.gradle.kts`
- `core/aljabr-diagnostics/.../Diagnostic.java`
- Tensor construction validation in `DefaultTensor`.

Confirmed:
- The diagnostics artifact declares no runtime dependencies.
- `Diagnostic` is immutable and structured around stable code, severity, category, message, explicitly supplied context and timestamp.
- Context values are strings and are copied into an immutable sorted map.
- Tensor construction can report validation failures to a supplied `DiagnosticSink`; existing constructors remain silent/source-compatible.

Risks / follow-up:
- The diagnostics API is currently demonstrated in tensor validation, not yet proven to be the consistent error/diagnostic surface across backends, model loading, format conversion, memory allocation, graph compilation and provider selection.
- Define the relationship between thrown typed exceptions and emitted diagnostics. Diagnostics should enrich failures, not replace exceptions or allow execution to continue after invalid state.
- Ensure diagnostic context remains bounded and does not automatically capture tensor contents, prompts, weights, credentials or other sensitive payloads.

### 2.3 Build and module graph — modular direction, global build coupling remains

Inspected:
- `settings.gradle.kts`
- Root `build.gradle.kts`
- `plugins/ml/aljabr-tensor/build.gradle.kts`
- Existing `GRADLE_DISTRIBUTION_AUDIT.md`.

Confirmed in current settings/build excerpts:
- Gradle discovers projects under core, SPI, engine, tools, integration, plugins, backend and model areas.
- Legacy plugin core, selected storage adapters, legacy autograd, experimental HAT and legacy accelerator integrations have explicit opt-in switches.
- Diffusion has a dedicated nested model-subsystem discovery path.
- Tensor is currently located at `:plugins:ml:aljabr-tensor` and depends on `:core:aljabr-diagnostics`; CPU backend is test-only in its module build file.
- The root build still applies broad Java toolchain/compiler/test conventions and global dependency substitution/version resolution rules. The prior distribution audit identified global preview/vector flags, Jandex work, publication metadata, Tafkir substitution and Maven Local as items requiring executable validation and scoped remediation.

Risks / follow-up:
- Older docs refer to `:core:aljabr-tensor`, while current settings/build substitution and source evidence use `:plugins:ml:aljabr-tensor`. Reconcile stale module paths in documentation and examples.
- A BOM aligns versions; it must not become a transitive all-modules aggregator.
- Verify actual resolved runtime graphs and published POM/module metadata using clean external Gradle and Maven consumers before claiming profiles are minimal.
- Keep preview/incubator/native-access flags scoped to modules that require them; verify with Gradle tasks before changing the root conventions.

### 2.4 Scientific and ML breadth — existing foundations, important validated gaps

The earlier capability inventory records tensor operations, CPU SIMD kernels, NN layers/losses, tokenizer contracts and a broad model catalogue. It also records missing or partial dedicated capability families such as statistics/inference, general linear-algebra decompositions/solvers, classical ML estimators, scientific solvers and time-series methods.

The current Gradle settings show a growing separation between `core`, `plugins/ml`, `engine`, `backend` and `models`, but module existence or model catalogue size is not proof of algorithm coverage or supported execution.

Required follow-up:
- Refresh the capability inventory from current source and Gradle paths.
- Mark every capability as declared, implemented, tested, validated, stable and optimized separately.
- Do not create a new module for each algorithm. Group cohesive capability families and keep optional adapters independent.

### 2.5 Training boundary — keep foundational work in Aljabr

The research-readiness audit documents legacy autograd code excluded from default builds, stale trainer API dependencies, incomplete gradient capability signaling and optimizer paths that do not yet provide reliable collection-based parameter updates.

This is still the right ownership split:
- Aljabr: tensor, autograd, differentiable operations, NN/parameter contracts, losses, optimizer algorithms and reusable training computation.
- Tafkir: training loops/workflows, dataset orchestration, experiment management and fine-tuning/adaptation.
- AQLI: inference serving and deployment.

Before advertising training as supported, repair build visibility and optimizer/gradient semantics and run deterministic convergence tests against the CPU reference.

## 3. Priority backlog

| Priority | Work item | Why now | Acceptance evidence |
|---|---|---|---|
| P0 | Reconcile documentation and module paths against current Gradle settings | Existing docs contain stale `:core` tensor paths while current source is under `:plugins:ml` | Links and commands resolve; CI runs documented tasks |
| P0 | Tensor ownership/lifecycle conformance audit | Ownership is a differentiator and a source of severe FFM/off-heap defects | Every implementation/operation documents owned/borrowed/view/copy behavior; tests cover close, aliasing and failure paths |
| P0 | Establish one diagnostic/error contract | A diagnostics artifact exists but consistency across layers is unproven | Stable codes, typed exceptions, context policy and tests across tensor/backend/model/format boundaries |
| P1 | Reconcile public API styles | Fluent, traditional and declarative experiences must wrap one semantic core | Examples for explicit and fluent use compile and produce equivalent results; annotations remain optional |
| P1 | Publish a real minimal dependency/profile matrix | Modular source layout is not enough | Clean external consumers and dependency reports for numerics, tensor+CPU, ML and multimodal profiles |
| P1 | Developer tooling baseline | Profiling/inspection should not be an afterthought | Tensor/model inspection, backend explanation, memory/copy trace and operation profiling prototype |
| P1 | Model/algorithm extension testkit | External extension ease is a core platform differentiator | External sample project registers an extension and passes conformance suite |
| P2 | JShell/JBang/Jupyter compatibility matrix | All environments should use the same published APIs | Reproducible tested examples for each entry point and version |
| P2 | Scientific/data capability gap closure | Broad scientific scope must be built on reusable foundations | Prioritized statistics, probability, datasets and solver milestones with reference tests |
| P2 | Multimodal/diffusion capability matrix | Diffusion and modalities must be first-class but truthful | Per-model/operator/backend capability declarations and executable reference tests |

## 4. Recommended next implementation increment

Do not start by redesigning the entire Tensor API or creating a new SDK facade. The existing tensor contract already contains useful ownership documentation and the default implementation has a release guard.

The next code increment should be a **Tensor Lifecycle and Ownership Conformance** workstream:

1. Inventory every concrete `Tensor` implementation, wrapper, view, lazy node and backend-produced tensor.
2. Classify each tensor-producing method as newly owned, borrowed, view/alias with retained storage, or materializing copy.
3. Audit `eval()`, `contiguous()`, `reshape()`, `slice()`, `to()`, `cast()`, `grad()`, `setGrad()`, `storage()` and all backend operations for matching implementation behavior.
4. Test close/release idempotency, use-after-release failure, alias survival after source release, storage retain/release balance, failure during construction/operation and gradient ownership.
5. Decide the compatibility strategy for the no-op default `Tensor.release()`; do not silently break external Tensor implementations without an API-versioning plan.
6. Add a concise ownership table and try-with-resources examples to the public Tensor API guide.
7. Run the focused tensor tests and full relevant CPU-backed suite; record the exact JDK/Gradle commands and results.

This is the best first implementation increment because memory safety and lifecycle clarity underpin tensors, datasets, models, zero-copy interop, multimodal pipelines and accelerator backends.

## 5. Guardrails for subsequent work

- Keep API semantics provider-neutral and diagnostics Aljabr-owned.
- Keep third-party types out of stable public APIs; use explicit adapters.
- Keep pure Java/reference paths available as correctness oracles where practical.
- Keep native, accelerator, notebook and dataset connectors opt-in.
- Support traditional, fluent, functional and annotation-assisted styles over the same semantic contracts.
- Make multimodal and diffusion first-class model families without putting their domain semantics into generic Tensor APIs.
- Make scientific math/statistics/data capabilities independently consumable.
- Do not equate source presence, module inclusion, provider declaration or model catalogue entries with validated support.
- Do not claim zero-copy, deterministic execution, backend parity, tree-shaking or minimal packaging without executable evidence.


## 6. Execution architecture and multi-team work plan

**Status:** planning guidance based on the targeted source inspection summarized below. This section does not claim that the proposed contracts or migrations have been implemented or validated by a build.

### 6.1 Memory and execution findings

The inspected tensor stack already separates several useful concerns:

- `TensorStorage` expresses backend-neutral capacity and explicit retain/release ownership.
- `TensorAllocator` separates allocation policy from compute execution.
- `HostAccessibleStorage` distinguishes host-readable storage from generic/device storage.
- `TensorLayout` describes shape, strides and storage offsets without owning memory.
- `ArenaTensorStorage` and `HostAccessibleStorageView` provide FFM-backed storage and retained zero-copy views.
- CPU layout access has a contiguous fast path and a strided/offset fallback; the inspected path is currently F32-focused.
- `TensorFactory` uses explicit backend and allocator selection; the CPU backend still has a legacy `CpuBuffer`/pool allocation path in its default output allocator.
- `ComputeBackend` currently combines allocation, host copy/access, validation, device identity and a broad tensor-operation surface. Its default allocation methods retain a legacy `CpuBuffer` path.
- The lazy graph stack includes graph execution, nodes, optimization, lazy tensors and materialization leases.

These are targeted observations, not a complete audit of every implementation or consumer. In particular, a full call-site inventory and runtime test pass are still required before deprecating legacy APIs or changing shared contracts.

### 6.2 Architectural risks to resolve

1. **Two allocation paths:** reconcile canonical `TensorAllocator`/storage allocation with legacy `CpuBuffer` and pool-based allocation.
2. **Overlapping ownership abstractions:** compare legacy buffer views and new retained storage views; consolidate only after behavior and consumers are mapped.
3. **Execution versus ownership lifetime:** reference counting alone does not prove that queued GPU/native work has finished using a buffer. Define completion-bound resource retention.
4. **Backend contract breadth:** split or delegate responsibilities only after mapping callers and establishing the minimal provider-neutral submission/completion contract.
5. **Inference-specific lifecycle:** review `InferenceSession` in the tensor memory area; serving/request lifecycle belongs to AQLI, while reusable compute resource/session contracts may remain in Aljabr.
6. **Persistent storage separation:** database/key-value persistence is not tensor allocation or execution memory; keep those lifecycles and APIs distinct.

### 6.3 Parallel audit assignments

The following six audits may run concurrently:

| Team | Scope | Required deliverable |
|---|---|---|
| A — Runtime | Compute runtime, provider discovery/selection, sessions, lifecycle, Aljabr/AQLI boundary | Runtime flow, ownership map, integration proposal |
| B — Backend | `ComputeBackend`, compute SPI, CPU kernels, capabilities, dispatch and fallback | Contract map, dispatch flow, conformance gaps |
| C — Graph | Graph executor/nodes/optimizer, lazy graph, materialization, fusion and scheduling | Graph flow, general-compute boundary, planner proposal |
| D — Async | Queues, completion, synchronization, cancellation, errors and shutdown | Completion and in-flight resource-lifetime contract |
| E — Memory | Storage/allocator, legacy buffers/pools, arena storage, views and consumers | Ownership matrix, migration and compatibility plan |
| F — Quality | Cross-backend tests, lifecycle/concurrency, diagnostics and benchmarks | Test matrix, reference strategy and benchmark plan |

Each team audits first and distinguishes facts from hypotheses. Shared contracts must have a single coordinator/owner; teams should not independently modify the same public API/SPI files.

### 6.4 Sequencing and integration gates

The implementation dependency chain is:

**Memory ownership → asynchronous execution lifetime → backend execution contract → graph planning/scheduling → runtime integration → cross-backend conformance.**

This is not a requirement to delay all work: runtime, graph, backend and quality teams can inspect current behavior and prepare isolated tests/prototypes in parallel. Production implementations that depend on unsettled contracts should wait or remain explicitly provisional.

Before integration, require:

- A documented ownership classification for owned values, borrowed handles, retained views/aliases and copies.
- A guarantee that in-flight work retains resources until completion, including error/cancellation/shutdown paths.
- Provider-neutral operation capability and submission/completion/error semantics.
- Graph dependency/materialization behavior consistent with those semantics.
- Runtime lifecycle and selection diagnostics that do not introduce AQLI serving policy into Aljabr.
- Independent CPU/reference correctness tests, lifecycle/concurrency tests and reproducible performance measurements.

### 6.5 Immediate next increment

1. Complete the six source-backed audits and consumer inventories.
2. Agree on memory ownership and asynchronous execution lifetime before broad refactoring.
3. Select one narrow vertical slice—allocation, operation submission, completion and cleanup—and validate it end to end on the CPU reference backend.
4. Migrate additional operations/providers incrementally, preserving compatibility where required.
5. Only then decide whether `ComputeBackend` needs decomposition and which graph/runtime abstractions are justified.

**Validation status:** source inspection only for this addendum. No Gradle build, test suite, benchmark or hardware validation was run as part of this documentation update.
