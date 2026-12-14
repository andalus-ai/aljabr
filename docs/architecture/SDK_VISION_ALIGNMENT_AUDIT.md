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


## 7. Copy-ready team briefs

Use the following briefs to delegate the initial audit. These are deliberately audit-first: teams should not start broad refactors or change shared public contracts during this pass.

### Shared instructions for every team

> Work in the existing `andalus-ai/aljabr` repository. Inspect the current default branch and actual Gradle project/source layout before relying on this document; this audit is a guide, not a substitute for source evidence.
>
> For this assignment, perform a source-backed audit first. Do not make broad production-code changes, delete/deprecate APIs, relocate modules or independently redesign shared public contracts. Trace important types to their callers, implementations, tests and build dependencies. Distinguish confirmed facts, likely risks and unverified hypotheses.
>
> Reuse existing contracts where possible. Do not introduce a universal plugin framework, scheduler, execution framework or abstraction solely for architectural neatness. Keep Aljabr independent of AQLI serving and Tafkir workflow orchestration. Preserve the CPU/reference implementation as a correctness baseline.
>
> Submit one focused report at `docs/architecture/workstreams/WORKSTREAM-<LETTER>-<SLUG>.md`. Include: (1) scope and inspected commit; (2) source paths and dependency/call-site map; (3) current behavior and lifecycle; (4) evidence-backed problems and severity; (5) target contract and explicit non-goals; (6) migration steps and compatibility risks; (7) tests and benchmarks needed; (8) dependencies on other teams; (9) tasks safe to parallelize versus tasks that must wait. Do not claim tests or benchmarks were run unless you actually ran them; record exact commands and results.
>
> Before proposing a shared API change, identify its consumers and coordinate with the architecture coordinator and the owner of the related upstream contract. Keep the PR limited to the audit report unless the coordinator explicitly approves a small isolated test/prototype.

### Team A — Execution runtime audit

**Objective:** Establish what owns compute-provider discovery, initialization, selection, runtime/session lifecycle and shutdown in Aljabr, and where the boundary with AQLI should sit.

**Inspect:** Existing compute runtime/context/session types; provider registry and discovery; ServiceLoader and explicit registration; backend selection and fallback; initialization failures and partial cleanup; diagnostics; all direct consumers in Aljabr and downstream-facing APIs.

**Answer these questions:**
- Which runtime/session abstractions already exist, and which are actually used?
- Does runtime lifecycle duplicate provider lifecycle or inference-serving lifecycle?
- Who selects a provider, and can a caller explicitly request one for reproducibility?
- Are rejected providers and fallback decisions observable?
- What reusable compute lifecycle belongs in Aljabr, and what request/serving lifecycle belongs in AQLI?

**Do not:** design AQLI request scheduling, deployment control planes or a new universal runtime framework.

### Team B — Backend contract and kernel dispatch audit

**Objective:** Determine the smallest coherent provider-neutral contract for backend capabilities, operation support and dispatch.

**Inspect:** `ComputeBackend`, `aljabr-spi-compute`, CPU backend and kernel delegates, operation interfaces, capability descriptors, dispatch/fallback paths, device identity, allocation/copy responsibilities and backend tests.

**Answer these questions:**
- Which responsibilities are currently combined in `ComputeBackend`?
- Are capability declarations precise enough for operation, dtype, shape, layout, precision, determinism, device and memory constraints?
- How are unsupported operations handled? Is fallback explicit and semantically safe?
- Which methods belong to compute submission, storage/allocation, host transfer or diagnostics?
- Can an external backend implement the published contract without depending on Aljabr internals?

**Do not:** split the interface or create new SPIs before producing a consumer map and coordinating with Teams D and E.

### Team C — Graph and execution planning audit

**Objective:** Map the current eager/lazy graph model and determine which planning responsibilities are general computation rather than neural-network-specific behavior.

**Inspect:** `GraphExecutor`, `GraphNode`, `GraphOptimizer`, `LazyTensor`, `GraphMaterializationLease`, operation/backward-function registries, graph construction, materialization, fusion and graph-related tests.

**Answer these questions:**
- What triggers execution and materialization today?
- How are dependencies, graph ownership, cached results and failure cleanup represented?
- Which optimizations are implemented versus only represented by types or declarations?
- Are graph semantics tied to NN/autograd, or can the graph represent general tensor/scientific computation?
- What must the graph contract receive from backend submission and asynchronous completion?

**Do not:** implement a new scheduler or graph compiler before Teams B and D have reviewed the execution/completion semantics.

### Team D — Asynchronous execution and synchronization audit

**Objective:** Define the missing or existing guarantees connecting operation submission, completion, synchronization and resource lifetime.

**Inspect:** Async/future/queue APIs, backend command submission, native/FFM/GPU calls, host/device transfers, synchronization points, cancellation, exception propagation, shutdown and resource retain/release paths.

**Answer these questions:**
- Does a method return after submission or after completion? Is that distinction explicit?
- What prevents storage from being released while an operation still uses it?
- How are dependencies between operations and transfers represented?
- What happens on partial submission failure, cancellation, device error and runtime shutdown?
- What is the smallest provider-neutral completion abstraction needed, if any?

**Do not:** assume reference counting alone protects in-flight operations; do not add a generic task framework without evidence from current providers.

### Team E — Memory ownership and migration audit

**Objective:** Establish one evidence-backed ownership and allocation model, including a safe migration path from legacy buffers.

**Inspect:** `TensorStorage`, `TensorAllocator`, `HostAccessibleStorage`, `HostAccessibleStorageView`, `ArenaTensorStorage`, `ArenaTensorAllocator`, `CpuBuffer`, `Buffer`, `OffHeapBufferPool`, `LockFreeBufferPool`, `TensorFactory`, CPU output allocation and every relevant consumer. Inspect `InferenceSession` ownership and callers separately.

**Answer these questions:**
- Which allocation path is canonical in actual production call paths?
- For each tensor/storage/view API, who owns, borrows, retains and releases the resource?
- Are view/alias lifetimes safe when the source handle closes?
- Do all pools track outstanding leases and close safely?
- Which APIs are legacy, still required or unused—and what evidence supports that classification?
- Which lifecycle belongs to generic compute, and which is inference-serving policy for AQLI?

**Do not:** remove legacy classes or migrate every backend in one change. Coordinate the proposed ownership contract with Team D before implementation.

### Team F — Tests, benchmarks and observability audit

**Objective:** Provide an independent validation strategy for memory, execution, graph and provider contracts.

**Inspect:** Existing tensor/backend tests and fixtures, conformance utilities, diagnostics, JMH benchmarks, concurrency tests and CI task wiring.

**Answer these questions:**
- Which ownership, aliasing, close, failure and concurrent-use behaviors are already tested?
- Which tests use an independent numerical reference rather than comparing two paths that may share the same defect?
- How can CPU and future device providers share capability-specific conformance tests?
- Which measurements distinguish allocation, transfer, submission, synchronization and kernel time?
- What diagnostics are needed to explain provider selection, fallback, copies and resource lifetime without exposing tensor contents or sensitive payloads?

**Do not:** create benchmark claims from microbenchmarks alone or make hardware-specific tests mandatory for CPU-only consumers.

### Coordinator checklist

The architecture coordinator should:
1. Assign one accountable owner to each team and record the inspected base commit.
2. Ensure all teams use the shared instructions and report path convention.
3. Collect audit reports before approving cross-cutting production changes.
4. Resolve disagreements on ownership and execution semantics with a short decision record in the existing architecture documentation.
5. Review the memory ownership and async completion proposals together; they are one coupled design problem.
6. Approve a narrow CPU vertical-slice implementation only after those contracts are sufficiently clear.
7. Keep the audit status explicit: proposed, implemented, tested, validated and optimized are different states.

**Delegation status:** briefs are ready to assign. No team has been assigned by this document, and no implementation work is implied.


## 8. Architecture coordinator decision process and lightweight ADRs

**Purpose:** turn the six independent audits into one coherent architecture without creating a heavyweight approval process. This section governs cross-workstream decisions; it does not replace normal code review.

### 8.1 Coordinator responsibilities

The coordinator is the single integrator for cross-cutting architecture, not the sole implementer or a bottleneck for isolated work.

- Maintain the decision log and identify the current owner of each shared contract.
- Ensure proposals are based on the same inspected base commit and current source.
- Resolve overlaps between teams, especially memory ownership (E), asynchronous completion (D), backend contracts (B) and graph planning (C).
- Keep Aljabr/AQLI/Tafkir boundaries explicit.
- Approve only the smallest coherent next increment; defer unrelated cleanup.
- Make unresolved assumptions and validation gaps visible.

Each workstream still owns its domain analysis and implementation. A shared public API or SPI has one accountable owner, even when several teams contribute.

### 8.2 Decision flow

1. **Discover:** teams submit source-backed findings, consumers, tests and risks. No shared contract changes during this stage.
2. **Frame:** coordinator writes a short problem statement and identifies affected contracts, owners and downstream consumers.
3. **Compare:** affected teams provide compatible options, trade-offs, migration impact and evidence. Prefer reuse and the smallest change that resolves the demonstrated problem.
4. **Decide:** record one outcome: **Accept**, **Accept with conditions**, **Experiment**, **Defer**, or **Reject**. State the rationale and consequences.
5. **Implement:** assign one owner, a bounded scope, dependencies and acceptance tests. Shared-interface changes are coordinated rather than merged independently.
6. **Validate:** record exact build/test/benchmark commands and outcomes. Update the decision status if evidence changes the conclusion.

A decision may be made asynchronously in a focused review of the written proposals. Hold a joint review only when teams have incompatible assumptions or the decision changes a shared contract.

### 8.3 Decision rules and escalation

- **Evidence before abstraction:** do not add a new interface, registry, scheduler or lifecycle layer without a concrete use case and consumer map.
- **One contract, one owner:** contributors may propose changes, but the named owner coordinates the canonical contract and compatibility.
- **Upstream before downstream:** settle memory ownership and in-flight completion before backend and graph implementations depend on them.
- **Preserve a working reference:** CPU behavior and independent correctness tests remain the baseline for execution changes.
- **Compatibility is explicit:** every public API change states source/binary compatibility impact, deprecation window (if any), migration path and release boundary.
- **Separate fact from proposal:** an ADR must not describe a proposed design as existing behavior or imply validation that has not happened.
- **Escalate only real conflicts:** if two teams cannot agree, each records its preferred option and evidence; the coordinator makes or escalates the decision to the repository maintainers. Do not leave competing public contracts in parallel by default.

### 8.4 Lightweight ADR lifecycle

Use an ADR when a decision affects a public API/SPI, module boundary, ownership/lifecycle semantics, backend contract, execution model, compatibility policy or a cross-team dependency. Do not write an ADR for routine implementation details.

Store decisions in `docs/architecture/decisions/` using a sortable name such as `0001-memory-ownership-and-completion.md`. Keep a short index at `docs/architecture/decisions/README.md` when the first ADR is accepted.

Suggested statuses:
- **Proposed** — under review; not implementation authority.
- **Accepted** — chosen direction; implementation may proceed within stated conditions.
- **Experimental** — approved only for a bounded prototype; not a stable public contract.
- **Superseded** — replaced by a later ADR; link to the replacement.
- **Rejected** — considered and explicitly not chosen; retain the rationale to prevent repeated debate.

An ADR is not a proof of implementation. Track implementation and validation separately in the relevant workstream report or PR.

### 8.5 Copy-ready ADR template

Use this compact template; remove sections that genuinely do not apply, but retain the decision and validation status.

```markdown
# ADR-NNNN: <short decision title>

- Status: Proposed
- Date: YYYY-MM-DD
- Decision owner: <team/person>
- Contributors/reviewers: <teams>
- Related workstreams: <A-F>
- Supersedes / superseded by: <ADR, if applicable>

## Context
What concrete problem or constraint requires a decision? Cite inspected source paths,
call sites, tests or build evidence. Separate confirmed facts from assumptions.

## Decision drivers
- <required behavior, safety, compatibility, portability, performance, DX, etc.>

## Options considered
1. <Option A> — benefits, costs and risks.
2. <Option B> — benefits, costs and risks.
3. <Keep current behavior / defer>, where meaningful.

## Decision
State the selected option precisely. Identify the contract owner and what is in/out
of scope. Avoid describing future work as already implemented.

## Consequences
- Positive:
- Negative / trade-offs:
- Compatibility and migration:
- Aljabr / AQLI / Tafkir ownership impact:
- Dependencies on other decisions:

## Implementation and acceptance
- Owner:
- Bounded implementation steps:
- Required tests / conformance:
- Required benchmarks or observability (if applicable):
- Rollback or compatibility strategy:

## Validation status
- Not run / in progress / passed / failed:
- Exact commands and environment:
- Results and remaining gaps:
```

### 8.6 First decisions to bring forward

Do not pre-judge these decisions before the audits. The first review should prepare, at minimum:

1. **Memory ownership and in-flight lifetime (Teams E + D):** distinguish handle ownership, storage retention and operation completion; define cleanup on failure, cancellation and shutdown.
2. **Backend submission and completion (Teams B + D):** define what submission returns, how completion/errors are observed, and how capabilities constrain dispatch.
3. **Graph interaction with execution (Teams C + B + D):** define dependencies, materialization and failure propagation using the agreed execution semantics.
4. **Runtime boundary (Team A, reviewed with B):** decide what provider lifecycle belongs in Aljabr and what serving/request orchestration remains in AQLI.

These are candidate decision topics, not decisions already made. The coordinator should create an ADR only after the relevant evidence and options are available.

**Process acceptance:** a decision is ready when its owner, scope, rationale, compatibility impact, dependencies and acceptance evidence are clear. Keep the process lightweight: one short ADR per meaningful cross-cutting decision, not one document per code change.


## 9. Cross-team contract handoff matrix

**Purpose:** make the six parallel audits converge on compatible contracts and implementation increments. Each team produces its own report, but cross-team outputs must be handed off in the order below. This matrix defines dependencies; it does not pre-approve a design.

### 9.1 Contract handoff overview

| Producing team | Required handoff | Primary consumers | Unblocks |
|---|---|---|---|
| E — Memory | Ownership vocabulary, allocation/storage map, owned/borrowed/view/copy matrix, migration constraints | D, B, C, A, F | Safe resource retention and release |
| D — Async | Submission/completion lifecycle, in-flight retention requirements, failure/cancel/shutdown semantics | B, C, A, F, E | Backend execution contract and safe graph execution |
| B — Backend | Provider capability model, operation dispatch map, submission contract proposal, fallback/error semantics | C, A, F, E, D | Backend conformance and graph/runtime integration |
| C — Graph | Graph ownership/dependency/materialization model, optimizer boundaries, execution requirements | B, D, A, F | Graph implementation aligned with backend completion |
| A — Runtime | Provider discovery/selection/lifecycle map, Aljabr/AQLI boundary, diagnostics and shutdown flow | B, C, D, F | Runtime integration and public entry-point decisions |
| F — Quality | Independent reference strategy, lifecycle/concurrency test matrix, observability and benchmark plan | All teams | Acceptance criteria and validation gates |

The handoff is a reviewable artifact, not an informal verbal agreement. Teams should link the relevant report section and identify open questions explicitly.

### 9.2 Required handoff packages

**E → D (ownership foundation)**

Deliver:
- Canonical terms for storage, allocation, tensor handle, ownership, borrow, retain, view/alias and materialized copy.
- A per-API ownership matrix covering the important tensor/storage operations and failure paths.
- Current allocator and buffer/pool call-site map, including outstanding compatibility dependencies.
- Proposed rules for retaining resources beyond the caller's scope.

D must respond with the additional lifetime requirements imposed by queued or asynchronous work. E and D jointly own the resulting ownership-plus-completion proposal; neither report alone is sufficient to approve it.

**D → B (execution lifecycle)**

Deliver:
- Clear distinction between operation submission, completion, synchronization and result availability.
- Required completion/error observation and cancellation/shutdown behavior.
- Resource-retention obligations from submission until the provider can no longer access the resource.
- Requirements for partial submission failure and cleanup.

B uses this to shape provider-neutral backend submission semantics. B must not assume synchronous completion simply because the CPU reference implementation completes inline.

**B → C and A (provider contract)**

Deliver:
- Operation and capability declaration map, including dtype/layout/device constraints where currently represented.
- Provider dispatch and unsupported-operation behavior.
- Proposed minimal submission/result/completion/error contract, with ownership obligations.
- Explicit boundary between provider execution, allocation/transfer and runtime policy.

C uses the contract to define graph execution and materialization. A uses it to define provider initialization, selection and lifecycle integration. These are consumers of the contract, not separate owners of competing backend APIs.

**C → B and A (graph contract)**

Deliver:
- Graph dependency and materialization semantics.
- Ownership rules for graph nodes, cached/materialized values and failure cleanup.
- Which optimizations are real, which are planned, and what provider capabilities they require.
- Required backend operations and completion behavior.

B checks that the proposed graph can be implemented by providers without hidden assumptions. A checks how graph execution is created, observed and shut down without importing inference-serving policy into Aljabr.

**A → all (runtime integration contract)**

Deliver:
- Provider discovery, explicit selection, initialization, failure and shutdown flow.
- Ownership of runtime/session resources and their relationship to backend/provider lifecycles.
- Diagnostics required for selection, fallback and initialization failures.
- Clear list of responsibilities that remain in AQLI (request serving, deployment, API/CLI orchestration and serving policy).

This handoff prevents teams from putting request-level inference lifecycle into tensor memory or generic compute runtime APIs.

**F → all (validation contract)**

Deliver:
- Independent numerical/reference test strategy and CPU baseline.
- Ownership, aliasing, in-flight lifetime, failure, cancellation and shutdown test matrix.
- Provider capability and graph conformance matrix.
- Benchmarks that separate allocation, transfer, submission, wait/synchronization and kernel execution.
- Diagnostics/trace requirements that avoid capturing tensor contents or sensitive user payloads.

F reviews proposed contracts early and reports gaps; it does not need to wait until all implementation is complete to prepare test fixtures or independent reference cases.

### 9.3 Dependency and parallelism matrix

| Work | May start immediately? | Must wait for | Safe parallel output |
|---|---|---|---|
| A runtime audit | Yes | None for inspection | Current lifecycle and AQLI boundary map |
| B backend audit | Yes | None for inspection | Existing contract/call-site and capability map |
| C graph audit | Yes | None for inspection | Current graph semantics and optimizer inventory |
| D async audit | Yes | None for inspection | Current submission/completion and lifetime map |
| E memory audit | Yes | None for inspection | Current ownership and allocation map |
| F quality audit | Yes | None for inspection | Existing test/benchmark inventory and proposed test matrix |
| E+D shared ownership/completion proposal | After initial findings are exchanged | E ownership map and D async lifecycle map | One joint contract proposal |
| B backend contract proposal | After initial findings | E+D shared constraints | One provider contract proposal |
| C graph contract proposal | After initial findings | B+D execution semantics; may prepare current-state analysis earlier | Graph contract aligned with submission/completion |
| A runtime integration proposal | After initial findings | B provider contract; E+D lifecycle constraints | Runtime lifecycle aligned with backend/resource contracts |
| CPU vertical-slice implementation | No | E+D decision, B contract, focused F acceptance tests | One end-to-end implementation |
| Broader provider/graph migration | No | CPU slice validated and relevant contracts accepted | Incremental provider/operation migrations |

"May start immediately" means source inspection, tests against existing behavior and isolated prototypes. It does not authorize conflicting changes to shared public contracts.

### 9.4 Integration gates and exit criteria

**Gate 0 — Audit complete**
- Each team submits a source-backed report with inspected commit, consumers and tests.
- Findings distinguish confirmed behavior, risks and open questions.
- No shared contract is changed independently.

**Gate 1 — Ownership and completion aligned**
- E and D agree on ownership vocabulary and in-flight resource lifetime.
- Normal completion, failure, cancellation and shutdown are covered.
- The coordinator records the decision or explicitly lists unresolved issues.

**Gate 2 — Backend contract aligned**
- B maps the existing API to the proposed provider contract.
- Allocation, transfer, operation submission and completion responsibilities are unambiguous.
- Unsupported operations and fallback behavior are explicit.

**Gate 3 — Graph and runtime aligned**
- C maps graph dependencies/materialization to the accepted execution semantics.
- A maps provider/runtime lifecycle to the accepted resource and backend contracts.
- Aljabr/AQLI responsibilities are documented without overlap.

**Gate 4 — CPU vertical slice validated**
- A narrow path covers allocation, operation submission, completion, result use and cleanup.
- Tests include success and at least the relevant failure/lifetime paths.
- Exact commands, JDK/Gradle versions and results are recorded.
- Performance is measured against a reproducible baseline; no optimization claim is made without evidence.

**Gate 5 — Incremental expansion**
- Add operation families and providers in bounded increments.
- Run shared conformance tests for each provider's declared capabilities.
- Update ADRs and migration notes when accepted contracts change.

### 9.5 Shared handoff record

For each cross-team handoff, use this small record in the relevant workstream report or review:

```markdown
### Handoff: <producer> → <consumer>

- Source report:
- Inspected base commit:
- Contract/artifact delivered:
- Confirmed facts:
- Proposed decisions (not yet accepted):
- Consumer response: accepted / needs changes / blocked
- Open questions:
- Dependencies and affected public APIs:
- Tests or evidence:
- Coordinator decision / ADR:
```

A handoff is complete when the consumer has acknowledged the artifact or recorded specific blocking questions. Silence is not approval.

### 9.6 First integration sequence

1. All six teams perform their audits concurrently and publish reports.
2. E and D exchange ownership/completion findings and prepare one joint proposal.
3. B consumes that proposal and prepares the backend contract.
4. C and A consume the backend/lifecycle proposals and prepare graph and runtime integration proposals in parallel.
5. F reviews all proposals continuously and finalizes the CPU vertical-slice acceptance matrix.
6. The coordinator records only the decisions needed for the vertical slice, then assigns one implementation owner and supporting reviewers.
7. Validate the CPU slice before authorizing broader provider or graph migrations.

**Handoff status:** this matrix is ready for team use. It does not mean reports have been submitted, decisions accepted, teams assigned or implementation started.


## 10. Repository readiness and execution baseline

**Audit date:** 2026-12-14  
**Inspected branch:** `main`  
**Inspected commit:** `9eced8c6fcaf2205049043ad8db23807edc13d17`  
**Method:** read-only inspection of repository guidance, Gradle wrapper/properties, root Gradle build, settings and the primary CPU/core/Metal GitHub Actions workflows. No checkout, local Gradle invocation, build, test, benchmark or workflow dispatch was performed.

### 10.1 Confirmed baseline

| Area | Observed state | Implication for workstream execution |
|---|---|---|
| Default branch | `main`; latest inspected commit is the handoff-matrix documentation commit above | Use this exact commit as the initial audit baseline; record a newer commit if the branch advances before work starts |
| Branch protection | GitHub reports branch protection disabled for `main` | Do not assume required checks or review gates enforce the architecture process; maintainers should decide whether to enable protection and required checks before implementation PRs |
| Gradle wrapper | Gradle `9.4.0` in `gradle/wrapper/gradle-wrapper.properties` | Use `./gradlew`; do not rely on a locally installed Gradle version |
| Root Java toolchain | `JavaLanguageVersion.of(25)` in root `build.gradle.kts` | The repository's configured toolchain remains JDK 25, not JDK 28 |
| Default feature selection | `gradle.properties` sets CPU and Metal backend names; training is disabled; optional providers/integrations are gated in settings | Audit the actual default project graph before adding flags; optional modules must be tested explicitly |
| Main CI | `.github/workflows/ci.yml` sets up Temurin 25; compiles linear-algebra JMH sources, tests numerics/linear algebra/signal, then runs the default CPU-oriented `test` lifecycle excluding the Metal backend test task | This is the broad default CI baseline; it is not evidence that every optional provider or integration is validated |
| Core CI | `.github/workflows/aljabr-core-ci.yml` uses Temurin 25 and has separate tensor+CPU and off-heap/legacy-memory jobs | Useful focused checks for memory work; note the explicit optional-store flags in the memory job |
| Metal CI | `.github/workflows/metal-ci.yml` uses `macos-15`, verifies Apple Silicon and Xcode, compiles the Objective-C bridge, then runs Metal and GGUF tests | Metal validation is a separate platform-specific lane, not part of the Linux CPU baseline |
| Kotlin/JDK 28 | A prior local build observation reported Kotlin falling back from target 28 to JVM target 25 | Treat JDK 28 readiness as unresolved until the Kotlin Gradle plugin/compiler and all relevant build plugins support the desired target |

### 10.2 JDK 28 decision: target policy versus current build reality

The architectural intention to adopt JDK 28 must not be confused with the current repository configuration. The inspected root build explicitly configures Java 25, and the primary CI workflows install Java 25. The previous Kotlin target warning is an additional compatibility signal.

For now:

1. Keep the repository's verified build baseline at JDK 25 while the teams perform source audits and contract design.
2. Do not silently change the root toolchain or CI matrix to 28 as part of the execution-architecture refactor.
3. Create a separate toolchain-readiness task to verify the exact Gradle wrapper, Kotlin Gradle plugin/compiler, annotation processors, test tooling, publishing plugins and native/FFM build paths against JDK 28.
4. Decide whether JDK 28 is the minimum supported toolchain, an optional toolchain, or a development-only target. State that policy explicitly.
5. Once compatibility is demonstrated, update toolchain configuration, CI and contributor docs together; keep preview/incubator/native-access flags scoped to the modules that need them.

The target JDK decision should be coordinated with the repository maintainers; execution-contract teams should not each independently change compiler targets.

### 10.3 Reproducible starting commands

These commands are derived from the inspected workflow and module paths. They are proposed starting points for a clean checkout, not commands executed during this audit.

**Record environment and repository state first:**

```bash
git status --short --branch
git rev-parse HEAD
java -version
./gradlew --version
```

**Focused numerical baseline (mirrors the primary CI stage):**

```bash
./gradlew --no-daemon --stacktrace \
  :plugins:ml:aljabr-numerics:test \
  :plugins:ml:aljabr-linear-algebra:test \
  :plugins:ml:aljabr-signal:test
```

**Tensor and CPU backend baseline (mirrors Core CI):**

```bash
./gradlew --no-daemon --stacktrace \
  :plugins:ml:aljabr-tensor:test \
  :backend:cpu:aljabr-backend-cpu:test
```

**Memory-provider baseline (explicitly opts in to both providers used by Core CI):**

```bash
./gradlew --no-daemon --stacktrace \
  -PwithOffHeapStore=true -PwithHelixDb=true \
  :core:aljabr-offheap:test \
  :core:aljabr-helixdb:test
```

**Default broad CI lifecycle (mirrors the main CI test invocation):**

```bash
./gradlew --no-daemon --stacktrace --warning-mode all \
  test -x :backend:metal:aljabr-backend-metal:test
```

For a team report, record the exact command, exit code, JDK vendor/version, Gradle wrapper version, OS/architecture, commit SHA and any required Gradle properties. A successful focused task does not imply that the full repository build passes.

### 10.4 Team start checklist

Before a team begins:
- [ ] Confirm the worktree is clean or list pre-existing local changes; do not overwrite another team's work.
- [ ] Record the actual base commit and branch.
- [ ] Use the checked-in Gradle wrapper and report the Java runtime/toolchain selected by Gradle.
- [ ] Run only the focused baseline relevant to the team's scope; capture failures without broad unrelated cleanup.
- [ ] Confirm the relevant optional modules and flags from `settings.gradle.kts`.
- [ ] Read the current `AGENTS.md`, Sections 6–10 of this audit and the shared team brief.
- [ ] Create the assigned workstream report using the agreed path; include source paths, consumers and exact evidence.
- [ ] Do not change shared public contracts, JDK targets or root build conventions without coordinator agreement.

### 10.5 Coordinator readiness gates

Before implementation assignments are issued, the coordinator should confirm:

1. **Baseline pinned:** all teams know the same base commit or explicitly record why they use a newer one.
2. **Build reality recorded:** JDK 25 is the current configured baseline; JDK 28 is a separate compatibility decision.
3. **Focused checks understood:** teams know the relevant CI lane and optional feature flags for their scope.
4. **Review enforcement understood:** branch protection is currently disabled; maintainers decide the review/check policy rather than assuming it exists.
5. **Ownership assigned:** one accountable owner per workstream and one owner per shared public contract.
6. **Reports coordinated:** report paths and handoff expectations are known before parallel work starts.

**Readiness status:** repository configuration and CI workflows have been inspected, but no build/test was run and no team readiness has been demonstrated. The six audits can begin from the pinned source baseline. Cross-cutting implementation should wait for the contract gates in Sections 8–9. JDK 28 adoption remains a separate toolchain-readiness decision.

## 11. Independent workstream G — JDK 28 toolchain readiness

**Status:** ready for assignment as an independent audit. This workstream does not block Teams A–F from inspecting execution, backend, graph, memory, runtime or quality behavior. It does block changing JDK 28 into a required repository baseline until its evidence and policy decision are reviewed.

### 11.1 Objective and scope

Establish whether Aljabr can build, test, package and publish reliably with JDK 28, and determine the least disruptive supported-toolchain policy. The user's strategic direction is to target JDK 28 and use newer Java capabilities when they provide concrete value; repository configuration and toolchain compatibility must nevertheless be verified rather than assumed.

Audit the complete build path, not only `JavaLanguageVersion`:

1. **Java toolchain and compiler:** Gradle JVM versus Java toolchain, `sourceCompatibility`, `targetCompatibility`, `--release`, compiler options and preview-feature flags. Identify which settings are global and which are module-scoped.
2. **Kotlin:** Kotlin Gradle plugin, Kotlin compiler and `jvmTarget` support. Reproduce and explain the previously observed fallback from requested target 28 to `JVM_25`; distinguish compiler target support from running Gradle on JDK 28.
3. **Gradle:** wrapper 9.4.0 baseline, Gradle daemon/runtime compatibility, toolchain discovery/provisioning and any required Gradle upgrades.
4. **Build plugins and processors:** annotation processors, code generators, Jandex, publishing/signing, test/reporting, formatting and static-analysis plugins. Record exact versions and compatibility evidence.
5. **Tests and runtime libraries:** JUnit and other test frameworks, bytecode tools, coverage, mocking and test-runtime compatibility on JDK 28.
6. **FFM and native paths:** native access flags, FFM API changes, JNI/Objective-C bridges, native toolchains and CPU/Metal provider builds. Separate compile compatibility from runtime/hardware validation.
7. **CI and developer experience:** GitHub Actions setup, Temurin/vendor matrix, caches, container/dev environment, contributor documentation and reproducible local commands.
8. **Modern Java feature policy:** evaluate preview features (including Valhalla/value objects and Vector API status) as optional, explicitly gated experiments unless their final status and compatibility are verified. Do not make preview APIs mandatory in stable public signatures merely because the target JDK supports them.

### 11.2 Required audit method

- Pin the inspected commit and record OS/architecture, JDK vendor/build, Gradle wrapper and relevant plugin versions.
- Inspect root and module Gradle configuration, version catalogs, convention plugins, CI workflows, publishing configuration and native build scripts.
- Reproduce the Kotlin warning with the exact task and configuration that produced it; capture the complete diagnostic and resolved compiler/plugin versions.
- Test the existing JDK 25 baseline first, then test JDK 28 where a usable distribution is available. If JDK 28 cannot be obtained or a dependency does not yet support it, record that as an evidence-backed blocker rather than silently substituting another JDK.
- Use a clean checkout/worktree for each JDK lane. Do not mix local build outputs or toolchain caches when comparing results.
- Run representative focused tasks before the broad lifecycle: numerics/linear algebra, tensor+CPU, core memory providers, Kotlin-bearing modules, publication configuration and native/FFM compile or test tasks where available.
- Distinguish: Gradle daemon runs on JDK X; Java compiler toolchain is JDK Y; Java release target is Z; Kotlin compiler runs on X and emits bytecode target Y. These are separate facts.

### 11.3 Policy decision to prepare

Compare three explicit options; do not assume the answer before compatibility evidence exists:

| Option | Meaning | Trade-off |
|---|---|---|
| JDK 28 minimum | All supported builds and published artifacts require JDK 28 | Clean modern baseline, but raises contributor and downstream build requirements |
| JDK 25 minimum, JDK 28 supported/CI-tested | Keep a compatibility floor while validating JDK 28 as an additional build/runtime lane | Broader compatibility and lower migration risk, with more CI/build complexity |
| JDK 28 development target only | Permit experimentation on JDK 28 without promising it as a supported build baseline | Fast exploration, but must be clearly labeled and must not leak preview requirements into stable APIs |

The report must recommend one option with concrete reasons, migration impact, release/versioning implications and a review date. Also specify whether preview features are prohibited, opt-in for selected modules, or allowed only in experiments.

### 11.4 Required deliverables

Create `docs/architecture/workstreams/WORKSTREAM-G-JDK28-TOOLCHAIN.md` containing:

- Inspected commit and environment matrix.
- Current Java, Kotlin, Gradle, plugin, processor, test, publishing and native-tool versions.
- Reproduction and root cause of the Kotlin `JVM_25` fallback, or a clear statement of why it could not be reproduced.
- Compatibility matrix with separate columns for Gradle runtime, Java toolchain, Java release target, Kotlin target, compile, test, package/publish and native/FFM validation.
- Exact commands, exit codes and relevant diagnostic excerpts for every attempted lane.
- Blockers and risks ranked by impact, with upstream compatibility references where applicable.
- Recommended JDK policy and preview-feature policy.
- Minimal proposed build/CI/docs changes, ordered by dependency and risk.
- Rollback/compatibility strategy and acceptance criteria.

### 11.5 Suggested starting commands

These are a proposed test sequence, not commands already executed. Adapt task paths after inspecting the current build.

```bash
git status --short --branch
git rev-parse HEAD
java -version
./gradlew --version
./gradlew properties
```

Inspect toolchain and compiler configuration:

```bash
grep -RInE 'JavaLanguageVersion|jvmToolchain|jvmTarget|VERSION_25|VERSION_28|options.release|--release|enable-preview|kotlin\(' \
  --include='*.gradle' --include='*.gradle.kts' --include='*.toml' .
```

Capture the resolved Kotlin plugin/compiler and reproduce the target warning using the actual Kotlin-bearing project/task identified by the audit. Do not invent a task path before inspecting project tasks.

Run the focused baseline from Section 10 under JDK 25, then repeat under JDK 28 when available. Add the relevant Kotlin, publication and native tasks discovered in the repository. For every lane record:

```text
commit:
OS / architecture:
JDK vendor and version (Gradle runtime):
Gradle wrapper:
Java compiler toolchain:
Java release target:
Kotlin Gradle plugin / compiler:
Kotlin jvmTarget:
preview / native-access flags:
task and exact command:
exit code:
result / diagnostic:
```

### 11.6 Boundaries and coordination

- G owns the toolchain compatibility report and the JDK policy proposal; it does not own Aljabr memory, backend, graph or runtime contracts.
- Teams A–F may continue source audits and isolated tests using the currently verified repository baseline. They must not independently change root toolchain, Kotlin target, wrapper or shared CI configuration.
- G may inspect and propose build changes, but the audit phase must not modify production build configuration, wrapper, CI or public APIs.
- Any implementation proposal affecting root Gradle conventions or CI is reviewed by the architecture coordinator and maintainers, then delivered as one coordinated change.
- If JDK 28 compatibility requires module-specific exceptions, document the smallest scope and avoid global preview/native flags.
- A successful Java compile alone is not acceptance: required evidence includes tests, publication metadata/configuration, and relevant native/FFM paths.

### 11.7 Acceptance and exit gate

Workstream G is complete when maintainers can answer, with reproducible evidence:

1. Which JDK runs Gradle, and which JDK compiles Java and Kotlin?
2. What is the minimum supported JDK and what is the tested JDK matrix?
3. Why did Kotlin fall back to `JVM_25`, and is that limitation resolved by the selected versions/configuration?
4. Which plugins, processors, test libraries and publishing tools block or constrain JDK 28?
5. Which native/FFM paths have been validated, on which operating systems and hardware?
6. Are preview features required, optional or excluded, and are they absent from stable public API contracts?
7. What exact coordinated changes are required in Gradle, CI, docs and release policy?

**Exit gate:** the coordinator and maintainers accept a documented JDK policy and migration plan. Until then, the verified JDK 25 configuration remains the repository baseline; JDK 28 remains the intended direction under compatibility evaluation.

**Validation status:** this section is a delegation brief only. No JDK 28 build, Kotlin reproduction, Gradle task, test, publication or native/FFM validation was executed while preparing it.

## 12. Unified workstream tracker and reporting protocol

**Purpose:** give the architecture coordinator one consistent view of all seven audit workstreams while preserving independent execution. This section is a tracking template and operating protocol; it is not evidence that teams have been assigned or that reports, builds or implementation work have started.

### 12.1 Workstream register

Use this table as the single summary index. Update it when an owner accepts the assignment, a report is submitted, a blocker appears or a gate is passed. Link the report and relevant PR/ADR rather than copying detailed findings into this table.

| ID | Workstream | Report path | Primary handoffs | Initial state |
|---|---|---|---|---|
| A | Execution runtime | `docs/architecture/workstreams/WORKSTREAM-A-RUNTIME.md` | B, C, D, F | Brief ready; owner/report pending |
| B | Backend contract and kernel dispatch | `docs/architecture/workstreams/WORKSTREAM-B-BACKEND.md` | A, C, D, E, F | Brief ready; owner/report pending |
| C | Graph and execution planning | `docs/architecture/workstreams/WORKSTREAM-C-GRAPH.md` | A, B, D, F | Brief ready; owner/report pending |
| D | Asynchronous execution and synchronization | `docs/architecture/workstreams/WORKSTREAM-D-ASYNC.md` | A, B, C, E, F | Brief ready; owner/report pending |
| E | Memory ownership and migration | `docs/architecture/workstreams/WORKSTREAM-E-MEMORY.md` | A, B, D, F | Brief ready; owner/report pending |
| F | Tests, benchmarks and observability | `docs/architecture/workstreams/WORKSTREAM-F-QUALITY.md` | A, B, C, D, E | Brief ready; owner/report pending |
| G | JDK 28 toolchain readiness | `docs/architecture/workstreams/WORKSTREAM-G-JDK28-TOOLCHAIN.md` | All teams; coordinator/maintainers | Brief ready; owner/report pending |

**Owner:** TBD for every workstream until a maintainer explicitly assigns and the assignee accepts it.  
**Baseline:** record the actual inspected commit in each report; use the repository baseline in Section 10 only if it is still the commit being inspected.

### 12.2 Shared status vocabulary

Use exactly one primary status per workstream:

| Status | Meaning | Evidence required to advance |
|---|---|---|
| Ready | Scope and brief are prepared; assignment may be made | Brief exists and boundaries are understood |
| Assigned | An accountable owner has accepted the work | Owner and target branch/base commit recorded |
| In progress | Audit or approved bounded task is actively underway | Report contains dated progress and inspected evidence |
| Review | Deliverable is submitted for coordinator/consumer review | Report/PR link and explicit review request |
| Blocked | Work cannot proceed on a named dependency | Blocker, impact, responsible resolver and unblocking condition recorded |
| Accepted | Audit deliverable or decision is accepted | Coordinator/required consumers acknowledge it; open conditions recorded |
| Complete | Workstream's defined exit criteria are satisfied | Acceptance evidence, tests where required and remaining limitations recorded |
| Deferred | Maintainers intentionally postpone the work | Reason, owner of revisit and trigger/date recorded |

Do not use “complete” to mean merely that a report file exists. Keep implementation, test, validation and optimization status separate. A proposal is not an accepted decision; a passing unit test is not cross-backend validation.

### 12.3 Required report header and progress record

Every workstream report starts with this compact metadata block:

```markdown
# Workstream <ID> — <Title>

- Status: Ready / Assigned / In progress / Review / Blocked / Accepted / Complete / Deferred
- Owner:
- Reviewers / consumers:
- Inspected repository:
- Inspected branch:
- Inspected commit:
- Report updated:
- Related PRs:
- Related ADRs:
- Blocking dependencies:
- Next concrete deliverable:
```

For each meaningful update, append a dated record:

```markdown
### Progress — YYYY-MM-DD

- Status:
- Inspected areas / source paths:
- Confirmed findings:
- Hypotheses still requiring validation:
- Tests / commands actually run and results:
- Decisions requested:
- Handoffs sent / received:
- Blockers and who can resolve them:
- Next action and expected artifact:
```

Reports should be append/update-in-place, not a sequence of near-duplicate documents. Keep source evidence and detailed analysis in the report; keep the tracker concise.

### 12.4 Cross-workstream blocker and handoff log

The coordinator maintains a short log here or in the relevant report. Every blocker must be actionable; “waiting for another team” is insufficient without naming the exact artifact or decision required.

| Date | From → To | Required artifact / decision | Impact if delayed | Owner to resolve | State |
|---|---|---|---|---|---|
| TBD | E → D | Ownership vocabulary and storage lifetime map | Delays in-flight resource-lifetime proposal | TBD | Not yet raised |
| TBD | D → B | Submission/completion and in-flight retention requirements | Delays backend execution contract | TBD | Not yet raised |
| TBD | B → C/A | Provider capabilities and submission contract proposal | Delays graph/runtime integration proposals | TBD | Not yet raised |
| TBD | C → B/A | Graph dependency and materialization semantics | Delays aligned graph/runtime design | TBD | Not yet raised |
| TBD | F → all | Independent reference and conformance acceptance matrix | Delays validation gate definition | TBD | Not yet raised |
| TBD | G → coordinator/maintainers | JDK compatibility matrix and supported-toolchain recommendation | Blocks JDK 28 baseline/toolchain changes, not A–F source audits | TBD | Not yet raised |

These rows describe expected handoffs, not completed handoffs or currently active blockers. Replace “TBD / Not yet raised” only when an actual assignment or handoff exists.

### 12.5 Coordinator review cadence and decision rules

At each coordination review, cover only:

1. **Status changes:** what moved since the previous review, with links to evidence.
2. **New findings:** confirmed behavior versus hypotheses; severity and affected public contracts.
3. **Handoffs:** what was delivered, who acknowledged it and what remains unresolved.
4. **Blockers:** one named resolver and a specific unblocking condition for each.
5. **Decision requests:** options, trade-offs, compatibility impact and required reviewers.
6. **Next bounded increment:** the smallest useful deliverable that can proceed without assuming unsettled contracts.

Record architecture decisions using the ADR process in Section 8. The coordinator should not resolve technical disagreements by editing a shared API unilaterally; obtain evidence from affected workstreams and name the contract owner.

### 12.6 Readiness dashboard and implementation authorization

The coordinator should maintain the following gate view. A gate is passed only when its evidence is linked and reviewed.

| Gate | Required evidence | Current state |
|---|---|---|
| G0 — Audit assignments accepted | Named owners, common base commit and report locations for A–G | Pending |
| G1 — Audit reports reviewed | Source-backed reports from A–G; findings and gaps classified | Pending |
| G2 — Ownership and async lifetime aligned | Joint E+D proposal and accepted decision/ADR | Pending |
| G3 — Backend contract aligned | B proposal incorporates accepted E+D constraints | Pending |
| G4 — Graph/runtime aligned | C and A proposals consume the agreed backend/lifecycle contracts | Pending |
| G5 — CPU vertical slice authorized | Narrow scope, implementation owner, F acceptance tests and rollback plan approved | Pending |
| G6 — CPU vertical slice validated | Exact commands/results, lifecycle/failure tests and reproducible performance baseline | Pending |
| G7 — Broader migration authorized | Provider-by-provider conformance and incremental migration plan approved | Pending |
| G-JDK — JDK policy accepted | G evidence reviewed; maintainers accept minimum/tested JDK and preview-feature policy | Pending |

G-JDK is an independent policy gate. It does not need to be passed before A–F complete their source audits or prepare contract proposals. It must be passed before changing the repository's required JDK baseline or coordinating shared Java/Kotlin/Gradle/CI target changes.

**Implementation rule:** audit acceptance does not automatically authorize implementation. The coordinator records the specific gate passed, the bounded implementation scope, accountable owner, reviewers, tests and compatibility/rollback plan before shared-contract or broad migration work begins.

### 12.7 Initial tracker snapshot

At the time this section is added:

- Seven workstream briefs exist in this document (A–F in Section 7 and G in Section 11).
- No team owner or reviewer is recorded as assigned by this tracker.
- No workstream report is represented here as submitted or accepted.
- The repository baseline and CI configuration are documented in Section 10; no new build or test execution is claimed.
- All implementation gates remain pending until evidence is submitted and reviewed.

This snapshot must be updated from actual team reports and maintainer decisions; do not infer progress from the existence of this planning document.

