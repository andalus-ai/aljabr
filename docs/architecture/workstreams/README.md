# Aljabr Architecture Audit — Workstream Delegation Pack

**Repository:** `andalus-ai/aljabr`  
**Canonical architecture brief:** [SDK Vision Alignment Audit](../SDK_VISION_ALIGNMENT_AUDIT.md)  
**Tracker and reporting protocol:** [Section 12](../SDK_VISION_ALIGNMENT_AUDIT.md#12-unified-workstream-tracker-and-reporting-protocol)  
**Delegation status:** prepared for assignment; this document does not assign people or claim that work has started.

This file contains copy-ready assignment messages for Teams A–G. The detailed technical scope remains in the canonical audit: Teams A–F are specified in Section 7, and Team G in Section 11. If this pack and the audit ever differ, follow the current repository source and raise the discrepancy with the coordinator.

## 1. Shared instructions — send to every team

> You are assigned to one bounded Aljabr architecture audit workstream. Work in `andalus-ai/aljabr` and read `AGENTS.md`, the relevant workstream brief in `docs/architecture/SDK_VISION_ALIGNMENT_AUDIT.md`, and Section 12's tracker/reporting rules before starting.
>
> First inspect the current branch, commit, Gradle project layout and relevant source. Record the exact inspected commit and environment. Treat the architecture audit as guidance, not a substitute for source evidence.
>
> Start with an audit, not a broad refactor. Trace important contracts through implementations, callers, tests, Gradle dependencies and CI. Classify each statement as **confirmed**, **hypothesis**, **proposal**, or **not validated**. Do not claim a build, test, benchmark, native run or compatibility result unless you personally executed it and record the exact command and result.
>
> Do not independently change shared public APIs, SPIs, root Gradle conventions, JDK targets, CI workflows, module locations or cross-team contracts. Do not delete or deprecate APIs based only on apparent lack of use. Identify consumers and compatibility risks first. Small isolated tests or prototypes require coordinator approval if they touch shared contracts.
>
> Submit one report at the exact path assigned below. Use the report header and dated progress format in Section 12. Include findings, evidence paths, consumers, risks, non-goals, options, dependencies, proposed next steps and acceptance evidence. Keep the report focused; link code and PRs instead of copying large source fragments.
>
> Raise cross-team dependencies as explicit handoffs: name the producing team, exact artifact or decision required, impact if delayed, and the person responsible for resolving it. Do not treat silence as approval.
>
> Your assignment is complete when the report meets the workstream's exit criteria and the coordinator/required consumers explicitly accept it. Audit acceptance does not itself authorize implementation.

## 2. Assignment messages

Send each message to one team lead. Replace the owner and reviewer placeholders before sending.

### Team A — Execution runtime

**Owner:** TBD  
**Report:** `docs/architecture/workstreams/WORKSTREAM-A-RUNTIME.md`  
**Canonical scope:** Audit Section 7, “Team A — Execution runtime audit”.

**Copy-ready assignment**

> Lead Workstream A: audit Aljabr's compute runtime, provider discovery and selection, initialization, session lifecycle, diagnostics and shutdown. Establish the boundary between reusable compute lifecycle in Aljabr and request/serving orchestration in AQLI.
>
> Trace existing runtime/context/session types, provider registration and ServiceLoader use, fallback behavior, failure cleanup and all important consumers. Determine what is actually used versus merely declared. Do not design a new universal runtime framework or move AQLI serving policy into Aljabr.
>
> Deliver a source-backed lifecycle map, consumer/dependency map, Aljabr/AQLI responsibility boundary, risks and a bounded proposal. Coordinate backend questions with B and resource lifetime with D/E. Do not split or replace runtime APIs during the audit.

### Team B — Backend contract and kernel dispatch

**Owner:** TBD  
**Report:** `docs/architecture/workstreams/WORKSTREAM-B-BACKEND.md`  
**Canonical scope:** Audit Section 7, “Team B — Backend contract and kernel dispatch audit”.

**Copy-ready assignment**

> Lead Workstream B: audit `ComputeBackend`, `aljabr-spi-compute`, CPU backend delegates and kernels, operation dispatch, capability declarations, allocation/transfer responsibilities and fallback behavior.
>
> Map current responsibilities and all relevant consumers. Assess whether capabilities describe operation, dtype, shape, layout, precision, determinism, device and memory constraints accurately. Determine how unsupported operations and fallback are handled, and whether an external provider can implement the contract without depending on internals.
>
> Deliver a contract/call-site map, capability and dispatch inventory, conformance gaps, and a minimal provider-neutral contract proposal. Coordinate submission/completion with D, allocation/ownership with E, and graph/runtime consumers with C/A. Do not split interfaces or create new SPIs during the audit.

### Team C — Graph and execution planning

**Owner:** TBD  
**Report:** `docs/architecture/workstreams/WORKSTREAM-C-GRAPH.md`  
**Canonical scope:** Audit Section 7, “Team C — Graph and execution planning audit”.

**Copy-ready assignment**

> Lead Workstream C: audit the existing eager/lazy graph model, graph executor/nodes/optimizer, lazy tensor behavior, materialization leases, fusion and scheduling.
>
> Trace what triggers execution, how dependencies and cached/materialized results are owned, and how failures are cleaned up. Separate implemented optimizations from declarations or plans. Determine whether the graph represents general tensor/scientific computation or is coupled to NN/autograd assumptions.
>
> Deliver a graph lifecycle and dependency map, ownership/materialization analysis, general-compute boundary and a proposal for graph requirements. Coordinate execution/completion semantics with B and D, and runtime integration with A. Do not implement a new scheduler or graph compiler during the audit.

### Team D — Asynchronous execution and synchronization

**Owner:** TBD  
**Report:** `docs/architecture/workstreams/WORKSTREAM-D-ASYNC.md`  
**Canonical scope:** Audit Section 7, “Team D — Asynchronous execution and synchronization audit”.

**Copy-ready assignment**

> Lead Workstream D: audit operation submission, asynchronous queues/futures, completion, synchronization, transfers, cancellation, error propagation, shutdown and in-flight resource lifetime across current CPU/native/device paths.
>
> Establish whether calls return after submission or completion and what prevents storage from being released while queued work still uses it. Trace normal completion, partial submission failure, device error, cancellation and shutdown. Distinguish handle ownership from operation completion; do not assume reference counting alone solves in-flight lifetime.
>
> Deliver a current-state lifecycle map and the smallest provider-neutral completion/lifetime requirements justified by evidence. Coordinate memory ownership with E and backend contract with B; provide requirements to C and A. Do not introduce a generic task framework without demonstrated need.

### Team E — Memory ownership and migration

**Owner:** TBD  
**Report:** `docs/architecture/workstreams/WORKSTREAM-E-MEMORY.md`  
**Canonical scope:** Audit Section 7, “Team E — Memory ownership and migration audit”.

**Copy-ready assignment**

> Lead Workstream E: audit tensor storage/allocation ownership and the migration path from legacy buffers. Inspect `TensorStorage`, `TensorAllocator`, host-accessible storage and views, arena storage/allocators, `CpuBuffer`, `Buffer`, buffer pools, `TensorFactory`, CPU output allocation and all important consumers. Trace `InferenceSession` separately to determine whether it contains inference-serving policy.
>
> Establish which allocation path is canonical in real call paths. Classify APIs as owned, borrowed, retained view/alias or copy; inspect close/use-after-release, pool lease tracking, source-close behavior and failure cleanup. Identify legacy APIs only with consumer evidence.
>
> Deliver an ownership matrix, allocation/consumer map, risk assessment and staged compatibility-aware migration proposal. Coordinate the shared ownership-plus-completion design with D before implementation. Do not delete legacy classes or migrate all providers in one change.

### Team F — Tests, benchmarks and observability

**Owner:** TBD  
**Report:** `docs/architecture/workstreams/WORKSTREAM-F-QUALITY.md`  
**Canonical scope:** Audit Section 7, “Team F — Tests, benchmarks and observability audit”.

**Copy-ready assignment**

> Lead Workstream F: independently audit tests, fixtures, conformance utilities, diagnostics, benchmarks and CI for tensor memory, execution, graph and provider behavior.
>
> Determine which ownership, aliasing, close, failure, concurrency and shutdown behaviors are tested. Identify independent numerical references and gaps where two paths may share the same defect. Propose provider capability conformance tests and measurements that separate allocation, transfer, submission, synchronization and kernel execution. Define useful diagnostics without capturing tensor contents or sensitive payloads.
>
> Deliver a test/benchmark/observability inventory, prioritized acceptance matrix, independent reference strategy and reproducible commands. Review A–E proposals early; do not wait for implementation to prepare tests. Do not present microbenchmarks as broad performance proof or make hardware-specific tests mandatory for CPU-only consumers.

### Team G — JDK 28 toolchain readiness

**Owner:** TBD  
**Report:** `docs/architecture/workstreams/WORKSTREAM-G-JDK28-TOOLCHAIN.md`  
**Canonical scope:** Audit Section 11, “Independent workstream G — JDK 28 toolchain readiness”.

**Copy-ready assignment**

> Lead Workstream G: establish evidence-based JDK 28 compatibility for the complete Aljabr build, test, package and publish path. Audit Gradle runtime versus Java toolchain/release target, Kotlin Gradle plugin/compiler and `jvmTarget`, build plugins, annotation processors, test tooling, publishing/signing, FFM/native access, CPU/Metal build paths and CI.
>
> Reproduce and explain the previously observed Kotlin fallback from target 28 to `JVM_25`, or document exactly why it cannot be reproduced. Test the verified JDK 25 baseline first, then JDK 28 where a usable distribution is available. Record separate facts for Gradle daemon JDK, Java compiler toolchain, Java release target, Kotlin compiler and emitted target. Do not assume preview feature status or require preview APIs in stable public signatures.
>
> Compare the JDK policy options in Section 11 and recommend a minimum/tested toolchain and preview-feature policy. Deliver a compatibility matrix, exact commands/results, blockers, minimal Gradle/CI/docs migration plan and rollback strategy.
>
> This workstream is independent of A–F and must not block their source audits. During the audit, do not change root build configuration, wrapper, CI or public APIs. Coordinate any eventual build migration with the architecture coordinator and maintainers.

## 3. Coordinator launch checklist

Before sending assignments:

- [ ] Name one accountable owner and reviewers for each accepted workstream.
- [ ] Confirm each owner has access to the repository and understands the audit-first boundary.
- [ ] Pin the common base commit; allow a newer commit only when the report records why.
- [ ] Agree on a reporting/review cadence and where status updates will be recorded.
- [ ] Confirm report paths do not conflict and that only the coordinator owns cross-cutting decisions.
- [ ] Send the shared instructions plus exactly one team-specific assignment to each lead.

After assignments are accepted:

- [ ] Update Section 12's workstream register with owner, status, base commit and report link.
- [ ] Have A–G publish an initial progress record before substantial investigation.
- [ ] Keep A–F source audits moving in parallel; G proceeds independently.
- [ ] Review E+D ownership/completion findings together before approving dependent backend work.
- [ ] Let B prepare its contract proposal after E+D constraints are understood.
- [ ] Let C and A prepare graph/runtime proposals against the emerging backend and lifecycle contracts.
- [ ] Have F review proposals continuously and prepare the CPU vertical-slice acceptance matrix.
- [ ] Review G's toolchain recommendation separately; do not make JDK 28 mandatory without the G-JDK gate.
- [ ] Authorize implementation only through the explicit gates in Section 12.

## 4. First response expected from each team lead

Ask each lead to reply with this small acceptance record before starting:

```text
Workstream:
Owner:
Reviewers:
Accepted scope:
Inspected base commit:
Availability / expected first report date:
Potential conflicts or dependencies:
Access or environment blockers:
Confirmation: audit-first; no shared-contract/build changes without approval.
```

The coordinator should update the tracker from actual replies. Do not mark a team Assigned until its owner has accepted.

## 5. Definition of a useful first report

The first report should answer, at minimum:

1. What is present in source and what is actually used?
2. Which public/internal contracts and consumers are involved?
3. What is confirmed by code/tests/build configuration, and what remains unverified?
4. What are the highest-impact architectural risks?
5. What should remain in Aljabr, and what belongs in AQLI, Tafkir or an external extension/adapter?
6. Which decisions require another workstream's evidence?
7. What is the smallest safe next increment, and what evidence would accept it?

A concise, evidence-backed report is more valuable than a broad redesign proposal.
