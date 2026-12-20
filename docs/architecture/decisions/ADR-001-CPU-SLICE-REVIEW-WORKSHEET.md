# Joint Review Worksheet: ADR-001 and CPU-First Vertical Slice

- **Status:** Ready for Workstreams D/E/B/F to complete; no review responses recorded
- **Date prepared:** 2026-12-14
- **Coordinator:** TBD
- **Review base commit:** Record the exact repository commit inspected by each reviewer
- **Documents under review:**
  - [ADR-001 — Memory Ownership and Execution Lifetime](ADR-001-memory-ownership-and-execution-lifetime.md)
  - [CPU-First Vertical Slice](CPU-FIRST-VERTICAL-SLICE.md)

This worksheet is the shared handoff for the first joint review. It is intentionally evidence-driven: do not select a production API, CPU operation or test seam until the relevant source and consumers have been inspected.

## 1. Review outcome vocabulary

For each requirement, select exactly one outcome:

- **Confirmed:** current source behavior supports the requirement, with evidence.
- **Needs refinement:** the intent is valid, but wording or boundaries are incomplete.
- **Not supported:** current implementation does not provide the behavior; describe the gap.
- **Not applicable:** explain why the requirement does not apply to the selected vertical slice.
- **Unverified:** source evidence is insufficient; name the next inspection or experiment.

A proposed future design is not evidence that current behavior is confirmed. Keep current-state findings separate from target-state recommendations.

## 2. Workstream E — storage and ownership review

### 2.1 Required source trace

Complete this table from actual source and call sites.

| Area | Current implementation / path | Ownership semantics | Evidence and consumers | Gap / risk |
|---|---|---|---|---|
| Canonical storage abstraction | TBD | TBD | TBD | TBD |
| Canonical allocation path | TBD | TBD | TBD | TBD |
| CPU storage allocation path | TBD | TBD | TBD | TBD |
| Tensor construction path | TBD | TBD | TBD | TBD |
| Retained storage view | TBD | TBD | TBD | TBD |
| Legacy buffer path | TBD | TBD | TBD | TBD |
| Pool/lease lifecycle | TBD | TBD | TBD | TBD |
| Arena/FFM reclamation | TBD | TBD | TBD | TBD |

### 2.2 Questions requiring explicit answers

1. Which allocation path is actually used by the chosen CPU operation from public tensor construction through output allocation?
2. Which types are owners, borrows, retained views, aliases or copies? Identify exact methods and semantics.
3. Is retain-versus-close atomic under concurrent use? If yes, what synchronization enforces it? If not, what is the required caller restriction?
4. Can a view be created concurrently with parent close? What prevents a retain-after-free race?
5. Does final release reclaim storage immediately, enqueue reclamation, or wait for outstanding work?
6. Which current APIs bypass the selected canonical path?
7. Which legacy APIs have production consumers, test-only consumers or no known consumers? Include evidence for each classification.
8. What is the smallest safe storage-lifetime seam for execution to retain resources without importing queue/future concepts into the storage module?

### 2.3 E recommendation

- **Canonical storage provider for the slice:** TBD
- **Canonical allocator / construction path:** TBD
- **Existing retain/release mechanism to reuse:** TBD
- **Required change, if any:** TBD
- **Compatibility concern:** TBD
- **Tests needed before integration:** TBD

## 3. Workstream D — execution lifecycle review

### 3.1 Required source trace

| Stage | Current implementation / path | Observable semantics | Resource set | Evidence / gap |
|---|---|---|---|---|
| Validation | TBD | TBD | TBD | TBD |
| Prepare / retain | TBD | TBD | TBD | TBD |
| Submission acceptance | TBD | TBD | TBD | TBD |
| Execution | TBD | TBD | TBD | TBD |
| Completion | TBD | TBD | TBD | TBD |
| Failure | TBD | TBD | TBD | TBD |
| Cancellation | TBD | TBD | TBD | TBD |
| Shutdown | TBD | TBD | TBD | TBD |

### 3.2 Questions requiring explicit answers

1. Is the selected CPU operation synchronous today? Does it return only after output writes are complete and visible?
2. Is there any existing accepted-work handle, completion object, queue or event contract that can be reused?
3. What is the exact acceptance point after which the backend may access resources?
4. Which resources can the operation access: input, output, scratch, staging, temporary buffers, metadata or dependent submissions?
5. Who owns provisional retention before acceptance? Who owns execution retention after acceptance?
6. What proves the operation can no longer access storage after success, failure, cancellation or shutdown?
7. Can a cancellation request be distinguished from confirmed termination?
8. What is the smallest provider-neutral seam for testing pending work without introducing a production scheduler?

### 3.3 D recommendation

- **Chosen CPU operation candidate:** TBD (include source and test evidence)
- **Current submission semantics:** TBD
- **Acceptance point:** TBD
- **Terminal completion signal:** TBD
- **Resource set:** TBD
- **Failure/cancellation/shutdown policy:** TBD
- **Required change, if any:** TBD

## 4. Workstream B — backend feasibility review

1. Can the proposed retention behavior be integrated around the selected CPU operation without changing unrelated kernel APIs?
2. Does the current backend contract expose a clear point for acceptance and terminal completion?
3. Can the same contract support inline synchronous CPU completion and asynchronous device completion?
4. Does the backend need to retain resources itself, or can a shared execution scope own retention while the backend reports terminal completion?
5. What is the smallest compatible change to a backend interface or implementation, if one is required?
6. What would a third-party provider need to implement, and can it do so through supported public/SPI contracts?

**B recommendation:** TBD, with exact interfaces, implementers and consumers named.

## 5. Workstream F — test feasibility review

For every proposed test, record the fixture, observable assertion and deterministic synchronization mechanism.

| Test | Existing fixture reusable? | Required instrumentation | Deterministic gate | Expected evidence |
|---|---|---|---|---|
| CPU synchronous success | TBD | TBD | Not applicable / TBD | TBD |
| Close handles while accepted work pending | TBD | TBD | TBD | TBD |
| Submission rejected before acceptance | TBD | TBD | TBD | TBD |
| Accepted execution failure | TBD | TBD | TBD | TBD |
| Cancellation requested but not confirmed | TBD | TBD | TBD | TBD |
| Cancellation confirmed | TBD | TBD | TBD | TBD |
| Retained view lifetime | TBD | TBD | TBD | TBD |
| Multiple input/output resources | TBD | TBD | TBD | TBD |
| Shutdown with pending work | TBD | TBD | TBD | TBD |

F must confirm that the delayed fixture uses the same production retention/release path. A test that keeps an unrelated extra owner alive does not prove execution lifetime.

**F recommendation:** TBD, including exact test source locations and commands.

## 6. Joint D/E contract reconciliation

D and E must complete this section together.

| Topic | E position | D position | Agreed rule | Unresolved issue / owner |
|---|---|---|---|---|
| Storage retain/release semantics | TBD | TBD | TBD | TBD |
| Execution-owned retention | TBD | TBD | TBD | TBD |
| Retention before acceptance | TBD | TBD | TBD | TBD |
| Rejected submission cleanup | TBD | TBD | TBD | TBD |
| Accepted work completion | TBD | TBD | TBD | TBD |
| Failure after acceptance | TBD | TBD | TBD | TBD |
| Cancellation requested vs confirmed | TBD | TBD | TBD | TBD |
| Shutdown with in-flight work | TBD | TBD | TBD | TBD |
| Transfer/staging resources | TBD | TBD | TBD | TBD |
| Host visibility after completion | TBD | TBD | TBD | TBD |

### Joint recommendation

- **ADR-001:** Accept / Accept with conditions / Experiment / Defer / Reject
- **Required ADR edits:** TBD
- **Remaining blockers:** TBD
- **Smallest CPU vertical slice:** TBD
- **Implementation authorization requested:** Yes / No

No implementation authorization is implied by filling out this worksheet.

## 7. Select the CPU operation using evidence

The team should compare at least two small candidates if more than one is viable. Do not default to an operation simply because its name sounds simple.

| Candidate | Public construction path | CPU implementation | Deterministic output test | Storage path | Complexity / caveats |
|---|---|---|---|---|---|
| Candidate 1 | TBD | TBD | TBD | TBD | TBD |
| Candidate 2 | TBD | TBD | TBD | TBD | TBD |

**Selection criteria:**
- Uses the canonical storage path identified by E.
- Exercises real backend submission and output allocation.
- Has a small deterministic correctness test.
- Does not require model loading, inference sessions or graph-wide changes.
- Allows a test-only delayed execution seam to use the same retention mechanism.
- Minimizes unrelated interface and compatibility changes.

**Selected candidate and rationale:** TBD.

## 8. Proposed review handoff

| Order | Owner | Required output | Can proceed in parallel? |
|---|---|---|---|
| 1 | E | Ownership map and canonical storage path | Yes |
| 1 | D | Submission/completion map and resource set | Yes |
| 1 | B | Backend acceptance/completion feasibility | Yes |
| 1 | F | Test fixture and deterministic synchronization feasibility | Yes |
| 2 | D + E | Joint reconciliation and proposed contract wording | After initial findings |
| 3 | B + F | Confirm implementability and acceptance tests | After joint contract draft |
| 4 | Coordinator | Accept/revise ADR-001 and authorize or defer slice | After reviews |

C and A should be consulted where graph materialization and runtime shutdown are affected, but they do not need to block the initial E/D source trace.

## 9. Review response template

Each team should append a dated response to its own workstream report and link it here or in the tracker.

```text
Workstream:
Owner / reviewers:
Inspected base commit:
Relevant source paths and call sites:

Confirmed findings:
- ...

Unverified assumptions:
- ...

ADR-001 review:
- Requirement / section:
- Outcome:
- Evidence:
- Proposed wording or follow-up:

CPU vertical-slice review:
- Candidate operation:
- Storage provider / allocator:
- Submission and completion path:
- Resource set:
- Test seam:
- Required changes:

Risks / compatibility:
Cross-workstream handoffs:
Exact commands executed and results:
Recommendation:
  Accept / Accept with conditions / Experiment / Defer / Reject
```

## 10. Coordinator decision record

Do not fill this section until all required reviews are received.

- **D review received:** No
- **E review received:** No
- **B review received:** No
- **F review received:** No
- **C/A consultation required:** TBD
- **ADR-001 decision:** Pending
- **CPU operation selected:** Pending
- **Implementation authorization:** Not granted
- **Decision date / commit:** Pending

The coordinator must update this section from actual team responses, not from this template's existence.

## 11. Focused contract decisions for the joint E/D review

The following issues must be resolved explicitly. They are deliberately phrased as decision questions rather than assumed design answers.

### 11.1 Aliased resources and duplicate retention

- What is the canonical identity of a storage resource when multiple tensor handles or views alias it?
- Must an execution retain each unique storage resource once, or may multiple independently acquired leases be valid?
- If deduplicating, where is deduplication performed and how is identity compared safely?
- How are overlapping views represented for data-dependency purposes? Do not confuse storage lifetime with concurrent read/write safety.

**Required evidence:** storage identity implementation, view construction, retain/release call paths, and at least one aliasing test or a clearly recorded test gap.

**Decision:** TBD  
**Evidence / source paths:** TBD  
**Owner:** E + D  
**Status:** Unverified

### 11.2 Atomic retain versus close

- Can execution acquire a retention while another thread closes the final owner?
- What synchronization makes the operation atomic with respect to reclamation?
- If the current API cannot guarantee this, what minimal contract change is needed?
- What happens when retention loses the race: a defined rejection/failure, never a partially retained resource?

**Required evidence:** implementation of retain/release/close, arena reclamation path, concurrency tests, and any documented caller-thread restrictions.

**Decision:** TBD  
**Evidence / source paths:** TBD  
**Owner:** E  
**Status:** Unverified

### 11.3 Submission ownership handoff

- When are provisional resource references acquired: before backend preparation, during preparation, or at another precisely defined point?
- What exact event means the backend has accepted responsibility for eventual completion?
- Who releases provisional references if validation or submission fails before acceptance?
- How is the race handled if completion occurs inline before the submit call returns?
- Can the backend report rejection without creating an accepted-work obligation?

**Required evidence:** actual CPU submission call path and existing backend/provider contracts. If the current CPU path is purely synchronous, document that fact and distinguish it from the test-only delayed fixture.

**Decision:** TBD  
**Evidence / source paths:** TBD  
**Owner:** D + B  
**Status:** Unverified

### 11.4 Terminal completion and cleanup

- What observable event proves that the operation can no longer access any retained resource?
- Are success, execution failure, confirmed cancellation and backend/device failure all represented as terminal outcomes?
- How is exactly-once release enforced when completion callbacks, exception paths and shutdown race?
- If device loss makes completion uncertain, what safe reclamation policy applies? Do not release merely because cancellation was requested or a host-side future was cancelled.

**Required evidence:** completion/event/queue implementation, error and shutdown paths, and deterministic tests for competing terminal paths.

**Decision:** TBD  
**Evidence / source paths:** TBD  
**Owner:** D + B + F  
**Status:** Unverified

### 11.5 Output allocation and ownership before acceptance

- Who owns newly allocated output and scratch storage before submission is accepted?
- If allocation succeeds but preparation or submission fails, which scope releases each resource?
- After acceptance, does the execution scope retain output storage until writes are complete?
- When and how is output ownership transferred to the caller?
- How are partially initialized outputs handled after an accepted execution failure?

**Required evidence:** output allocator path, operation implementation, failure cleanup, and public API ownership conventions.

**Decision:** TBD  
**Evidence / source paths:** TBD  
**Owner:** E + D + B  
**Status:** Unverified

### 11.6 Required joint outcome

The E/D reconciliation is incomplete until each topic above has one of these explicit outcomes:

- **Agreed:** supported by source evidence and suitable for ADR wording.
- **Agreed with condition:** accepted only with a named prerequisite or constraint.
- **Experiment required:** source inspection cannot resolve the behavior; define a minimal experiment and expected observation.
- **Deferred:** not required for the first slice; name the owner and follow-up gate.
- **Disputed:** E and D disagree; record both positions and escalate to the coordinator.

Do not mark a topic Agreed based only on the proposed architecture documents. Record current behavior separately from the target contract.

### 11.7 Coordinator decision summary

| Topic | E position | D position | B/F review | Coordinator outcome |
|---|---|---|---|---|
| Aliased resource identity | TBD | TBD | TBD | Pending |
| Atomic retain versus close | TBD | TBD | TBD | Pending |
| Submission ownership handoff | TBD | TBD | TBD | Pending |
| Terminal completion and cleanup | TBD | TBD | TBD | Pending |
| Output ownership before/after acceptance | TBD | TBD | TBD | Pending |

**ADR-001 remains Proposed until the required reviews and coordinator decision are recorded. Implementation authorization remains Not granted.**



## 12. Coordinator source-audit addendum — 2026-12-20

This addendum records source inspections completed after the worksheet was prepared. It is **not** a substitute for signed-off Workstream D/E/B/F responses, and it does not change the review or implementation-authorization gates.

### 12.1 Confirmed implementation facts

| Topic | Source-backed finding | Review consequence |
|---|---|---|
| Storage retention primitive | `OperationResourceLease` identity-deduplicates supplied `TensorStorage` instances, retains each unique storage, rolls back partial acquisition on failure, and releases in reverse order on close. | Reuse this existing primitive; do not introduce a generic resource-lease framework for the slice. |
| Execution handle | `ExecutionHandle` already owns a lease across accepted work and releases it before publishing terminal completion. | The proposed lifetime contract is partly implemented; review its exact acceptance and terminal-state semantics rather than designing a duplicate. |
| CPU queue | `CpuExecutionQueue` delegates scheduling, dependencies, retention, completion and failure handling to `ExecutionHandle`; it does not own the supplied executor. | CPU delayed-work tests should exercise this production path or its exact lease mechanism, not a parallel test-only lifecycle. |
| Storage providers | `ArenaTensorStorage`, `HostAccessibleStorageView`, `CpuBuffer`, `SafetensorTensorStorage`, and `OwnedHostStorage` have source-level atomic or synchronized retain/final-release arbitration. | This is source evidence only; concurrency tests were not run in this audit. |
| KV adapter storage | `KVCacheTensorAdapter` constructs `DefaultTensor` over `ByteBufferBackedBuffer`; the latter permits retain-after-final-release and release underflow, and does not guard borrowed segment access. | Treat as a concrete ownership-contract defect on a reachable adapter path. |
| KV adapter construction failure | If `DefaultTensor` validation fails, the adapter catch path does not release its newly created buffer, so the cache unpin callback may not run. | Fix ownership transfer in the adapter and add a forced-construction-failure regression test. |
| Metal native dispatch | Current inspected native bridge is synchronous and waits for command-buffer completion before returning. | No async Metal execution handle is justified for the present path. |
| Metal input lifetime | `MetalComputeBackend` centralizes output ownership but does not acquire a corresponding input lease before all borrowed segment access. | Add a backend-local input lease around the full synchronous operation, beginning before the earliest segment lookup. |
| Metal dependencies | Metal already depends on compute SPI, which exposes `OperationResourceLease` and tensor storage types. | No new Gradle dependency or SPI change is required for the bounded Metal fix. |

### 12.2 Bounded implementation candidates

These are separate, source-backed remediation items; neither should be misrepresented as the approved CPU vertical slice:

1. **KV adapter/storage correctness:** harden `ByteBufferBackedBuffer` lifecycle (reject retain after final release, reject duplicate release/underflow, define external ByteBuffer lifetime), and make `KVCacheTensorAdapter` release its locally owned buffer exactly once if tensor construction fails.
2. **Metal input retention:** use a private backend helper that acquires `OperationResourceLease` for the complete input read set before any segment/optional-segment access, holds it through native dispatch, fallback and result construction, and closes it on every exit. Preserve `dispatchOutputObserved` as the independent output-ownership scope.

For Metal, the audited native input sets are: `where` (condition/selected/otherwise), regular and quantized matmul (both operands), attention/GQA (Q/K/V), softmax and row-wise softmax, sin/cos, SiLU, GELU, layer norm (input plus optional weight/bias), RMS norm (input/weight), and RoPE (input). Re-audit when new native binding calls are added.

### 12.3 Required tests before calling either path complete

- KV buffer lifecycle: retain-vs-final-release arbitration, retain-after-release rejection, double-release rejection, live-segment checks, and exactly-once external unpin.
- KV adapter ownership transfer: force tensor construction validation failure and assert unpin occurs exactly once; assert successful construction transfers ownership without premature release.
- KV operation lifetime: use a genuinely pin-counted cache fixture; release the caller's tensor while an operation is deterministically blocked and verify the page remains pinned until the operation lease closes.
- Metal input lifetime: latch-controlled dispatch seam using the production helper; release caller handles from another thread while dispatch is blocked; verify storage remains live until return. Cover aliases, native failure/fallback, native exception and result-construction failure.
- Do not use sleeps for concurrency ordering. No concurrency test or Gradle test command was executed as part of this source audit.

### 12.4 Review status and coordinator disposition

- The findings above are **coordinator source-audit evidence**, not submitted Workstream D/E/B/F reports.
- The CPU slice still needs the selected operation, exact public construction/output path, and proof that the delayed fixture exercises the same production retention path.
- The five contract checklist decisions in Section 11 remain **Unverified/Pending** until D/E/B/F reconcile the actual submission and terminal semantics.
- The Metal and KV findings should be tracked as bounded backend/adapter correctness fixes; they do not, by themselves, settle or require broad acceptance of ADR-001.
- **ADR-001:** Proposed; no acceptance recorded.
- **CPU vertical slice:** candidate and implementation gate pending.
- **Implementation authorization:** Not granted by this addendum.



## 13. CPU operation candidate assessment — 2026-12-20

A focused source trace compared the existing pointwise `add` path with the lifecycle primitives already present. This is a candidate assessment, not a final selection or implementation authorization.

### 13.1 Candidate: F32 elementwise add

The smallest useful end-to-end candidate is `TensorFactory.of(float[], backend, ...)` followed by `CpuBackend.add(left, right)`.

Source path:

1. `TensorFactory.of(float[], ComputeBackend, ...)` allocates through `backend.allocateStorage`, copies host data through `backend.copyFromHost`, and transfers the storage reference to `DefaultTensor` after successful construction.
2. `DefaultTensor.add(other)` delegates to `backend.add(this, other)` and records the autograd operation.
3. `CpuBackend.add(a, b)` allocates output via `allocateOutput`, delegates reads and writes to `CpuTensorLayoutAccess.binary`, then wraps the output storage in a `DefaultTensor`.
4. `CpuTensorLayoutAccess.binary` resolves both host segments and reads them either through the contiguous CPU kernel or the logical-stride gather path.
5. `CpuBackendStorageTest.cpuKernelsReadHostAccessibleStorageWithoutLegacyBuffer` already verifies deterministic values using custom `HostAccessibleStorage`; `pointwiseArithmeticReadsNonZeroOffsetAndStridedLayouts` covers offset/strided access.

This candidate is preferable to attention, matmul or graph execution for a first CPU slice: two input storages, one output allocation, deterministic values, no model loading, and an existing regression test.

### 13.2 Important gap: direct synchronous CPU add does not retain its inputs

The inspected `CpuBackend.add` implementation allocates output and passes inputs to `CpuTensorLayoutAccess.binary` without acquiring `OperationResourceLease`. The latter borrows the input segments and reads them after resolving storage. Therefore the direct synchronous `Tensor.add` path does not itself protect against a concurrent final release of either input while the kernel is running.

This is distinct from the existing `CpuExecutionQueue` path: `ExecutionHandle.submit(...)` acquires a lease before executor submission, and `CpuExecutionQueueTest` already verifies retain-before-enqueue, release while queued/running, cleanup on failure/rejection, aliases and cancellation. Those tests establish the queue's lease behavior; they do not establish that ordinary direct `CpuBackend.add` calls use that queue.

### 13.3 Recommendation and remaining decision

- **Preferred operation candidate:** F32 elementwise add.
- **Current direct API behavior:** synchronous CPU kernel; no operation lease visible in the `add` call path.
- **Existing delayed-work mechanism:** `CpuExecutionQueue` / `ExecutionHandle`, already tested independently.
- **Required design decision:** decide whether the first slice is (a) a bounded operation-scope lease for direct synchronous CPU kernels, (b) an explicit queued execution API that calls the backend kernel under `ExecutionHandle`, or (c) both in separate stages. Do not silently claim that the queue has integrated all ordinary tensor operations.
- **Output ownership:** `allocateOutput` returns storage and `out` transfers it to the result tensor; add's exceptional cleanup should be reviewed when defining the lease scope.
- **Status:** candidate selected for focused review only. Workstream D/E/B/F must confirm the intended contract and failure semantics before production changes. ADR-001 remains Proposed; implementation authorization remains Not granted.
