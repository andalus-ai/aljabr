# CPU-First Vertical Slice: Storage Ownership Through Execution Completion

- **Status:** Proposed implementation specification — gated on ADR-001 review and acceptance
- **Date:** 2026-12-14
- **Decision owner:** Architecture coordinator
- **Required contributors:** Workstreams E (memory), D (async execution), B (backend), F (quality)
- **Consulted contributors:** C (graph), A (runtime)
- **Related decision:** [ADR-001 — Memory Ownership and Execution Lifetime](ADR-001-memory-ownership-and-execution-lifetime.md)
- **Related plan:** [SDK Vision Alignment Audit, Section 6](../SDK_VISION_ALIGNMENT_AUDIT.md#6-execution-architecture-and-multi-team-work-plan)

## 1. Purpose

Prove one complete and narrow lifecycle through Aljabr:

**allocate storage → create tensor handles → submit one operation → retain resources → execute → observe completion → release resources exactly once.**

The first production integration should use the CPU reference backend and the canonical storage/allocation path selected by Workstream E. The tests must also exercise a deterministically delayed completion so they can prove that closing caller-owned tensor handles does not reclaim memory still used by accepted work.

A synchronous CPU call alone cannot prove the in-flight lifetime guarantee: if the operation completes before the call returns, there is no interval in which the caller can close its handles while work is still pending. Therefore this specification requires both:
- a real CPU-backend integration test for normal synchronous behavior; and
- a test-only controllable execution fixture that holds accepted work pending while the same ownership/lease mechanism is exercised.

The controllable fixture is a lifecycle test tool, not a new production backend or public scheduler.

## 2. Gate before implementation

Do not begin shared-contract implementation until:

1. ADR-001 has been reviewed by D and E and accepted by the architecture coordinator, possibly with explicit conditions.
2. E has identified the canonical storage retain/release path and documented which current APIs are owners, borrows, retained views and copies.
3. D has identified the submission acceptance point and terminal completion semantics.
4. B has confirmed that the proposed execution-lifetime hook can be implemented by backend providers without depending on CPU-specific internals.
5. F has reviewed the proposed test matrix and confirmed that the critical lifetime cases can be tested deterministically.

If ADR-001 is revised, update this specification before implementation. Do not infer a concrete API name from this document.

## 3. Scope of the first slice

### Included

- One canonical storage allocation route, chosen from the audited `TensorAllocator` / `TensorStorage` implementation.
- One small tensor operation supported by the CPU reference backend.
- A bounded input/output set: preferably two read inputs and one written output, if the existing API supports this without adding new abstractions.
- Explicit retention of every storage resource the operation can access.
- A clear distinction between submission rejection and accepted work.
- Synchronous completion through the real CPU backend.
- Deterministically delayed completion through a test-only fixture.
- Exactly-once release and failure cleanup.
- Tests for caller close while work is pending.
- A retained-view case if current public APIs already support it cleanly.

### Excluded

- Rewriting `ComputeBackend` or decomposing its entire operation surface.
- Migrating every CPU kernel, allocator, buffer pool or backend.
- Removing `CpuBuffer`, `Buffer`, `OffHeapBufferPool`, `LockFreeBufferPool` or `InferenceSession`.
- Implementing GPU queues, Metal/CUDA/Vulkan/OpenCL integration or device transfers.
- A general-purpose task scheduler, universal async framework or plugin registry.
- Graph fusion, graph scheduling or full lazy execution integration.
- Concurrent mutation guarantees for aliased tensors.
- Changing the JDK baseline or introducing preview APIs.
- Performance optimization beyond measuring that the slice has no unexpected material regression.

The first slice should validate a contract, not become a vehicle for unrelated cleanup.

## 4. Proposed execution scenario

Choose the smallest existing CPU operation that:
- reads at least one input tensor;
- writes a distinct output tensor;
- uses the canonical tensor storage path;
- has deterministic expected values;
- does not require model loading, inference sessions or a large graph stack.

A simple elementwise operation is preferred if the existing public API and CPU backend support it. Otherwise choose an equally small copy or arithmetic operation and document why.

Conceptual flow:

```text
TensorAllocator allocates input/output storage
        |
TensorFactory (or existing public construction API) creates handles
        |
caller submits operation to backend
        |
submission path obtains execution leases for all accessed storage
        |
backend accepts operation
        |
operation executes (inline on CPU or held pending in test fixture)
        |
terminal completion is observed
        |
execution releases each lease exactly once
        |
caller-owned handles may close independently
        |
storage is reclaimed only after the final owner/view/execution lease ends
```

The exact order of caller close and operation completion must be varied in tests.

## 5. Contract behavior to implement

These are required observable behaviors, not prescribed class or method names.

### 5.1 Before acceptance

- The submission path identifies every storage resource the operation may access: inputs, output, scratch, staging or other buffers where applicable.
- It acquires the required execution retention before accepted work can access those resources.
- If validation or submission fails before acceptance, provisional retention is released and caller ownership remains unchanged.
- A partially acquired resource set is rolled back safely if a later acquisition fails.
- No accepted work is reported when the backend did not accept it.

### 5.2 After acceptance

- The accepted operation is responsible for retaining its resources until it can no longer access them.
- Closing an input/output tensor handle after acceptance does not invalidate storage used by the operation.
- Completion has one terminal outcome: success, failure or confirmed cancellation/termination.
- Every execution retention is released exactly once after the terminal condition is safe.
- If cleanup itself fails, the original operation failure remains observable and cleanup failure is retained as secondary diagnostic information.

### 5.3 Synchronous CPU behavior

- The CPU backend follows the same resource-retention contract.
- It may complete inline before the submission call returns.
- On return, the caller can observe the operation's documented completion semantics and output visibility.
- No unnecessary background thread, queue or public future is introduced solely to make CPU execution look asynchronous.

### 5.4 Delayed test-fixture behavior

- The fixture accepts an operation and holds it pending under explicit test control.
- The test closes caller handles while the operation remains pending.
- The fixture can then execute or terminate the operation and signal terminal completion.
- The test can inspect storage lifecycle counters or a test-only allocation tracker to prove storage was not reclaimed while pending and was reclaimed after the last reference was released.
- The fixture uses the same production retention/release path as the CPU backend. It must not simulate safety by keeping unrelated extra references alive in the test.
- Use deterministic latches/barriers or explicit gates; do not use sleeps or timing assumptions.

The fixture should be minimal and test-only. If the existing architecture cannot expose a safe seam for this fixture, D and E must explain the limitation and propose the smallest seam before adding one.

## 6. Required test matrix

F must turn this into concrete tests using existing project conventions. The following behaviors are the minimum acceptance set.

| Case | Setup / action | Required result |
|---|---|---|
| CPU synchronous success | Allocate, construct, execute the selected operation | Correct output; operation completes according to CPU contract; all execution retention released |
| Pending work, caller closes handles | Accept delayed work, close caller input/output handles while pending | Storage remains valid and is not reclaimed before terminal completion |
| Pending work completes | Release the fixture gate and complete operation | Execution retention released exactly once; storage reclaimed only after all owners/views are closed |
| Reject before acceptance | Force validation/submission rejection | No accepted operation; provisional retention released; caller handles remain valid |
| Failure after acceptance | Accept, then fail execution | Failure observable; retention released exactly once after work is known to have stopped |
| Cancellation requested | Request cancellation while fixture still holds work | No early release while work may still access storage |
| Cancellation confirmed | Fixture confirms termination | Terminal cancellation observable; retention released exactly once |
| Retained view | Create a supported retained view, close parent handle | View remains valid; final release occurs only after view and execution retention end |
| Multiple resources | Operation uses multiple input/output resources | Every resource remains valid until terminal completion; no partial-release leak |
| Repeated close/release | Exercise documented idempotency/invalid-close semantics | No double free, underflow or silent leak |
| Concurrent retain/close | Race retain against owner close where API promises this is safe | Outcome follows documented atomicity contract; no use-after-free |
| Shutdown with pending work | Close/stop the test execution scope while work is pending | Defined terminal policy; no reclamation while work may still access storage |

Do not mark a case passed if the relevant API does not promise that behavior. First resolve the contract and record the decision.

## 7. Instrumentation and evidence

Prefer existing test fixtures and diagnostics. Add narrowly scoped test instrumentation only if current code cannot prove lifecycle behavior.

Evidence should include:
- storage identity and allocation/reclamation counts in tests, without exposing raw memory addresses as a public API;
- lease acquisition/release counts or equivalent test-visible accounting;
- operation acceptance and terminal outcome;
- exact test names and commands;
- assertions that no lease is released before terminal completion and none remains afterward;
- failure-path evidence, not only happy-path counters.

Instrumentation must not add production hot-path overhead beyond what the accepted contract requires. Avoid logging tensor contents or large payloads.

## 8. Ownership and implementation boundaries

| Concern | Primary owner | Review |
|---|---|---|
| Canonical storage API and atomic retain/release behavior | E | D, F |
| Execution lease acquisition/release at submission/completion | D | E, B |
| CPU operation integration | B | D, E |
| Deterministic delayed test fixture and lifecycle tests | F, with D/E support | B |
| Graph follow-up implications | C | D, E |
| Runtime shutdown follow-up implications | A | D |
| Shared contract and sequencing decisions | Architecture coordinator | A–G as relevant |

Avoid placing queue/future/completion types in the storage package merely to solve execution lifetime. Equally, do not let the execution layer bypass the storage contract with backend-specific raw-memory ownership.

## 9. Suggested implementation increments

Each increment should be a small reviewable PR or a clearly isolated commit series. The coordinator may adjust the order after D/E report their findings.

1. **Contract mapping:** annotate the chosen real call path with ownership and submission/completion transitions. No production code changes.
2. **Storage retention seam:** ensure the chosen storage path can safely retain and release an execution-owned reference. Add focused unit tests for concurrent close/retain and retained views only where promised.
3. **Submission integration:** connect one CPU operation to acquire execution retention before acceptance and release it on every terminal path.
4. **Deterministic fixture:** add a test-only delayed execution fixture using the same retention mechanism.
5. **Lifecycle tests:** implement the required cases for the chosen operation and storage provider.
6. **CPU correctness regression:** run existing relevant tensor and CPU backend tests; verify numerical output and existing API behavior.
7. **Review and record:** update ADR-001 with the final contract, link test evidence, and record any deferred cases before expanding to more operations.

Do not combine legacy pool removal, broad interface splitting or unrelated kernel refactoring with these increments.

## 10. Exit criteria for the vertical slice

The slice is ready for coordinator acceptance only when:

- [ ] ADR-001 is accepted or its accepted conditions are explicitly reflected here.
- [ ] The selected production path uses the agreed canonical storage allocator and lifetime contract.
- [ ] One real CPU backend operation executes correctly with no regression in existing behavior.
- [ ] The delayed fixture exercises the same retention/release mechanism as production integration.
- [ ] Caller close during pending work cannot reclaim resources still in use.
- [ ] Pre-acceptance rejection releases provisional retention.
- [ ] Accepted success, failure and confirmed cancellation release retention exactly once.
- [ ] Shutdown behavior for the fixture is explicit and tested.
- [ ] F can run the lifecycle tests deterministically without sleeps.
- [ ] Existing relevant tensor and CPU backend tests pass, with exact commands/results recorded.
- [ ] The PR documents compatibility impact, rollback path and deferred work.
- [ ] No unrelated legacy API removal or broad architecture rewrite is included.

A green test suite is necessary but not sufficient: reviewers must confirm that the test fixture exercises the same retention path as production.

## 11. After acceptance: expansion plan

Only after the CPU slice is accepted should the coordinator authorize expansion:

1. Apply the same lifecycle contract to additional CPU operations by category.
2. Validate graph/lazy materialization and intermediate retention with C.
3. Validate actual asynchronous/native/device submission and completion with one device backend (Metal is a candidate if its CI/hardware environment is available).
4. Add transfer/staging resource retention and host-visibility tests.
5. Reconcile remaining legacy allocation/pool paths based on E's consumer inventory.
6. Add cross-backend conformance coverage and performance measurements.
7. Revisit broader `ComputeBackend` decomposition only with B's evidence and actual migration pressure.

No device backend should be declared compliant solely because the CPU fixture passes. Device completion and visibility must be validated on that backend.

## 12. Current status and next action

**Proposed; not approved for implementation.** This document does not claim that the selected operation, test seam or canonical allocator has been finalized, nor that any code or tests have been changed or run.

The immediate task is for E, D, B and F to review Sections 2–8 and return:
- accepted requirements;
- requirements needing refinement;
- current API/call-path blockers;
- the proposed first CPU operation and storage provider;
- a minimal implementation/test change list;
- evidence needed for acceptance.

The coordinator should authorize the first code change only after that review and ADR-001 acceptance.

## 9. Existing implementation baseline (source inspection, 2026-12-16)

A read-only inspection of the current `main` source tree found that several behaviors required by this slice already have concrete implementations. The first implementation task should therefore be an integration and gap-validation exercise, not a second resource-lease or execution-handle framework.

### 9.1 Existing production contracts

| Concern | Existing implementation | Initial assessment |
|---|---|---|
| Storage ownership | `plugins/ml/aljabr-tensor/.../core/memory/TensorStorage.java` | Explicit retain/release contract; borrowed storage access is documented. |
| FFM storage | `.../ArenaTensorStorage.java` | Atomic reference count; closes its shared arena on final release. |
| Allocation | `.../TensorAllocator.java` | Allocation transfers one ownership reference to the caller. |
| Retained host views | `.../HostAccessibleStorageView.java` | Retains parent storage and releases it after the view's final reference. |
| Per-operation retention | `spi/aljabr-spi-compute/.../OperationResourceLease.java` | Retains distinct storage objects by identity, rolls back partial acquisition, and closes idempotently. |
| Execution lifecycle | `spi/aljabr-spi-compute/.../ExecutionHandle.java` | Provides submission, completion, failure, cancellation, dependencies and lease cleanup. |
| CPU integration adapter | `backend/cpu/aljabr-backend-cpu/.../CpuExecutionQueue.java` | Delegates to the provider-neutral `ExecutionHandle`; does not own the supplied executor. |

### 9.2 Existing test coverage

The inspected CPU tests already exercise meaningful parts of the proposed slice:

- `CpuExecutionQueueTest`: retain-before-enqueue, release-before-completion publication, task failure, executor rejection, repeated storage arguments, queued cancellation and cooperative cancellation while running.
- `CpuExecutionDependencyTest`: dependencies across executors, dependency failure/cancellation, executor rejection after dependency completion and cancellation while waiting.
- `CpuDerivedViewStorageLifetimeTest`: split, transpose and chained views remain valid after ancestor handles are released.
- `CpuBackendStorageTest` and `CpuBackendStorageTest`-related storage contract tests: CPU tensor storage, layouts and ownership behavior.

These are source-inspection findings only. No Gradle task or test was executed during this audit.

### 9.3 Revised scope: validate and integrate, do not duplicate

Before adding production classes, the reviewers should answer:

1. Can the existing `ExecutionHandle` and `OperationResourceLease` satisfy the agreed ADR-001 invariants without changing their fundamental model?
2. Is `CpuExecutionQueue` intended as the reusable CPU reference adapter for the provider-neutral lifecycle, or is it currently only an isolated submission utility?
3. Which existing CPU operation should exercise the queue and the same production lease path end to end? Do not create a second fake execution contract just to satisfy the earlier fixture wording.
4. Does the current contract need to retain only `TensorStorage`, or must it also represent non-storage resources such as backend command buffers, events, staging allocations or other provider-owned objects?
5. What is the exact shutdown/termination policy when an executor or device can no longer establish whether accepted work has stopped accessing resources?
6. Are the existing tests deterministic and sufficient for concurrent retain/close, inline executor completion, lease-acquisition rollback, cleanup failure and output ownership transfer? Add only missing cases.

### 9.4 Current gaps and cautions

- `ExecutionHandle` is a real lifecycle implementation, but its resource lease currently accepts `TensorStorage` objects. Workstream B/D must decide whether this is sufficient for all backends or whether a narrowly scoped additional resource-retention contract is required.
- `CpuExecutionQueue` wraps an injected `Executor` and explicitly does not own its shutdown. The lifecycle of the executor and outstanding work therefore remains an integration responsibility; do not silently add executor ownership to this adapter.
- The ordinary `ComputeBackend` operation API remains predominantly synchronous in the inspected CPU implementation. The existence of `CpuExecutionQueue` does not by itself prove that existing tensor operations are submitted through it.
- `CpuBuffer` and `ArenaTensorStorage` remain parallel storage implementations. This vertical slice must use the selected canonical `TensorStorage` path and must not broaden into legacy-buffer removal.
- A cancellation request is not terminal completion. Existing tests explicitly preserve the lease until queued work is skipped or running work exits; retain this behavior.
- The source tree contains additional lifecycle and storage tests beyond the initial proposed test list. Review and reuse them before adding overlapping test fixtures.

### 9.5 Recommended next implementation gate

The next deliverable is a **source-backed gap report**, jointly reconciled by E and D and checked by B and F. It should name the exact existing classes and tests to reuse, list only uncovered invariants, select one CPU operation, and state whether the current `ExecutionHandle` resource model is sufficient.

Do not create a replacement `ExecutionLease`, `ExecutionHandle`, queue abstraction or general scheduler unless the report demonstrates a concrete unmet requirement. ADR-001 remains Proposed, and this section does not grant implementation authorization.

## 10. Coordinator recommendation: keep the first lease storage-specific

Based on the source contracts inspected on 2026-12-16, the recommended answer to the resource-scope question is:

**Keep `OperationResourceLease` storage-specific for the first vertical slice. Do not generalize it to arbitrary `AutoCloseable` or introduce a universal execution-resource framework now.**

Rationale:

1. `TensorStorage` is already explicitly backend-neutral. Its contract does not assume heap, host address, `MemorySegment` or device-local memory. An opaque device allocation can therefore be retained through the same contract without exposing GPU implementation details.
2. `OperationResourceLease` retains each distinct `TensorStorage` by object identity, rolls back partial acquisition, and releases in reverse order. This is a focused and understandable contract for tensor data allocations.
3. Backend command buffers, queue events and native completion objects are normally implementation details of the backend submission. Their lifetime should be owned by that submission/queue and cleaned up when the backend establishes terminal completion; they do not need to be inserted into the tensor-storage lease merely because they participate in execution.
4. Host staging allocations or scratch buffers that are represented as tensor storage should be included in the storage lease. If a backend has a separately managed allocation that is not a `TensorStorage`, its owning backend execution scope must keep it alive until safe completion.
5. Only if a concrete backend needs a non-storage resource to cross the provider-neutral execution boundary should B/D propose a minimal additional retention protocol. The proposal must show the actual resource type, owner, retain/release or close semantics, and why backend-local ownership is insufficient. Do not choose `AutoCloseable` as a shortcut: it does not define retainability, shared ownership, identity/deduplication, or safe terminal completion.

### 10.1 Boundary to validate

| Resource | Recommended lifetime owner | Included in current storage lease? |
|---|---|---|
| Tensor input/output allocation | Tensor owner plus accepted operation | Yes |
| Opaque device-local tensor allocation implementing `TensorStorage` | Tensor owner plus accepted operation | Yes |
| Tensor-backed staging/scratch allocation | Backend operation plus storage contract | Yes |
| Backend command buffer | Backend submission/queue | No, backend-private |
| Native completion event/fence | Backend submission/queue | No, backend-private |
| Queue/executor itself | Backend/runtime lifecycle | No, separate lifecycle |
| Non-storage provider allocation | Backend execution scope initially | No; escalate only if cross-layer retention is demonstrated |

### 10.2 Important caution from the current tree

The repository also contains `MetalCommandQueueManager`, an older queue-management implementation whose source describes asynchronous command submission, but its `synchronize` method is currently only a logging placeholder and its command worker catches and logs task exceptions. It must not be treated as proof of a production-safe native completion contract or used as the basis for this slice. The current `MetalComputeBackend` and native bridge have now received a separate source inspection; see Section 11 for the synchronous-completion finding and remaining input-lifetime gap.

### 10.3 Proposed coordinator decision record

- **Decision topic:** Scope of operation resource retention.
- **Recommendation:** Keep `OperationResourceLease` typed to `TensorStorage` for the first CPU slice.
- **Condition:** B/D must document backend-private resource cleanup and identify any concrete resource that genuinely must cross the execution SPI.
- **Revisit trigger:** A real backend cannot safely retain a required non-storage resource within its own accepted submission lifecycle.
- **Status:** Proposed recommendation only; pending E/D/B/F review and coordinator acceptance.

This recommendation narrows the first implementation rather than expanding it. It does not change ADR-001 status or authorize production-code changes.


## 11. Current Metal path: synchronous completion and input-lifetime gap

A read-only source inspection of the current `main` tree on 2026-12-16 examined `MetalComputeBackend`, `MetalBinding`, the Objective-C buffer/runtime/elementwise/matmul/attention implementations, and the Metal output-ownership and native-provider smoke tests.

### 11.1 Observed production call path

- `MetalComputeBackend` obtains host-addressable `MemorySegment` values from `HostAccessibleStorage`; opaque device-local tensor storage is explicitly rejected by the current FFM bridge.
- `MetalBinding` binds native functions through Java FFM downcalls. The exposed operation methods return integer status codes; the inspected API does not expose a Metal command-buffer handle, completion token or asynchronous future.
- Inspected native compute paths create an `MTLCommandBuffer`, encode work, call `commit`, then call `waitUntilCompleted` before returning status. This is visible in the elementwise kernels, MPS matrix multiplication helper, attention paths and matvec dispatch paths.
- `aljabr_metal_wrap_ptr` creates dispatch-scoped wrappers for ordinary tensor pointers. Its source comment explicitly relies on command buffers being committed and waited before returning, so the wrapper does not outlive the Java FFM-backed memory it references.
- Model-weight wrappers and retained KV-cache buffers have separate, longer-lived ownership paths. They must not be conflated with ordinary dispatch-scoped tensor wrappers.
- `MetalExecutionEvent` reports an execution route, not GPU completion. Its `METAL_NATIVE` event is emitted after the synchronous FFM call returns; it is not a fence or completion callback.
- `MetalComputeBackendOutputOwnershipTest` checks output cleanup on native failure/exception and ownership transfer on success. The inspected test does not cover input storage being concurrently released during native dispatch.

### 11.2 Consequence for ADR-001

The current Metal compute calls are synchronous at the Java/native boundary. For the inspected paths, the native call does not return while its command buffer is still executing. Therefore:

1. Do not introduce an asynchronous Metal completion API solely to make the current synchronous bridge fit the CPU vertical slice.
2. Keep native command buffers and their completion state backend-private. They do not need to cross the execution SPI while dispatch remains synchronous.
3. Preserve the synchronous completion guarantee for every native entry point that uses dispatch-scoped host pointers. Any new native entry point must either wait for completion before returning or introduce an explicit asynchronous submission contract with backend-owned resource retention.
4. Do not treat `MetalExecutionEvent` as proof of asynchronous completion or as a resource-lifetime signal.

### 11.3 Concrete gap: input storage during a synchronous downcall

Synchronous native completion protects the input pointer after the native call returns, but it does not by itself protect that storage from a concurrent owner close while the downcall is in progress.

The inspected `MetalComputeBackend` obtains input segments and dispatches native calls, but does not visibly acquire an `OperationResourceLease` for those input storages around each call. The existing output helper owns a newly allocated output until dispatch success/failure, but does not retain input storage.

Workstream B/D/E should therefore decide and test one of these explicit contracts before declaring Metal lifecycle-safe:

- **Preferred:** acquire a short-lived `OperationResourceLease` for all tensor storages read or written by the native operation before obtaining/using their segments; close the lease only after the synchronous native call has returned and its status has been handled.
- **Alternative:** formally require callers to keep every input handle open and unmodified for the full duration of a synchronous backend method call, and enforce/document that contract consistently across all backends. This is less robust when tensor handles can be closed concurrently.

The preferred lease must cover every input, output and tensor-backed scratch allocation touched by the operation. It must be acquired before the first native access, and it must close on success, native error, thrown downcall, fallback and result-construction failure. Avoid duplicating or nesting ownership of the output allocation incorrectly: the local output owner and returned tensor ownership transfer still need exactly-once semantics.

### 11.4 Remaining validation before Metal conformance

This was source inspection only; no macOS Metal hardware test or Gradle task was run. Before claiming Metal conforms to ADR-001, B/D/F should:

- audit every native entry point reachable from `MetalComputeBackend` and the GGUF/native decode path, not just the inspected representative kernels;
- confirm every dispatch-scoped pointer path waits for completion before returning, including all fallback/error branches;
- inspect shared scratch buffers and cached model/KV resources for concurrent-operation and shutdown behavior;
- add a deterministic test for concurrent input-handle close versus an in-progress synchronous dispatch, using a controllable binding seam if necessary;
- run the opt-in native Metal tests on supported Apple Silicon CI/hardware and record exact commands/results.

### 11.5 Updated coordinator recommendation

For the current Metal backend, the correct near-term model is **synchronous FFM dispatch + backend-private native completion + explicit input-storage retention for the duration of the call**. Do not retrofit the older `MetalCommandQueueManager` into this path; it is not the command queue used by the inspected `MetalComputeBackend` native dispatch route.

This is a source-backed recommendation, not an accepted decision. ADR-001 remains Proposed; no implementation authorization is granted.


## 12. Metal input-retention integration gap report

A second focused read-only inspection of the current `main` tree on 2026-12-18 traced the Java-side dispatch boundary, storage access helper, existing output-ownership tests, and the reusable compute lease implementation.

### 12.1 Existing pieces to reuse

| Existing component | Relevant behavior | Reuse decision |
|---|---|---|
| `OperationResourceLease.acquire(Collection<? extends TensorStorage>)` | Identity-deduplicates storage, retains each unique object, rolls back partial acquisition, closes idempotently | Reuse; no replacement lease |
| `TensorStorage` | Backend-neutral retain/release ownership contract; tensor storage access is borrowed | Reuse; no Metal-specific ownership interface |
| `MetalTensorStorageAccess.hostStorage/segment` | Resolves a tensor's borrowed storage and enforces the current host-accessible FFM requirement | Keep as representation check; call only after input retention is acquired |
| `MetalComputeBackend.dispatchOutput` | Owns a new output allocation until successful result construction; releases it on dispatch/result failure or fallback | Preserve output transfer semantics |
| `MetalComputeBackend.dispatchOutputObserved` | Centralizes output dispatch and observer reporting | Best narrow integration seam for an input lease |
| `MetalComputeBackendOutputOwnershipTest` | Covers output release on native status failure, thrown dispatch, and result-construction failure; covers success transfer | Extend with input-retention lifecycle cases rather than duplicate output tests |

### 12.2 Exact gap in the current dispatch shape

The current native path generally has this shape:

```text
read tensor.storage()/segment()
allocate output
dispatchOutputObserved(output, native lambda, CPU fallback, result factory)
```

The helper retains no input storage. Several paths also obtain a segment before entering the helper (for example, `where` resolves and validates the condition segment before output dispatch). Consequently, adding a lease only inside the existing dispatch lambda would be too late for those paths and would leave some input access outside the retained interval.

The lease must be acquired **before the first borrowed storage lookup or segment access**, and held through native dispatch, fallback selection, result construction, and all cleanup paths. The existing output allocation remains separately owned by `dispatchOutput`; it should not be added to the input lease unless ownership is deliberately redesigned, because the output helper already controls its exactly-once release/transfer.

### 12.3 Recommended minimal integration

Prefer a small helper in `MetalComputeBackend` that:

1. Accepts the operation's input tensors (including optional inputs that are non-null).
2. Resolves their borrowed `TensorStorage` references and acquires one `OperationResourceLease` (identity deduplication already handles aliases).
3. Enters the existing output-dispatch helper only after retention succeeds.
4. Closes the lease in a `finally`/try-with-resources boundary after the synchronous native call and any CPU fallback/result construction have returned.
5. Leaves output allocation and ownership transfer entirely with `dispatchOutput`.

All native-eligible operation call sites should pass their full read set: e.g. `where` condition/selected/otherwise; matmul left/right; attention Q/K/V; layer norm input plus optional weight/bias; RMS norm input/weight; unary kernels' input; RoPE input. The implementation must also check every other direct `metalBinding` call site in the class before declaring coverage complete.

Move any pre-helper segment resolution inside the retained scope. In particular, `where` must not resolve `conditionSource` before the lease is acquired. Metadata allocated in a confined arena remains scoped around the synchronous native call as it is today.

If lease acquisition fails because an owner has already closed storage, fail before any segment is obtained or native call is made. Do not silently switch to CPU fallback after a lifetime failure: fallback would access the same invalid input. Ordinary unsupported-operation fallback, by contrast, should preserve its current policy and execute while the input lease is held if it follows the same dispatch wrapper.

### 12.4 Important concurrency and API conditions

- `OperationResourceLease` assumes each storage implementation's `retain()` safely arbitrates against final `release()`. The interface documents the lifetime rule but does not itself specify a cross-implementation concurrency guarantee. Workstream E must verify the concrete storage providers used by Metal and document the guarantee relied upon.
- The lease protects storage lifetime, not tensor mutation. Concurrent writes to aliased input storage remain outside this fix and need a separate mutation/data-race contract.
- `MetalTensorStorageAccess` should remain backend-private. It should not become a general tensor-storage API.
- Do not route synchronous Metal operations through `ExecutionHandle` just to obtain a lease. That handle introduces executor/submission semantics that are not needed for an inline FFM call.
- The existing `CpuExecutionQueue` is an adapter over `ExecutionHandle`; the inspected `ComputeBackend` interface is predominantly synchronous. This report does not establish that ordinary CPU tensor operations use that queue. CPU parity should be a separately scoped audit, not bundled into the Metal fix.

### 12.5 Proposed test additions

Extend `MetalComputeBackendOutputOwnershipTest` or add a focused companion test with a controllable fake `TensorStorage` and injected dispatch seam:

- input retain occurs before the dispatch callback can obtain/use its segment;
- all distinct input storages are retained once, including when two tensor arguments alias the same storage;
- lease release occurs after successful synchronous dispatch;
- lease release occurs after native non-zero status and CPU fallback completion;
- lease release occurs after native exception;
- lease release occurs if result construction fails;
- if retaining a later input fails, earlier retains are rolled back and no dispatch/fallback occurs;
- output ownership remains unchanged: output is released on failure/fallback and transferred only on successful result construction;
- closing the caller's input handle while the fake dispatch is blocked does not reclaim storage until dispatch exits.

Use latches/barriers rather than sleeps. The fake dispatch must execute inside the same helper that production uses; a test that retains unrelated references itself would not prove the integration.

### 12.6 Scope and status

**Recommendation:** implement a synchronous, input-storage lease around the existing Metal dispatch boundary; preserve backend-private native completion and the current output ownership helper. Do not introduce a generic resource framework, Metal asynchronous queue, or CPU scheduler integration as part of this change.

This is a focused source-backed gap report, not a code change or implementation authorization. ADR-001 remains Proposed. Before implementation, E should confirm retain-vs-final-release atomicity for the actual storage providers, B should confirm complete native call-site coverage, and F should agree on the deterministic test seam. No Gradle tests or Metal hardware tests were run for this report.


### 12.7 Storage-provider concurrency evidence inspected

A focused follow-up inspection checked the current host storage implementations relevant to the proposed retain-before-segment pattern:

- `ArenaTensorStorage.retain()` and `release()` both use compare-and-set loops over one `AtomicInteger`. If retain wins before the final release, the reference count remains positive and the arena is not closed. If final release wins first and transitions the count to zero, a later retain observes a non-positive count and fails. This provides the required atomic arbitration for this provider.
- `HostAccessibleStorageView.retain()` and its reference-count decrement are synchronized on the view. The view retains its parent when created and releases the parent only when the view's own final reference is released. This serializes retain versus final release for the view itself.
- This evidence is specific to these inspected implementations. It does not prove that every `TensorStorage` provider used by Aljabr has the same concurrency guarantee. Workstream E must inventory the concrete storage types that can reach Metal's host-accessible path and verify each one.
- The default Metal output allocator is currently `CpuBuffer::new`; this output allocation remains governed by the existing output ownership helper and is not evidence about the input providers' retain/release behavior.

No concurrency test was executed. The implementation review should add deterministic retain-vs-final-release tests for each supported provider where such a test is not already present.


## 13. Expanded host-storage provider audit

A read-only follow-up on 2026-12-18 expanded the provider inventory beyond the two implementations noted in Section 12.7. This is source inspection only; no code or tests were changed or run.

### 13.1 Provider inventory

| Provider | Host-accessible | Retain/release implementation | Assessment for retain-before-segment |
|---|---:|---|---|
| `ArenaTensorStorage` | Yes | Atomic CAS reference count; final release closes its arena | Safe arbitration observed |
| `HostAccessibleStorageView` | Yes | Synchronized view reference count; owns a retained parent reference | Safe arbitration observed |
| `CpuBuffer` | Yes, through `Buffer` | Synchronized reference count; final release returns a pool lease, releases parent, or closes owned arena | Safe arbitration observed; caller must retain before borrowing the segment |
| `SafetensorTensorStorage` | Yes | Atomic CAS reference count; final release closes the Safetensors session lease | Safe arbitration observed |
| `OwnedHostStorage` | Yes | Synchronized reference count; final release closes its arena | Safe arbitration observed |
| `ByteBufferBackedBuffer` | Yes, through `Buffer` | Atomic counter, but retain/release do not reject released state or guard overflow; segment access is unguarded | **Does not satisfy the same ownership contract** |
| `LockFreeBufferPool` | No; returns raw `MemorySegment` leases | No per-lease reference count or active-lease accounting; `close()` closes the arena directly | Not a `TensorStorage`; unsafe to treat as a lifecycle-equivalent replacement for `OffHeapBufferPool` |

### 13.2 Concrete defect: `ByteBufferBackedBuffer`

The current implementation at `plugins/ml/aljabr-tensor/src/main/java/tech/kayys/aljabr/integration/kv/ByteBufferBackedBuffer.java` implements the legacy `Buffer` interface and therefore also implements `HostAccessibleStorage` and `TensorStorage`.

Its current lifecycle has several defects relative to the documented `TensorStorage` contract:

- `retain()` increments the counter without checking whether it is already zero or negative.
- `release()` decrements without checking for underflow or duplicate release.
- `segment()` and `sizeBytes()` do not check that the storage is still live.
- The atomic counter prevents a torn update, but does not make retain-versus-final-release safe: a retain can succeed after the final release callback has run.
- The class creates a shared arena even when the segment is a view of an externally owned direct `ByteBuffer`; in that path, closing the arena does not itself establish ownership of the external buffer's lifetime.

This is a concrete contract inconsistency, not merely missing test coverage. Before this provider is allowed to back a tensor used by a backend, it should be corrected or explicitly excluded from the supported tensor-storage path. A correction should use a CAS lifecycle equivalent to `ArenaTensorStorage` or synchronized state equivalent to `CpuBuffer`, reject retain after final release, reject double release, and define the external ByteBuffer owner's lifetime contract. Do not silently change the external buffer ownership semantics while fixing the counter.

### 13.3 Pool distinction

`OffHeapBufferPool` tracks active segment leases and delays arena closure until outstanding leases are returned. `CpuBuffer` wraps such a lease and returns it on final release. `LockFreeBufferPool` does not track active leases and closes its arena directly. Keep the two pools distinct in the migration inventory; do not substitute the lock-free pool into a lifecycle-sensitive path without first adding and testing equivalent close/lease semantics.

### 13.4 Scope of the evidence

The five providers assessed as safe above have source-level retain/final-release arbitration, but this audit did not execute concurrency tests. A follow-up tree inspection did establish a concrete construction path for `ByteBufferBackedBuffer`: `KVCacheTensorAdapter.tensorFromCache(...)` wraps the result of a reflective cache `pin(key)` call in `DefaultTensor`. Therefore the defect is reachable through an existing tensor adapter, even though repository code search did not return indexed usages. The adapter's external cache contract and the exact production callers still need tracing before determining the runtime impact for each cache implementation.

The Metal input-lease recommendation in Sections 12.2–12.5 remains unchanged: acquire the lease before the first borrowed storage or segment lookup, hold it through synchronous dispatch/fallback/result construction, and keep output ownership with the existing output helper. The immediate source-backed follow-up is to resolve the `ByteBufferBackedBuffer` contract and prove its reachability, then add deterministic concurrency tests for each provider actually supported on the tensor path.

**Status:** audit finding and recommendation only. ADR-001 remains Proposed; this section does not authorize production-code changes.


### 13.5 Confirmed adapter reachability

The repository contains a concrete path from the legacy buffer into a tensor:

- `plugins/ml/aljabr-tensor/src/main/java/tech/kayys/aljabr/integration/kv/KVCacheTensorAdapter.java` reflectively invokes a cache's `pin(long)`, wraps the returned `ByteBuffer` in `ByteBufferBackedBuffer`, and passes that buffer to `new DefaultTensor(...)`.
- The adapter's release callback reflectively invokes `unpin(key)`. This is intended to tie the tensor's final storage release to the external cache's pin lifetime.
- `plugins/ml/aljabr-tensor/src/test/java/tech/kayys/aljabr/integration/kv/KVCacheTensorIntegrationTest.java` exercises this adapter and expects tensor release to permit eviction.
- The in-repository `core/aljabr-core/.../PagedKVCache.java` currently has a minimal implementation: `pin(key)` returns a duplicate view and `unpin(key)` is a no-op. It therefore does not demonstrate a real pin-counting cache implementation. Other reflective cache implementations may have materially different pin/unpin semantics.

This changes the reachability conclusion: `ByteBufferBackedBuffer` is not an unused class. It is used by a public adapter to construct tensors, so its ownership contract must be fixed or the adapter must be constrained to a documented safe lifecycle. The immediate remediation should preserve the intended callback behavior and make retain/release safe; it must not assume that closing the wrapper's auxiliary arena owns or frees the external cache page.

Before declaring the path safe, test a genuinely pin-counted cache fixture with these cases: tensor retains storage for an operation; caller releases the tensor while the operation is blocked; the page remains pinned until the operation lease closes; final storage release invokes unpin exactly once; duplicate release and retain-after-final-release fail; and cache shutdown/eviction cannot invalidate a live borrowed segment. The current minimal `PagedKVCache` is not sufficient evidence for those pinning guarantees.


### 13.6 Adapter construction failure also needs ownership cleanup

The ownership contract in `DefaultTensor` is explicit: it adopts the supplied storage reference only after successful validation; if construction fails, ownership remains with the caller. `KVCacheTensorAdapter.tensorFromCache(...)` creates `ByteBufferBackedBuffer` and then constructs `DefaultTensor`, but its catch path only wraps/rethrows the failure. It does not release the buffer when tensor construction fails.

That leaves the adapter-created storage reference outstanding and can skip the `onRelease` callback that invokes the external cache's `unpin(key)`. This is a second, independent lifecycle defect in the same adapter path.

The adapter should use an explicit ownership-transfer pattern: after creating the buffer, keep local ownership until `DefaultTensor` construction succeeds; on any construction failure, release the buffer exactly once; after success, transfer ownership to the tensor and do not release it in the adapter. Add a test that forces tensor validation to fail (for example, insufficient buffer capacity for the requested shape/dtype) and asserts the cache unpin callback runs exactly once. Also cover failures during buffer wrapping if the cache's `pin` succeeds but segment adaptation/copy fails.

This is consistent with the constructor contract and avoids changing `DefaultTensor` semantics. The fix belongs in the adapter and buffer lifecycle implementation, not in a broader tensor ownership redesign.


## 14. Metal native input read-set and lease placement audit

A complete pass over the current `MetalComputeBackend` native call sites confirms that output ownership is centralized in `dispatchOutputObserved`, while input storage ownership is not. The following inventory is based on the current source and is not a claim that tests were executed.

| Native operation | Input storage that must be retained | Earliest borrowed access / special note |
|---|---|---|
| `where` | condition, selected, otherwise | `segment(condition)` is called and validated before output dispatch begins; acquire all three leases before this access |
| regular `matmul` | a, b | Segment lookup occurs inside the dispatch lambda |
| quantized `matmul` | a, db | Multiple row dispatches read the same input pair; one operation lease must cover the entire loop and fallback |
| `attention` / GQA | Q, K, V | Segment lookup occurs inside native dispatch; temporary context metadata is separate arena-owned scratch |
| `softmax` | a | Segment lookup occurs inside dispatch |
| `sin` / `cos` | a | Shared unary-trig path |
| `silu` | a | Segment lookup occurs inside dispatch |
| `gelu` | a | Segment lookup occurs inside dispatch |
| row-wise `softmax` | a | Only last-dimension native path |
| `layerNorm` | input, optional weight, optional bias | Optional tensors are read by `optionalSegment`; null values must be omitted from the lease set |
| `rmsNorm` | input, weight | Weight is mandatory in the current native path |
| `applyRoPE` | input | Current native path is restricted to rank-2 input |

The native operations not listed above currently use CPU fallback or non-native paths and do not enter a Metal native read set in this class. The inventory should be rechecked whenever another direct native binding call is added.

### 14.1 Required helper placement

A narrow helper should accept the complete set of input tensors and wrap the *whole operation*, not only the native lambda. It must:

1. Validate non-null inputs according to each operation's existing API.
2. Resolve each tensor's `TensorStorage` and acquire one `OperationResourceLease` before any `segment()`, `optionalSegment()`, or other borrowed host-memory access.
3. Hold the lease across native dispatch, native failure handling, CPU fallback, and result construction.
4. Close the lease in a `finally`/try-with-resources path after the synchronous operation has returned or thrown.
5. Preserve existing output handling in `dispatchOutputObserved`; input retention must not absorb or duplicate output ownership.
6. Propagate retain failure before native access. Do not interpret a failed retain as a reason to run CPU fallback with the same invalid input.
7. Deduplicate aliased storage by identity using the existing `OperationResourceLease`; do not infer that this provides read/write synchronization.

The helper must begin before the first segment lookup. In particular, wrapping only the `dispatchOutputObserved` callback is insufficient for `where`, because `conditionSource` is obtained and validated before that callback. A helper that accepts the tensor arguments at the public operation boundary is the simplest safe placement.

A conceptual shape is:

```java
private <T> T withInputLease(
        Collection<? extends Tensor> inputs,
        Supplier<T> operation) {
    // Resolve TensorStorage inputs and acquire OperationResourceLease
    // before operation.get() can borrow any segment.
    // Close the lease only after operation.get() returns or throws.
}
```

This is illustrative, not a proposed public API. Keep it private to the Metal backend unless another concrete backend requires the same contract.

### 14.2 Existing output helper remains separate

`dispatchOutput` owns only the temporary output buffer: it releases on native failure/exception or result-construction failure, and transfers ownership to the result factory on success. `dispatchOutputObserved` adds execution-path reporting. Neither helper currently retains the operation's input tensors.

Do not merge input retention into output ownership. The minimal implementation should compose the two scopes:

- outer input lease: all source tensors, acquired before borrowed access and held through fallback/result construction;
- inner output lifecycle: allocate output, dispatch, release or transfer exactly once;
- native bridge: remains synchronous; no new queue, future, fence, or asynchronous execution API is needed for this fix.

### 14.3 Deterministic Metal test seam

The current output ownership tests exercise output cleanup only. They do not block dispatch while another thread releases an input. Add a package-private seam around the synchronous native dispatch boundary (or a focused helper test) that can block on latches:

- test thread enters dispatch after the production input lease is acquired;
- a second thread releases the caller's tensor handle;
- assert the underlying storage remains live while dispatch is blocked;
- release the dispatch latch and assert the operation completes and the final storage reference is released exactly once;
- repeat with native status failure and CPU fallback, native exception, and result-factory exception;
- include two tensor handles aliasing the same storage and assert the lease does not double-retain the same storage identity.

Use latches/barriers, not sleeps. The fake seam must exercise the exact production lease helper; a test-only extra retain would not prove the implementation.

### 14.4 Current scope boundary

The current native bridge is synchronous and waits for native command-buffer completion before returning. This audit therefore does not justify introducing asynchronous Metal execution handles. It identifies a caller-release race during the synchronous call, which is addressed by the input lease. If the bridge later becomes asynchronous, the lease must move to the actual terminal-completion boundary rather than close when submission returns.

**Status:** source-backed implementation guidance only. No production code or tests changed; ADR-001 remains Proposed and the separate implementation gate remains pending.


### 14.5 No new Metal module dependency is required

The current Gradle dependency graph already makes `OperationResourceLease` available to the Metal backend:

- `backend/metal/aljabr-backend-metal` declares `api(project(":spi:aljabr-spi-compute"))`.
- `spi/aljabr-spi-compute` declares `api(project(":plugins:ml:aljabr-tensor"))`.
- `OperationResourceLease` is in the compute SPI artifact and accepts `Collection<? extends TensorStorage>`.

Therefore the proposed private Metal helper can build its storage collection from each input tensor's `storage()` accessor and call `OperationResourceLease.acquire(...) ` without adding a new Gradle dependency or changing the SPI. The existing lease already performs identity-based deduplication and rolls back successfully acquired references if a later retain fails.

This narrows the likely Metal implementation to backend-local orchestration and tests. It does not establish that the existing storage provider implementations are all safe; the `ByteBufferBackedBuffer` defect and KV adapter cleanup remain separate required fixes.
