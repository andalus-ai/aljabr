# ADR-001: Memory Ownership and Execution Lifetime

- **Status:** Proposed — joint review required from Workstreams D and E
- **Date:** 2026-12-14
- **Decision owners:** Architecture coordinator, with D (async execution) and E (memory ownership) as required authors/reviewers
- **Scope:** Aljabr tensor storage and compute execution contracts
- **Related work:** `docs/architecture/SDK_VISION_ALIGNMENT_AUDIT.md` Sections 6, 8, 9 and 12; Workstreams D and E

## 1. Context

Aljabr has explicit storage and allocation concepts, including `TensorStorage`, `TensorAllocator`, host-accessible storage, storage views and arena-backed storage. It also has legacy buffer and pool abstractions, lazy graph materialization, and CPU/backend execution paths.

These concerns meet at an important boundary: a tensor handle may be closed while an already-submitted asynchronous operation still needs the underlying storage. Reference-counted ownership alone does not define when queued or device work has stopped using memory. Conversely, execution completion should not become a hidden responsibility of every storage implementation.

This ADR proposes a shared vocabulary and a small set of behavioral invariants for Workstreams D and E to validate. It does **not** select concrete public class names, prescribe a universal task framework, or authorize implementation.

## 2. Decision question

What minimum provider-neutral contract must Aljabr guarantee so that:

1. storage ownership and aliasing are explicit;
2. submitted work can safely retain every resource it needs;
3. completion, failure, cancellation and shutdown release those resources exactly once;
4. synchronous CPU and asynchronous device backends obey the same observable rules; and
5. tensor storage remains independent of any one execution backend?

## 3. Shared vocabulary

Use these terms consistently in D and E reports.

| Term | Meaning |
|---|---|
| **Storage** | The underlying allocation or resource containing tensor elements. It may be heap, direct, FFM/arena-backed, mapped or device-local. |
| **Tensor handle** | A user-facing reference that describes a tensor's storage, layout, dtype and view semantics. A handle is not itself the allocation. |
| **Owner** | A handle or scope responsible for releasing one ownership reference to storage. |
| **Borrow** | Temporary access that does not independently extend storage lifetime. The borrower must not outlive the owner unless it first obtains a retained reference/lease. |
| **Retained view** | A tensor handle that shares storage and layout semantics while holding its own lifetime reference, so closing the parent handle does not invalidate the view. |
| **Alias** | A handle or view that refers to overlapping or identical elements in the same storage. Aliasing is a data-dependency concern as well as a lifetime concern. |
| **Storage lease** | A scoped retention of storage that keeps it alive for a defined use. A lease is not a new allocation and does not imply exclusive access. |
| **Submission** | The point at which a backend accepts an operation for execution. Submission is distinct from operation completion. |
| **Completion** | The terminal outcome of submitted work: success, failure or confirmed cancellation/termination. |
| **Execution lease** | A retention held on behalf of submitted work for every storage/resource that work may access, until that work reaches a safe terminal state. |
| **Synchronization** | A guarantee that specified work has completed and its writes are visible to the required observer. It is stronger than merely receiving a submission handle. |

If an existing API uses these words differently, the reports must document the mismatch rather than silently redefining behavior.

## 4. Proposed invariants

### 4.1 Ownership and storage

1. Every storage allocation has a well-defined lifetime authority. Allocation APIs must make clear whether they return an owned handle, a borrow, or another scoped form.
2. Releasing one owner must not invalidate another valid owner, retained view or active execution lease.
3. Closing an owner releases that owner's reference; it does not necessarily mean the underlying allocation is immediately reclaimed.
4. Retained views must preserve the parent storage lifetime independently of the parent's handle. View creation must validate layout bounds and retain the storage atomically with respect to release.
5. Borrowed access must have a bounded lifetime. It must not escape into asynchronous work unless that work obtains its own execution lease before the borrow can end.
6. Releasing the final reference makes storage eligible for reclamation. Reclamation must occur exactly once and must respect the storage implementation's close/free requirements.
7. A failed allocation, view construction or retain operation must not leak a reference or leave a partially valid handle.
8. Storage lifetime and data-race/aliasing rules are separate. Retaining storage prevents use-after-free; it does not make concurrent mutation safe.

### 4.2 Submission and execution lifetime

1. Before a backend accepts work that may access storage, the submission path must retain all required storage/resources for that work.
2. The accepted operation owns those execution leases until its work can no longer access the resources. A caller closing its tensor handles after submission must not cause use-after-free.
3. If submission is rejected or fails before acceptance, all provisional leases must be released.
4. If submission is accepted, leases must be released exactly once on a terminal completion path, including failure and confirmed cancellation.
5. A cancellation request is not proof that execution has stopped. Leases remain held until the backend confirms that the operation can no longer access the resources.
6. Backend shutdown must define how queued and in-flight operations reach a terminal state. It must not silently free resources still in use by device work.
7. Synchronous backends follow the same contract: the operation may reach completion before the submit call returns, but the observable lifetime rules do not change.
8. If one operation is composed from multiple backend submissions, the owning execution scope must retain resources until every dependent submission that may access them has completed or been safely terminated.

### 4.3 Visibility, host access and transfers

1. Completion and host visibility are distinct unless the backend contract explicitly guarantees that completion includes the required visibility.
2. Host access to device-local or asynchronously written storage must use an explicit synchronization/transfer boundary where required.
3. A copy or transfer must retain both source and destination resources for the full period in which the transfer can access them.
4. Layout/shape metadata may be immutable and shared, but storage access must still obey ownership and synchronization rules.
5. The contract must not assume all storage is host-accessible or that all backends share CPU memory ordering.

### 4.4 Error handling

1. Every accepted submission must have one observable terminal outcome, even if the outcome represents device loss or backend failure.
2. Cleanup failures must not mask the original execution failure; reports should recommend how secondary cleanup errors are surfaced.
3. No completion path may release an execution lease twice, and no terminal path may omit release.
4. If terminal completion cannot be established after device/backend failure, the backend must follow a documented safe policy; it must not claim resources are safe to reclaim without evidence.

## 5. Responsibility boundary

**Storage/memory layer (Workstream E):**
- Allocation, storage identity, capacity, dtype/element representation where owned by the storage contract.
- Owner references, retain/release semantics, storage views and alias lifetime.
- Host-access capability and storage-specific reclamation.
- No responsibility for knowing whether a GPU queue or graph has completed an operation.

**Execution/backend layer (Workstream D, with B):**
- Submission acceptance, completion outcome, synchronization, cancellation and shutdown semantics.
- Acquiring and releasing execution leases for all resources used by submitted work.
- Device/queue/event behavior needed to prove that resources are no longer in use.
- No ownership of the tensor's user-facing handle beyond the execution scope.

**Integration responsibilities:**
- E defines the minimal safe way to retain/release storage and how views participate.
- D defines when an execution lease must be acquired and the exact terminal condition for releasing it.
- B ensures backend provider contracts can implement those semantics consistently.
- C ensures graph execution retains inputs, intermediates and outputs across deferred execution and materialization.
- A ensures runtime/session shutdown coordinates outstanding work without moving request-serving policy into Aljabr.
- F defines tests that prove the invariants across synchronous and asynchronous implementations.

## 6. Lifecycle sketches

These are conceptual sequences, not prescribed API signatures.

### 6.1 Owner closes after successful submission

```text
caller owns tensor handle
        |
backend prepares submission
        |
execution acquires storage lease(s)
        |
backend accepts work --------------> caller closes tensor handle
        |                                      |
work may access storage                       owner reference released
        |                                      |
terminal completion                            storage remains retained
        |                                      |
execution releases lease(s) <-----------------+
        |
final reference released -> storage may be reclaimed
```

### 6.2 Submission rejected before acceptance

```text
prepare submission -> provisional lease(s) acquired
        |
backend rejects / submission fails before acceptance
        |
release provisional lease(s)
        |
caller ownership remains unchanged
```

### 6.3 Cancellation

```text
accepted work -> cancellation requested -> backend still may be using storage
                                             |
                                  wait for confirmed termination
                                             |
                                  terminal cancellation outcome
                                             |
                                  release execution lease(s)
```

A cancellation signal alone must never trigger reclamation.

## 7. Required review questions for D and E

**Workstream E must answer:**
- Which current storage APIs represent owners, borrows, retained views and leases?
- Is retain/release safe under concurrent close/retain attempts?
- Are views guaranteed to keep storage alive, and are bounds/offset checks complete?
- Which legacy buffer/pool paths bypass or duplicate the canonical storage lifetime?
- What is the smallest storage-lifetime contract required by execution without importing queue/future concepts into the memory module?

**Workstream D must answer:**
- At what exact point is a submission accepted?
- How are all input, output, scratch, staging and transfer resources retained?
- What proves an operation has stopped accessing resources?
- How are failure, cancellation, device loss and shutdown represented as terminal outcomes?
- Can synchronous and asynchronous backends expose one coherent completion contract without forcing unnecessary asynchronous machinery on CPU callers?

**Joint questions:**
- Is a distinct execution lease abstraction necessary, or can the current storage retain/release contract support it safely?
- Who owns provisional leases during submission preparation?
- How are multiple submissions and graph dependencies grouped into one resource lifetime?
- What are the semantics of host access after device execution?
- What is the smallest vertical slice that can prove the design on CPU first, while preserving a path for Metal and other device backends?

## 8. Non-goals

This ADR does not:
- prescribe a concrete `TensorLease`, `ExecutionLease`, `CompletionToken`, future or queue class;
- require reference counting if a safer existing or simpler mechanism is demonstrated;
- introduce a universal task scheduler, executor framework, plugin lifecycle or dependency-injection system;
- decide graph fusion, kernel scheduling or backend selection policy;
- make all tensor storage host-accessible;
- guarantee thread-safe concurrent mutation of aliased tensors;
- mandate a particular GPU API or native memory implementation;
- authorize removal of `CpuBuffer`, pools, `InferenceSession` or other legacy APIs;
- change the JDK baseline or require preview language features.

## 9. Acceptance criteria

D and E should jointly recommend acceptance only when:

- [ ] The vocabulary maps unambiguously to current code and identifies naming conflicts.
- [ ] Ownership categories and close/retain behavior are documented with actual call paths.
- [ ] Submission acceptance and terminal completion are precisely distinguished.
- [ ] The resource set retained by an operation is defined, including transfers and scratch/staging resources.
- [ ] Failure-before-acceptance, accepted-work failure, cancellation and shutdown cleanup are specified.
- [ ] The design does not couple storage abstractions to a particular backend or queue implementation.
- [ ] The design covers lazy graph/deferred execution or explicitly records the follow-up contract required by C.
- [ ] F has a test matrix for use-after-close prevention, exactly-once release, failed submission, cancellation, host visibility and shutdown.
- [ ] B confirms the contract is implementable by backend providers without depending on Aljabr internals.
- [ ] A confirms runtime shutdown can honor the lifecycle without taking ownership of serving/request policy.
- [ ] Any unresolved issue is recorded as a blocker or a deliberately deferred decision, not hidden in implementation assumptions.

## 10. Proposed validation sequence

1. E documents current storage ownership and identifies the canonical retain/release path.
2. D documents current submission/completion behavior and identifies every resource an operation can access.
3. D and E produce a joint lifecycle model and resolve the shared questions above.
4. B reviews provider implementability; C reviews deferred graph/materialization implications; A reviews runtime shutdown implications.
5. F turns the accepted invariants into a CPU-first acceptance test plan and identifies device-specific tests.
6. The coordinator records an ADR decision: Accept, Accept with conditions, Experiment, Defer or Reject.
7. Only after acceptance should implementation be split into small, reviewable changes with compatibility and rollback plans.

## 11. Current status

**Proposed; not yet accepted.** This document is a review starting point. It does not claim that the current code satisfies these invariants, that D/E have reviewed them, or that any implementation or tests have been completed.

The first requested output is a joint D/E review that marks each invariant **confirmed**, **needs refinement**, **not currently supported**, or **not applicable**, with source evidence and proposed wording changes.
