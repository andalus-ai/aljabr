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

