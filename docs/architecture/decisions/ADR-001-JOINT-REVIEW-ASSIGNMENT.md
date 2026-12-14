# ADR-001 Joint Review Assignment

**Status:** Ready to assign; no owners assigned and no review submitted.  
**Purpose:** Turn the proposed memory-ownership and execution-lifetime principles into one evidence-backed contract that can be reviewed before implementation.

## Source documents

- [ADR-001 — Memory ownership and execution lifetime](ADR-001-memory-ownership-and-execution-lifetime.md) — proposed principles; not accepted.
- [CPU-first vertical slice](CPU-FIRST-VERTICAL-SLICE.md) — proposed validation scenario; not approved for implementation.
- [Joint review worksheet](ADR-001-CPU-SLICE-REVIEW-WORKSHEET.md) — the required review record.
- [Workstream delegation pack](../workstreams/README.md) — shared instructions and report conventions.
- [Architecture audit and tracker](../SDK_VISION_ALIGNMENT_AUDIT.md) — overall coordination, gates and report paths.

## Assignment structure

This is a review task, not an implementation task. The coordinator should assign the following work and collect evidence in the existing workstream reports.

| Review | Lead | Required contribution | Depends on |
|---|---|---|---|
| Memory ownership | E — Memory | Trace current storage, allocator, views, legacy buffers/pools and close/release behavior. Identify the canonical ownership primitives and unresolved races. | None |
| Execution lifetime | D — Async execution | Trace validation, submission, acceptance, in-flight retention, completion, failure, cancellation and shutdown. Identify the exact point at which execution can no longer access resources. | None |
| Backend feasibility | B — Backend | Review whether the proposed contract can be implemented consistently by the current CPU backend and later device backends. Identify required SPI changes and backend-specific constraints. | Draft findings from E and D |
| Test feasibility | F — Quality | Review whether the CPU-first slice can deterministically test pending work, retain/close races, failure, cancellation and shutdown without relying on timing or hardware. | Draft findings from E and D |

E and D should investigate in parallel, then reconcile their findings in one joint session. B and F may begin independent feasibility reviews, but must revisit their conclusions against the reconciled E/D contract. The coordinator owns the final synthesis.

## Copy-ready task brief: E + D

> Review ADR-001 and the CPU-first vertical slice together with the current implementation. Do not implement or refactor code.
>
> **E (Memory):** produce a source-backed ownership map covering allocation, storage handles, retained views, aliases, reference counting, close/release, and legacy buffer/pool consumers. State which existing abstractions should remain canonical, which overlap, and which consumers block migration.
>
> **D (Execution):** produce a source-backed lifecycle map from validation through submission, acceptance, execution, completion, failure, cancellation and shutdown. Identify the precise acceptance boundary and the event that proves a backend can no longer access submitted resources.
>
> **Jointly:** agree on vocabulary and invariants for owner, borrowed handle, retained view, submission, accepted work, completion and terminal failure. Resolve who retains resources, when retention begins, and who releases them. Explicitly cover concurrent close/retain, rejected submission, cancellation requested versus cancellation completed, backend failure and shutdown.
>
> Fill the E and D sections of the joint review worksheet and record unresolved disagreements rather than silently choosing one interpretation. Update the existing E and D workstream reports with file paths, symbols, evidence, findings, risks and recommendations. Do not edit production code or mark ADR-001 accepted.

## Copy-ready task brief: B

> Review the E/D findings and proposed contract against the current backend SPI and CPU implementation. Do not implement changes.
>
> Identify the smallest backend-facing contract needed to retain resources until terminal completion, report accepted versus rejected submission, expose completion/failure, and handle cancellation and shutdown. Distinguish generic contract requirements from CPU- or device-specific implementation details. Note compatibility impact, current consumers and any missing evidence. Record findings in the B workstream report and the worksheet.

## Copy-ready task brief: F

> Review the E/D findings and proposed CPU-first vertical slice for deterministic testability. Do not implement tests yet.
>
> Propose a test seam that uses the same production retain/release mechanism while allowing a test to hold accepted work pending until explicitly completed. Define tests for close while pending, rejected submission, execution failure, cancellation requested versus confirmed, retained views, multiple resources, concurrent retain/close and shutdown. Explain how each test avoids sleeps, timing assumptions and hardware dependence. Record findings in the F workstream report and the worksheet.

## Required evidence in each review

Each reviewer must include:

1. Repository commit SHA and branch inspected.
2. Exact source paths and relevant types/methods.
3. Current behavior observed, separated from proposed behavior.
4. Concrete risks or counterexamples.
5. Recommendation: Confirmed, Needs refinement, Not supported, Not applicable, or Unverified.
6. Open questions and downstream workstream impact.

A conclusion without source evidence must be marked **Unverified**.

## Coordinator review sequence

1. Confirm E and D inspected the same repository commit, or document the differences.
2. Review E and D findings together; settle the ownership/execution boundary and update the worksheet.
3. Ask B and F to validate the reconciled contract, not independent interpretations.
4. Resolve contradictions and record any remaining questions with an owner.
5. Update ADR-001 with the agreed wording and decision rationale. Keep it Proposed until the decision is explicit.
6. Decide separately whether the CPU-first slice is ready for implementation. Acceptance of ADR-001 does not automatically authorize implementation.
7. Only after the contract and slice are approved, prepare a narrowly scoped implementation plan and identify the first code owners.

## Decision gates

- [ ] E ownership map and recommendation submitted.
- [ ] D execution lifecycle map and recommendation submitted.
- [ ] E/D joint reconciliation recorded.
- [ ] B backend feasibility review submitted.
- [ ] F deterministic test feasibility review submitted.
- [ ] All material disagreements resolved or explicitly deferred with an owner.
- [ ] Coordinator records ADR-001 decision and rationale.
- [ ] CPU-first slice receives a separate implementation authorization.

**Current authorization:** review only. No production-code changes, API redesign, refactor, or test implementation are authorized by this assignment.
