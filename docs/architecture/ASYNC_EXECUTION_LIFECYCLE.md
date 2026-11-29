# Asynchronous Execution Lifecycle Contract

## Status

Design contract for review. This document does not introduce a public asynchronous API or change the synchronous `ComputeBackend` contract.

## Context

Aljabr currently has two distinct lifecycle concerns:

1. **Storage ownership** — `TensorStorage.retain()` and `release()` describe who owns a storage allocation and when its lifetime ends.
2. **Execution completion** — a backend may enqueue work that continues to read input storage or write output storage after the submitting method returns.

The current storage contract intentionally describes capacity and lifetime only. It does not represent pending work, device events, streams, or completion dependencies.

The current `ComputeBackend` API is synchronous at its public operation boundary: operations return a `Tensor` directly. The Metal and CUDA queue-manager utilities contain executor-backed task submission, but their current `synchronize()` methods are placeholders rather than completion barriers. They must not be treated as a provider-neutral execution contract.

## Goals

- Make in-flight work safe with explicit storage ownership.
- Propagate asynchronous failures to the caller instead of logging and losing them.
- Represent completion and dependency ordering without exposing Metal, CUDA, or other vendor types in core APIs.
- Keep the existing synchronous tensor and backend APIs source-compatible.
- Allow CPU-only deterministic tests for submission, completion, failure, cancellation, and resource release.
- Permit providers to implement completion using native events/fences or a host executor without changing public semantics.

## Non-goals

- Making every tensor operation asynchronous.
- Adding a mandatory stream or queue abstraction to `ComputeBackend`.
- Exposing native event handles or vendor stream types in `aljabr-tensor`.
- Treating `TensorStorage` as an execution event.
- Requiring a particular executor, thread pool, callback framework, or GPU runtime.
- Making cancellation imply that already-submitted native work has stopped.

## Core invariants

### 1. Submission establishes ownership before returning

Before asynchronous work can observe an input allocation, the submission path must acquire an operation-owned reference to every input storage it may access.

- If validation or submission fails before work is accepted, all acquired references are released.
- Once work is accepted, the operation owns those references until the backend confirms that the work can no longer access them.
- Releasing the caller's tensor while work is in flight must not invalidate the operation's inputs.

The operation must retain storage, not merely retain the `Tensor` wrapper. Tensor wrappers can be closed independently and are not a substitute for an explicit storage reference.

### 2. Output storage is protected until completion

If an asynchronous operation writes into newly allocated output storage, that storage must remain alive until the write has completed or failed.

- The operation owns a temporary reference while the output is being written.
- On success, ownership is transferred or retained for the returned result according to one documented rule.
- On failure, unpublished output storage is released.
- If the caller releases a published result before completion, the operation's reference still protects the in-flight write.

A result must never become observably complete before its output writes are complete.

### 3. Completion is distinct from ownership

An execution completion token reports whether work has finished and whether it succeeded. It is not itself a tensor-storage reference.

- A completion token may retain provider resources such as a native event.
- It must not require callers to understand native event types.
- Completion releases operation-owned storage references exactly once.
- A completion token's own resource lifecycle must be documented independently from tensor storage ownership.

### 4. Failures are observable

An asynchronous failure must be delivered through the returned completion/result abstraction.

- Preserve the original cause.
- Do not silently convert failure into success or only log it.
- Cleanup must run on both success and failure.
- Cleanup failures must not hide the primary execution failure; attach them as suppressed failures where possible.

### 5. Cancellation is a request, not proof of completion

Cancellation may prevent work that has not started. It may be unsupported or best-effort after a native command has been submitted.

- A cancellation request must not release input or output storage while native work may still access it.
- The completion lifecycle remains responsible for final cleanup.
- The API must distinguish cancellation requested from execution actually terminated.
- A provider that cannot cancel native work may report that cancellation was not accepted while still allowing the operation to complete normally.

### 6. Dependencies are explicit across execution domains

Same-queue ordering may be guaranteed by a provider's queue semantics. Cross-queue or cross-provider dependencies require an explicit completion dependency or a documented synchronization point.

- Never infer ordering from Java submission order across unrelated executors.
- A provider may translate a dependency token into a native event wait.
- A provider without native dependency support may wait on the host, but must not claim non-blocking execution.

### 7. Synchronous APIs keep synchronous semantics

Existing `Tensor` and `ComputeBackend` methods continue to return completed results under their current contract.

- No hidden pending state is added to `Tensor` in the first iteration.
- Existing callers do not need to await a tensor before reading it.
- Async support is introduced through an optional capability/API, not by changing the meaning of existing methods.

## Proposed conceptual model

Names are provisional and are not public API commitments.

| Concept | Responsibility | Must not own |
| --- | --- | --- |
| Execution submission | Accept work, validate dependencies, retain inputs and outputs | Long-lived caller tensor ownership |
| Completion token / fence | Report completion and failure; support dependency ordering | Tensor storage ownership after completion |
| Operation resource lease | Hold storage references used by in-flight work | Public tensor identity |
| Async result | Publish result only with defined completion semantics | Vendor-specific event handles |
| Provider queue / stream | Schedule work and implement provider ordering | Cross-provider policy |

A future optional capability could expose an operation submission contract that returns a result/completion handle. The exact shape—`CompletionStage`, a dedicated `ExecutionHandle`, or a paired result and fence—must be selected only after reviewing cancellation, resource cleanup, and cross-stream composition requirements together.

Do not add a generic `CompletableFuture` field to `TensorStorage` or make `Tensor` inherit a provider-specific event model.

## Lifecycle state model

The conceptual operation state machine is:

```text
CREATED
  |
  v
SUBMITTING ---- validation / enqueue failure ----> FAILED
  |
  v
SUBMITTED
  |
  v
RUNNING
  |       \
  |        \ cancellation accepted before execution
  |         v
  |      CANCELLED
  |
  +----> SUCCEEDED
  |
  +----> FAILED
```

The terminal state is published only after the backend has established that no in-flight work can access the operation's retained resources. A cancellation request made after submission may leave the operation in `SUBMITTED` or `RUNNING` until actual completion.

## Required conformance tests

The shared execution test kit should use a deterministic fake executor and instrumented storage. It must not require a GPU or native runtime.

1. **Input retention:** release the caller's input tensor after submission; verify storage remains live until task completion.
2. **Output retention:** release the returned/pending output handle before task completion; verify the write target remains live until completion.
3. **Success cleanup:** all operation-owned references are released exactly once after successful completion.
4. **Failure cleanup:** a thrown task failure is observable and all operation-owned references are released exactly once.
5. **Submission rejection:** a rejected submission releases all references acquired before enqueue.
6. **Cancellation before start:** accepted cancellation prevents execution and releases resources only after the cancellation terminal state is established.
7. **Cancellation after start:** cancellation does not free storage while the task is still running.
8. **Dependency ordering:** a dependent task cannot execute before its dependency completes, including when tasks use different fake queues.
9. **Failure propagation through dependencies:** dependent work observes the upstream failure and does not execute unless an explicit recovery policy allows it.
10. **Close races:** closing a result, backend, or queue during execution does not cause early storage release or duplicate cleanup.

Each test must assert both the observable result and exact retain/release balance.

## Implementation sequence

1. **Contract and inventory** — review this document and inventory existing backend queue/event implementations. Do not add new public interfaces yet.
2. **Provider-neutral primitive** — add the smallest completion abstraction needed by the existing execution model, with explicit terminal states, failure propagation, and deterministic tests.
3. **Operation resource lease** — centralize retain-before-submit and release-after-terminal-completion behavior. Keep this separate from `TensorStorage`.
4. **Optional async capability** — introduce an opt-in backend capability. Keep `ComputeBackend` and `Tensor` synchronous.
5. **CPU reference provider** — implement the capability with a deterministic executor and use it as the conformance reference.
6. **Native provider adapters** — adapt Metal/CUDA events only after their real native completion and error semantics are verified. Remove or deprecate placeholder queue synchronization rather than wrapping it as if it were correct.
7. **Graph and cross-stream composition** — add dependency scheduling only after single-operation ownership and failure semantics are stable.

## Acceptance criteria

- Existing synchronous API behavior is unchanged.
- Every accepted operation owns all storage it may access until actual completion.
- Every terminal path releases operation-owned references exactly once.
- Asynchronous failures and cancellation outcomes are observable.
- A deterministic CPU test suite validates lifecycle behavior without GPU hardware.
- Vendor backends implement the same contract without leaking native types into the tensor API.
- No implementation claims that a no-op synchronization method is a completion barrier.
