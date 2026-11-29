# Execution Cancellation Contract

## Purpose

Define cancellation for provider-neutral asynchronous compute operations without weakening tensor-storage lifetime guarantees. Cancellation is a request to stop work, not proof that work has stopped.

## Core invariants

1. An operation retains every declared `TensorStorage` before it is accepted by an executor.
2. A retained resource lease remains active until the operation's runnable has either been skipped before task entry or has fully exited.
3. Cancellation never releases operation resources merely because the caller requested cancellation.
4. Completion is published only after resource cleanup has been attempted.
5. The executor remains externally owned; cancellation does not shut it down or assume it supports interruption.
6. The synchronous `Tensor` and `ComputeBackend` contracts remain unchanged.

## Cancellation model

Cancellation is cooperative and non-interrupting by default.

- **Submitted / queued:** cancellation records a request. When the queued runnable is eventually dispatched, it observes the request, skips user task invocation, releases its lease, and completes as cancelled.
- **Running:** cancellation records a request and exposes it through an operation-scoped cancellation token. The task remains running until it cooperatively exits. The handle must not report terminal cancellation or release resources while the task may still access them.
- **Terminal:** cancellation returns false and does not alter a successful, failed, or cancelled result.
- **Executor rejection:** submission still fails synchronously and the acquired lease is rolled back. No accepted handle is returned.
- **Cleanup failure:** cleanup failure remains observable. It must not be hidden by a cancellation result.

The API should distinguish a cancellation request from a terminal cancelled state. A successful cancellation request means only that the request was recorded; it does not promise immediate termination.

## API shape

The implementation should preserve the existing `CheckedSupplier<T>` overload and add a token-aware task contract, for example:

- `ExecutionHandle.submit(executor, resources, task)` — existing behavior.
- `ExecutionHandle.submitCancellable(executor, resources, task)` — task receives an `ExecutionCancellationToken`.
- `ExecutionHandle.cancel()` — records a cancellation request; never interrupts the executor thread.
- `ExecutionHandle.isCancellationRequested()` — observable request state.
- `ExecutionCancellationToken.isCancellationRequested()` and `throwIfCancellationRequested()` — cooperative task checkpoints.

The exact public naming may be adjusted to match existing API conventions. Do not expose a mutable `Future` as the cancellation mechanism.

## State model

Keep lifecycle state and cancellation-request state conceptually distinct. A request can be pending while the operation is still `SUBMITTED` or `RUNNING`. A terminal `CANCELLED` state is reached only after the task has been skipped or has exited and resource cleanup has completed.

If the enum is extended, terminal-state checks must include `CANCELLED`; callers must not infer that `CANCEL_REQUESTED` is terminal.

## Concurrency requirements

- Serialize the transition from submitted to running with cancellation observation so a queued task is either skipped or considered running, never both.
- A cancellation request racing with task start must have a deterministic outcome under the handle's synchronization policy.
- A running task sees cancellation through a thread-safe token; no forced thread interruption is implied.
- Cancellation is idempotent.
- Multiple callers may request cancellation concurrently.
- The task's final result wins only if cancellation was not accepted before the operation crossed its documented non-cancellable completion boundary.
- Resource cleanup runs exactly once even if cancellation races with task completion.
- Completion callbacks must not execute user compute work inline on an unrelated provider completion thread.

## Testing requirements

Use deterministic executors and controllable tasks; do not require GPU hardware or timing sleeps.

1. Cancel while queued: task body is never invoked; lease is released only when the queued runnable is drained and observes cancellation.
2. Cancel while running: request is visible to the token; lease remains retained until the task exits.
3. Cancel after success/failure: request is rejected and terminal state is unchanged.
4. Concurrent cancel/start race: exactly one defined path occurs.
5. Repeated cancellation: idempotent, with no duplicate release.
6. Task ignores cancellation: handle remains running until task returns; resources remain retained.
7. Cancellation plus cleanup failure: cleanup failure is observable.
8. Caller releases tensor while cancellation is pending: operation lease continues to protect storage.
9. Existing non-cancellable submit behavior remains source- and behavior-compatible.

## Explicit non-goals

- Interrupting worker threads.
- Removing a queued runnable from arbitrary `Executor` implementations.
- Preempting native GPU kernels.
- Provider-specific CUDA, Metal, Vulkan, or OpenCL cancellation handles.
- Cancellation propagation across dependency graphs; define this after dependency composition is integrated.
- Timeouts, deadlines, and structured concurrency.

## Follow-up implementation sequence

1. Add cancellation token and request state without changing existing submit semantics.
2. Add deterministic queued/running cancellation tests.
3. Integrate with the CPU reference queue.
4. Review native provider semantics before exposing provider-specific cancellation.
5. Only then compose cancellation with dependency-aware execution.
