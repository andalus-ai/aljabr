# Execution Dependency Composition

## Scope

This document defines dependency composition for the provider-neutral
ExecutionHandle lifecycle. It builds on single-operation ownership and
cooperative cancellation without exposing native event handles or inferring
ordering between unrelated queues.

## API contract

```java
ExecutionHandle<T> submitAfter(
    Executor executor,
    Collection<? extends TensorStorage> resources,
    Collection<? extends ExecutionHandle<?>> dependencies,
    CheckedSupplier<T> task)
```

The CPU reference adapter exposes the same operation as
CpuExecutionQueue.submitAfter(resources, dependencies, task).

## Required semantics

1. Validate the executor, dependency collection, and task before retaining operation resources.
2. Retain the dependent operation's declared storage immediately. The lease remains held while prerequisites are pending and while the task executes.
3. Do not block an executor thread waiting for a prerequisite.
4. Schedule dependent work only after every prerequisite completes successfully. The task is submitted to the dependent operation's executor. The executor
controls its execution thread and may legally execute inline.
5. If any prerequisite fails, skip the dependent task, propagate the original failure cause, and release the dependent lease before publishing failure.
6. If the dependent executor rejects scheduling after prerequisites complete, complete the returned handle exceptionally and release its lease.
7. Completion is published only after the dependent operation's lease is released.
8. Duplicate dependencies are harmless; they do not change execution ordering.
9. An empty dependency collection is equivalent to ordinary submission.

## Cross-executor behavior

Dependencies are completion relationships, not shared queue identities.
An upstream operation may run on a CPU executor while its dependent runs on a
different executor or provider adapter. Java submission order across those
executors does not establish a happens-before relationship; the explicit
completion dependency does.

A native provider may later translate the same relationship into a device event
or fence. That optimization must preserve the public success/failure and
resource-lifetime semantics. No native handle is exposed by this API.

## Failure policy

A dependent task is not a recovery callback. If a prerequisite fails, the
dependent task is not invoked. Callers that want recovery should submit a
separate operation after observing the failure and explicitly choose the
resources and recovery behavior.

For multiple prerequisites, the dependent task is scheduled only after all
have completed successfully. If one or more fail, the aggregate dependency
failure is propagated; no ordering is guaranteed between independent failure
completions.

## Deliberate exclusions

- Cancellation propagation from a cancelled prerequisite to its dependent.
- Dependency cycles and graph validation beyond explicit handle references.
- Priority scheduling, queue affinity, and work stealing.
- Native event/fence interop.
- Automatic resource discovery from tensor arguments.
- Implicit dependencies inferred from shared storage.

## Conformance tests

The CPU reference tests must prove:

- a dependent remains submitted until all prerequisites complete;
- the dependent is submitted to its own executor after every prerequisite succeeds;
- one successful prerequisite does not release a multi-dependency operation;
- upstream failure skips dependent work and releases dependent storage;
- rejection by the dependent executor becomes an observable failure and releases dependent storage;
- already-completed dependencies are handled without blocking.


## Cancellation interaction

A dependent handle may be cancelled while it is waiting for prerequisites.
The request is cooperative and does not release its retained storage early.
When the prerequisites resolve, the dependent runnable observes the request,
skips its task, releases its lease, and completes as cancelled. If a
prerequisite itself is cancelled, the dependent task is skipped and the
dependent handle completes as cancelled after its lease is released.

A prerequisite failure remains a failure. Cancellation of a prerequisite
propagates as cancellation to the dependent. Cleanup failure takes precedence
over cancellation and is reported as a failure, with the cancellation cause
preserved as a suppressed exception where possible. Cancellation never
interrupts a worker or claims that native work has stopped.
