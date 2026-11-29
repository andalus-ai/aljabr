# Execution Graph Composition

- **Status:** Proposed
- **Scope:** Provider-neutral asynchronous operation DAGs
- **Prerequisite:** ExecutionHandle lifecycle, cooperative cancellation, and dependency composition

## Purpose

Define a small orchestration layer for submitting compute operations as a directed acyclic graph (DAG). It composes existing ExecutionHandle instances; it does not replace their resource ownership, cancellation, completion, or error semantics.

This is distinct from the lazy tensor expression graph in plugins/ml/aljabr-tensor. A lazy tensor graph describes mathematical operations and materialization. An execution graph describes accepted asynchronous work, executor placement, runtime dependencies, and completion. The two may be connected by adapters later, but must not share ownership responsibilities or be conflated.

## Design principles

1. **Compose, do not duplicate.** Every submitted node is represented by an ExecutionHandle. The graph layer must not implement a second resource lease, completion future, cancellation token, or provider queue.
2. **Explicit dependencies.** Only declared edges order work. Independent nodes may execute concurrently; insertion order does not imply ordering.
3. **Validate before submission.** Reject null nodes, unknown dependency references, duplicate node identifiers, self-edges, and cycles before any node is submitted or resources are retained.
4. **Provider-neutral scheduling.** Each node supplies an executor/queue adapter. The graph layer does not know CPU, Metal, CUDA, Vulkan, or native event types.
5. **Non-blocking fan-in.** A node with multiple predecessors is submitted through dependency composition. No worker waits synchronously for another worker.
6. **Observable completion.** The graph result exposes node handles and a graph-level completion stage that resolves only after every accepted node reaches a terminal state and graph bookkeeping is complete.
7. **Deterministic cleanup.** Resource leases remain owned by node handles. The graph must not release a node's resources early when a sibling fails or the graph is cancelled.
8. **Diagnostics are first-class.** Preserve stable node IDs, dependency edges, operation labels, executor/provider identity where available, and original failure causes.

## Proposed API shape

Illustrative only; final signatures must preserve generic result types without unchecked casts:

```java
ExecutionGraph graph = ExecutionGraph.builder()
    .add("upload", uploadQueue, uploadResources, uploadTask)
    .add("encode", cpuQueue, encodeResources, encodeTask).after("upload")
    .add("attend", gpuQueue, attentionResources, attentionTask).after("encode")
    .add("project", cpuQueue, projectionResources, projectionTask).after("attend")
    .build();

ExecutionGraphHandle run = graph.submit();
Tensor result = run.node("project").await();
run.await();
```

If typed node references are required, prefer an opaque ExecutionNode<T> handle over string-keyed result casts.

## Graph lifecycle

### Build and validation

- A builder records immutable node definitions and explicit predecessor references.
- Build performs ID/reference validation, then cycle detection using a deterministic topological sort.
- A cycle error reports involved node IDs and a useful cycle path.
- Validation must not retain tensor storage, submit work, initialize providers, or invoke user task code.
- A built graph is immutable. Repeated submission is supported only when captured resources are reusable; otherwise require per-submission resource suppliers or document one-shot semantics.

### Submission

- Create node handles in topological order.
- Root nodes use ExecutionHandle.submit or submitCancellable.
- Dependent nodes use ExecutionHandle.submitAfter with all predecessor handles.
- Fan-in nodes run only after all predecessors succeed.
- No executor thread blocks while waiting for dependencies.
- Independent branches are submitted without artificial global serialization.

### Failure policy

The first release should use a simple, explicit policy:

- **Fail-fast scheduling:** a node runs only if all direct prerequisites succeed. A failed prerequisite prevents its descendants from running.
- **Independent branches:** nodes not depending on the failed node are allowed to finish; do not abandon accepted work whose resources are still in use.
- **Graph completion:** wait for all accepted node handles to become terminal, then report graph failure with failed node IDs and original causes. Do not complete while accepted sibling work is still accessing resources.
- **Failure aggregation:** choose a deterministic primary failure (topological order, then node ID) and attach other failures as structured aggregate entries. Do not rely on callback arrival order.
- **Cleanup:** node handles remain solely responsible for releasing their own leases before completion is published.

### Cancellation policy

- Graph cancellation requests cancellation on every nonterminal node handle.
- Cancellation is cooperative; it never interrupts executor threads or native work.
- Descendants still waiting are cancelled/skipped through dependency cancellation semantics.
- Running cancellable nodes observe their own tokens at safe points.
- Running non-cancellable nodes may finish normally or have their result suppressed according to ExecutionHandle semantics; resources remain retained until they exit.
- Graph cancellation completion is published only after all accepted node handles are terminal and cleanup is complete.
- Cancellation does not rewrite an already-recorded task failure as cancellation.

## Initial non-goals

- Dynamic graph mutation after submission.
- Loops, conditionals, retries, speculative execution, and backpressure policies.
- Distributed scheduling or remote worker control planes.
- Native device event/fence interoperability.
- Automatic graph fusion or tensor graph optimization.
- A second memory/resource ownership system.
- Hidden queue affinity or implicit provider selection.

## Required conformance tests

1. Reject a cycle before any executor receives work or storage is retained.
2. Reject duplicate IDs, unknown predecessors, self-edges, and invalid node definitions.
3. Submit independent roots concurrently without imposing builder insertion order.
4. Submit a fan-in node only after all predecessors succeed.
5. Preserve independent branch completion when another branch fails.
6. Skip descendants of a failed or cancelled prerequisite.
7. Aggregate multiple branch failures deterministically, independent of callback order.
8. Graph cancellation requests every nonterminal node and does not release running-node storage early.
9. Graph completion waits for every accepted node's cleanup.
10. Repeated graph submission follows its documented resource-supplier/one-shot policy.
11. Diagnostics preserve node IDs, edges, operation labels, and original causes.
12. No graph code duplicates OperationResourceLease or ExecutionHandle terminal-state logic.

## Implementation sequence

1. Stabilize and validate ExecutionHandle.submitAfter and CPU conformance tests.
2. Add immutable graph definitions, typed node references, and pre-submission cycle validation.
3. Add graph submission by composing node handles.
4. Add deterministic failure aggregation and graph-level cancellation.
5. Add provider adapter conformance and diagnostics integration.
6. Consider adapters from lazy tensor execution only after both graph lifecycles are independently stable.
