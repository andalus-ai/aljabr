# jitNN comparison and Aljabr execution direction

- **Status:** Adopted architectural reference; implementation work remains evidence-gated
- **Review date:** 2026-12-22
- **Compared project:** [beestream-ai/jitNN](https://github.com/beestream-ai/jitNN)
- **Aljabr baseline:** `main` at `1bd07df4499ae79ef9c3be62e9cb023607b730cb`

## 1. Decision

**Keep Aljabr on its existing architectural path. Use jitNN as a focused engineering reference, not as a replacement, dependency, or blueprint to copy wholesale.**

The projects have different characteristics:

- jitNN is a JVM neural/ML framework whose distinguishing execution approach is built around TornadoVM: Java kernels are compiled for supported accelerators, and recorded work can be compiled and replayed as TornadoVM task graphs.
- Aljabr is a broader Java computational framework. It owns numerical and mathematical semantics, tensor and memory contracts, reusable algorithms, model computation, execution-provider contracts, and independently selectable capabilities. It must remain useful without a particular accelerator runtime.

The useful lesson is to improve Aljabr's own execution path while preserving its public programming model, provider independence, optional dependencies, and AQLI/Tafkir boundaries.

This document records a source-level architectural comparison. It is not a claim that every listed Aljabr component has passed the current build or runtime tests, and it does not authorize a broad rewrite.

## 2. What is valuable in jitNN

The jitNN README and development notes describe several worthwhile engineering ideas:

1. **Recorded work and compiled execution plans.** Build a reusable representation of work, compile it for a target runtime, and reuse the plan when the graph structure is compatible.
2. **Structural plan caching.** Separate graph structure from invocation-specific tensor values, and rebind inputs/intermediates on a cache hit.
3. **Device residency.** Keep parameters, optimizer state, and intermediate values on the device across operations; transfer data only at explicit host-observation boundaries.
4. **Fusion and memory planning.** Fuse safe elementwise chains and operation epilogues, reuse buffers according to liveness, and reduce launch and allocation overhead.
5. **Backend-aware kernel specialization.** Select optimized implementations for a device family while preserving a portable reference path.
6. **Autotuning with reproducible decisions.** Benchmark valid kernel variants and retain decisions scoped to device identity and relevant workload characteristics.
7. **Independent correctness evidence.** Compare forward and backward behavior against trusted references, use finite differences for gradients, and test imported models against their source/runtime behavior.
8. **Operational visibility.** Report transfers, execution plans, cache behavior, and device placement so performance claims can be explained.

These are engineering patterns, not a requirement to adopt TornadoVM or its programming model.

## 3. What Aljabr already has

The current source tree already contains meaningful foundations. Preserve and harden them before adding another abstraction.

| Existing Aljabr area | Source evidence | Interpretation |
|---|---|---|
| Lazy mathematical DAG | `plugins/ml/aljabr-tensor/.../lazy/GraphNode.java`, `GraphExecutor.java` | Records operation nodes and evaluates reachable nodes in topological order. |
| Graph rewrites/fusion | `GraphOptimizer.java`, `GraphFusionTest.java` | Applies guarded rewrite/fusion rules. Rules must preserve dtype, shape, numerical and autograd semantics. |
| Graph materialization lifetime | `GraphMaterializationLease.java`, `GraphMaterializationLeaseTest.java`, `LazyTensorGraphLeaseIntegrationTest.java`, `LazyTensorLifecycleConcurrencyTest.java` | Identity-based leases protect shared operation materializations; CONSTANT leaves remain borrowed. |
| Provider-neutral asynchronous work | `spi/aljabr-spi-compute` `ExecutionHandle` contracts and `docs/architecture/EXECUTION_DEPENDENCY_COMPOSITION.md` | Defines asynchronous operation completion, dependencies, resource retention and failure behavior. |
| CPU execution adapter | `backend/cpu/.../CpuExecutionQueue.java` | Delegates lifecycle and dependency semantics to `ExecutionHandle`; it does not own another scheduler/lifecycle system. |
| Backend execution and observability | CPU/Metal backend projects and diagnostics modules | Provides the provider-specific execution boundary; actual capability must be checked per operation and device. |

### 3.1 Important distinction: a lazy graph is not yet a compiled task-graph runtime

In the inspected `GraphExecutor`, graph evaluation walks the topologically ordered nodes and dispatches each operation through the selected `ComputeBackend`. `GraphOptimizer` performs guarded graph rewrites, including fusion opportunities, but this is not the same as a general compiler that lowers a complete graph into a backend-native task graph, caches a compiled plan, and replays it with rebound inputs.

Likewise, `ExecutionHandle` dependency composition is an asynchronous operation-lifecycle contract. It is not a tensor compiler, and it should not become one.

Therefore, do not describe Aljabr as already having jitNN-equivalent graph compilation or plan caching. Treat those as possible future capabilities to evaluate against concrete workloads.

### 3.2 Reconcile the graph lifecycle documentation

The source tree now contains `GraphMaterializationLease` and dedicated lifecycle/concurrency tests, while ADR-0006 still labels the lease decision as proposed. Before further lifecycle changes, reconcile that ADR with the current implementation and test results. Do not add another graph-wide retain/release abstraction.

## 4. Architectural boundaries to preserve

Keep three related but separate layers:

### A. Tensor expression graph

Owns mathematical operation recording, graph rewrites, autograd metadata, materialization, and graph-result lifetime. It belongs with Aljabr's tensor/computation APIs.

### B. Asynchronous execution composition

Owns dependencies between accepted operations, completion, cancellation, failure propagation, and resource leases. It composes existing `ExecutionHandle` instances and must not duplicate their lifecycle logic.

### C. Provider execution planning

A future provider-neutral planning layer may choose kernels, placements, fusion boundaries, temporary allocations, and executable plans. It must consume existing Aljabr operation/provider contracts rather than introduce a competing tensor API or provider SPI.

The relationship should be explicit adapters between layers—not one generic graph type that tries to own mathematical semantics, asynchronous lifecycle, device scheduling, and memory reclamation simultaneously.

## 5. What to adopt, conditionally

| jitNN idea | Aljabr direction | Gate before implementation |
|---|---|---|
| Structural execution-plan cache | Evaluate a provider-neutral plan cache for repeated model/tensor workloads | Stable operation descriptors, complete cache key, shape/dtype/layout/device/precision constraints, invalidation and bounded memory policy |
| Whole-graph lowering | Introduce only where a backend can execute a supported subgraph as a unit | Measured launch/dispatch bottleneck and a correct fallback to existing per-op execution |
| Elementwise/epilogue fusion | Extend existing `GraphOptimizer` rules or backend kernels; avoid parallel fusion engines | Numerical parity, alias/lifetime safety, autograd correctness and backend conformance |
| Liveness-based buffer reuse | Reuse existing storage/lease contracts and allocator facilities | Explicit graph liveness, alias analysis, asynchronous completion and cross-device lifetime tests |
| Device-resident execution | Improve placement and transfer observability through existing backend/storage contracts | Correct device identity, synchronization, ownership and no hidden host copies |
| Backend-specific kernel variants | Extend provider capability reporting and operation dispatch | Same semantic contract, explicit precision/determinism constraints, scalar/reference fallback |
| Autotuning | Optional provider implementation, not a core requirement | Repeatable benchmark, bounded tuning cost, cache invalidation and no startup surprise |
| Differential/finite-difference validation | Make this a cross-provider quality gate | Independent references, tolerances, deterministic fixtures and adversarial cases |
| Distributed training primitives | Evaluate in Aljabr only as reusable computation contracts; keep training workflow in Tafkir | Clear partitioning/aggregation semantics and no cluster-control-plane ownership |

## 6. What not to adopt

- Do not make TornadoVM a required dependency or the canonical execution model.
- Do not require every backend to expose TornadoVM concepts or vendor-specific task-graph handles.
- Do not copy jitNN's APIs, package structure, module boundaries, or all-in-one distribution.
- Do not add a second tensor graph, execution queue, task scheduler, memory lease, provider SPI, or capability registry.
- Do not treat graph fusion as universally safe. Preserve dtype, shape, broadcasting, NaN/infinity, precision, determinism, aliasing, and gradient semantics.
- Do not turn device-specific optimization into a public API requirement.
- Do not move inference request scheduling/serving policy from AQLI into Aljabr.
- Do not move dataset, experiment, fine-tuning, or training workflow orchestration from Tafkir into Aljabr.
- Do not make optional acceleration, native libraries, or JDK preview/incubator APIs mandatory for CPU/core consumers.

## 7. JDK and provider strategy

The repository's current compatibility policy keeps JDK 25 as the supported baseline; JDK 28 remains a readiness target until Gradle, plugins, toolchains, CI and release workflows support it together.

- Keep scalar Java/reference implementations as correctness baselines.
- Use the Vector API only in optional modules/providers where benchmarks show a real benefit.
- Keep FFM/native declarations and native resource lifetimes behind narrow optional adapters.
- Evaluate Valhalla value objects only for identity-free value data when the target toolchain is supported and allocation/performance measurements justify the change. Do not convert tensors, buffers, storage handles, device contexts, graph leases, or execution handles.
- A backend may use TornadoVM, native libraries, Vector API, or another implementation internally only through a justified optional provider/adapter. The Aljabr API and semantics remain independent.

## 8. Validation and performance gates

Any future graph-planning or fusion work should be measured and validated against the current eager/per-operation reference path.

Minimum correctness matrix:

- Forward outputs for each supported operation and fused pattern.
- Gradient checks against finite differences for differentiable paths.
- Shared-subgraph and repeated-input cases.
- Shape, dtype, layout, broadcasting, non-contiguous views and aliasing.
- NaN, infinity, signed zero, overflow, and precision-sensitive cases where relevant.
- Failure rollback, cancellation, concurrent execution and exactly-once resource release.
- CPU reference parity and provider-specific conformance for every claimed backend.
- Model-level golden tests where graph planning is used for model execution.

Minimum benchmark matrix:

- Elementwise chains and activation epilogues.
- GEMM and representative reduction workloads.
- Attention and normalization subgraphs.
- Forward plus backward and optimizer step.
- Repeated inference with stable shapes and changing inputs.
- Allocation count, peak live memory, host/device transfers, kernel launches, plan compile time, cache hit rate, and steady-state latency/throughput.

Always separate cold compilation/planning cost from warm steady-state execution. Compare the same mathematical workload, precision, shape, hardware, and warm-up protocol. A faster microbenchmark is not sufficient if end-to-end model behavior or memory usage regresses.

## 9. Recommended implementation sequence

1. **Inventory and reconcile:** map current lazy graph, optimizer, graph lifecycle, ExecutionHandle, backend operation, memory allocator and diagnostics implementations to their tests. Reconcile ADR-0006's status.
2. **Establish a baseline:** run focused tensor graph, fusion, lifecycle, CPU backend and provider conformance tests on the supported JDK/build baseline. Record failures before changing code.
3. **Measure current execution:** add or reuse diagnostics for operation dispatch, allocation/release, transfers and graph materialization. Benchmark representative graph shapes.
4. **Close correctness gaps first:** fix graph/autograd/lifecycle issues exposed by tests; do not introduce plan caching before keys and ownership are well-defined.
5. **Prototype one bounded optimization:** choose one repeatable workload with measured dispatch/allocation overhead. Keep it behind existing provider contracts and retain the reference path.
6. **Promote only with evidence:** require parity, lifecycle safety, cross-provider tests where applicable, and repeatable end-to-end improvement before making the optimization a default.

## 10. Sources

- jitNN README: https://github.com/beestream-ai/jitNN/blob/main/README.md
- jitNN development architecture: https://github.com/beestream-ai/jitNN/blob/main/docs/DEVELOPMENT.md
- Aljabr tensor graph: `plugins/ml/aljabr-tensor/src/main/java/tech/kayys/aljabr/core/tensor/lazy/`
- Aljabr execution dependency composition: `docs/architecture/EXECUTION_DEPENDENCY_COMPOSITION.md`
- Aljabr graph composition proposal: `docs/architecture/EXECUTION_GRAPH_COMPOSITION.md`
- Aljabr lazy graph lifetime decision: `docs/architecture/ADR-0006-LAZY-GRAPH-MATERIALIZATION-LIFETIME.md`
- Aljabr JDK policy: `docs/JDK_COMPATIBILITY.md`
- Aljabr contributor rules: `AGENTS.md`
