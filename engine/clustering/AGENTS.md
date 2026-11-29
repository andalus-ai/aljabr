# Clustering contributor guidance

This directory contains Aljabr-owned clustering algorithms and reusable clustering contracts. Clustering is a computational capability: it is not an inference-serving subsystem and it is not a training-workflow orchestrator.

## Ownership and boundaries

- Aljabr owns clustering APIs, algorithm semantics, numerical implementations, reusable execution primitives, and clustering artifact contracts.
- AQLI may consume trained centroids or indexes for runtime retrieval. Do not add AQLI dependencies or serving lifecycle policy here.
- Tafkir may orchestrate clustering as part of data preparation or training workflows. Do not add Tafkir dependencies, experiment tracking, or workflow orchestration here.
- Keep clustering independent of model formats, embedding-model implementations, vector databases, and retrieval products.
- Do not introduce mandatory Python, PyTorch, Faiss, JNI, native, CUDA, or Metal dependencies. Optional providers and adapters must remain opt-in.

## Existing contracts are the starting point

Before adding or changing a type, inspect the current clustering API and its callers, implementations, tests, and Gradle dependencies. In particular, preserve and deliberately evolve the existing contracts for:

- `ClusteringAlgorithm` and `ClusteringConfig`;
- tensor-backed `ClusteringDataset`;
- `ClusteringResult`, including its explicit `AutoCloseable` ownership semantics;
- `ClusteringMetrics`, `ClusteringMetadata`, and `DistanceMetric`.

Do not create parallel dataset, tensor, execution-context, provider-registry, memory-manager, or resource-lifecycle abstractions when an Aljabr contract already serves the need. Architecture sketches and proposed module names are not evidence that a module or abstraction exists.

## API and algorithm design

- Keep public APIs small, Java-first, immutable where practical, and independent of algorithm implementations and execution providers.
- Keep shared configuration limited to genuinely common semantics. Put e-means, Lloyd k-means, and mini-batch-specific parameters in their own configuration types.
- Keep assignment, distance evaluation, initialization, centroid updates, convergence, finalization, and evaluation as cohesive responsibilities. Extract internal components only when doing so reduces duplication or enables a real independent implementation.
- Make unsupported dtype, device, metric, shape, and size combinations fail explicitly with actionable errors. Never silently copy to another device or change precision/semantics.
- Define deterministic seed and tie-breaking behavior. Document where parallel reductions or accelerator execution may change bitwise reproducibility.
- Distinguish training-pass assignments from assignments recomputed against finalized centroids. Expose the consistency semantics explicitly; do not imply labels are nearest-centroid labels unless they have been computed against the returned centroids.
- Keep spherical/cosine behavior mathematically explicit, including input and centroid normalization and zero-vector handling.

## Dataset and memory semantics

- The existing tensor-backed dataset is a valid in-memory path; do not break it while designing future streaming or memory-mapped sources.
- Any future batch-source contract must specify ordering, repeatability/reset behavior, epoch accounting, partial final batches, ownership of returned tensors, cancellation, and close behavior.
- Algorithms must not retain borrowed input tensors beyond the documented lifetime.
- Bound temporary memory for assignment and distance computation. Separate algorithm batch size from assignment chunk size.
- Avoid requiring Java arrays or int-sized indexing in public contracts when the underlying dataset contract supports long-sized sample counts. An implementation may impose documented limits and must validate them before allocation.
- Check dimensions and element-count multiplication for overflow before allocating arrays or tensors.

## e-means fidelity

- Treat the paper and a pinned reference implementation/version as the algorithmic specification; record the exact reference revision used for parity work.
- Validate every update rule, schedule, scaling law, revival policy, fractional-epoch rule, and finalization mode against that specification before calling the implementation faithful.
- Keep optional heuristics configurable and document their applicability limits. Do not generalize empirical scaling laws beyond the evaluated data regimes.
- Test low-dimensional, degenerate, duplicate, imbalanced, empty/dead-cluster, non-finite, and zero-vector cases.
- Do not infer correctness from convergence speed or benchmark results alone.

## Results, artifacts, and lifecycle

- Preserve explicit tensor ownership and borrowed-view documentation on every public result type.
- Any future checkpoint or artifact format must be versioned, portable, validated on load, and independent of the original training process.
- Record enough provenance to reproduce or explain a run: algorithm/version, resolved configuration, seed, data shape/type, precision, backend/device, finalization semantics, and relevant objective/iteration statistics.
- Keep synchronous fitting simple. Add managed sessions, cancellation, progress, checkpoint/resume, or asynchronous execution only when their lifecycle and resource ownership can be specified and tested.
- Do not make artifact persistence or a training-session framework a prerequisite for basic in-memory clustering.

## Testing and performance

- Use deterministic, small mathematical fixtures and independent reference calculations for correctness.
- Test resource closure, borrowed tensor lifetime, invalid inputs, overflow, and failure cleanup.
- Maintain algorithm-level tests separately from backend conformance tests.
- Compare CPU and accelerator results using documented tolerances and objective/quality metrics; do not require bitwise equality unless the contract guarantees it.
- Benchmark only after correctness tests pass. Record dataset dimensions, sample/cluster counts, dtype, backend/device, warmup, repetitions, objective quality, and peak memory.
- Compare algorithms at equivalent quality targets, not merely equal epoch counts.
- Keep benchmarks out of the production runtime dependency graph.

## Module and change discipline

- Follow the existing Gradle module discovery and dependency conventions. Do not add module directories or split small helpers into modules without an actual dependency or publication boundary.
- Avoid circular dependencies. The API must not depend on algorithm implementations; algorithm implementations depend on the API and the necessary lower-level Aljabr tensor contracts.
- Do not introduce god classes, god files, speculative extension frameworks, or a second execution engine.
- Keep changes additive and focused. Update tests and documentation alongside public contract changes, and state compatibility implications.
