# Clustering contract audit

Status: repository inspection snapshot; implementation work remains open.

## Scope

This audit records the verified starting point for strengthening the clustering contracts before expanding e-means, streaming execution, IVF, or quantization. It is not a claim that all clustering behavior has been validated.

## Existing Gradle modules

The inspected repository contains:

- `engine/clustering/aljabr-clustering-api`
- `engine/clustering/aljabr-clustering-kmeans`
- `engine/clustering/aljabr-clustering-emeans`

The API module depends on the existing tensor module `:plugins:ml:aljabr-tensor`. The k-means and e-means modules depend on the clustering API. The e-means build also defines a JMH source set and benchmark task, and its benchmark configuration references the k-means module and CPU backend.

The repository's existing Gradle module discovery should be preserved. Do not create a second module-discovery mechanism.

## Verified public API observations

### ClusteringAlgorithm and ClusteringConfig

The current generic algorithm contract exposes a stable `id()` and synchronous `fit(dataset, config)`. The common configuration contract contains cluster count, seed, and distance metric. Keep algorithm-specific settings out of the common interface.

### ClusteringDataset

The current dataset is a final tensor-backed wrapper. It validates rank-2 shape and non-empty sample/dimension axes, borrows the supplied tensor, and exposes sample count and dimensions as long values.

This is a useful in-memory baseline, but it is not yet a streaming or out-of-core dataset abstraction. Preserve this path while designing any future batch-source contract.

### ClusteringResult

The current result is `AutoCloseable`. Its centroid tensor is documented as a borrowed view owned by the result and valid only until close. Assignments are exposed through long-indexed `clusterOf(long)`, avoiding an int-indexed public lookup contract.

Implementations must preserve and test these ownership semantics. Do not change the API to expose a raw mutable assignment array.

### Metrics and metadata

The current metrics record contains one objective name and value. The metadata record contains algorithm ID, iteration count, seed, and convergence status.

These are intentionally small baseline records. Future richer diagnostics should be additive and structured (for example, per-iteration statistics or a separate training report), rather than turning either record into an unbounded bag of optional fields.

## Verified implementation observations

The inspected CPU Lloyd k-means implementation:

- Accepts F32 CPU tensors only and fails explicitly for unsupported dtype/device combinations.
- Copies the input tensor into a Java float array.
- Uses int-sized arrays for assignments and intermediate data.
- Implements random and k-means++ initialization.
- Reassigns samples against final centroid values before calculating the returned objective.
- Retains a previous centroid when a cluster is empty.
- Implements cosine-distance handling by normalizing rows and centroids.

These choices are reasonable for a CPU reference implementation, but the implementation is necessarily bounded by Java array indexing and in-memory data. Document those limits and test overflow checks before allocation.

The inspected e-means module build already has a JMH benchmark source set. Benchmark infrastructure is therefore not a blank-slate task. Audit its existing benchmark cases and correctness fixtures before adding another benchmark framework.

## Gaps to resolve

1. **Assignment consistency:** make the distinction between training-pass labels and labels recomputed against final centroids explicit in the result contract.
2. **Dataset extensibility:** specify a future batch-source contract without breaking the existing tensor-backed dataset.
3. **Memory bounds:** separate training batch size from assignment chunk size; bound temporary assignment/distance buffers.
4. **Execution lifecycle:** add progress, cancellation, managed sessions, or checkpointing only after resource ownership and failure semantics are specified. Synchronous `fit` must remain simple.
5. **Reproducibility:** record resolved algorithm settings and relevant precision/backend information in structured run provenance.
6. **Metrics:** provide objective and per-iteration diagnostics without overloading the current minimal metrics record.
7. **Artifact persistence:** define a portable, versioned artifact only when the serialized contents, compatibility rules, and validation-on-load behavior are specified.
8. **Backend conformance:** test shared numerical behavior against an independent CPU reference before declaring accelerator support.
9. **e-means fidelity:** pin the paper/reference revision and verify update equations, scaling laws, schedule, revival, fractional epochs, and finalization semantics individually.
10. **Large-data limits:** make implementation-specific array and device-memory limits explicit; do not imply that the current CPU implementation is out-of-core.

## Recommended order

1. Add API tests for current ownership, validation, and assignment semantics.
2. Design and review the assignment-consistency contract.
3. Define batch-source semantics (ordering, reset/repeatability, epoch accounting, partial batches, tensor ownership, and close behavior).
4. Add structured progress/iteration reporting only where the existing implementations can populate it correctly.
5. Add artifact/provenance contracts after deciding which fields are stable and portable.
6. Strengthen e-means parity tests against a pinned reference.
7. Only then extend to accelerated and out-of-core implementations.

## Non-goals for the contract-hardening increment

- No AQLI or Tafkir dependency.
- No mandatory Faiss, Python, PyTorch, JNI, or native runtime.
- No distributed scheduler or cluster control plane.
- No premature IVF, vector database, or KV-cache compression implementation.
- No broad module split unless an actual dependency or publication boundary requires it.

## Validation status

This document is based on source and Gradle-file inspection. It does not claim that tests, benchmarks, Metal hardware checks, CUDA checks, or numerical parity runs were executed as part of this audit.
