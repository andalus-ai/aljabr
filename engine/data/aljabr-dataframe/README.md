# Aljabr DataFrame

A dependency-light, immutable, in-memory columnar data API for scientific and ML workflows. No Tensor, NN, model-format, GPU, or storage-provider dependency is required.

## Initial core

- Ordered named columns and typed Series.
- Primitive-backed FLOAT64 and INT64 columns, bit-packed BOOLEAN columns, and reference-backed STRING columns.
- Explicit null bitmaps for primitive columns; nullable strings use null references.
- Construction, inspection, projection, column replacement/removal, row filtering, stable sorting, and slicing.
- Defensive copies at public array boundaries; transformations produce independent column storage.
- Null entries in boolean filter masks are treated as false.

## Example

```java
var frame = DataFrame.of(
    Series.of("id", 1L, 2L, 3L),
    Series.of("score", 0.91, 0.72, 0.98),
    Series.of("label", "cat", "dog", "cat"));
var selected = frame.filter(row -> (double) row.get("score") >= 0.9)
    .select("id", "label").sortBy("id", true);
```

## Scope and semantics

This first release is eager and in-memory, not a claim of full pandas compatibility. Grouping/aggregation, joins, index semantics, CSV/Parquet/Arrow adapters, chunked/streaming execution, and Tensor interop will be added as separately testable extensions. The core stays small and independently installable.
