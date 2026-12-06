# Aljabr DataFrame

A dependency-light, immutable, in-memory columnar data API for scientific and ML workflows. No Tensor, NN, model-format, GPU, or storage-provider dependency is required.

## Core

- Ordered named columns and typed Series.
- Primitive-backed FLOAT64 and INT64 columns, bit-packed BOOLEAN columns, and reference-backed STRING columns.
- Explicit null bitmaps for primitive columns; nullable strings use null references.
- Construction, inspection, projection, column replacement/removal, row filtering, stable sorting, and slicing.
- Defensive copies at public array boundaries; transformations produce independent column storage.
- Null entries in boolean filter masks are treated as false.

## Grouping and aggregation

```java
var counts = frame.groupBy("region", "category").countRows();
var totals = frame.groupBy("region").sum("revenue");
var averages = frame.groupBy("region").mean("revenue");
```

- Groups retain first-seen order; multiple keys are supported.
- Null key values form valid groups.
- countRows() counts source rows; count(column) counts non-null values.
- Aggregations ignore null input values. An all-null sum or mean is null; a count is zero.
- INT64 sums use checked arithmetic and throw ArithmeticException on overflow.
- FLOAT64 sums and means use compensated accumulation. Means are FLOAT64.
- Aggregate output names are row_count, <column>_count, <column>_sum, and <column>_mean.

## Example

```java
var frame = DataFrame.of(
    Series.of("id", 1L, 2L, 3L),
    Series.of("score", 0.91, 0.72, 0.98),
    Series.of("label", "cat", "dog", "cat"));
var selected = frame.filter(row -> (double) row.get("score") >= 0.9)
    .select("id", "label").sortBy("id", true);
```

## JDK and representation strategy

The project targets JDK 28. In the current JDK 28 early-access specification, Valhalla value objects (JEP 401) are a preview feature. We should experiment with them only behind an explicit opt-in build/profile and keep the default artifacts free of preview flags until the feature is finalized. Good candidates include immutable group-key tuples, compact shape/stride descriptors, and numeric metadata. Adoption requires benchmarks showing lower allocation or better locality, plus compatibility tests. Public API contracts must not depend on preview-only representations. The current implementation therefore uses ordinary Java types and explicit primitive column storage.

## Scope and semantics

This is an eager in-memory foundation, not a claim of full pandas compatibility. Joins, index semantics, CSV/Parquet/Arrow adapters, chunked/streaming execution, and Tensor interop remain separately testable extensions. The core stays small and independently installable.
