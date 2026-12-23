# Aljabr DataFrame

A dependency-light, immutable, in-memory columnar data API for scientific and ML workflows. No Tensor, NN, model-format, GPU, or storage-provider dependency is required.

## Core

- Ordered named columns and typed Series.
- Primitive-backed FLOAT64 and INT64 columns, bit-packed BOOLEAN columns, and reference-backed DECIMAL and STRING columns.
- Explicit null bitmaps for primitive columns; nullable DECIMAL and STRING values use null references.
- Construction, inspection, projection, column replacement/removal, row filtering, stable sorting, and slicing.
- Defensive copies at public array boundaries; transformations produce independent column storage.
- Null entries in boolean filter masks are treated as false.

## Column expressions

```java
var total = frame.column("price").multiply(frame.column("quantity"));
var selected = frame.filter(frame.column("score").greaterThan(
    Series.of("threshold", 0.8, 0.7, 0.9)));
var ratio = frame.column("total").divide(frame.column("count"));
var keep = frame.column("active").and(frame.column("verified"));
```

- Arithmetic is element-wise and requires equal-length operands with identical numeric types.
- INT64 addition, subtraction, and multiplication are overflow checked; FLOAT64 operations preserve FLOAT64.
- Division always returns FLOAT64 and follows IEEE-754 semantics for division by zero.
- Comparisons return nullable BOOLEAN masks; null operands produce null results.
- BOOLEAN and/or/not use SQL three-valued logic. Filtering treats null mask entries as false.
- Expressions are eager and immutable. Attach a derived Series with `frame.withColumn(series)`.

## Descriptive Series statistics

```java
var stats = frame.column("latency_ms").statistics();
long observations = stats.count();
long missing = stats.nullCount();
double average = stats.mean().orElseThrow();
double spread = stats.sampleVariance().orElseThrow();
```

- `count()` and `nullCount()` work for every logical Series type.
- `statistics()` currently requires INT64 or FLOAT64 and excludes null entries.
- Sum preserves INT64 or FLOAT64; INT64 overflow is checked and FLOAT64 uses compensated accumulation.
- Mean, min, max, population variance, and sample variance are available. Min/max preserve the source boxed type.
- Empty/all-null input has absent sum, mean, min, max, and variance; sample variance is absent for fewer than two observations.
- Variance uses a centered second pass around the computed mean with compensated squared-deviation accumulation, reducing cancellation for large-offset, small-spread data. The result distinguishes population variance (divide by N) from sample variance (divide by N-1).

## Quantiles and median

```java
var median = frame.column("latency_ms").median();
var p95 = frame.column("latency_ms").quantile(0.95);
```

- `quantile(p)` uses linear interpolation at position `p * (n - 1)` (the common type-7 convention); `median()` is `quantile(0.5)`.
- Null values are excluded. Empty and all-null Series return an empty `Optional`.
- Exact INT64 observations remain `Long`; interpolated INT64 quantiles use `BigDecimal` so values near the `long` limits are not rounded through binary floating point.
- FLOAT64 quantiles remain `Double`. Ordering follows `Double.compare`, placing NaN after positive infinity; interpolation follows IEEE-754 arithmetic.
- Probability must be finite and within the inclusive range [0, 1].

## DataFrame descriptive statistics

```java
var summary = frame.describe();
var latency = summary.column("latency_ms");
var selected = frame.describe("latency_ms", "request_size");
```

- `describe()` summarizes INT64 and FLOAT64 columns in source order and skips non-numeric columns.
- `describe(String...)` summarizes only the requested numeric columns, preserving the requested order.
- The result is an immutable `DataFrameStatistics` mapping column names to the existing `SeriesStatistics` values.
- Each column keeps its own logical type; INT64 sum/min/max remain exact rather than being coerced to FLOAT64.
- Empty and all-null numeric columns remain present with the same absent-result semantics as `Series.statistics()`.

## DataFrame percentiles

```java
var percentiles = frame.percentiles(0.50, 0.90, 0.95, 0.99);
var p95Latency = percentiles.quantile("latency_ms", 0.95);
var selected = frame.percentiles(new String[]{"latency_ms", "request_size"}, 0.50, 0.95);
```

- Computes any caller-selected probability set using the same `Series.quantile()` implementation and interpolation convention. INT64 interpolation is represented by `BigDecimal`; exact observations remain `Long`.
- The all-numeric overload preserves source column order and skips non-numeric columns; the selector overload preserves requested order and rejects non-numeric selections.
- Probability and column order are retained in an immutable DataFramePercentiles result. Duplicate probabilities and duplicate selected columns are rejected.
- Nulls are excluded; empty/all-null columns remain present with empty optional values. Exact INT64 observations remain `Long`; interpolated INT64 values are `BigDecimal`, while FLOAT64 results remain `Double`.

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

### Multi-column grouped aggregation

```java
var summary = frame.groupBy("region").aggregate(
    Aggregation.countRows(),
    Aggregation.count("customer_id"),
    Aggregation.sum("revenue"),
    Aggregation.mean("latency_ms"),
    Aggregation.median("revenue"),
    Aggregation.quantile("latency_ms", 0.95));
```

- One call combines row counts, non-null counts, sums, means, medians, and quantiles across different input columns.
- Compatible scalar operations (counts, sums, and means) share one traversal of each group's row indexes; quantiles/medians use a separate order-statistic pass because they require sorting.
- Aggregation descriptors are created with typed factories; each produces one deterministically named result column.
- Group keys and rows retain first-seen order, and the existing grouped view is reused rather than rebuilding group membership.
- Existing semantics are preserved: nulls are excluded from numeric aggregates, all-null numeric groups produce null, INT64 sums are overflow checked, FLOAT64 sums/means use compensated accumulation, and quantiles use the Series interpolation convention.
- Duplicate result names (including collisions with grouping keys) and empty aggregation lists are rejected.

### Batched grouped quantiles

```java
var percentiles = frame.groupBy("region")
    .quantiles("latency_ms", 0.50, 0.90, 0.95, 0.99);
```

- Computes all requested probabilities in one pass per group using `Series.quantiles()`, which sorts that group's non-null values once.
- Returns grouping keys followed by one aggregate column per requested probability, preserving the requested order.
- Aggregate columns are named `<column>_quantile_<probability>`. Each probability column independently preserves INT64 for exact observed integer results, uses DECIMAL (`BigDecimal`) if any INT64 group result interpolates, and remains FLOAT64 for FLOAT64 inputs.

### Grouped quantiles

```java
var medians = frame.groupBy("region").median("latency_ms");
var p95 = frame.groupBy("region").quantile("latency_ms", 0.95);
```

- Each group uses the same linear interpolation and null-exclusion rules as Series quantiles.
- All-null groups produce null; empty grouped inputs produce an empty result.
- The aggregate column is named `<column>_median` or `<column>_quantile`.
- INT64 results remain INT64 when every non-null group result is an observed integer. If any group interpolates, the result column uses DECIMAL (`BigDecimal`) to preserve exact precision across all groups; FLOAT64 inputs remain FLOAT64.

## Missing values and replacement

```java
var missing = frame.isNull("feature");
var present = frame.isNotNull("label");
var completeRows = frame.dropNulls();
var completeFeatures = frame.dropNulls("feature_a", "feature_b");
var imputed = frame.fillNull("feature", 0.0);
var normalized = frame.replace("label", "unknown", null);
```

- `isNull` and `isNotNull` return BOOLEAN masks suitable for filtering.
- `dropNulls()` checks all columns; supplying a subset checks only those columns.
- `fillNull` replaces nulls in one column; `replace` supports null or non-null targets and replacements.
- Transformations preserve column order, logical types, and primitive-backed storage. Replacement values must use the column's exact boxed Java type.
## Distinct values and frequency counts

```java
var uniqueRows = frame.distinct();
var uniqueCustomers = frame.dropDuplicates("customer_id");
var labelFrequency = frame.valueCounts("label");
```

- Distinct and duplicate removal retain the first occurrence and preserve input order.
- Multi-column keys are supported; null values form valid key components and compare equal.
- `valueCounts` includes null as a value, preserves first-seen order and the source column's logical type, and returns an INT64 `count` column.

## Example

```java
var frame = DataFrame.of(
    Series.of("id", 1L, 2L, 3L),
    Series.of("score", 0.91, 0.72, 0.98),
    Series.of("label", "cat", "dog", "cat"));
var selected = frame.filter(row -> (double) row.get("score") >= 0.9)
    .select("id", "label").sortBy("id", true);
```

## Joins and concatenation

```java
var appended = DataFrame.concat(training, validation);
var matched = customers.join(orders, JoinType.LEFT, "customer_id");
var reconciled = oldSnapshot.join(newSnapshot, JoinType.FULL_OUTER, "record_id");
```

- concat is vertical and requires the same ordered column names and exact logical types.
- INNER, LEFT, RIGHT, and FULL_OUTER joins support one or multiple identically named keys.
- Null join keys do not match (SQL-style semantics); unmatched rows are retained according to the join type.
- INNER/LEFT/FULL_OUTER results are left-major; RIGHT results are right-major. FULL_OUTER appends unmatched right rows in right input order.
- Key columns appear once. Conflicting right-side non-key names receive a _right suffix, with a numeric suffix if needed.
- Joins preserve source column types and represent missing-side values as null.

## JDK and representation strategy

The project targets JDK 28. In the current JDK 28 early-access specification, Valhalla value objects (JEP 401) are a preview feature. We should experiment with them only behind an explicit opt-in build/profile and keep the default artifacts free of preview flags until the feature is finalized. Good candidates include immutable group-key tuples, compact shape/stride descriptors, and numeric metadata. Adoption requires benchmarks showing lower allocation or better locality, plus compatibility tests. Public API contracts must not depend on preview-only representations. The current implementation therefore uses ordinary Java types and explicit primitive column storage.

## Scope and semantics

This is an eager in-memory foundation, not a claim of full pandas compatibility. Index semantics, CSV/Parquet/Arrow adapters, chunked/streaming execution, and Tensor interop remain separately testable extensions. The core stays small and independently installable.


## Column selection benchmarks

The JMH suite compares the current typed-accessor implementation of
`takeNullable()` and `takeCoalesced()` with a benchmark-only reproduction
of the previous boxed `getObject()` copy path. Inputs and index vectors are
prepared in trial setup and excluded from timed methods. The matrix varies
column size (10k/1m), null density (0%/25%), and storage type
(INT64/FLOAT64/DECIMAL/BOOLEAN). The same source is used on both sides of the
coalesced selection so the benchmark isolates selection/copy cost rather than
join-key construction or matching.

Run the benchmark:

```bash
./gradlew :engine:data:aljabr-dataframe:jmh \
  -Pjmh.include=ColumnSelectionBenchmark
```

Capture allocation and GC data:

```bash
./gradlew :engine:data:aljabr-dataframe:jmh \
  -Pjmh.include=ColumnSelectionBenchmark \
  -Pjmh.prof=gc
```

Use a focused parameter set when iterating, for example:

```bash
./gradlew :engine:data:aljabr-dataframe:jmh \
  -Pjmh.include=ColumnSelectionBenchmark \
  -Pjmh.params=rowCount=1000000,nullPercent=25,columnType=INT64
```

The benchmark records a comparison baseline but makes no speedup claim until
runs are collected on representative hardware. The boxed implementation is
kept only in benchmark source and is not part of the runtime API.

## Grouped aggregation benchmarks

The JMH suite compares a combined scalar aggregation with the equivalent
individual grouped operations. The DataFrame and grouped view are created in
trial setup, outside the timed methods, so the comparison isolates aggregation
work rather than input construction or group formation.

Run the full parameter matrix:

```bash
./gradlew :engine:data:aljabr-dataframe:jmh \
  -Pjmh.include=GroupedAggregationBenchmark
```

The matrix varies row count (10k/100k), group cardinality (10/1k), numeric
storage (INT64/FLOAT64), and null density (0%/25%). To capture allocation data:

```bash
./gradlew :engine:data:aljabr-dataframe:jmh \
  -Pjmh.include=GroupedAggregationBenchmark \
  -Pjmh.prof=gc
```

For a focused run, pass JMH parameters through `-Pjmh.params`, for example
`-Pjmh.params=rowCount=100000,groupCount=1000,valueType=FLOAT64,nullPercent=25`.
The benchmark reports measurements only; no performance claim or regression
threshold is encoded until representative runs have been collected on target
hardware.


### Series expression benchmarks

The JMH suite measures nullable BOOLEAN conjunction/disjunction, primitive
numeric arithmetic, and numeric comparison kernels. Inputs are built in trial setup and excluded from timed
methods. The matrix varies input size (10k/1m) and null density (0%/25%/50%). Inputs are
prepared once per trial; benchmark methods consume results through JMH's
Blackhole. INT64 and FLOAT64 kernels use package-private primitive accessors
rather than boxing each row through the public object accessor. DECIMAL keeps
its exact BigDecimal arithmetic semantics.

Run the focused benchmark:

```bash
./gradlew :engine:data:aljabr-dataframe:jmh \
  -Pjmh.include=SeriesExpressionBenchmark
```

Capture allocation data with:

```bash
./gradlew :engine:data:aljabr-dataframe:jmh \
  -Pjmh.include=SeriesExpressionBenchmark \
  -Pjmh.prof=gc
```

The benchmark provides a repeatable measurement point; it does not assert a
performance threshold or imply a measured speedup.


## Join planning and materialization benchmarks

The JMH suite separates three costs: row-selection planning, typed column
materialization from precomputed selections, and the end-to-end public LEFT
join. The planning comparison keeps key lookup and iteration semantics the
same while comparing boxed `List<Integer>` row indexes with primitive buffers.
Trial setup constructs the input frames and materialization selections outside
the timed methods. The matrix varies input size (10k/50k rows) and duplicate
factor (1/4), which controls output cardinality. Results are consumed through
JMH's Blackhole; no speedup is assumed in advance.

```bash
./gradlew :engine:data:aljabr-dataframe:jmh -Pjmh.include=JoinBenchmark
```

Capture allocation data:

```bash
./gradlew :engine:data:aljabr-dataframe:jmh \\
  -Pjmh.include=JoinBenchmark -Pjmh.prof=gc
```

For a focused run:

```bash
./gradlew :engine:data:aljabr-dataframe:jmh \\
  -Pjmh.include=JoinBenchmark \\
  -Pjmh.params=rowCount=50000,duplicateFactor=4
```

The planning methods are benchmark-only algorithm baselines, not alternate
runtime implementations. The materialization method excludes join planning,
and the end-to-end method includes both. Compare all three before attributing
an end-to-end change to one stage.
