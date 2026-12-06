# SDK Facade and Developer Experience Contract

**Status:** Proposed foundation contract  
**Target:** JDK 25; Java-first, independently consumable artifacts  
**Scope:** Public entry points, equivalent API styles, dependency minimization, tabular/dataframe capability

> This document defines the facade direction. It does not claim that the proposed facade or DataFrame API is implemented. Existing module APIs remain authoritative until a facade implementation and compatibility tests are merged.

## 1. Decision

Aljabr will provide a coherent SDK experience without forcing every user into one programming style or one dependency bundle.

The facade is a **thin entry point and composition layer**, not a second implementation of computation. It must delegate to canonical capability APIs. Every supported style must preserve the same validation, defaults, numerical semantics, ownership, diagnostics, execution behavior and exceptions.

The SDK must support:
- direct, explicit Java APIs;
- fluent composition;
- declarative/annotation-based conveniences where they genuinely reduce boilerplate;
- static imports and concise notebook/JShell usage;
- optional adapters for tabular, tensor, model and backend integrations.

No style may silently change computation semantics.

## 2. Artifact and dependency strategy

Do not publish one mandatory `aljabr-all` runtime. Keep capability artifacts independently consumable and make convenience dependencies opt-in.

Target shape (names are proposed; reconcile with existing artifact IDs before implementation):

| Layer | Responsibility | Dependency rule |
|---|---|---|
| `aljabr-sdk-api` | Stable facade contracts, capability handles and shared SDK metadata | Minimal; no backend, model catalogue or native runtime |
| `aljabr-numerics` | Precision, tolerance and scalar numerical primitives | Independent |
| `aljabr-linear-algebra` | Matrix/vector algorithms and decompositions | Exports Numerics where public signatures require it |
| `aljabr-tensor` | Tensor, dtype, shape, layout, storage and lifecycle | Does not depend on dense Linear Algebra |
| `aljabr-nn`, `aljabr-optim` | Neural and optimization computation | Depend only on required Tensor/NN contracts |
| `aljabr-dataframe` | Typed tabular/columnar data and relational-style operations | Independent of Tensor, NN and model runtimes |
| `aljabr-*-adapter` | Explicit interop between capability families | Optional, narrow dependencies |
| `aljabr-bom` | Version alignment only | Platform/BOM; no runtime aggregation |
| `aljabr-sdk-*` profiles | Optional convenience dependency sets | Explicit opt-in; never transitively pulled by minimal APIs |

A Gradle BOM aligns versions; it does not pull implementation modules. Convenience profiles may be published as separate starter/platform artifacts, but users must be able to depend on one capability without resolving unrelated modules.

### Dependency-minimization requirements

1. Use `api` only when a dependency's types occur in public signatures; otherwise use `implementation`.
2. Keep CPU reference execution separate from optional Vector API, FFM/native and accelerator providers.
3. Keep model families, format loaders, databases, plotting, notebook integrations and native libraries out of foundational SDK artifacts.
4. Avoid classpath scanning and mandatory reflection. Prefer explicit registration and `ServiceLoader` only at documented extension boundaries.
5. Publish Gradle module metadata and Maven POMs, then test clean external consumers for each profile.
6. Document that dependency minimization is achieved primarily through artifact/module boundaries. Do not promise automatic bytecode tree-shaking on the JVM; native-image reachability and application packaging are separate concerns.

## 3. Facade shape

The facade should expose capability-specific accessors rather than a god object containing every operation.

Illustrative API (names and signatures are not yet frozen):

```java
var la = Aljabr.linearAlgebra();
var decomposition = la.svd().factor(matrix);

var stats = Aljabr.statistics();
var summary = stats.describe(values);

var df = DataFrame.readCsv(path);
var grouped = df.groupBy("region").mean("revenue");
```

The facade delegates to the canonical public modules. It must not:
- duplicate algorithms or defaults;
- hide materialization, device transfers or copies;
- silently choose a different precision/tolerance policy;
- require Tensor for ordinary Matrix, statistics or DataFrame use;
- own inference scheduling, training workflows or application orchestration.

The initial facade implementation should be deliberately small: capability accessors and composition helpers only after the underlying APIs and artifact boundaries are verified. Avoid a global mutable singleton. Configuration and provider selection should be explicit and scoped.

## 4. Multiple styles, one semantic core

Support multiple idioms by adapting syntax to the same canonical operation objects.

| Style | Example shape | Intended audience |
|---|---|---|
| Explicit/traditional | `SvdResult result = SingularValueDecomposition.factor(matrix, options);` | Scientific and production code |
| Fluent | `matrix.svd().withTolerance(tolerance).factor();` | Composable application code |
| Facade | `Aljabr.linearAlgebra().svd().factor(matrix);` | Discoverability and quick starts |
| Declarative | `@Compute(backend = "cpu")` on supported boundaries | Repetitive integration/configuration only |
| Notebook/REPL | concise imports and scoped resource helpers | Exploration and education |

Equivalence is mandatory. Each style must route through the same implementation and policy objects. Conformance tests should compare outputs, diagnostics, exceptions, precision, resource ownership and backend selection across styles. Annotation processing must generate calls to canonical APIs rather than introduce a second execution path.

Do not add a style merely for symmetry. Explicit Java APIs remain the stable baseline; fluent and declarative layers are optional conveniences.

## 5. DataFrame / pandas-inspired tabular capability

Aljabr should provide a Java-native DataFrame API inspired by the useful data-manipulation model of pandas. This is not a promise of pandas API compatibility or a full Python pandas port.

The DataFrame capability belongs in an independently selectable artifact (proposed `aljabr-dataframe`). It must be useful without Tensor, NN, model execution or a GPU.

### Initial semantic model

- A DataFrame is a labeled collection of typed columns with a schema and row count.
- A Series is a typed, labeled one-dimensional column view/value abstraction.
- Support explicit dtypes, nullable values/missing-value semantics and deterministic column ordering.
- Keep row labels/index optional; do not force pandas-style index semantics into every workload.
- Define ownership, view/copy and mutation rules. Prefer immutable transformations or clearly scoped mutable builders; never make aliasing implicit.
- Support eager in-memory execution first, with a clean extension point for chunked/streaming and memory-mapped sources.
- Preserve type information and avoid converting every column to boxed Java objects.
- CSV/Parquet/Arrow connectors are optional adapters, not mandatory dependencies of the core DataFrame API.

### Initial API capability groups

| Group | Initial operations |
|---|---|
| Construction | From typed columns, rows, records and arrays; schema builder |
| Inspection | `head`, `tail`, `shape`, `columns`, `dtypes`, `describe`, null counts |
| Selection | Column selection, projection, filtering, sorting, slicing |
| Column operations | Rename, add, replace, drop, cast, derive |
| Aggregation | Count, sum, mean, min, max, variance, standard deviation, quantiles |
| Grouping | `groupBy` with explicit aggregate expressions |
| Combining | Join, concat, union, distinct, value counts |
| Missing data | Null detection, fill, drop, explicit policies |
| Interop | Explicit conversion adapters to/from arrays and Tensor |

Statistical definitions must be explicit: sample versus population variance, quantile interpolation, null exclusion/propagation, numeric overflow and type promotion. A `describe()` result must document its conventions.

Do not implement the entire pandas surface in the first release. Prioritize typed columns, selection, filtering, grouping, aggregation, joins and reliable missing-value behavior.

## 6. Relationship to existing capability modules

- Numerics and Linear Algebra remain usable independently.
- DataFrame may reuse scalar numerical semantics but must not depend on dense Linear Algebra for ordinary column operations.
- A future statistics module may accept Series/column views through a narrow adapter; the statistics implementation remains reusable on primitive arrays and other inputs.
- Tensor/DataFrame conversion belongs in an optional adapter with explicit copy, dtype and ownership behavior.
- Tafkir may consume DataFrame for data preparation, but dataset pipelines and training orchestration remain Tafkir responsibilities.
- Farabi may use DataFrame and statistical APIs; catalog, governance, provenance and reporting remain Farabi responsibilities.

## 7. Validation and acceptance criteria

Before calling the facade stable:

1. Inventory existing public classes and artifact IDs; map each concept to one canonical owner.
2. Demonstrate minimal Gradle and Maven consumers for Numerics-only, Linear-Algebra, Tensor+CPU, DataFrame-only and combined profiles.
3. Verify dependency reports contain no unrelated model, backend, native, database or serving artifacts.
4. Test each supported programming style against shared semantic conformance fixtures.
5. Test DataFrame schema, dtype promotion, null semantics, column ordering, view/copy behavior, overflow and deterministic aggregation.
6. Add API compatibility checks and publish module metadata/POM verification.
7. Provide runnable Java, JShell and JBang examples using published artifacts.
8. Document optional capabilities and their runtime prerequisites; do not imply that module presence means backend or algorithm validation.

## 8. Implementation sequence

1. Complete a source-based public API/artifact inventory; reconcile proposed names with existing modules.
2. Establish the minimal facade API artifact and capability-specific accessors without moving existing implementations.
3. Add external-consumer and dependency-profile tests.
4. Add equivalent-style conformance tests and examples.
5. Implement the DataFrame core as a separate capability, beginning with typed Series/columns and DataFrame schema.
6. Add optional CSV/Arrow/Parquet and Tensor adapters only after core semantics are stable.
7. Update the capability matrix with implemented, tested, validated and optimized states separately.
