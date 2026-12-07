# JDK 28 numerical and linear-algebra readiness audit

**Audit baseline:** JDK 25  
**Scope:** `plugins/ml/aljabr-numerics` and `plugins/ml/aljabr-linear-algebra`  
**Intent:** identify compatibility boundaries and evidence-based Valhalla candidates without introducing preview APIs.

## Findings

### Module boundaries and execution model

- `aljabr-numerics` is a dependency-light foundation with no tensor, model, native-runtime, or external math-library dependency.
- `aljabr-linear-algebra` exports `aljabr-numerics` because public decomposition APIs expose `Tolerance`; its implementation is documented as dense double-precision CPU reference code.
- Neither module is included in the root build's `usesVectorApi` module set. Their build files do not add `jdk.incubator.vector` compiler or runtime flags.
- Neither module declares an FFM/native dependency or owns a native memory boundary. Keep these modules portable; any future accelerated/native implementation belongs behind an optional provider or adapter, not in the numerical contracts.
- The root build currently adds `--enable-native-access=ALL-UNNAMED` to every `Test` and `JavaExec` task. That is broader than these two modules require. A separate repository-wide build audit should scope native access to tasks/modules that actually cross an FFM boundary; this audit does not change that cross-cutting build behavior.

### Valhalla/value-object candidates

The current code already uses records for several small immutable values:

| Type | Current representation | Assessment |
| --- | --- | --- |
| `Tolerance` | Two-double record | Already expresses value semantics cleanly. Keep as a record; only evaluate a future value-class form if allocation profiling demonstrates a meaningful hot-path cost. |
| `Eigenvalue`, `ComplexEigenvalue` | Two-double records | Good semantic value types, but no evidence currently justifies a preview-dependent representation. |
| `ConditionNumberEstimate`, `IterativeRefinementOutcome`, `LeastSquaresResult` | Records containing references and diagnostics | Preserve ordinary records. They are result/API objects, not primitive hot-loop state. |
| `RealSchurShift` | Final immutable class containing four doubles | A possible future experiment because it is a compact scalar descriptor. First measure construction frequency, escape behavior, and allocation cost in Schur iteration. |
| `SchurPermutation.Result` | Record containing matrices and a defensive-copy `int[]` | Not a value-class candidate: it owns/references aggregate state and enforces defensive array semantics. |
| `Matrix`, `Vector`, `StableNorm` | Reference classes with array or mutable accumulator state | Keep as reference types. Their storage, identity, and mutation/ownership semantics are not suitable for wholesale flattening. |

No value-class conversion is recommended by this audit. Records already provide clear value semantics for the scalar result types, and no JMH allocation evidence was gathered for a proposed replacement.

## JDK 28 readiness policy

1. Keep JDK 25 as the supported build and CI baseline.
2. Do not add Valhalla preview flags to the default build, published artifacts, or public API.
3. Keep the pure-Java numerical reference implementations usable without Vector API or FFM module flags.
4. If an accelerated implementation is later introduced, isolate it as an optional implementation and retain the reference implementation as the correctness oracle.
5. Revisit value-class experiments only after the target JDK, Gradle wrapper, plugins, and CI support the required feature without destabilizing the baseline, and after representative JMH measurements demonstrate a benefit.
6. Do not convert matrices, vectors, decomposition outputs with aggregate state, buffers, or resource/lifecycle objects merely because value classes become available.

## Validation and limitations

- Inspected the root Gradle JDK toolchain and Vector API module allowlist, the two module build files and READMEs, and representative numerical/value-type implementations.
- This is a source/configuration audit only. No Gradle build, tests, JMH benchmarks, JDK 28 preview compilation, or allocation profiling was run.
- The root build's broad native-access task configuration is recorded as a separate follow-up; it is intentionally not changed as part of this focused audit.
