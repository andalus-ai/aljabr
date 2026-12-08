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
- The repository-wide native-access setting was removed in PR #2153. The root build now grants `--enable-native-access=ALL-UNNAMED` only to the Metal backend, CUDA kernel bindings, GGUF native converter/bridge, and llama.cpp FFM adapter modules, whose code uses restricted FFM linker/library lookup APIs.
- Consumer-task audit: `:engine:gguf:aljabr-gguf-java` has the Metal provider on its test runtime classpath, but its current tests exercise provider discovery metadata, fixture-based method-handle binding, or the explicit Metal-disabled path; they do not initialize the real Metal binding. No extra native-access grant is justified for that test task today. If a future integration test initializes Metal (or invokes another restricted native provider), grant native access to that specific test/executable JVM rather than restoring a repository-wide flag.
- `:engine:gguf:aljabr-gguf-converter-java` is the pure-Java conversion module and is distinct from `:engine:gguf:aljabr-gguf-converter`, which owns the native FFM bridge and remains in the native-access allowlist.
- Native access is a process-level runtime permission. Applications launched outside these Gradle subproject tasks must still opt in when they load and initialize a restricted FFM provider; the subproject task allowlist does not automatically configure downstream application launchers.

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
