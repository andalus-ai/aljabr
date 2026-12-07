# Java Compatibility and JDK Readiness

## Supported baseline

Aljabr's supported development, build, test and release baseline is **JDK 25**.

- Use JDK 25 as the Gradle daemon JVM in local development and CI.
- Use the JDK 25 Gradle Java toolchain for compilation, tests and Javadoc.
- Keep the Gradle Wrapper at the repository-pinned version. The current wrapper is Gradle 9.4.0.
- Keep CI, package publication and release verification on JDK 25.
- Optional native backends may require additional platform toolchains, but they do not change the Java baseline.

The Java toolchain is the authoritative project compiler/runtime selection. Do not assume that setting a toolchain also configures every external launcher, Native Image builder or separately spawned process; those must be configured and tested independently.

## Gradle and JDK 28

JDK 28 is a readiness target, **not a supported build JDK**.

The current Gradle compatibility matrix does not list Java 28 as supported for running Gradle or as a supported Java toolchain. Gradle 9.4.0 is the wrapper currently pinned here; do not move the wrapper or project toolchain to JDK 28 based on a local early-access build or a successful isolated experiment.

A JDK 28 upgrade is gated on all of the following:

1. A released Gradle version officially supports JDK 28 both as the Gradle runtime and as a Java toolchain.
2. Quarkus, Kotlin (if introduced), Native Image, test, publishing and other applied plugins explicitly support that Gradle/JDK combination.
3. The wrapper and plugin versions are upgraded together in a focused change.
4. CI validates compilation, tests, Javadoc, packaging/publication and supported native/backend paths on JDK 28.
5. The public compatibility documentation and developer setup are updated in the same release.

Until every gate passes, JDK 25 remains the required and supported version. Do not add a blocking JDK 28 CI lane or advertise JDK 28 support prematurely.

## Feature flags and API stability

- Do not enable Java preview features globally. If a future feature is evaluated, isolate it to the smallest experimental module and explicit test/runtime invocation; production artifacts and ordinary consumers must not inherit preview flags.
- The Vector API is an incubator module, not a preview feature. Keep `jdk.incubator.vector` compiler, test, Javadoc and runtime flags scoped to modules that actually use it.
- The Foreign Function & Memory API is finalized. Do not add preview flags for FFM; grant native access only to the processes that need it.
- A future JDK upgrade must re-audit incubator modules and native-access requirements rather than copying old JVM flags forward.

## Local and CI checks

Before changing the baseline, verify:

- `./gradlew --version` reports the intended Gradle version and daemon JVM.
- `java -version` and the selected toolchain resolve to JDK 25.
- CI setup actions use JDK 25 for verification and publishing.
- No global `--enable-preview` or global Vector API module injection has been reintroduced.
- Optional backend tests are run on their supported operating systems and hardware.

See the [Gradle compatibility matrix](https://docs.gradle.org/current/userguide/compatibility.html) and [Gradle toolchains guide](https://docs.gradle.org/current/userguide/toolchains.html) before proposing an upgrade.


## Valhalla and value-object experiments

Valhalla value objects are an optional experiment, not a reason to raise the JDK baseline or convert public APIs wholesale.

- Keep stable public APIs buildable on the JDK 25 baseline until a deliberate compatibility decision is made.
- Consider only small immutable metadata/value types where value semantics are already correct and allocation or throughput measurements justify the change.
- Do not convert tensors, buffers, storage handles, model instances, KV caches, execution contexts, streams, or lifecycle/concurrency objects merely because value objects become available.
- Preserve ordinary records where they already express the required semantics. Benchmark before introducing preview-dependent representations.
- Isolate preview-based experiments from the default build and published artifacts.

The current Gradle compatibility matrix lists support for running Gradle through JDK 27 and toolchains through JDK 27; JDK 28 is not listed as supported. Re-check the official matrix at upgrade time: https://docs.gradle.org/current/userguide/compatibility.html.
