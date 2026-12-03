# SVD performance benchmarking

Aljabr's dense SVD currently uses a one-sided Jacobi factorization. Keep
performance changes benchmark-driven: record the JDK, CPU, operating system,
commit, matrix shape, dimensions, spectrum profile, and JMH settings alongside
every result.

## Run the full linear-algebra benchmark suite

```bash
./gradlew :plugins:ml:aljabr-linear-algebra:jmh
```

## Focus on SVD

```bash
./gradlew :plugins:ml:aljabr-linear-algebra:jmh \
  -Pjmh.include=SingularValueDecompositionBenchmark
```

## Compare matrix shapes and spectrum profiles

```bash
./gradlew :plugins:ml:aljabr-linear-algebra:jmh \
  -Pjmh.include=SingularValueDecompositionBenchmark \
  -Pjmh.params=shape=tall,dimension=64,spectrum=random
```

The `jmh.params` property accepts comma-separated JMH parameter assignments.
Omit it to run the complete parameter matrix.

## Measure allocation pressure

```bash
./gradlew :plugins:ml:aljabr-linear-algebra:jmh \
  -Pjmh.include=SingularValueDecompositionBenchmark \
  -Pjmh.prof=gc
```

The GC profiler reports allocation and collection metrics alongside latency.
Use multiple forks and longer warmup/measurement windows for publishable
comparisons; the Gradle task's defaults are intended for a practical local
baseline, not a substitute for a controlled benchmark study.

## Optimization decision gates

1. Capture baseline latency and allocation rate for tall, wide, square,
   graded, and rank-deficient inputs.
2. Profile before changing the algorithm. Separate time in Jacobi pair
   reductions, column rotations, sorting, and result materialization.
3. Preserve reconstruction error, orthogonality, rank behavior, and
   convergence across the existing regression suite.
4. Compare one change at a time against the same JDK, machine, parameters,
   and JMH settings.

Do not introduce QR preconditioning, blocked Jacobi, or a new memory layout
solely from theoretical operation counts. Require repeatable benchmark gains
and unchanged numerical invariants first.
