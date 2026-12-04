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
  -Pjmh.params=shape=tall,dimension=64,spectrum=ill-conditioned
```

The benchmark includes four input profiles:

- `random`: dense random entries; no prescribed spectrum.
- `graded`: a prescribed geometric singular-value decay from 1 to 1e-8.
- `ill-conditioned`: a prescribed geometric singular-value decay from 1 to 1e-12.
- `rank-deficient`: an exactly zero tail in the prescribed spectrum.

The controlled profiles are constructed as `Q * diag(sigma) * P^T`, with
orthonormal columns in Q and P. Consequently, the nonzero singular values are
known by construction (up to floating-point rounding), unlike a profile made
by scaling the columns of a random matrix. Matrix construction is performed
once per JMH trial and is excluded from the measured factorization.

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
   random, graded, ill-conditioned, and rank-deficient inputs.
2. Profile before changing the algorithm. Separate time in Jacobi pair
   reductions, column rotations, sorting, and result materialization.
3. Preserve reconstruction error, orthogonality, rank behavior, and
   convergence across the existing regression suite.
4. Compare one change at a time against the same JDK, machine, parameters,
   and JMH settings.

Do not introduce QR preconditioning, blocked Jacobi, or a new memory layout
solely from theoretical operation counts. Require repeatable benchmark gains
and unchanged numerical invariants first.
