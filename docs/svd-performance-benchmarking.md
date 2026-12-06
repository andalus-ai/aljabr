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

## Benchmark downstream operations

The SVD benchmark also measures `solve`, `solveVector`, and `pseudoInverse`.
Their factorization is prepared once during JMH trial setup, so these benchmarks
isolate the downstream operation. `solve` measures the public multi-RHS
least-squares API, including residual diagnostics; `solveVector` measures the
single-vector API without materializing matrix residual diagnostics. The
`rhsCount` parameter runs multi-RHS solve with 1, 4, and 16 right-hand sides.
These are not factorization-plus-solve measurements.

Run all SVD operations with:

```bash
./gradlew :plugins:ml:aljabr-linear-algebra:jmh \\
  -Pjmh.include=SingularValueDecompositionBenchmark
```

JMH reports each benchmark method separately (`factor`, `solve`, `solveVector`,
and `pseudoInverse`). Compare methods only within matching shape, dimension,
spectrum, RHS count for `solve`, JDK, and machine configurations. The
setup-time factorization is excluded from all downstream-operation measurements.
Because RHS count is a parameter of the solve-specific state, the other three
methods do not incur duplicate runs for each RHS count.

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
- `rank-deficient`: a zero tail in the prescribed spectrum.

The controlled profiles are constructed as `Q * diag(sigma) * P^T`, with
orthonormal columns in Q and P. Consequently, the nonzero singular values are
known by construction (up to floating-point rounding), unlike a profile made
by scaling the columns of a random matrix. Matrix construction is performed
once per JMH trial and is excluded from the measured factorization.

For `rank-deficient`, the zero tail describes the target spectrum before the
matrix is assembled. The floating-point products and sums used to form the
dense matrix can introduce roundoff-scale residual singular values, so the
factorized matrix need not be exactly rank-deficient in machine arithmetic.
Interpret numerical rank using the decomposition's rank tolerance rather than
requiring every computed tail value to be exactly zero. Treat this profile as
a workload for rank-deficient inputs, not as an exact-zero assertion at every
matrix dimension.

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

## Save machine-readable results

The Gradle task can pass JMH's result format and output-file options through
these properties:

```bash
./gradlew :plugins:ml:aljabr-linear-algebra:jmh \
  -Pjmh.include=SingularValueDecompositionBenchmark \
  -Pjmh.prof=gc \
  -Pjmh.result=json \
  -Pjmh.output=build/svd-baseline.json
```

JMH writes the JSON result to the requested path. Keep the result file with
the commit SHA and the environment metadata listed above. Use a distinct
output filename for each run so a new measurement does not overwrite the
baseline. JSON results make it possible to compare benchmark parameters and
primary/secondary metrics without scraping console output.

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
