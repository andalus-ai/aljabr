package tech.kayys.aljabr.linalg;

import java.util.SplittableRandom;
import java.util.concurrent.TimeUnit;

import org.openjdk.jmh.annotations.Benchmark;
import org.openjdk.jmh.annotations.AuxCounters;
import org.openjdk.jmh.annotations.BenchmarkMode;
import org.openjdk.jmh.annotations.Fork;
import org.openjdk.jmh.annotations.Level;
import org.openjdk.jmh.annotations.Measurement;
import org.openjdk.jmh.annotations.Mode;
import org.openjdk.jmh.annotations.OutputTimeUnit;
import org.openjdk.jmh.annotations.Param;
import org.openjdk.jmh.annotations.Scope;
import org.openjdk.jmh.annotations.Setup;
import org.openjdk.jmh.annotations.State;
import org.openjdk.jmh.annotations.Warmup;
import org.openjdk.jmh.infra.Blackhole;

/**
 * Reproducible baseline for the one-sided Jacobi SVD.
 *
 * <p>Controlled profiles are generated as Q * diag(sigma) * P^T, where Q
 * and P have orthonormal columns. This makes the requested spectrum explicit
 * instead of relying on column scaling as a proxy for singular values.</p>
 */
@State(Scope.Thread)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MILLISECONDS)
@Warmup(iterations = 3, time = 1)
@Measurement(iterations = 5, time = 1)
@Fork(1)
public class SingularValueDecompositionBenchmark {
    @Param({"tall", "wide", "square"})
    public String shape;

    @Param({"64", "256"})
    public int dimension;

    @Param({"random", "graded", "ill-conditioned", "rank-deficient"})
    public String spectrum;

    private Matrix matrix;
    private Vector rightHandSide;
    private SingularValueDecomposition decomposition;

    @Setup(Level.Trial)
    public void setUp() {
        int rows = "wide".equals(shape) ? dimension : dimension * 2;
        int columns = "tall".equals(shape) ? dimension
                : "wide".equals(shape) ? dimension * 2 : dimension;
        if ("square".equals(shape)) {
            rows = columns = dimension;
        }

        SplittableRandom random = new SplittableRandom(0x5356444a4d48L);
        matrix = "random".equals(spectrum)
                ? randomMatrix(rows, columns, random)
                : prescribedSpectrumMatrix(rows, columns, random, spectrum);
        double[] vectorValues = new double[rows];
        SplittableRandom vectorRandom = new SplittableRandom(0x535644564543L);
        for (int row = 0; row < rows; row++) {
            vectorValues[row] = vectorRandom.nextDouble(-1.0, 1.0);
        }
        rightHandSide = Vector.of(vectorValues);
        // Pre-factor once for solve/pseudoinverse benchmarks so those methods
        // measure the downstream operation rather than repeating factorization.
        decomposition = SingularValueDecomposition.factor(matrix);
    }

    private static Matrix randomMatrix(int rows, int columns, SplittableRandom random) {
        double[][] values = new double[rows][columns];
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < columns; column++) {
                values[row][column] = random.nextDouble(-1.0, 1.0);
            }
        }
        return Matrix.of(values);
    }

    private static Matrix prescribedSpectrumMatrix(
            int rows, int columns, SplittableRandom random, String profile) {
        int rankDimension = Math.min(rows, columns);
        double[][] left = orthonormalColumns(rows, rankDimension, random);
        double[][] right = orthonormalColumns(columns, rankDimension, random);
        double[] singularValues = new double[rankDimension];

        int nonZeroCount = "rank-deficient".equals(profile)
                ? Math.max(1, rankDimension * 3 / 4)
                : rankDimension;
        double smallest = "ill-conditioned".equals(profile) ? 1.0e-12 : 1.0e-8;
        for (int i = 0; i < rankDimension; i++) {
            if (i >= nonZeroCount) {
                singularValues[i] = 0.0;
            } else if ("rank-deficient".equals(profile)) {
                singularValues[i] = 1.0 - 0.5 * i / Math.max(1, nonZeroCount - 1);
            } else {
                double exponent = (double) i / Math.max(1, rankDimension - 1);
                singularValues[i] = Math.pow(smallest, exponent);
            }
        }

        double[][] values = new double[rows][columns];
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < columns; column++) {
                double value = 0.0;
                for (int k = 0; k < rankDimension; k++) {
                    value = Math.fma(left[row][k] * singularValues[k],
                            right[column][k], value);
                }
                values[row][column] = value;
            }
        }
        return Matrix.of(values);
    }

    /**
     * Builds a matrix with orthonormal columns using twice-reorthogonalized
     * modified Gram-Schmidt. The dimensions used here are small benchmark
     * setup data and are excluded from the measured operation.
     */
    private static double[][] orthonormalColumns(
            int rows, int columns, SplittableRandom random) {
        double[][] result = new double[rows][columns];
        for (int column = 0; column < columns; column++) {
            for (int row = 0; row < rows; row++) {
                result[row][column] = random.nextDouble(-1.0, 1.0);
            }
            for (int pass = 0; pass < 2; pass++) {
                for (int previous = 0; previous < column; previous++) {
                    double projection = 0.0;
                    for (int row = 0; row < rows; row++) {
                        projection = Math.fma(
                                result[row][previous], result[row][column], projection);
                    }
                    for (int row = 0; row < rows; row++) {
                        result[row][column] = Math.fma(
                                -projection, result[row][previous], result[row][column]);
                    }
                }
            }
            double norm = 0.0;
            for (int row = 0; row < rows; row++) {
                norm = Math.hypot(norm, result[row][column]);
            }
            if (!(norm > 0.0)) {
                throw new IllegalStateException("failed to construct benchmark orthogonal factor");
            }
            for (int row = 0; row < rows; row++) {
                result[row][column] /= norm;
            }
        }
        return result;
    }

    @Benchmark
    public void factor(Blackhole blackhole) {
        blackhole.consume(SingularValueDecomposition.factor(matrix));
    }

    /**
     * Diagnostic companion to {@link #factor(Blackhole)}. The auxiliary
     * counters expose average Jacobi sweep and final-correlation behavior
     * without changing the production decomposition API or the primary
     * throughput benchmark.
     */
    @Benchmark
    public void factorWithDiagnostics(FactorizationCounters counters, Blackhole blackhole) {
        SingularValueDecomposition result = SingularValueDecomposition.factor(matrix);
        counters.factorizations++;
        counters.sweeps += result.sweeps();
        counters.finalMaxCorrelation += result.finalMaxCorrelation();
        blackhole.consume(result);
    }

    @State(Scope.Thread)
    @AuxCounters(AuxCounters.Type.EVENTS)
    public static class FactorizationCounters {
        public long factorizations;
        public long sweeps;
        public double finalMaxCorrelation;

        @Setup(Level.Iteration)
        public void reset() {
            factorizations = 0;
            sweeps = 0;
            finalMaxCorrelation = 0.0;
        }
    }

    /** Measures the public multi-RHS least-squares API on a precomputed factorization. */
    @Benchmark
    public void solve(SolveState solveState, Blackhole blackhole) {
        blackhole.consume(decomposition.solve(solveState.rightHandSides));
    }

    /**
     * Keeps RHS-count parameterization local to multi-RHS solve. Other
     * benchmark methods therefore run only once per matrix configuration.
     */
    @State(Scope.Thread)
    public static class SolveState {
        @Param({"1", "4", "16"})
        public int rhsCount;

        private Matrix rightHandSides;

        @Setup(Level.Trial)
        public void setUp(SingularValueDecompositionBenchmark benchmark) {
            int rows = "wide".equals(benchmark.shape) ? benchmark.dimension : benchmark.dimension * 2;
            if ("square".equals(benchmark.shape)) {
                rows = benchmark.dimension;
            }
            rightHandSides = randomMatrix(
                    rows, rhsCount, new SplittableRandom(0x535644524853L));
        }
    }

    /** Measures the single-vector least-squares API without matrix residual diagnostics. */
    @Benchmark
    public void solveVector(Blackhole blackhole) {
        blackhole.consume(decomposition.solve(rightHandSide));
    }

    /** Measures materialization of the tolerance-truncated Moore-Penrose inverse. */
    @Benchmark
    public void pseudoInverse(Blackhole blackhole) {
        blackhole.consume(decomposition.pseudoInverse());
    }
}
