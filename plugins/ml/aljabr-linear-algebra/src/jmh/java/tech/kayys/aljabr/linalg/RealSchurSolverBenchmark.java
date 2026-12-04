package tech.kayys.aljabr.linalg;

import java.util.SplittableRandom;
import java.util.concurrent.TimeUnit;

import org.openjdk.jmh.annotations.Benchmark;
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

/**
 * Measures the complete real Schur solver on deterministic dense and
 * upper-Hessenberg inputs. Matrix generation and a convergence preflight run
 * outside the measured operation.
 *
 * <p>Run with
 * {@code ./gradlew :plugins:ml:aljabr-linear-algebra:jmh -Pjmh.include=RealSchurSolverBenchmark}.</p>
 */
@State(Scope.Thread)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MILLISECONDS)
@Warmup(iterations = 3, time = 1)
@Measurement(iterations = 5, time = 1)
@Fork(1)
public class RealSchurSolverBenchmark {
    @Param({"32", "64", "96"})
    public int size;

    @Param({"dense", "hessenberg"})
    public String matrixProfile;

    private Matrix matrix;
    private int iterationBudget;

    @Setup(Level.Trial)
    public void setUp() {
        double[][] values = new double[size][size];
        SplittableRandom random = new SplittableRandom(0x53434855524cL + size);
        for (int row = 0; row < size; row++) {
            int firstColumn = "hessenberg".equals(matrixProfile) ? row - 1 : 0;
            for (int column = Math.max(0, firstColumn); column < size; column++) {
                values[row][column] = random.nextDouble(-1.0, 1.0);
            }
        }
        matrix = Matrix.of(values);
        iterationBudget = Math.max(5_000, 500 * size);

        RealSchurSolver.Result preflight =
                RealSchurSolver.decompose(matrix, iterationBudget, 1.0e-13);
        if (!preflight.converged()) {
            throw new IllegalStateException("benchmark input did not converge during setup: "
                    + matrixProfile + ", n=" + size);
        }
    }

    @Benchmark
    public double realSchurDecomposition() {
        RealSchurSolver.Result result =
                RealSchurSolver.decompose(matrix, iterationBudget, 1.0e-13);
        if (!result.converged()) {
            throw new IllegalStateException("real Schur benchmark iteration did not converge");
        }
        return checksum(result.schur()) + result.residualNorm()
                + result.orthogonalityError() + result.iterations();
    }

    private static double checksum(Matrix matrix) {
        double checksum = 0.0;
        for (int row = 0; row < matrix.rows(); row++) {
            checksum = Math.fma(row + 1.0, matrix.get(row, row), checksum);
            if (row + 1 < matrix.rows()) {
                checksum = Math.fma(row + 0.5, matrix.get(row + 1, row), checksum);
            }
        }
        return checksum;
    }
}
