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
 * Measures dense LU factorization separately from vector and matrix solves.
 *
 * <p>Inputs are deterministic, diagonally dominant matrices. Matrix and
 * right-hand-side construction, as well as the reusable factorization for
 * solve-only measurements, happen outside the measured operations. The
 * factorization benchmark consumes a checksum of U's diagonal to prevent
 * dead-code elimination. Run with
 * {@code ./gradlew :plugins:ml:aljabr-linear-algebra:jmh -Pjmh.include=LUFactorizationBenchmark}.</p>
 */
@State(Scope.Thread)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MICROSECONDS)
@Warmup(iterations = 3, time = 1)
@Measurement(iterations = 5, time = 1)
@Fork(1)
public class LUFactorizationBenchmark {
    @Param({"32", "128", "512"})
    public int size;

    @Param({"1", "8"})
    public int rightHandSides;

    private Matrix matrix;
    private Vector vectorRightHandSide;
    private Matrix matrixRightHandSides;
    private LUDecomposition factorization;

    @Setup(Level.Trial)
    public void setUp() {
        double[][] values = new double[size][size];
        double[][] rhsValues = new double[size][rightHandSides];
        SplittableRandom random = new SplittableRandom(0x4c55424cL);

        for (int row = 0; row < size; row++) {
            double offDiagonalMagnitude = 0.0;
            for (int column = 0; column < size; column++) {
                if (row == column) continue;
                double value = random.nextDouble(-0.25, 0.25);
                values[row][column] = value;
                offDiagonalMagnitude += Math.abs(value);
            }
            values[row][row] = offDiagonalMagnitude + 1.0;
            for (int column = 0; column < rightHandSides; column++) {
                rhsValues[row][column] = random.nextDouble(-1.0, 1.0);
            }
        }

        matrix = Matrix.of(values);
        matrixRightHandSides = Matrix.of(rhsValues);
        double[] vectorValues = new double[size];
        for (int row = 0; row < size; row++) {
            vectorValues[row] = rhsValues[row][0];
        }
        vectorRightHandSide = Vector.of(vectorValues);
        factorization = LUDecomposition.factor(matrix);
    }

    @Benchmark
    public double factorization() {
        return diagonalChecksum(LUDecomposition.factor(matrix).upperFactor());
    }

    @Benchmark
    public double factorAndSolveVector() {
        LUDecomposition decomposition = LUDecomposition.factor(matrix);
        return vectorChecksum(decomposition.solve(vectorRightHandSide));
    }

    @Benchmark
    public double solveVector() {
        return vectorChecksum(factorization.solve(vectorRightHandSide));
    }

    @Benchmark
    public double solveMultipleRightHandSides() {
        return matrixChecksum(factorization.solve(matrixRightHandSides));
    }

    @Benchmark
    public double solveTransposeMultipleRightHandSides() {
        return matrixChecksum(factorization.solveTranspose(matrixRightHandSides));
    }

    private static double diagonalChecksum(Matrix upper) {
        double checksum = 0.0;
        for (int i = 0; i < upper.rows(); i++) {
            checksum = Math.fma(i + 1.0, upper.get(i, i), checksum);
        }
        return checksum;
    }

    private static double vectorChecksum(Vector vector) {
        double checksum = 0.0;
        for (int i = 0; i < vector.size(); i++) {
            checksum = Math.fma(i + 1.0, vector.get(i), checksum);
        }
        return checksum;
    }

    private static double matrixChecksum(Matrix matrix) {
        double checksum = 0.0;
        for (int row = 0; row < matrix.rows(); row++) {
            for (int column = 0; column < matrix.columns(); column++) {
                checksum = Math.fma(row + column + 1.0, matrix.get(row, column), checksum);
            }
        }
        return checksum;
    }
}
