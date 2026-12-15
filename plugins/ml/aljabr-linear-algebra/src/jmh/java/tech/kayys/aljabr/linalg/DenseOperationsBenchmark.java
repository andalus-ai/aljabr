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
 * Baseline benchmarks for foundational dense vector and matrix operations.
 *
 * <p>Inputs are deterministic and created outside measured methods. Results
 * are consumed through checksums to prevent dead-code elimination. Allocation
 * performed by the operation itself remains part of the measurement. Run with
 * {@code ./gradlew :plugins:ml:aljabr-linear-algebra:jmh
 * -Pjmh.include=DenseOperationsBenchmark}.</p>
 */
@State(Scope.Thread)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MICROSECONDS)
@Warmup(iterations = 3, time = 1)
@Measurement(iterations = 5, time = 1)
@Fork(1)
public class DenseOperationsBenchmark {
    @Param({"64", "256", "512"})
    public int size;

    private Vector leftVector;
    private Vector rightVector;
    private Matrix leftMatrix;
    private Matrix rightMatrix;

    @Setup(Level.Trial)
    public void setUp() {
        SplittableRandom random = new SplittableRandom(0x414c4a414252L);
        double[] left = new double[size];
        double[] right = new double[size];
        double[][] leftValues = new double[size][size];
        double[][] rightValues = new double[size][size];

        for (int i = 0; i < size; i++) {
            left[i] = random.nextDouble(-1.0, 1.0);
            right[i] = random.nextDouble(-1.0, 1.0);
            for (int j = 0; j < size; j++) {
                leftValues[i][j] = random.nextDouble(-1.0, 1.0);
                rightValues[i][j] = random.nextDouble(-1.0, 1.0);
            }
        }

        leftVector = Vector.of(left);
        rightVector = Vector.of(right);
        leftMatrix = Matrix.of(leftValues);
        rightMatrix = Matrix.of(rightValues);
    }

    @Benchmark
    public double vectorDot() {
        return leftVector.dot(rightVector);
    }

    @Benchmark
    public double vectorNorm2() {
        return leftVector.norm2();
    }

    @Benchmark
    public double matrixVectorMultiply() {
        return checksum(leftMatrix.multiply(rightVector));
    }

    @Benchmark
    public double matrixMultiply() {
        return checksum(leftMatrix.multiply(rightMatrix));
    }

    @Benchmark
    public double matrixTranspose() {
        return checksum(leftMatrix.transpose());
    }

    private static double checksum(Vector vector) {
        double result = 0.0;
        for (int i = 0; i < vector.size(); i++) {
            result = Math.fma(i + 1.0, vector.get(i), result);
        }
        return result;
    }

    private static double checksum(Matrix matrix) {
        double result = 0.0;
        for (int row = 0; row < matrix.rows(); row++) {
            for (int column = 0; column < matrix.columns(); column++) {
                result = Math.fma(row + column + 1.0, matrix.get(row, column), result);
            }
        }
        return result;
    }
}
