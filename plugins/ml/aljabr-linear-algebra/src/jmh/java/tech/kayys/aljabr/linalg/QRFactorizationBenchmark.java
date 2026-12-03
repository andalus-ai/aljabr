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
 * Measures dense Householder QR against rank-revealing column-pivoted QR.
 *
 * <p>Matrix construction is outside the measured operation. Both methods
 * factor the same deterministic tall matrix; the graded-column case helps
 * expose the additional pivot-search and trailing-norm cost when column
 * magnitudes differ. Each benchmark consumes a checksum of the computed
 * R diagonal so the measured factorization contributes to the result. Run
 * with {@code ./gradlew :plugins:ml:aljabr-linear-algebra:jmh}.</p>
 */
@State(Scope.Thread)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MICROSECONDS)
@Warmup(iterations = 3, time = 1)
@Measurement(iterations = 5, time = 1)
@Fork(1)
public class QRFactorizationBenchmark {
    @Param({"256", "1024"})
    public int rows;

    @Param({"32", "128"})
    public int columns;

    @Param({"uniform", "graded"})
    public String columnProfile;

    private Matrix matrix;

    @Setup(Level.Trial)
    public void setUp() {
        double[][] values = new double[rows][columns];
        SplittableRandom random = new SplittableRandom(0x51524cL);
        for (int column = 0; column < columns; column++) {
            double scale = "graded".equals(columnProfile)
                    ? 1.0 / (1.0 + column)
                    : 1.0;
            for (int row = 0; row < rows; row++) {
                values[row][column] = random.nextDouble(-1.0, 1.0) * scale;
            }
        }
        matrix = Matrix.of(values);
    }

    @Benchmark
    public double householderQr() {
        return diagonalChecksum(QRDecomposition.factor(matrix).r());
    }

    @Benchmark
    public double columnPivotedQr() {
        return diagonalChecksum(PivotedQRDecomposition.factor(matrix).r());
    }

    private static double diagonalChecksum(Matrix upper) {
        double checksum = 0.0;
        for (int i = 0; i < upper.rows(); i++) {
            checksum = Math.fma(i + 1.0, upper.get(i, i), checksum);
        }
        return checksum;
    }
}
