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
 * Establishes a reproducible baseline for the one-sided Jacobi SVD.
 *
 * <p>Input generation is performed once per trial and excluded from the
 * measured operation. The shape and spectrum parameters cover tall, wide,
 * and square matrices with ordinary, graded, and rank-deficient columns.
 * Run with {@code ./gradlew :plugins:ml:aljabr-linear-algebra:jmh -Pjmh.includes=SingularValueDecompositionBenchmark}.</p>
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

    @Param({"random", "graded", "rank-deficient"})
    public String spectrum;

    private Matrix matrix;

    @Setup(Level.Trial)
    public void setUp() {
        int rows = "wide".equals(shape) ? dimension : dimension * 2;
        int columns = "tall".equals(shape) ? dimension
                : "wide".equals(shape) ? dimension * 2 : dimension;
        if ("square".equals(shape)) rows = columns = dimension;

        double[][] values = new double[rows][columns];
        SplittableRandom random = new SplittableRandom(0x5356444a4d48L);
        int independentColumns = Math.max(1, columns / 2);
        double[][] independent = new double[rows][independentColumns];
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < independentColumns; column++) {
                independent[row][column] = random.nextDouble(-1.0, 1.0);
            }
        }

        for (int column = 0; column < columns; column++) {
            double scale = "graded".equals(spectrum)
                    ? 1.0 / (1.0 + column)
                    : 1.0;
            for (int row = 0; row < rows; row++) {
                double value = "rank-deficient".equals(spectrum)
                        ? independent[row][column % independentColumns]
                        : random.nextDouble(-1.0, 1.0);
                values[row][column] = value * scale;
            }
        }
        matrix = Matrix.of(values);
    }

    @Benchmark
    public int factor() {
        return SingularValueDecomposition.factor(matrix).singularValues().length;
    }
}
