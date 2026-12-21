package tech.kayys.aljabr.backend.cpu;

import java.util.Arrays;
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
 * Compares F32 and F64 online weighted-value accumulation using identical F32
 * source values.
 *
 * <p>The F64 candidate promotes each source value during the measured loop,
 * rather than using a pre-converted double array. This captures the conversion
 * and wider-accumulator costs relevant when comparing rank-2 and rank-4 CPU
 * attention. It intentionally isolates the accumulation recurrence: score
 * computation, exponentials, tensor allocation, and MemorySegment access are
 * outside the measurement.</p>
 */
@State(Scope.Thread)
@BenchmarkMode(Mode.Throughput)
@OutputTimeUnit(TimeUnit.SECONDS)
@Warmup(iterations = 5, time = 1)
@Measurement(iterations = 8, time = 1)
@Fork(2)
public class CpuAttentionAccumulationPrecisionBenchmark {

    @Param({"64", "80", "96", "128"})
    public int headDimension;

    @Param({"64", "256", "1024"})
    public int keyCount;

    private float[] values;
    private double[] previousScales;
    private double[] currentScales;
    private float[] f32Accumulator;
    private double[] f64Accumulator;

    @Setup(Level.Trial)
    public void setUp() {
        values = new float[Math.multiplyExact(keyCount, headDimension)];
        previousScales = new double[keyCount];
        currentScales = new double[keyCount];

        for (int key = 0; key < keyCount; key++) {
            previousScales[key] = 0.997d + (key % 3) * 0.001d;
            currentScales[key] = 0.001d + (key % 5) * 0.0001d;
            for (int d = 0; d < headDimension; d++) {
                values[key * headDimension + d] =
                        (float) Math.sin((key + 1) * (d + 1) * 0.013);
            }
        }

        f32Accumulator = new float[headDimension];
        f64Accumulator = new double[headDimension];
    }

    @Setup(Level.Invocation)
    public void resetAccumulators() {
        Arrays.fill(f32Accumulator, 0f);
        Arrays.fill(f64Accumulator, 0d);
    }

    /**
     * Models F32 weighted-value state, including F32 scale rounding and
     * arithmetic at every key update.
     */
    @Benchmark
    public double f32WeightedValueAccumulation() {
        for (int key = 0; key < keyCount; key++) {
            float previous = (float) previousScales[key];
            float current = (float) currentScales[key];
            int offset = key * headDimension;
            for (int d = 0; d < headDimension; d++) {
                f32Accumulator[d] = f32Accumulator[d] * previous
                        + current * values[offset + d];
            }
        }
        return checksum(f32Accumulator);
    }

    /**
     * Models F64 weighted-value state while promoting the same F32 source
     * values inside the measured recurrence.
     */
    @Benchmark
    public double f64WeightedValueAccumulation() {
        for (int key = 0; key < keyCount; key++) {
            double previous = previousScales[key];
            double current = currentScales[key];
            int offset = key * headDimension;
            for (int d = 0; d < headDimension; d++) {
                f64Accumulator[d] = f64Accumulator[d] * previous
                        + current * (double) values[offset + d];
            }
        }
        return checksum(f64Accumulator);
    }

    private static double checksum(float[] values) {
        double sum = 0d;
        for (float value : values) {
            sum += value;
        }
        return sum;
    }

    private static double checksum(double[] values) {
        double sum = 0d;
        for (double value : values) {
            sum += value;
        }
        return sum;
    }
}
