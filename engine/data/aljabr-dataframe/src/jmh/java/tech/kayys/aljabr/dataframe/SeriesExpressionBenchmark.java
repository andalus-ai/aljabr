package tech.kayys.aljabr.dataframe;

import java.util.BitSet;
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
import org.openjdk.jmh.infra.Blackhole;

/**
 * Measures nullable Boolean logic and numeric comparison expression kernels.
 * Input construction is performed once per trial and excluded from timed methods.
 *
 * <p>Run with
 * {@code ./gradlew :engine:data:aljabr-dataframe:jmh -Pjmh.include=SeriesExpressionBenchmark}.</p>
 */
@State(Scope.Thread)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MICROSECONDS)
@Warmup(iterations = 3, time = 1)
@Measurement(iterations = 5, time = 1)
@Fork(1)
public class SeriesExpressionBenchmark {
    @Param({"10000", "1000000"})
    public int size;

    @Param({"0", "25", "50"})
    public int nullPercent;

    @Param({"INT64", "FLOAT64"})
    public String numericType;

    private BooleanColumn leftBoolean;
    private BooleanColumn rightBoolean;
    private Series leftNumeric;
    private Series rightNumeric;

    @Setup(Level.Trial)
    public void setUp() {
        Boolean[] left = new Boolean[size];
        Boolean[] right = new Boolean[size];
        double[] leftValues = new double[size];
        double[] rightValues = new double[size];
        long[] leftIntegers = new long[size];
        long[] rightIntegers = new long[size];
        BitSet nulls = new BitSet(size);
        BitSet numericNulls = new BitSet(size);
        for (int i = 0; i < size; i++) {
            left[i] = (i & 1) == 0;
            right[i] = (i % 3) == 0;
            leftValues[i] = i * 0.25;
            rightValues[i] = i * 0.2;
            leftIntegers[i] = i * 3L;
            rightIntegers[i] = i * 2L + 1L;
            if (nullPercent > 0 && i % 100 < nullPercent) {
                left[i] = null;
                rightValues[i] = 0.0;
                nulls.set(i);
                numericNulls.set(i);
            }
        }
        for (int i = 0; i < size; i++) {
            if (nulls.get(i)) right[i] = null;
        }
        leftBoolean = BooleanColumn.nullable(left);
        rightBoolean = BooleanColumn.nullable(right);
        if ("INT64".equals(numericType)) {
            leftNumeric = new Series("left", LongColumn.nullable(leftIntegers, numericNulls));
            rightNumeric = Series.of("right", rightIntegers);
        } else {
            leftNumeric = new Series("left", DoubleColumn.nullable(leftValues, numericNulls));
            rightNumeric = Series.of("right", rightValues);
        }
    }

    @Benchmark
    public void nullableAnd(Blackhole blackhole) {
        blackhole.consume(leftBoolean.and(rightBoolean));
    }

    @Benchmark
    public void nullableOr(Blackhole blackhole) {
        blackhole.consume(leftBoolean.or(rightBoolean));
    }


    @Benchmark
    public void numericAdd(Blackhole blackhole) {
        blackhole.consume(leftNumeric.add(rightNumeric));
    }

    @Benchmark
    public void numericMultiply(Blackhole blackhole) {
        blackhole.consume(leftNumeric.multiply(rightNumeric));
    }

    @Benchmark
    public void numericDivide(Blackhole blackhole) {
        blackhole.consume(leftNumeric.divide(rightNumeric));
    }

    @Benchmark
    public void numericComparison(Blackhole blackhole) {
        blackhole.consume(leftNumeric.greaterThan(rightNumeric));
    }
}
