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
 * Compares the combined grouped scalar aggregation path with equivalent
 * individual grouped operations. Frame construction and group formation are
 * performed once per trial and are excluded from the timed benchmark methods.
 *
 * <p>Run with
 * {@code ./gradlew :engine:data:aljabr-dataframe:jmh -Pjmh.include=GroupedAggregationBenchmark}.</p>
 */
@State(Scope.Thread)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MILLISECONDS)
@Warmup(iterations = 3, time = 1)
@Measurement(iterations = 5, time = 1)
@Fork(1)
public class GroupedAggregationBenchmark {
    @Param({"10000", "100000"})
    public int rowCount;

    @Param({"10", "1000"})
    public int groupCount;

    @Param({"INT64", "FLOAT64"})
    public String valueType;

    @Param({"0", "25"})
    public int nullPercent;

    private GroupedDataFrame grouped;

    @Setup(Level.Trial)
    public void setUp() {
        String[] groups = new String[rowCount];
        BitSet nulls = new BitSet(rowCount);
        long[] integers = new long[rowCount];
        double[] floating = new double[rowCount];

        for (int row = 0; row < rowCount; row++) {
            groups[row] = "group-" + (row % groupCount);
            integers[row] = (row * 31L) % 10_007L;
            floating[row] = ((row * 31L) % 10_007L) / 7.0;
            if (nullPercent > 0 && row % 100 < nullPercent) {
                nulls.set(row);
            }
        }

        Series values = "INT64".equals(valueType)
                ? new Series("value", LongColumn.nullable(integers, nulls))
                : new Series("value", DoubleColumn.nullable(floating, nulls));
        DataFrame frame = DataFrame.of(Series.of("group", groups), values);
        grouped = frame.groupBy("group");
    }

    /** One traversal for row count, non-null count, sum, and mean. */
    @Benchmark
    public void combinedScalarAggregations(Blackhole blackhole) {
        blackhole.consume(grouped.aggregate(
                Aggregation.countRows(),
                Aggregation.count("value"),
                Aggregation.sum("value"),
                Aggregation.mean("value")));
    }

    /** Four independent operations over the same precomputed group membership. */
    @Benchmark
    public void individualScalarAggregations(Blackhole blackhole) {
        blackhole.consume(grouped.countRows());
        blackhole.consume(grouped.count("value"));
        blackhole.consume(grouped.sum("value"));
        blackhole.consume(grouped.mean("value"));
    }
}
