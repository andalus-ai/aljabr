package tech.kayys.aljabr.dataframe;

import java.math.BigDecimal;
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
 * Compares typed column selection with the former boxed getObject() copy path.
 * Source columns and index vectors are prepared once per trial.
 *
 * <p>Run with
 * {@code ./gradlew :engine:data:aljabr-dataframe:jmh -Pjmh.include=ColumnSelectionBenchmark}.</p>
 */
@State(Scope.Thread)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MILLISECONDS)
@Warmup(iterations = 3, time = 1)
@Measurement(iterations = 5, time = 1)
@Fork(1)
public class ColumnSelectionBenchmark {
    @Param({"10000", "1000000"})
    public int rowCount;

    @Param({"0", "25"})
    public int nullPercent;

    @Param({"INT64", "FLOAT64", "DECIMAL", "BOOLEAN"})
    public String columnType;

    private Column source;
    private Column right;
    private int[] takeIndices;
    private int[] leftIndices;
    private int[] rightIndices;

    @Setup(Level.Trial)
    public void setUp() {
        BitSet nulls = new BitSet(rowCount);
        long[] longs = new long[rowCount];
        double[] doubles = new double[rowCount];
        BigDecimal[] decimals = new BigDecimal[rowCount];
        Boolean[] booleans = new Boolean[rowCount];
        for (int i = 0; i < rowCount; i++) {
            longs[i] = i * 31L;
            doubles[i] = i * 0.125d;
            decimals[i] = BigDecimal.valueOf(i, 2);
            booleans[i] = (i & 1) == 0;
            if (nullPercent > 0 && i % 100 < nullPercent) {
                nulls.set(i);
                decimals[i] = null;
                booleans[i] = null;
            }
        }

        source = switch (DataType.valueOf(columnType)) {
            case INT64 -> LongColumn.nullable(longs, nulls);
            case FLOAT64 -> DoubleColumn.nullable(doubles, nulls);
            case DECIMAL -> DecimalColumn.nullable(decimals);
            case BOOLEAN -> BooleanColumn.nullable(booleans);
            case STRING -> throw new IllegalStateException("STRING is not part of this benchmark");
        };
        right = source;

        takeIndices = new int[rowCount];
        leftIndices = new int[rowCount];
        rightIndices = new int[rowCount];
        for (int i = 0; i < rowCount; i++) {
            takeIndices[i] = i % 10 == 0 ? -1 : i;
            leftIndices[i] = i % 3 == 0 ? -1 : i;
            rightIndices[i] = i;
        }
    }

    @Benchmark
    public void typedNullableSelection(Blackhole blackhole) {
        blackhole.consume(ColumnOps.takeNullable(source, takeIndices));
    }

    @Benchmark
    public void boxedNullableSelectionBaseline(Blackhole blackhole) {
        blackhole.consume(boxedTakeNullable(source, takeIndices));
    }

    @Benchmark
    public void typedCoalescedSelection(Blackhole blackhole) {
        blackhole.consume(ColumnOps.takeCoalesced(source, right, leftIndices, rightIndices));
    }

    @Benchmark
    public void boxedCoalescedSelectionBaseline(Blackhole blackhole) {
        blackhole.consume(boxedTakeCoalesced(source, right, leftIndices, rightIndices));
    }

    /*
     * Benchmark-only reproduction of the former getObject()-based copy path.
     * Keep this out of production code; it exists solely as a comparison baseline.
     */
    private static Column boxedTakeNullable(Column source, int[] indices) {
        return switch (source.dataType()) {
            case INT64 -> {
                long[] values = new long[indices.length];
                BitSet nulls = new BitSet(indices.length);
                for (int i = 0; i < indices.length; i++) {
                    int index = indices[i];
                    if (index < 0 || source.isNull(index)) nulls.set(i);
                    else values[i] = ((Number) source.getObject(index)).longValue();
                }
                yield LongColumn.nullable(values, nulls);
            }
            case FLOAT64 -> {
                double[] values = new double[indices.length];
                BitSet nulls = new BitSet(indices.length);
                for (int i = 0; i < indices.length; i++) {
                    int index = indices[i];
                    if (index < 0 || source.isNull(index)) nulls.set(i);
                    else values[i] = ((Number) source.getObject(index)).doubleValue();
                }
                yield DoubleColumn.nullable(values, nulls);
            }
            case DECIMAL -> {
                BigDecimal[] values = new BigDecimal[indices.length];
                for (int i = 0; i < indices.length; i++) {
                    int index = indices[i];
                    if (index >= 0 && !source.isNull(index)) values[i] = (BigDecimal) source.getObject(index);
                }
                yield DecimalColumn.nullable(values);
            }
            case BOOLEAN -> {
                BitSet values = new BitSet(indices.length);
                BitSet nulls = new BitSet(indices.length);
                for (int i = 0; i < indices.length; i++) {
                    int index = indices[i];
                    if (index < 0 || source.isNull(index)) nulls.set(i);
                    else if ((Boolean) source.getObject(index)) values.set(i);
                }
                yield BooleanColumn.fromBitmaps(values, nulls, indices.length);
            }
            case STRING -> throw new IllegalStateException("STRING is not part of this benchmark");
        };
    }

    private static Column boxedTakeCoalesced(
            Column left, Column right, int[] leftIndices, int[] rightIndices) {
        if (left.dataType() != right.dataType()) {
            throw new IllegalArgumentException("Cannot coalesce different column types");
        }
        return switch (left.dataType()) {
            case INT64 -> {
                long[] values = new long[leftIndices.length];
                BitSet nulls = new BitSet(leftIndices.length);
                for (int i = 0; i < leftIndices.length; i++) {
                    Column source = leftIndices[i] >= 0 ? left : right;
                    int index = leftIndices[i] >= 0 ? leftIndices[i] : rightIndices[i];
                    if (index < 0 || source.isNull(index)) nulls.set(i);
                    else values[i] = ((Number) source.getObject(index)).longValue();
                }
                yield LongColumn.nullable(values, nulls);
            }
            case FLOAT64 -> {
                double[] values = new double[leftIndices.length];
                BitSet nulls = new BitSet(leftIndices.length);
                for (int i = 0; i < leftIndices.length; i++) {
                    Column source = leftIndices[i] >= 0 ? left : right;
                    int index = leftIndices[i] >= 0 ? leftIndices[i] : rightIndices[i];
                    if (index < 0 || source.isNull(index)) nulls.set(i);
                    else values[i] = ((Number) source.getObject(index)).doubleValue();
                }
                yield DoubleColumn.nullable(values, nulls);
            }
            case DECIMAL -> {
                BigDecimal[] values = new BigDecimal[leftIndices.length];
                for (int i = 0; i < leftIndices.length; i++) {
                    Column source = leftIndices[i] >= 0 ? left : right;
                    int index = leftIndices[i] >= 0 ? leftIndices[i] : rightIndices[i];
                    if (index >= 0 && !source.isNull(index)) values[i] = (BigDecimal) source.getObject(index);
                }
                yield DecimalColumn.nullable(values);
            }
            case BOOLEAN -> {
                BitSet values = new BitSet(leftIndices.length);
                BitSet nulls = new BitSet(leftIndices.length);
                for (int i = 0; i < leftIndices.length; i++) {
                    Column source = leftIndices[i] >= 0 ? left : right;
                    int index = leftIndices[i] >= 0 ? leftIndices[i] : rightIndices[i];
                    if (index < 0 || source.isNull(index)) nulls.set(i);
                    else if ((Boolean) source.getObject(index)) values.set(i);
                }
                yield BooleanColumn.fromBitmaps(values, nulls, leftIndices.length);
            }
            case STRING -> throw new IllegalStateException("STRING is not part of this benchmark");
        };
    }
}
