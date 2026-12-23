package tech.kayys.aljabr.dataframe;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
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
 * Separates join row-selection planning from typed column materialization.
 *
 * <p>The planning pair compares boxed row-index lists with primitive buffers
 * while keeping key representation and iteration order equivalent. The
 * materialization benchmark uses selections prepared during trial setup.
 * The end-to-end benchmark measures the public DataFrame join path.</p>
 */
@State(Scope.Thread)
@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MILLISECONDS)
@Warmup(iterations = 3, time = 1)
@Measurement(iterations = 5, time = 1)
@Fork(1)
public class JoinBenchmark {
    @Param({"10000", "50000"})
    public int rowCount;

    @Param({"1", "4"})
    public int duplicateFactor;

    private DataFrame left;
    private DataFrame right;
    private Column leftPayload;
    private Column rightPayload;
    private Column leftKey;
    private Column rightKey;
    private int[] materializeLeft;
    private int[] materializeRight;

    @Setup(Level.Trial)
    public void setUp() {
        int keyCardinality = Math.max(1, rowCount / duplicateFactor);
        Long[] leftKeys = new Long[rowCount];
        Long[] rightKeys = new Long[rowCount];
        Long[] leftValues = new Long[rowCount];
        Long[] rightValues = new Long[rowCount];
        for (int i = 0; i < rowCount; i++) {
            long key = i % keyCardinality;
            leftKeys[i] = key;
            rightKeys[i] = key;
            leftValues[i] = i * 3L;
            rightValues[i] = i * 7L;
        }

        left = DataFrame.of(Series.of("key", leftKeys), Series.of("left_value", leftValues));
        right = DataFrame.of(Series.of("key", rightKeys), Series.of("right_value", rightValues));
        leftPayload = left.column("left_value").values();
        rightPayload = right.column("right_value").values();
        leftKey = left.column("key").values();
        rightKey = right.column("key").values();

        // Materialization is intentionally timed separately from join planning.
        materializeLeft = new int[rowCount];
        materializeRight = new int[rowCount];
        for (int i = 0; i < rowCount; i++) {
            materializeLeft[i] = i;
            materializeRight[i] = i % 5 == 0 ? -1 : i;
        }
    }

    @Benchmark
    public void boxedRowSelectionPlanning(Blackhole blackhole) {
        blackhole.consume(planBoxed(left, right));
    }

    @Benchmark
    public void primitiveRowSelectionPlanning(Blackhole blackhole) {
        blackhole.consume(planPrimitive(left, right));
    }

    @Benchmark
    public void typedColumnMaterialization(Blackhole blackhole) {
        blackhole.consume(ColumnOps.takeNullable(leftPayload, materializeLeft));
        blackhole.consume(ColumnOps.takeNullable(rightPayload, materializeRight));
        blackhole.consume(ColumnOps.takeCoalesced(leftKey, rightKey, materializeLeft, materializeRight));
    }

    @Benchmark
    public void endToEndLeftJoin(Blackhole blackhole) {
        blackhole.consume(left.join(right, JoinType.LEFT, "key"));
    }

    private static JoinSelections planBoxed(DataFrame left, DataFrame right) {
        Map<Long, List<Integer>> rightIndex = new LinkedHashMap<>();
        Series rightKeys = right.column("key");
        for (int row = 0; row < right.rowCount(); row++) {
            Long key = (Long) rightKeys.get(row);
            rightIndex.computeIfAbsent(key, ignored -> new ArrayList<>()).add(row);
        }

        List<Integer> leftRows = new ArrayList<>();
        List<Integer> rightRows = new ArrayList<>();
        Series leftKeys = left.column("key");
        for (int row = 0; row < left.rowCount(); row++) {
            Long key = (Long) leftKeys.get(row);
            List<Integer> matches = rightIndex.get(key);
            if (matches == null) {
                leftRows.add(row);
                rightRows.add(-1);
            } else {
                for (int match : matches) {
                    leftRows.add(row);
                    rightRows.add(match);
                }
            }
        }
        return new JoinSelections(
                leftRows.stream().mapToInt(Integer::intValue).toArray(),
                rightRows.stream().mapToInt(Integer::intValue).toArray());
    }

    private static JoinSelections planPrimitive(DataFrame left, DataFrame right) {
        Map<Long, IntBuffer> rightIndex = new LinkedHashMap<>();
        Series rightKeys = right.column("key");
        for (int row = 0; row < right.rowCount(); row++) {
            Long key = (Long) rightKeys.get(row);
            rightIndex.computeIfAbsent(key, ignored -> new IntBuffer()).add(row);
        }

        IntBuffer leftRows = new IntBuffer();
        IntBuffer rightRows = new IntBuffer();
        Series leftKeys = left.column("key");
        for (int row = 0; row < left.rowCount(); row++) {
            Long key = (Long) leftKeys.get(row);
            IntBuffer matches = rightIndex.get(key);
            if (matches == null) {
                leftRows.add(row);
                rightRows.add(-1);
            } else {
                for (int i = 0; i < matches.size(); i++) {
                    leftRows.add(row);
                    rightRows.add(matches.get(i));
                }
            }
        }
        return new JoinSelections(leftRows.toArray(), rightRows.toArray());
    }

    private record JoinSelections(int[] left, int[] right) {}

    private static final class IntBuffer {
        private int[] values = new int[8];
        private int size;

        void add(int value) {
            if (size == values.length) values = Arrays.copyOf(values, size * 2);
            values[size++] = value;
        }

        int size() {
            return size;
        }

        int get(int index) {
            return values[index];
        }

        int[] toArray() {
            return Arrays.copyOf(values, size);
        }
    }
}
