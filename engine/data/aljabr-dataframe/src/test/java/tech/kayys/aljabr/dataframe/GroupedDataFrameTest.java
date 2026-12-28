package tech.kayys.aljabr.dataframe;

import static org.junit.jupiter.api.Assertions.*;

import java.util.BitSet;
import java.util.List;
import org.junit.jupiter.api.Test;

class GroupedDataFrameTest {
    @Test
    void groupedMinMaxPreserveNumericTypesAndIgnoreNulls() {
        BitSet nulls = new BitSet();
        nulls.set(1);
        nulls.set(4);
        DataFrame frame = DataFrame.of(
                Series.of("group", "a", "a", "a", "b", "b"),
                new Series("integer", LongColumn.nullable(new long[]{9L, 0L, -2L, 7L, 0L}, nulls)),
                Series.of("floating", 3.5, -1.0, 8.0, 4.0, 2.0),
                Series.of("decimal", new java.math.BigDecimal("1.00"),
                        new java.math.BigDecimal("-2.0"), new java.math.BigDecimal("3.0"),
                        new java.math.BigDecimal("10.0"), new java.math.BigDecimal("8.0")));
        var grouped = frame.groupBy("group");
        DataFrame mins = grouped.aggregate(Aggregation.min("integer"),
                Aggregation.min("floating"), Aggregation.min("decimal"));
        DataFrame maxs = grouped.aggregate(Aggregation.max("integer"),
                Aggregation.max("floating"), Aggregation.max("decimal"));
        assertEquals(-2L, mins.row(0).get("integer_min"));
        assertEquals(7L, mins.row(1).get("integer_min"));
        assertEquals(-1.0, mins.row(0).get("floating_min"));
        assertEquals(new java.math.BigDecimal("-2.0"), mins.row(0).get("decimal_min"));
        assertEquals(9L, maxs.row(0).get("integer_max"));
        assertEquals(7L, maxs.row(1).get("integer_max"));
        assertEquals(8.0, maxs.row(0).get("floating_max"));
        assertEquals(new java.math.BigDecimal("10.0"), maxs.row(1).get("decimal_max"));
    }

    @Test
    void groupedMinMaxReturnNullForAllNullGroupsAndRejectNonNumericInputs() {
        BitSet nulls = new BitSet();
        nulls.set(0, 2);
        DataFrame frame = DataFrame.of(
                Series.of("group", "a", "b"),
                new Series("value", LongColumn.nullable(new long[]{0L, 0L}, nulls)));
        var grouped = frame.groupBy("group");
        assertNull(grouped.min("value").row(0).get("value_min"));
        assertNull(grouped.max("value").row(1).get("value_max"));
        assertThrows(IllegalArgumentException.class, () -> grouped.min("group"));
        assertThrows(IllegalArgumentException.class, () -> grouped.max("group"));
        assertThrows(IllegalArgumentException.class, () -> grouped.aggregate(Aggregation.min("group")));
    }

    @Test
    void groupsMultipleKeysInFirstSeenOrderAndIncludesNullKeys() {
        DataFrame frame = DataFrame.of(
                Series.of("region", "west", "east", "west", null, "west"),
                Series.of("kind", "a", "a", "b", "a", "a"),
                Series.of("amount", 10L, 20L, 30L, 40L, 50L));

        DataFrame grouped = frame.groupBy("region", "kind").countRows();

        assertEquals(4, grouped.rowCount());
        assertEquals("west", grouped.row(0).get("region"));
        assertEquals("east", grouped.row(1).get("region"));
        assertEquals("b", grouped.row(2).get("kind"));
        assertNull(grouped.row(3).get("region"));
        assertEquals(1L, grouped.row(3).get("row_count"));
    }

    @Test
    void aggregatesIgnoreNullsAndKeepAllNullResultsNull() {
        BitSet nulls = new BitSet();
        nulls.set(1);
        nulls.set(2);
        DataFrame frame = DataFrame.of(
                Series.of("group", "a", "a", "b"),
                new Series("value", LongColumn.nullable(new long[]{5, 0, 0}, nulls)));

        DataFrame sums = frame.groupBy("group").sum("value");
        assertEquals(5L, sums.row(0).get("value_sum"));
        assertNull(sums.row(1).get("value_sum"));

        DataFrame means = frame.groupBy("group").mean("value");
        assertEquals(5.0, (double) means.row(0).get("value_mean"), 0.0);
        assertNull(means.row(1).get("value_mean"));

        DataFrame counts = frame.groupBy("group").count("value");
        assertEquals(1L, counts.row(0).get("value_count"));
        assertEquals(0L, counts.row(1).get("value_count"));
    }

    @Test
    void floatingPointAggregationUsesCompensatedAccumulation() {
        DataFrame frame = DataFrame.of(
                Series.of("group", "a", "a", "a"),
                Series.of("value", 1.0e16, 1.0, -1.0e16));

        assertEquals(1.0, (double) frame.groupBy("group").sum("value").row(0).get("value_sum"), 0.0);
    }

    @Test
    void int64SumDetectsOverflow() {
        DataFrame frame = DataFrame.of(Series.of("group", "a", "a"),
                Series.of("value", Long.MAX_VALUE, 1L));
        assertThrows(ArithmeticException.class, () -> frame.groupBy("group").sum("value"));
    }

    @Test
    void decimalGroupedAggregationsPreserveExactSumsAndQuantiles() {
        DataFrame frame = DataFrame.of(
                Series.of("group", "a", "a", "b", "b"),
                Series.of("amount", new java.math.BigDecimal("0.1"),
                        new java.math.BigDecimal("0.2"),
                        new java.math.BigDecimal("9007199254740993.00"),
                        new java.math.BigDecimal("9007199254740995.00")));
        var grouped = frame.groupBy("group");
        DataFrame sums = grouped.sum("amount");
        assertEquals(new java.math.BigDecimal("0.3"), sums.row(0).get("amount_sum"));
        assertEquals(new java.math.BigDecimal("18014398509481988.00"), sums.row(1).get("amount_sum"));

        DataFrame aggregate = grouped.aggregate(Aggregation.sum("amount"),
                Aggregation.mean("amount"), Aggregation.median("amount"));
        assertEquals(new java.math.BigDecimal("0.3"), aggregate.row(0).get("amount_sum"));
        assertEquals(0.15, ((Number) aggregate.row(0).get("amount_mean")).doubleValue(), 1e-15);
        assertEquals(new java.math.BigDecimal("0.15"), aggregate.row(0).get("amount_median"));
        assertEquals(new java.math.BigDecimal("9007199254740994.000"),
                aggregate.row(1).get("amount_median"));
    }

    @Test
    void allNullDecimalGroupsRetainDecimalQuantileTypes() {
        DataFrame frame = DataFrame.of(
                Series.of("group", "a", "b"),
                new Series("amount", DecimalColumn.nullable(new java.math.BigDecimal[2])));
        DataFrame median = frame.groupBy("group").median("amount");
        assertEquals(DataType.DECIMAL, median.column("amount_median").dataType());
        assertNull(median.row(0).get("amount_median"));
        assertNull(median.row(1).get("amount_median"));
        DataFrame quantiles = frame.groupBy("group").quantiles("amount", 0.25, 0.5);
        assertEquals(DataType.DECIMAL, quantiles.column("amount_quantile_0.25").dataType());
        assertEquals(DataType.DECIMAL, quantiles.column("amount_quantile_0.5").dataType());
    }

    @Test
    void computesGroupedQuantilesAndUsesFloat64WhenAnyGroupInterpolates() {
        DataFrame frame = DataFrame.of(
                Series.of("group", "a", "a", "a", "b", "b"),
                Series.of("value", 1L, 3L, 5L, 10L, 20L));

        DataFrame result = frame.groupBy("group").quantile("value", 0.5);

        assertEquals(DataType.DECIMAL, result.column("value_quantile").dataType());
        assertEquals("a", result.row(0).get("group"));
        assertEquals(3.0, ((Number) result.row(0).get("value_quantile")).doubleValue(), 0.0);
        assertEquals("b", result.row(1).get("group"));
        assertEquals(15.0, ((Number) result.row(1).get("value_quantile")).doubleValue(), 0.0);
    }

    @Test
    void preservesInt64WhenEveryGroupedQuantileIsAnObservedValue() {
        DataFrame frame = DataFrame.of(
                Series.of("group", "a", "a", "a", "b", "b", "b"),
                Series.of("value", 1L, 3L, 5L, 10L, 20L, 30L));

        DataFrame result = frame.groupBy("group").median("value");

        assertEquals(DataType.INT64, result.column("value_median").dataType());
        assertEquals(3L, result.row(0).get("value_median"));
        assertEquals(20L, result.row(1).get("value_median"));
    }

    @Test
    void groupedInt64QuantilesPreserveBigDecimalPrecision() {
        long lower = 9_223_372_036_854_775_000L;
        DataFrame frame = DataFrame.of(
                Series.of("group", "a", "a", "b", "b"),
                Series.of("value", lower, lower + 2L, lower + 10L, lower + 12L));

        DataFrame quantile = frame.groupBy("group").quantile("value", 0.5);
        assertEquals(DataType.DECIMAL, quantile.column("value_quantile").dataType());
        assertEquals(new java.math.BigDecimal("9223372036854775001.0"),
                quantile.row(0).get("value_quantile"));
        assertEquals(new java.math.BigDecimal("9223372036854775011.0"),
                quantile.row(1).get("value_quantile"));

        DataFrame aggregate = frame.groupBy("group").aggregate(Aggregation.median("value"));
        assertEquals(DataType.DECIMAL, aggregate.column("value_median").dataType());
        assertEquals(new java.math.BigDecimal("9223372036854775001.0"),
                aggregate.row(0).get("value_median"));
    }

    @Test
    void groupedMultipleQuantilesRetainDecimalResultsPerProbability() {
        long lower = 9_223_372_036_854_775_000L;
        DataFrame frame = DataFrame.of(
                Series.of("group", "a", "a"),
                Series.of("value", lower, lower + 2L));

        DataFrame result = frame.groupBy("group").quantiles("value", 0.25, 0.5, 1.0);

        assertEquals(DataType.DECIMAL, result.column("value_quantile_0.25").dataType());
        assertEquals(DataType.DECIMAL, result.column("value_quantile_0.5").dataType());
        assertEquals(DataType.INT64, result.column("value_quantile_1.0").dataType());
        assertEquals(0, new java.math.BigDecimal("9223372036854775000.5")
                .compareTo((java.math.BigDecimal) result.row(0).get("value_quantile_0.25")));
        assertEquals(new java.math.BigDecimal("9223372036854775001.0"),
                result.row(0).get("value_quantile_0.5"));
        assertEquals(lower + 2L, result.row(0).get("value_quantile_1.0"));
    }

    @Test
    void decimalGroupedResultsPromoteExactGroupsAndRemainOperational() {
        long lower = 9_223_372_036_854_775_000L;
        DataFrame frame = DataFrame.of(
                Series.of("group", "interpolated", "interpolated", "exact"),
                Series.of("value", lower, lower + 2L, lower + 20L));

        DataFrame result = frame.groupBy("group").median("value");
        assertEquals(DataType.DECIMAL, result.column("value_median").dataType());
        assertEquals(new java.math.BigDecimal("9223372036854775001.0"),
                result.row(0).get("value_median"));
        assertEquals(java.math.BigDecimal.valueOf(lower + 20L), result.row(1).get("value_median"));

        DataFrame sorted = result.sortBy("value_median", false);
        assertEquals(java.math.BigDecimal.valueOf(lower + 20L), sorted.row(0).get("value_median"));

        DataFrame combined = DataFrame.concat(result, result);
        assertEquals(DataType.DECIMAL, combined.column("value_median").dataType());
        assertEquals(result.row(0).get("value_median"), combined.row(0).get("value_median"));
    }

    @Test
    void groupedQuantileExcludesNullsAndKeepsAllNullGroupsNull() {
        BitSet nulls = new BitSet();
        nulls.set(1);
        nulls.set(2);
        DataFrame frame = DataFrame.of(
                Series.of("group", "a", "a", "b"),
                new Series("value", LongColumn.nullable(new long[]{7L, 0L, 0L}, nulls)));

        DataFrame result = frame.groupBy("group").median("value");

        assertEquals(7L, result.row(0).get("value_median"));
        assertNull(result.row(1).get("value_median"));
    }

    @Test
    void computesSeveralGroupedQuantilesWithOneResultColumnPerProbability() {
        DataFrame frame = DataFrame.of(
                Series.of("group", "a", "a", "a", "b", "b", "b"),
                Series.of("value", 1L, 3L, 5L, 10L, 20L, 30L));

        DataFrame result = frame.groupBy("group").quantiles("value", 0.9, 0.5);

        assertEquals(List.of("group", "value_quantile_0.9", "value_quantile_0.5"), result.columnNames());
        assertEquals(DataType.DECIMAL, result.column("value_quantile_0.9").dataType());
        assertEquals(DataType.INT64, result.column("value_quantile_0.5").dataType());
        assertEquals(4.6, ((Number) result.row(0).get("value_quantile_0.9")).doubleValue(), 1e-12);
        assertEquals(28.0, ((Number) result.row(1).get("value_quantile_0.9")).doubleValue(), 0.0);
        assertEquals(3L, result.row(0).get("value_quantile_0.5"));
        assertEquals(20L, result.row(1).get("value_quantile_0.5"));
    }

    @Test
    void groupedQuantilesRejectEmptyDuplicateAndInvalidProbabilitySets() {
        DataFrame frame = DataFrame.of(Series.of("group", "a"), Series.of("value", 1L));
        var grouped = frame.groupBy("group");

        assertThrows(IllegalArgumentException.class, () -> grouped.quantiles("value"));
        assertThrows(IllegalArgumentException.class, () -> grouped.quantiles("value", 0.5, 0.5));
        assertThrows(IllegalArgumentException.class, () -> grouped.quantiles("value", Double.NaN));
        assertThrows(IllegalArgumentException.class, () -> grouped.quantiles("value", -0.1));
        assertThrows(IllegalArgumentException.class, () -> grouped.quantiles("value", 1.1));
        assertThrows(IllegalArgumentException.class, () -> grouped.quantiles("group", 0.5));
    }

    @Test
    void allNullFloatGroupsRetainFloat64ResultType() {
        BitSet nulls = new BitSet();
        nulls.set(0, 2);
        DataFrame frame = DataFrame.of(
                Series.of("group", "a", "b"),
                new Series("value", DoubleColumn.nullable(new double[]{0.0, 0.0}, nulls)));

        DataFrame result = frame.groupBy("group").median("value");

        assertEquals(DataType.FLOAT64, result.column("value_median").dataType());
        assertNull(result.row(0).get("value_median"));
        assertNull(result.row(1).get("value_median"));
    }

    @Test
    void rejectsInvalidGroupedQuantileProbabilityAndNonNumericColumn() {
        DataFrame frame = DataFrame.of(
                Series.of("group", "a"),
                Series.of("label", "x"));
        var grouped = frame.groupBy("group");

        assertThrows(IllegalArgumentException.class, () -> grouped.quantile("label", 0.5));
        assertThrows(IllegalArgumentException.class, () -> grouped.quantile("label", Double.NaN));
        assertThrows(IllegalArgumentException.class, () -> grouped.quantile("label", -0.1));
        assertThrows(IllegalArgumentException.class, () -> grouped.quantile("label", 1.1));
    }

    @Test
    void combinesMultipleColumnsAndOperationsInOneGroupedResult() {
        DataFrame frame = DataFrame.of(
                Series.of("region", "west", "west", "east", "east"),
                Series.of("revenue", 10L, 30L, 5L, 15L),
                Series.of("latency", 2.0, 4.0, 8.0, 10.0),
                Series.of("label", "a", null, "b", "b"));

        DataFrame result = frame.groupBy("region").aggregate(
                Aggregation.countRows(),
                Aggregation.count("label"),
                Aggregation.sum("revenue"),
                Aggregation.mean("latency"),
                Aggregation.median("revenue"),
                Aggregation.quantile("latency", 0.75));

        assertEquals(List.of("region", "row_count", "label_count", "revenue_sum",
                "latency_mean", "revenue_median", "latency_quantile"), result.columnNames());
        assertEquals("west", result.row(0).get("region"));
        assertEquals(2L, result.row(0).get("row_count"));
        assertEquals(1L, result.row(0).get("label_count"));
        assertEquals(40L, result.row(0).get("revenue_sum"));
        assertEquals(3.0, (double) result.row(0).get("latency_mean"), 0.0);
        assertEquals(20.0, ((Number) result.row(0).get("revenue_median")).doubleValue(), 0.0);
        assertEquals(3.5, (double) result.row(0).get("latency_quantile"), 0.0);
        assertEquals("east", result.row(1).get("region"));
    }

    @Test
    void groupedAggregateSharesScalarSemanticsAcrossRepeatedColumns() {
        BitSet nulls = new BitSet();
        nulls.set(1);
        DataFrame frame = DataFrame.of(
                Series.of("group", "a", "a", "a"),
                new Series("amount", LongColumn.nullable(new long[]{4L, 0L, 9L}, nulls)),
                Series.of("ratio", 1.0e16, 1.0, -1.0e16));

        DataFrame result = frame.groupBy("group").aggregate(
                Aggregation.count("amount"), Aggregation.sum("amount"), Aggregation.mean("amount"),
                Aggregation.sum("ratio"), Aggregation.mean("ratio"));

        assertEquals(2L, result.row(0).get("amount_count"));
        assertEquals(13L, result.row(0).get("amount_sum"));
        assertEquals(6.5, (double) result.row(0).get("amount_mean"), 0.0);
        assertEquals(1.0, (double) result.row(0).get("ratio_sum"), 0.0);
        assertEquals(1.0 / 3.0, (double) result.row(0).get("ratio_mean"), 1e-15);
    }

    @Test
    void groupedAggregateDetectsInt64OverflowDuringSharedScan() {
        DataFrame frame = DataFrame.of(
                Series.of("group", "a", "a"), Series.of("amount", Long.MAX_VALUE, 1L));
        assertThrows(ArithmeticException.class, () -> frame.groupBy("group").aggregate(
                Aggregation.count("amount"), Aggregation.sum("amount"), Aggregation.mean("amount")));
    }

    @Test
    void groupedAggregateRejectsEmptyNullAndCollidingDescriptors() {
        DataFrame frame = DataFrame.of(
                Series.of("group", "a", "a"),
                Series.of("value", 1L, 3L));
        var grouped = frame.groupBy("group");

        assertThrows(IllegalArgumentException.class, () -> grouped.aggregate());
        assertThrows(NullPointerException.class, () -> grouped.aggregate((Aggregation) null));
        assertThrows(IllegalArgumentException.class,
                () -> grouped.aggregate(Aggregation.sum("value"), Aggregation.sum("value")));
        assertThrows(IllegalArgumentException.class,
                () -> grouped.aggregate(Aggregation.countRows(), Aggregation.countRows()));
        assertThrows(IllegalArgumentException.class,
                () -> grouped.aggregate(Aggregation.sum("group")));
        assertThrows(IllegalArgumentException.class, () -> Aggregation.quantile("value", Double.NaN));
    }

    @Test
    void groupedAggregatePreservesNullAndEmptyGroupSemantics() {
        BitSet nulls = new BitSet();
        nulls.set(0, 2);
        DataFrame frame = DataFrame.of(
                Series.of("group", "a", "b"),
                new Series("value", LongColumn.nullable(new long[]{0L, 0L}, nulls)));

        DataFrame result = frame.groupBy("group").aggregate(
                Aggregation.countRows(), Aggregation.count("value"), Aggregation.sum("value"),
                Aggregation.mean("value"), Aggregation.median("value"));

        assertEquals(2, result.rowCount());
        for (int row = 0; row < result.rowCount(); row++) {
            assertEquals(1L, result.row(row).get("row_count"));
            assertEquals(0L, result.row(row).get("value_count"));
            assertNull(result.row(row).get("value_sum"));
            assertNull(result.row(row).get("value_mean"));
            assertNull(result.row(row).get("value_median"));
        }

        DataFrame empty = DataFrame.of(
                Series.of("group", new String[0]),
                Series.of("value", new long[0]));
        assertEquals(0, empty.groupBy("group").aggregate(
                Aggregation.countRows(), Aggregation.sum("value")).rowCount());
    }


    @Test
    void computesGroupedPopulationAndSampleVarianceForNumericTypes() {
        DataFrame frame = DataFrame.of(
                Series.of("group", "a", "a", "a", "b", "b"),
                Series.of("integer", 1L, 2L, 3L, 10L, 14L),
                Series.of("floating", 1.0, 2.0, 3.0, 10.0, 14.0),
                Series.of("decimal", new java.math.BigDecimal("0.1"),
                        new java.math.BigDecimal("0.2"), new java.math.BigDecimal("0.3"),
                        new java.math.BigDecimal("10.0"), new java.math.BigDecimal("14.0")));
        var grouped = frame.groupBy("group");

        DataFrame population = grouped.populationVariance("integer");
        assertEquals(2.0 / 3.0, (double) population.row(0).get("integer_population_variance"), 1e-15);
        assertEquals(4.0, (double) population.row(1).get("integer_population_variance"), 0.0);
        DataFrame sample = grouped.sampleVariance("floating");
        assertEquals(1.0, (double) sample.row(0).get("floating_sample_variance"), 0.0);
        assertEquals(8.0, (double) sample.row(1).get("floating_sample_variance"), 0.0);

        DataFrame decimal = grouped.aggregate(Aggregation.populationVariance("decimal"),
                Aggregation.sampleVariance("decimal"),
                Aggregation.populationStandardDeviation("decimal"),
                Aggregation.sampleStandardDeviation("decimal"));
        assertEquals(DataType.FLOAT64, decimal.column("decimal_population_variance").dataType());
        assertEquals(2.0 / 3.0 * 0.01, (double) decimal.row(0).get("decimal_population_variance"), 1e-15);
        assertEquals(0.01, (double) decimal.row(0).get("decimal_sample_variance"), 1e-15);
        assertEquals(8.0, (double) decimal.row(1).get("decimal_sample_variance"), 0.0);
        assertEquals(Math.sqrt(2.0 / 3.0 * 0.01),
                (double) decimal.row(0).get("decimal_population_standard_deviation"), 1e-15);
        assertEquals(0.1, (double) decimal.row(0).get("decimal_sample_standard_deviation"), 1e-15);
        assertEquals(Math.sqrt(8.0), (double) decimal.row(1).get("decimal_sample_standard_deviation"), 1e-15);
    }

    @Test
    void groupedVarianceExcludesNullsAndReturnsNullWhenInsufficientValues() {
        BitSet nulls = new BitSet();
        nulls.set(1);
        nulls.set(2);
        nulls.set(4);
        DataFrame frame = DataFrame.of(
                Series.of("group", "a", "a", "b", "c", "c"),
                new Series("value", DoubleColumn.nullable(new double[]{2.0, 0.0, 0.0, 7.0, 0.0}, nulls)));
        var grouped = frame.groupBy("group");

        DataFrame population = grouped.populationVariance("value");
        DataFrame sample = grouped.sampleVariance("value");
        DataFrame populationStdDev = grouped.populationStandardDeviation("value");
        DataFrame sampleStdDev = grouped.sampleStandardDeviation("value");
        assertEquals(0.0, (double) population.row(0).get("value_population_variance"), 0.0);
        assertNull(sample.row(0).get("value_sample_variance"));
        assertNull(population.row(1).get("value_population_variance"));
        assertNull(sample.row(1).get("value_sample_variance"));
        assertEquals(0.0, (double) population.row(2).get("value_population_variance"), 0.0);
        assertNull(sample.row(2).get("value_sample_variance"));
        assertEquals(0.0, (double) populationStdDev.row(0).get("value_population_standard_deviation"), 0.0);
        assertNull(sampleStdDev.row(0).get("value_sample_standard_deviation"));
        assertNull(populationStdDev.row(1).get("value_population_standard_deviation"));
        assertNull(sampleStdDev.row(1).get("value_sample_standard_deviation"));
    }

    @Test
    void combinedVarianceAndStandardDeviationMatchStandaloneResults() {
        BitSet nulls = new BitSet();
        nulls.set(4);
        DataFrame frame = DataFrame.of(
                Series.of("group", "a", "a", "a", "b", "c"),
                new Series("value", LongColumn.nullable(new long[]{1L, 2L, 3L, 7L, 0L}, nulls)));
        var grouped = frame.groupBy("group");
        DataFrame result = grouped.aggregate(
                Aggregation.sampleStandardDeviation("value"),
                Aggregation.populationVariance("value"),
                Aggregation.sampleVariance("value"),
                Aggregation.populationStandardDeviation("value"));
        for (int row = 0; row < result.rowCount(); row++) {
            assertEquals(grouped.sampleStandardDeviation("value").row(row).get("value_sample_standard_deviation"),
                    result.row(row).get("value_sample_standard_deviation"));
            assertEquals(grouped.populationVariance("value").row(row).get("value_population_variance"),
                    result.row(row).get("value_population_variance"));
            assertEquals(grouped.sampleVariance("value").row(row).get("value_sample_variance"),
                    result.row(row).get("value_sample_variance"));
            assertEquals(grouped.populationStandardDeviation("value").row(row).get("value_population_standard_deviation"),
                    result.row(row).get("value_population_standard_deviation"));
        }
    }

    @Test
    void groupedVarianceRejectsNonNumericColumns() {
        DataFrame frame = DataFrame.of(Series.of("group", "a"), Series.of("label", "x"));
        var grouped = frame.groupBy("group");
        assertThrows(IllegalArgumentException.class, () -> grouped.populationVariance("label"));
        assertThrows(IllegalArgumentException.class, () -> grouped.sampleVariance("label"));
        assertThrows(IllegalArgumentException.class, () -> grouped.populationStandardDeviation("label"));
        assertThrows(IllegalArgumentException.class, () -> grouped.sampleStandardDeviation("label"));
        assertThrows(IllegalArgumentException.class,
                () -> grouped.aggregate(Aggregation.populationVariance("label")));
    }

    @Test
    void emptyInputProducesEmptyGroupedResult() {
        DataFrame frame = DataFrame.of(
                Series.of("group", new String[0]),
                Series.of("value", new long[0]));
        assertEquals(0, frame.groupBy("group").countRows().rowCount());
    }

    @Test
    void rejectsInvalidKeysAndNonNumericAggregates() {
        DataFrame frame = DataFrame.of(Series.of("group", "a"), Series.of("label", "x"));
        assertThrows(IllegalArgumentException.class, frame::groupBy);
        assertThrows(IllegalArgumentException.class, () -> frame.groupBy("missing"));
        assertThrows(IllegalArgumentException.class, () -> frame.groupBy("group", "group"));
        assertThrows(IllegalArgumentException.class, () -> frame.groupBy("group").sum("label"));
    }

    @Test
    void decimalGroupingUsesNumericEqualityAcrossScales() {
        DataFrame frame = DataFrame.of(
                Series.of("key", new java.math.BigDecimal("1.0"),
                        new java.math.BigDecimal("1.00"), new java.math.BigDecimal("2.0")),
                Series.of("value", 10L, 20L, 30L));

        DataFrame grouped = frame.groupBy("key").countRows();

        assertEquals(2, grouped.rowCount());
        assertEquals(new java.math.BigDecimal("1.0"), grouped.row(0).get("key"));
        assertEquals(2L, grouped.row(0).get("row_count"));
        assertEquals(1L, grouped.row(1).get("row_count"));
    }

    @Test
    void decimalMeanAccumulatesExactlyBeforeFloat64Conversion() {
        DataFrame frame = DataFrame.of(
                Series.of("group", "a", "a", "a", "b"),
                Series.of("amount",
                        new java.math.BigDecimal("0.1"),
                        new java.math.BigDecimal("0.2"),
                        new java.math.BigDecimal("0.3"),
                        new java.math.BigDecimal("0.4")));

        var grouped = frame.groupBy("group");
        DataFrame means = grouped.mean("amount");
        DataFrame aggregates = grouped.aggregate(Aggregation.mean("amount"));

        assertEquals(0.2, (double) means.row(0).get("amount_mean"), 0.0);
        assertEquals(0.4, (double) means.row(1).get("amount_mean"), 0.0);
        assertEquals(0.2, (double) aggregates.row(0).get("amount_mean"), 0.0);
        assertEquals(0.4, (double) aggregates.row(1).get("amount_mean"), 0.0);
    }


}
