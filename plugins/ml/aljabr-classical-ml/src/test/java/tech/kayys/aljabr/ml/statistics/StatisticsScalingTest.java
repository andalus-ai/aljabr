package tech.kayys.aljabr.ml.statistics;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

class StatisticsScalingTest {
    @Test
    void preservesRepresentableProductWhenSubnormalFactorWouldUnderflowEarly() {
        double actual = StatisticsScaling.product(
                Double.MIN_VALUE, 1.0e154, 1.0e154, "variance");
        assertEquals(Double.MIN_VALUE * 1.0e308, actual, 1.0e-30);
    }

    @Test
    void detectsOverflowOnlyAfterCombiningAllFactors() {
        assertThrows(ArithmeticException.class,
                () -> StatisticsScaling.product(1.0, 1.0e308, 1.0e308, "covariance"));
    }

    @Test
    void handlesZeroAndSignedFactors() {
        assertEquals(0.0, StatisticsScaling.product(0.0, Double.MAX_VALUE,
                Double.MAX_VALUE, "variance"));
        assertEquals(-24.0, StatisticsScaling.product(-2.0, 3.0, 4.0, "covariance"));
    }

    @Test
    void rejectsNonFiniteIntermediateFactors() {
        assertThrows(ArithmeticException.class,
                () -> StatisticsScaling.product(Double.POSITIVE_INFINITY, 1.0, 1.0, "variance"));
    }
}
