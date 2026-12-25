package tech.kayys.aljabr.testing.numerics;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.numerics.Tolerance;

import static org.junit.jupiter.api.Assertions.assertThrows;

class NumericalAssertionsTest {

    private static final Tolerance TOLERANCE = new Tolerance(1.0e-9, 1.0e-6);

    @Test
    void comparesScalarsWithCombinedTolerance() {
        NumericalAssertions.assertClose(1_000_000.0, 1_000_000.5, TOLERANCE);
        NumericalAssertions.assertClose(0.0, 5.0e-10, TOLERANCE);
        assertThrows(AssertionError.class,
                () -> NumericalAssertions.assertClose(0.0, 2.0e-9, TOLERANCE));
    }

    @Test
    void comparesVectorsAndReportsElementIndexOnMismatch() {
        NumericalAssertions.assertArrayClose(
                new double[] {1.0, 2.0, 3.0},
                new double[] {1.0, 2.0000001, 3.0},
                TOLERANCE);

        AssertionError failure = assertThrows(AssertionError.class,
                () -> NumericalAssertions.assertArrayClose(
                        new double[] {1.0, 2.0},
                        new double[] {1.0, 2.1},
                        TOLERANCE));
        org.junit.jupiter.api.Assertions.assertTrue(failure.getMessage().contains("index 1"));
    }

    @Test
    void comparesMatricesAndChecksRaggedRowsIndividually() {
        NumericalAssertions.assertMatrixClose(
                new double[][] {{1.0, 2.0}, {3.0, 4.0}},
                new double[][] {{1.0, 2.0}, {3.0, 4.0000001}},
                TOLERANCE);

        assertThrows(AssertionError.class,
                () -> NumericalAssertions.assertMatrixClose(
                        new double[][] {{1.0, 2.0}, {3.0, 4.0}},
                        new double[][] {{1.0, 2.0}, {3.0}},
                        TOLERANCE));
    }

    @Test
    void treatsNanAsMismatchAndAcceptsMatchingInfinityOnlyByToleranceContract() {
        assertThrows(AssertionError.class,
                () -> NumericalAssertions.assertClose(Double.NaN, Double.NaN, TOLERANCE));
        NumericalAssertions.assertClose(
                Double.POSITIVE_INFINITY, Double.POSITIVE_INFINITY, TOLERANCE);
        assertThrows(AssertionError.class,
                () -> NumericalAssertions.assertClose(
                        Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, TOLERANCE));
    }

    @Test
    void rejectsNonFiniteVectorElements() {
        NumericalAssertions.assertAllFinite(new double[] {-1.0, 0.0, 1.0});
        assertThrows(AssertionError.class,
                () -> NumericalAssertions.assertAllFinite(
                        new double[] {1.0, Double.NaN}));
        assertThrows(AssertionError.class,
                () -> NumericalAssertions.assertAllFinite(
                        new double[] {1.0, Double.POSITIVE_INFINITY}));
    }
}
