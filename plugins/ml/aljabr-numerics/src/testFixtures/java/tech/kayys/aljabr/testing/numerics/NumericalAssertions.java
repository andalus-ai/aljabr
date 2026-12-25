package tech.kayys.aljabr.testing.numerics;

import java.util.Objects;

import org.junit.jupiter.api.Assertions;

import tech.kayys.aljabr.numerics.Tolerance;

/**
 * Precision-aware assertions shared by numerical, tensor, and backend tests.
 *
 * <p>These helpers belong to the test-fixtures variant and are not part of
 * Aljabr's production runtime API. Comparisons use the symmetric absolute /
 * relative tolerance contract defined by {@link Tolerance}.</p>
 */
public final class NumericalAssertions {

    private NumericalAssertions() {
    }

    /** Assert that two scalar values satisfy the supplied tolerance. */
    public static void assertClose(double expected, double actual, Tolerance tolerance) {
        assertClose(expected, actual, tolerance, null);
    }

    /** Assert that two scalar values satisfy the supplied tolerance. */
    public static void assertClose(
            double expected,
            double actual,
            Tolerance tolerance,
            String message) {
        Objects.requireNonNull(tolerance, "tolerance");
        if (tolerance.isClose(expected, actual)) {
            return;
        }

        double absoluteError = Math.abs(expected - actual);
        double scale = Math.max(Math.abs(expected), Math.abs(actual));
        double allowedError = Math.max(
                tolerance.absolute(),
                tolerance.relative() * scale);
        String detail = "expected <" + expected + "> but was <" + actual + ">"
                + " (absolute error=" + absoluteError
                + ", allowed error=" + allowedError
                + ", tolerance=" + tolerance + ")";
        Assertions.fail(message == null || message.isBlank()
                ? detail
                : message + ": " + detail);
    }

    /** Assert that two vectors have equal length and element-wise close values. */
    public static void assertArrayClose(
            double[] expected,
            double[] actual,
            Tolerance tolerance) {
        assertArrayClose(expected, actual, tolerance, null);
    }

    /** Assert that two vectors have equal length and element-wise close values. */
    public static void assertArrayClose(
            double[] expected,
            double[] actual,
            Tolerance tolerance,
            String message) {
        Objects.requireNonNull(tolerance, "tolerance");
        Assertions.assertNotNull(expected, prefix(message) + "expected array must not be null");
        Assertions.assertNotNull(actual, prefix(message) + "actual array must not be null");
        Assertions.assertEquals(expected.length, actual.length,
                prefix(message) + "array lengths differ");

        for (int i = 0; i < expected.length; i++) {
            try {
                assertClose(expected[i], actual[i], tolerance, "index " + i);
            } catch (AssertionError failure) {
                throw new AssertionError(prefix(message) + failure.getMessage(), failure);
            }
        }
    }

    /** Assert that two matrices have equal shape and element-wise close values. */
    public static void assertMatrixClose(
            double[][] expected,
            double[][] actual,
            Tolerance tolerance) {
        assertMatrixClose(expected, actual, tolerance, null);
    }

    /** Assert that two matrices have equal shape and element-wise close values. */
    public static void assertMatrixClose(
            double[][] expected,
            double[][] actual,
            Tolerance tolerance,
            String message) {
        Objects.requireNonNull(tolerance, "tolerance");
        Assertions.assertNotNull(expected, prefix(message) + "expected matrix must not be null");
        Assertions.assertNotNull(actual, prefix(message) + "actual matrix must not be null");
        Assertions.assertEquals(expected.length, actual.length,
                prefix(message) + "matrix row counts differ");

        for (int row = 0; row < expected.length; row++) {
            try {
                assertArrayClose(expected[row], actual[row], tolerance, "row " + row);
            } catch (AssertionError failure) {
                throw new AssertionError(prefix(message) + failure.getMessage(), failure);
            }
        }
    }

    /** Assert that every element is finite; NaN and either infinity fail. */
    public static void assertAllFinite(double[] values) {
        Assertions.assertNotNull(values, "values must not be null");
        for (int i = 0; i < values.length; i++) {
            Assertions.assertTrue(Double.isFinite(values[i]),
                    "value at index " + i + " must be finite, but was " + values[i]);
        }
    }

    private static String prefix(String message) {
        return message == null || message.isBlank() ? "" : message + ": ";
    }
}
