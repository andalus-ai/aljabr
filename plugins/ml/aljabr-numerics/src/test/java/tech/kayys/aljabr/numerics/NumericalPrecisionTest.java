package tech.kayys.aljabr.numerics;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class NumericalPrecisionTest {
    @Test
    void exposesStorageWidthAndComparisonTolerance() {
        assertEquals(Float.SIZE, NumericalPrecision.FLOAT32.bits());
        assertEquals(Double.SIZE, NumericalPrecision.FLOAT64.bits());

        assertEquals(new Tolerance(1.0e-6, 1.0e-5),
                NumericalPrecision.FLOAT32.defaultTolerance());
        assertEquals(new Tolerance(1.0e-12, 1.0e-10),
                NumericalPrecision.FLOAT64.defaultTolerance());
    }

    @Test
    void factorizationToleranceIsRelativeOnly() {
        for (NumericalPrecision precision : NumericalPrecision.values()) {
            Tolerance tolerance = precision.defaultFactorizationTolerance();
            assertEquals(0.0, tolerance.absolute());
            assertEquals(precision.defaultTolerance().relative(), tolerance.relative());
        }
    }

    @Test
    void factorizationToleranceDoesNotChangeUnderUniformScaling() {
        Tolerance tolerance = NumericalPrecision.FLOAT64.defaultFactorizationTolerance();
        assertTrue(tolerance.isClose(1.0e-100, 1.0e-100 * (1.0 + 5.0e-11)));
        assertTrue(tolerance.isClose(1.0e100, 1.0e100 * (1.0 + 5.0e-11)));
        assertFalse(tolerance.isClose(1.0e-100, 1.0e-100 * (1.0 + 5.0e-9)));
    }
}
