package tech.kayys.aljabr.core.nn;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

class BatchNorm2dTest {

    @Test
    void rejectsNonPositiveFeatureCount() {
        assertThrows(IllegalArgumentException.class,
                () -> new BatchNorm2d(null, 0, 1.0e-5f, 0.1f, false, false));
        assertThrows(IllegalArgumentException.class,
                () -> new BatchNorm2d(null, -1, 1.0e-5f, 0.1f, false, false));
    }

    @Test
    void rejectsNegativeOrNonFiniteEpsilon() {
        assertThrows(IllegalArgumentException.class,
                () -> new BatchNorm2d(null, 4, -1.0f, 0.1f, false, false));
        assertThrows(IllegalArgumentException.class,
                () -> new BatchNorm2d(null, 4, Float.NaN, 0.1f, false, false));
        assertThrows(IllegalArgumentException.class,
                () -> new BatchNorm2d(null, 4, Float.POSITIVE_INFINITY, 0.1f, false, false));
    }

    @Test
    void rejectsMomentumOutsideUnitIntervalOrNonFiniteMomentum() {
        assertThrows(IllegalArgumentException.class,
                () -> new BatchNorm2d(null, 4, 1.0e-5f, -0.01f, false, false));
        assertThrows(IllegalArgumentException.class,
                () -> new BatchNorm2d(null, 4, 1.0e-5f, 1.01f, false, false));
        assertThrows(IllegalArgumentException.class,
                () -> new BatchNorm2d(null, 4, 1.0e-5f, Float.NaN, false, false));
        assertThrows(IllegalArgumentException.class,
                () -> new BatchNorm2d(null, 4, 1.0e-5f, Float.POSITIVE_INFINITY, false, false));
    }

    @Test
    void acceptsBackendSupportedBoundaryValues() {
        try (BatchNorm2d zeroMomentum = new BatchNorm2d(null, 4, 0f, 0f, false, false);
                BatchNorm2d fullMomentum = new BatchNorm2d(null, 2, 1.0e-5f, 1f, false, false)) {
            assertEquals(0f, zeroMomentum.eps(), 0f);
            assertEquals(0f, zeroMomentum.momentum(), 0f);
            assertEquals(1f, fullMomentum.momentum(), 0f);
        }
    }
}
