package tech.kayys.aljabr.linalg;

import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class NormalizedResidualContractTest {

    private static LeastSquaresDiagnostics diagnostics(double... residuals) {
        return new LeastSquaresDiagnostics(1, 1,
                ConditioningEstimate.unspecified(1.0),
                java.util.Arrays.stream(residuals).boxed().toList());
    }

    @Test
    void computesRelativeResidualForEachRightHandSide() {
        List<NormalizedResidual> normalized =
                diagnostics(0.5, 2.0).normalizedResiduals(List.of(10.0, 4.0));

        assertEquals(2, normalized.size());
        assertEquals(0.05, normalized.get(0).normalizedResidualNorm(), 1.0e-12);
        assertEquals(0.5, normalized.get(1).normalizedResidualNorm(), 1.0e-12);
        assertFalse(normalized.get(0).denominatorFloorApplied());
    }

    @Test
    void zeroRhsIsHandledWithoutNan() {
        List<NormalizedResidual> normalized =
                diagnostics(0.0, 1.0).normalizedResiduals(List.of(0.0, 0.0));

        assertEquals(0.0, normalized.get(0).normalizedResidualNorm());
        assertEquals(Double.POSITIVE_INFINITY, normalized.get(1).normalizedResidualNorm());
        assertTrue(normalized.get(0).isFinite());
        assertFalse(normalized.get(1).isFinite());
    }

    @Test
    void explicitFloorStabilizesNearZeroRhsAndIsReported() {
        NormalizedResidual normalized = diagnostics(1.0e-8)
                .normalizedResiduals(List.of(1.0e-12), 1.0e-6).get(0);

        assertEquals(1.0e-6, normalized.normalizationDenominator());
        assertEquals(0.01, normalized.normalizedResidualNorm(), 1.0e-12);
        assertTrue(normalized.denominatorFloorApplied());
    }

    @Test
    void floorIsNotAppliedWhenRhsAlreadyExceedsIt() {
        NormalizedResidual normalized = diagnostics(1.0)
                .normalizedResiduals(List.of(2.0), 1.0).get(0);

        assertEquals(2.0, normalized.normalizationDenominator());
        assertEquals(0.5, normalized.normalizedResidualNorm());
        assertFalse(normalized.denominatorFloorApplied());
    }

    @Test
    void rejectsMismatchedOrInvalidRhsNormsAndFloors() {
        LeastSquaresDiagnostics one = diagnostics(0.1);
        assertThrows(IllegalArgumentException.class, () -> one.normalizedResiduals(List.of()));
        assertThrows(IllegalArgumentException.class, () -> one.normalizedResiduals(List.of(-1.0)));
        assertThrows(IllegalArgumentException.class, () -> one.normalizedResiduals(List.of(1.0), -1.0));
        assertThrows(IllegalArgumentException.class, () -> one.normalizedResiduals(List.of(Double.NaN)));
    }
}
