package tech.kayys.aljabr.linalg;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class RealSchurShiftTest {

    @Test
    void describesRealTrailingBlockEigenvaluesAndNormalizedPolynomial() {
        Matrix h = Matrix.of(new double[][]{
                {4.0, 1.0, 0.0},
                {2.0, 3.0, 5.0},
                {0.0, 1.0, 2.0}
        });

        RealSchurShift shift = RealSchurShift.fromTrailingBlock(h);

        assertEquals(5.0, shift.scale());
        assertEquals(1.0, shift.trace(), 1.0e-15);
        assertEquals(0.04, shift.determinant(), 1.0e-15);
        assertFalse(shift.hasComplexConjugatePair());
        assertEquals((5.0 + Math.sqrt(21.0)) / 2.0, shift.eigenvalues().get(0).real(), 1.0e-15);
        assertEquals((5.0 - Math.sqrt(21.0)) / 2.0, shift.eigenvalues().get(1).real(), 1.0e-15);
        assertTrue(shift.eigenvalues().stream().allMatch(Eigenvalue::isReal));
    }

    @Test
    void identifiesComplexConjugatePair() {
        Matrix h = Matrix.of(new double[][]{
                {1.0, 1.0},
                {-1.0, 1.0}
        });

        RealSchurShift shift = RealSchurShift.fromTrailingBlock(h);

        assertTrue(shift.hasComplexConjugatePair());
        assertEquals(1.0, shift.eigenvalues().get(0).real(), 1.0e-15);
        assertEquals(1.0, shift.eigenvalues().get(0).imaginary(), 1.0e-15);
        assertEquals(-1.0, shift.eigenvalues().get(1).imaginary(), 1.0e-15);
    }

    @Test
    void handlesLargeFiniteEntriesWithoutOverflowingNormalizedCoefficients() {
        Matrix h = Matrix.of(new double[][]{
                {1.0e308, 0.0},
                {-1.0e308, 1.0e308}
        });

        RealSchurShift shift = RealSchurShift.fromTrailingBlock(h);

        assertEquals(1.0e308, shift.scale());
        assertTrue(Double.isFinite(shift.trace()));
        assertTrue(Double.isFinite(shift.determinant()));
        assertEquals(1.0e308, shift.eigenvalues().get(0).real());
        assertEquals(1.0e308, shift.eigenvalues().get(1).real());
    }

    @Test
    void preservesSmallEigenvalueWithCancellationResistantRootRecovery() {
        Matrix h = Matrix.of(new double[][]{
                {1.0e150, 1.0e150},
                {1.0e-150, 2.0e150}
        });

        RealSchurShift shift = RealSchurShift.fromTrailingBlock(h);
        var values = shift.eigenvalues();

        assertEquals(2.0e150, values.get(0).real(), 1.0e136);
        assertEquals(1.0e150, values.get(1).real(), 1.0e136);
    }

    @Test
    void allZeroBlockHasTwoZeroEigenvalues() {
        RealSchurShift shift = RealSchurShift.fromTrailingBlock(Matrix.of(new double[][]{
                {0.0, 0.0},
                {0.0, 0.0}
        }));

        assertEquals(0.0, shift.scale());
        assertEquals(0.0, shift.trace());
        assertEquals(0.0, shift.determinant());
        assertEquals(0.0, shift.eigenvalues().get(0).real());
        assertEquals(0.0, shift.eigenvalues().get(1).real());
    }

    @Test
    void rejectsNonSquareAndTooSmallMatrices() {
        assertThrows(IllegalArgumentException.class, () ->
                RealSchurShift.fromTrailingBlock(Matrix.of(new double[][]{{1.0, 2.0}})));
        assertThrows(IllegalArgumentException.class, () ->
                RealSchurShift.fromTrailingBlock(Matrix.identity(1)));
    }
}
