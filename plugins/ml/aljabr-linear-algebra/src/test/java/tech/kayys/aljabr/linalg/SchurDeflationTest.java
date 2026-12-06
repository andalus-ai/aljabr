package tech.kayys.aljabr.linalg;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class SchurDeflationTest {

    @Test
    void identifiesNegligibleSubdiagonalRelativeToAdjacentDiagonalScale() {
        Matrix h = Matrix.of(new double[][]{
                {1.0e8, 3.0, 0.0},
                {1.0e-8, -2.0e8, 4.0},
                {0.0, 2.0e-8, 3.0e8}
        });

        assertTrue(SchurDeflation.isDeflatable(h, 1, 1.0e-15));
        assertTrue(SchurDeflation.isDeflatable(h, 2, 1.0e-15));
        assertFalse(SchurDeflation.isDeflatable(h, 1, 1.0e-17));
    }

    @Test
    void handlesLargeDiagonalValuesWithoutOverflowingThreshold() {
        Matrix h = Matrix.of(new double[][]{
                {1.0e308, 0.0},
                {1.0e292, -1.0e308}
        });

        assertTrue(SchurDeflation.isDeflatable(h, 1, 1.0e-15));
        assertFalse(SchurDeflation.isDeflatable(h, 1, 1.0e-17));
    }

    @Test
    void doesNotDeflateMaterialSubdiagonalWhenAdjacentDiagonalScaleIsZero() {
        Matrix h = Matrix.of(new double[][]{
                {0.0, 1.0},
                {1.0e-300, 0.0}
        });

        assertFalse(SchurDeflation.isDeflatable(h, 1, 1.0e-15));
    }

    @Test
    void exactZeroCanBeDeflatedEvenWhenLocalScaleIsZero() {
        Matrix h = Matrix.of(new double[][]{
                {0.0, 1.0},
                {0.0, 0.0}
        });

        assertTrue(SchurDeflation.isDeflatable(h, 1));
    }

    @Test
    void deflatesByReturningAnImmutableCopyAndPreservesOtherEntries() {
        Matrix h = Matrix.of(new double[][]{
                {2.0, 7.0, 8.0},
                {1.0e-16, 3.0, 9.0},
                {0.0, 1.0, 4.0}
        });

        Matrix deflated = SchurDeflation.deflateIfNegligible(h, 1, 1.0e-15);

        assertNotSame(h, deflated);
        assertEquals(0.0, deflated.get(1, 0));
        assertEquals(1.0e-16, h.get(1, 0));
        assertEquals(7.0, deflated.get(0, 1));
        assertEquals(9.0, deflated.get(1, 2));
    }

    @Test
    void returnsSameMatrixWhenEntryIsNotDeflatable() {
        Matrix h = Matrix.of(new double[][]{
                {2.0, 1.0},
                {1.0, 3.0}
        });

        assertSame(h, SchurDeflation.deflateIfNegligible(h, 1, 1.0e-15));
    }

    @Test
    void validatesMatrixShapeIndexAndTolerance() {
        assertThrows(IllegalArgumentException.class, () ->
                SchurDeflation.isDeflatable(Matrix.of(new double[][]{{1.0, 2.0}}), 1));
        assertThrows(IndexOutOfBoundsException.class, () ->
                SchurDeflation.isDeflatable(Matrix.identity(2), 0));
        assertThrows(IndexOutOfBoundsException.class, () ->
                SchurDeflation.isDeflatable(Matrix.identity(2), 2));
        assertThrows(IllegalArgumentException.class, () ->
                SchurDeflation.isDeflatable(Matrix.identity(2), 1, -1.0));
        assertThrows(IllegalArgumentException.class, () ->
                SchurDeflation.isDeflatable(Matrix.identity(2), 1, Double.NaN));
        assertThrows(IllegalArgumentException.class, () ->
                SchurDeflation.isDeflatable(Matrix.identity(2), 1, 1.1));
    }
}
