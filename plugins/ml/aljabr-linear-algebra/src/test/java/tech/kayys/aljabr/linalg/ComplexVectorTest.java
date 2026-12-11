package tech.kayys.aljabr.linalg;

import static org.junit.jupiter.api.Assertions.*;

import org.junit.jupiter.api.Test;

class ComplexVectorTest {

    @Test
    void normUsesBothPartsAndDoesNotOverflow() {
        ComplexVector v = new ComplexVector(Vector.of(3.0, 0.0), Vector.of(0.0, 4.0));
        ComplexVector huge = new ComplexVector(Vector.of(3.0e200), Vector.of(4.0e200));

        assertEquals(5.0, v.norm2(), 1.0e-15);
        assertEquals(5.0e200, huge.norm2(), 5.0e200 * 1.0e-15);
        assertEquals(2, v.size());
    }

    @Test
    void conjugateNegatesOnlyTheImaginaryPart() {
        ComplexVector v = new ComplexVector(Vector.of(1.0, -2.0), Vector.of(3.0, 0.5));
        ComplexVector c = v.conjugate();

        assertArrayEquals(new double[]{1.0, -2.0}, c.real().toArray());
        assertArrayEquals(new double[]{-3.0, -0.5}, c.imaginary().toArray());
        assertEquals(v.norm2(), c.norm2(), 0.0);
    }

    @Test
    void isRealComparesTheLargestImaginaryMagnitudeToTheTolerance() {
        ComplexVector v = new ComplexVector(Vector.of(1.0, 2.0), Vector.of(1.0e-9, -2.0e-9));

        assertTrue(v.isReal(2.0e-9));
        assertFalse(v.isReal(1.0e-9));
        assertThrows(IllegalArgumentException.class, () -> v.isReal(-1.0));
        assertThrows(IllegalArgumentException.class, () -> v.isReal(Double.NaN));
    }

    @Test
    void mismatchedOrMissingPartsAreRejected() {
        assertThrows(IllegalArgumentException.class, () -> new ComplexVector(Vector.of(1.0), Vector.of(1.0, 2.0)));
        assertThrows(NullPointerException.class, () -> new ComplexVector(null, Vector.of(1.0)));
        assertThrows(NullPointerException.class, () -> new ComplexVector(Vector.of(1.0), null));
    }
}
