package tech.kayys.aljabr.linalg;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class EigenvalueTest {

    @Test
    void createsRealEigenvalues() {
        Eigenvalue value = Eigenvalue.real(3.5);

        assertTrue(value.isReal());
        assertEquals(3.5, value.real());
        assertEquals(0.0, value.imaginary());
        assertEquals(3.5, value.magnitude());
        assertEquals(value, value.conjugate());
    }

    @Test
    void representsComplexConjugatePairs() {
        Eigenvalue value = new Eigenvalue(2.0, 3.0);
        Eigenvalue conjugate = value.conjugate();

        assertFalse(value.isReal());
        assertEquals(2.0, conjugate.real());
        assertEquals(-3.0, conjugate.imaginary());
        assertEquals(value.magnitude(), conjugate.magnitude());
        assertEquals(value, conjugate.conjugate());
    }

    @Test
    void computesMagnitudeForLargeFiniteComponents() {
        Eigenvalue value = new Eigenvalue(1.0e308, 1.0e308);

        assertTrue(Double.isFinite(value.magnitude()));
        assertEquals(Math.sqrt(2.0) * 1.0e308, value.magnitude(), 1.0e293);
    }

    @Test
    void canonicalizesSignedZero() {
        assertEquals(Eigenvalue.real(0.0), new Eigenvalue(-0.0, -0.0));
    }

    @Test
    void rejectsNonFiniteComponents() {
        assertThrows(IllegalArgumentException.class,
                () -> new Eigenvalue(Double.NaN, 0.0));
        assertThrows(IllegalArgumentException.class,
                () -> new Eigenvalue(0.0, Double.POSITIVE_INFINITY));
    }
}
