package tech.kayys.aljabr.signal;

import static org.junit.jupiter.api.Assertions.*;

import org.junit.jupiter.api.Test;

class TwiddlesTest {

    @Test
    void quarterTurnsAreExactWithoutNegativeZeros() {
        double[] cos = new double[4];
        double[] sin = new double[4];
        Twiddles.fill(cos, sin, 4);

        assertArrayEquals(new double[]{1.0, 0.0, -1.0, 0.0}, cos, 0.0);
        assertArrayEquals(new double[]{0.0, 1.0, 0.0, -1.0}, sin, 0.0);
        long negativeZero = Double.doubleToRawLongBits(-0.0);
        for (int k = 0; k < 4; k++) {
            assertNotEquals(negativeZero, Double.doubleToRawLongBits(cos[k]), "cos[" + k + "] must not be -0.0");
            assertNotEquals(negativeZero, Double.doubleToRawLongBits(sin[k]), "sin[" + k + "] must not be -0.0");
        }
    }

    @Test
    void eighthTurnsUseTheExactSquareRootOfOneHalf() {
        double[] cos = new double[8];
        double[] sin = new double[8];
        Twiddles.fill(cos, sin, 8);
        double h = Math.sqrt(0.5);

        assertArrayEquals(new double[]{1.0, h, 0.0, -h, -1.0, -h, 0.0, h}, cos, 0.0);
        assertArrayEquals(new double[]{0.0, h, 1.0, h, 0.0, -h, -1.0, -h}, sin, 0.0);
    }

    @Test
    void valuesMatchHighPrecisionReferences() {
        double[] c = new double[1];
        double[] s = new double[1];
        // Reference values computed with mpmath at 40 digits; the tolerance is two ulps near 1.
        Twiddles.evaluate(1, 7, c, s, 0);
        assertEquals(0.62348980185873353053, c[0], 2.5e-16);
        assertEquals(0.78183148246802980871, s[0], 2.5e-16);
        Twiddles.evaluate(3, 11, c, s, 0);
        assertEquals(-0.14231483827328514044, c[0], 2.5e-16);
        assertEquals(0.98982144188093273238, s[0], 2.5e-16);
        Twiddles.evaluate(5, 12, c, s, 0);
        assertEquals(-0.86602540378443864676, c[0], 2.5e-16);
        assertEquals(0.5, s[0], 2.5e-16);
    }

    @Test
    void everyPointLiesOnTheUnitCircleAndIndicesWrapModuloThePeriod() {
        for (int period : new int[]{3, 7, 12, 100, 1000, 4096, 100003}) {
            double[] cos = new double[Math.min(period, 5000)];
            double[] sin = new double[cos.length];
            Twiddles.fill(cos, sin, period);
            for (int k = 0; k < cos.length; k++)
                assertEquals(1.0, cos[k] * cos[k] + sin[k] * sin[k], 4.0e-16, "period " + period + " k " + k);
        }
        double[] c1 = new double[1];
        double[] s1 = new double[1];
        double[] c2 = new double[1];
        double[] s2 = new double[1];
        Twiddles.evaluate(5, 12, c1, s1, 0);
        Twiddles.evaluate(5L + 12L * 1_000_003L, 12, c2, s2, 0);
        assertEquals(c1[0], c2[0], 0.0);
        assertEquals(s1[0], s2[0], 0.0);
    }
}
