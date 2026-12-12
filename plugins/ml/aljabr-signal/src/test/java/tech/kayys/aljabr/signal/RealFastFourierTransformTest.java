package tech.kayys.aljabr.signal;

import static org.junit.jupiter.api.Assertions.*;

import java.util.Random;
import org.junit.jupiter.api.Test;

/** The real transform is checked against numpy's rfft/irfft values and against the complex transform. */
class RealFastFourierTransformTest {

    private static final double[] R7 = {0.3, -1.1, 2.4, 0.0, 1.7, -0.6, 0.9};
    private static final double[] R7_EXP_RE = {3.5999999999999996, -1.7568827169272248, -0.2173071122732444, 1.2241898292004694};
    private static final double[] R7_EXP_IM = {0.0, -0.6235184151095626, 1.9223935215206707, 4.870639376348306};
    private static final double[] R12 = {-2.5, -1.5, 1.5, -0.5, -0.5, 1.5, -1.5, -2.5, -1.5, 1.5, -0.5, -0.5};
    private static final double[] R12_EXP_RE = {-7.0, -0.3660254037844388, -6.0, -4.0, -1.0, 1.3660254037844388, -3.0};
    private static final double[] R12_EXP_IM = {0.0, -2.098076211353316, 3.4641016151377544, -5.0, 5.196152422706631, 3.098076211353316, 0.0};

    private static double[] randomSignal(int n, Random random) {
        double[] values = new double[n];
        for (int i = 0; i < n; i++) values[i] = random.nextGaussian();
        return values;
    }

    private static void assertClose(double[] expected, double[] actual, double tolerance, String label) {
        assertEquals(expected.length, actual.length, label + " length");
        for (int i = 0; i < expected.length; i++) assertEquals(expected[i], actual[i], tolerance, label + "[" + i + "]");
    }

    @Test
    void matchesNumpyRfftReferenceVectors() {
        for (Object[] c : new Object[][]{{R7, R7_EXP_RE, R7_EXP_IM}, {R12, R12_EXP_RE, R12_EXP_IM}}) {
            double[] input = (double[]) c[0];
            RealFastFourierTransform plan = RealFastFourierTransform.of(input.length);
            double[] re = new double[plan.spectrumSize()];
            double[] im = new double[plan.spectrumSize()];

            plan.forward(input, re, im);

            assertClose((double[]) c[1], re, 1.0e-14, "n=" + input.length + " real");
            assertClose((double[]) c[2], im, 1.0e-14, "n=" + input.length + " imag");
            assertClose(input, plan.inverse((double[]) c[1], (double[]) c[2]), 1.0e-14, "irfft n=" + input.length);
        }
    }

    @Test
    void agreesWithTheComplexTransformOfTheSameRealSignal() {
        Random random = new Random(91);
        int[] sizes = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16, 17, 31, 32, 33, 64, 70, 100, 127, 128, 400, 512, 1000, 1001};
        for (int n : sizes) {
            double[] x = randomSignal(n, random);
            double[] re = x.clone();
            double[] im = new double[n];
            FastFourierTransform.of(n).forward(re, im);
            RealFastFourierTransform plan = RealFastFourierTransform.of(n);
            double[] realOut = new double[plan.spectrumSize()];
            double[] imagOut = new double[plan.spectrumSize()];

            plan.forward(x, realOut, imagOut);

            double scale = 0.0;
            for (int k = 0; k < n; k++) scale = Math.max(scale, Math.hypot(re[k], im[k]));
            for (int k = 0; k < plan.spectrumSize(); k++) {
                assertEquals(re[k], realOut[k], 2.0e-15 * scale, "n=" + n + " real " + k);
                assertEquals(im[k], imagOut[k], 2.0e-15 * scale, "n=" + n + " imag " + k);
            }
        }
    }

    @Test
    void inverseRecoversTheSignalForEvenAndOddSizes() {
        Random random = new Random(92);
        for (int n : new int[]{1, 2, 3, 4, 5, 8, 9, 12, 13, 100, 101, 400, 1000, 1024, 4097}) {
            double[] x = randomSignal(n, random);
            RealFastFourierTransform plan = RealFastFourierTransform.of(n);
            double[] re = new double[plan.spectrumSize()];
            double[] im = new double[plan.spectrumSize()];

            plan.forward(x, re, im);
            double[] back = plan.inverse(re, im);

            double error = 0.0;
            double norm = 0.0;
            for (int i = 0; i < n; i++) {
                error += Math.pow(x[i] - back[i], 2);
                norm += x[i] * x[i];
            }
            assertTrue(Math.sqrt(error / norm) < 2.0e-15, "round trip, n=" + n);
        }
    }

    @Test
    void dcIsTheSumAndTheDcAndNyquistBinsAreExactlyReal() {
        Random random = new Random(93);
        for (int n : new int[]{2, 8, 12, 400}) {
            double[] x = randomSignal(n, random);
            double sum = 0.0;
            double alternating = 0.0;
            for (int i = 0; i < n; i++) {
                sum += x[i];
                alternating += (i % 2 == 0 ? 1.0 : -1.0) * x[i];
            }
            RealFastFourierTransform plan = RealFastFourierTransform.of(n);
            double[] re = new double[plan.spectrumSize()];
            double[] im = new double[plan.spectrumSize()];

            plan.forward(x, re, im);

            assertEquals(sum, re[0], 1.0e-12, "DC, n=" + n);
            assertEquals(0.0, im[0], "DC imaginary part is exactly zero");
            assertEquals(alternating, re[n / 2], 1.0e-12, "Nyquist, n=" + n);
            assertEquals(0.0, im[n / 2], "Nyquist imaginary part is exactly zero");
        }
    }

    @Test
    void aCosineToneAppearsInItsBinWithAmplitudeNOverTwo() {
        for (int n : new int[]{64, 100, 101}) {
            int bin = 9;
            double[] x = new double[n];
            for (int j = 0; j < n; j++) x[j] = Math.cos(2.0 * Math.PI * ((long) bin * j % n) / n);
            RealFastFourierTransform plan = RealFastFourierTransform.of(n);
            double[] re = new double[plan.spectrumSize()];
            double[] im = new double[plan.spectrumSize()];

            plan.forward(x, re, im);

            for (int k = 0; k < plan.spectrumSize(); k++) {
                double expected = k == bin ? n / 2.0 : 0.0;
                assertEquals(expected, Math.hypot(re[k], im[k]), 1.0e-12 * n, "n=" + n + " k=" + k);
            }
        }
    }

    @Test
    void inverseIgnoresTheImaginaryPartsOfDcAndNyquist() {
        Random random = new Random(94);
        for (int n : new int[]{8, 12, 7}) {
            RealFastFourierTransform plan = RealFastFourierTransform.of(n);
            double[] x = randomSignal(n, random);
            double[] re = new double[plan.spectrumSize()];
            double[] im = new double[plan.spectrumSize()];
            plan.forward(x, re, im);
            double[] clean = plan.inverse(re, im);

            double[] dirty = im.clone();
            dirty[0] = 123.0;
            if (n % 2 == 0) dirty[n / 2] = -45.0;

            assertArrayEquals(clean, plan.inverse(re, dirty), 0.0, "n=" + n);
        }
    }

    @Test
    void inputArraysAreNotModified() {
        double[] x = randomSignal(12, new Random(95));
        double[] copy = x.clone();
        RealFastFourierTransform plan = RealFastFourierTransform.of(12);
        double[] re = new double[7];
        double[] im = new double[7];

        plan.forward(x, re, im);
        double[] reCopy = re.clone();
        double[] imCopy = im.clone();
        plan.inverse(re, im);

        assertArrayEquals(copy, x, 0.0);
        assertArrayEquals(reCopy, re, 0.0);
        assertArrayEquals(imCopy, im, 0.0);
    }

    @Test
    void sizesAndInvalidArgumentsAreReported() {
        RealFastFourierTransform even = RealFastFourierTransform.of(400);
        RealFastFourierTransform odd = RealFastFourierTransform.of(401);

        assertEquals(400, even.size());
        assertEquals(201, even.spectrumSize());
        assertEquals(201, odd.spectrumSize());
        assertEquals(1, RealFastFourierTransform.of(1).spectrumSize());
        assertThrows(IllegalArgumentException.class, () -> RealFastFourierTransform.of(0));
        assertThrows(NullPointerException.class, () -> even.forward(null, new double[201], new double[201]));
        assertThrows(IllegalArgumentException.class, () -> even.forward(new double[399], new double[201], new double[201]));
        assertThrows(IllegalArgumentException.class, () -> even.forward(new double[400], new double[200], new double[201]));
        assertThrows(IllegalArgumentException.class, () -> even.inverse(new double[201], new double[200]));
        assertThrows(NullPointerException.class, () -> even.inverse(null, new double[201]));
    }
}
