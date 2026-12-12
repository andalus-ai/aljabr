package tech.kayys.aljabr.signal;

import static org.junit.jupiter.api.Assertions.*;

import java.util.Random;
import java.util.stream.IntStream;
import org.junit.jupiter.api.Test;

/**
 * The FFT is checked against independent oracles: numpy reference vectors,
 * a direct O(n^2) DFT evaluated with exact modular angle reduction, closed
 * forms, and algebraic identities (Parseval, shift and convolution theorems).
 */
class FastFourierTransformTest {

    private static final double[] C5_RE = {0.5, -1.25, 2.0, 0.75, -0.5};
    private static final double[] C5_IM = {1.0, 0.25, -0.75, 0.0, 1.5};
    private static final double[] C5_EXP_RE = {1.5, -3.8952360592755606, 2.744137296543037, 2.78701565283149, -0.6359168900989673};
    private static final double[] C5_EXP_IM = {2.0, 2.126103307793142, 0.982117098650928, -2.2772020705256653, 2.168981664081595};
    private static final double[] C6_RE = {1.0, 2.0, -1.5, 0.25, 3.0, -2.0};
    private static final double[] C6_IM = {0.0, -1.0, 0.5, 2.0, -0.25, 1.0};
    private static final double[] C6_EXP_RE = {2.75, -1.0825317547305482, -1.8815698604072062, 2.25, 2.881569860407206, 1.0825317547305482};
    private static final double[] C6_EXP_IM = {2.25, -1.6919872981077808, -5.486215932167728, -1.7500000000000002, 9.236215932167728, -2.5580127018922196};
    private static final double[] C7_RE = {0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7};
    private static final double[] C7_IM = {-0.7, 0.3, -0.2, 0.9, 0.0, -0.4, 0.8};
    private static final double[] C7_EXP_RE = {2.8, -0.15543479359184806, -1.6278890381356501, 0.15412695491125616, -0.8541269549112563, 0.9278890381356504, -0.5445652064081523};
    private static final double[] C7_EXP_IM = {0.7000000000000001, 0.03526185010653604, 0.4360648011712074, -2.185543260332032, -2.345313692405137, -0.12216657104647544, -1.4183031274940994};
    private static final double[] C12_RE = {-1.5, -0.5, 0.5, 1.5, 2.5, -1.5, -0.5, 0.5, 1.5, 2.5, -1.5, -0.5};
    private static final double[] C12_IM = {0.0, 0.75, 0.5, 0.25, 0.0, 0.75, 0.5, 0.25, 0.0, 0.75, 0.5, 0.25};
    private static final double[] C12_EXP_RE = {3.0, -3.5, -8.5, 5.5, 1.5, -3.4999999999999996, -1.0000000000000004, -3.5, 1.5, 2.4999999999999996, -8.5, -3.5};
    private static final double[] C12_EXP_IM = {4.5, -0.598076211353316, -2.598076211353316, -0.5, -0.8660254037844386, 4.598076211353316, -1.4999999999999996, -4.598076211353316, 0.8660254037844386, -2.5, 2.5980762113533156, 0.598076211353316};

    private static double[] randomSignal(int n, Random random) {
        double[] values = new double[n];
        for (int i = 0; i < n; i++) values[i] = random.nextGaussian();
        return values;
    }

    /** Direct DFT with the product j*k reduced modulo n before the angle is formed (accurate for large n). */
    private static double[][] naiveDft(double[] re, double[] im) {
        int n = re.length;
        double[] outRe = new double[n];
        double[] outIm = new double[n];
        for (int k = 0; k < n; k++) {
            double sr = 0.0;
            double si = 0.0;
            for (int j = 0; j < n; j++) {
                double angle = -2.0 * Math.PI * ((long) j * k % n) / n;
                double c = Math.cos(angle);
                double s = Math.sin(angle);
                sr += re[j] * c - im[j] * s;
                si += re[j] * s + im[j] * c;
            }
            outRe[k] = sr;
            outIm[k] = si;
        }
        return new double[][]{outRe, outIm};
    }

    private static double relativeError(double[] expRe, double[] expIm, double[] actRe, double[] actIm) {
        double numerator = 0.0;
        double denominator = 0.0;
        for (int i = 0; i < expRe.length; i++) {
            numerator += Math.pow(expRe[i] - actRe[i], 2) + Math.pow(expIm[i] - actIm[i], 2);
            denominator += expRe[i] * expRe[i] + expIm[i] * expIm[i];
        }
        return Math.sqrt(numerator / Math.max(denominator, Double.MIN_NORMAL));
    }

    private static void assertMatches(double[] re, double[] im, double[] expRe, double[] expIm, double tolerance, String label) {
        int n = re.length;
        double[] r = re.clone();
        double[] i = im.clone();
        FastFourierTransform.of(n).forward(r, i);
        for (int k = 0; k < n; k++) {
            assertEquals(expRe[k], r[k], tolerance, label + " real[" + k + "]");
            assertEquals(expIm[k], i[k], tolerance, label + " imag[" + k + "]");
        }
    }

    @Test
    void matchesNumpyReferenceVectors() {
        assertMatches(C5_RE, C5_IM, C5_EXP_RE, C5_EXP_IM, 1.0e-14, "n=5");
        assertMatches(C6_RE, C6_IM, C6_EXP_RE, C6_EXP_IM, 1.0e-14, "n=6");
        assertMatches(C7_RE, C7_IM, C7_EXP_RE, C7_EXP_IM, 1.0e-14, "n=7");
        assertMatches(C12_RE, C12_IM, C12_EXP_RE, C12_EXP_IM, 1.0e-14, "n=12");
    }

    @Test
    void matchesADirectDftForPowerOfTwoAndArbitrarySizes() {
        Random random = new Random(81);
        int[] sizes = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 20, 25, 31, 32, 33, 40, 49, 64,
                97, 100, 127, 128, 243, 256, 400, 625, 1000, 1024};
        for (int n : sizes) {
            double[] re = randomSignal(n, random);
            double[] im = randomSignal(n, random);
            double[][] expected = naiveDft(re, im);
            double[] r = re.clone();
            double[] i = im.clone();

            FastFourierTransform.of(n).forward(r, i);

            assertTrue(relativeError(expected[0], expected[1], r, i) < 2.0e-15, "n=" + n);
        }
    }

    @Test
    void structuredInputsProduceExactResults() {
        // [1, 2, 3, 4] -> [10, -2+2i, -2, -2-2i] exactly, because the n = 4 twiddles are exact.
        double[] re = {1.0, 2.0, 3.0, 4.0};
        double[] im = new double[4];
        FastFourierTransform.of(4).forward(re, im);
        assertArrayEquals(new double[]{10.0, -2.0, -2.0, -2.0}, re);
        assertArrayEquals(new double[]{0.0, 2.0, 0.0, -2.0}, im);

        // A constant has all its energy in bin 0; every other bin is exactly zero.
        double[] ones = new double[16];
        double[] zeros = new double[16];
        java.util.Arrays.fill(ones, 1.0);
        FastFourierTransform.of(16).forward(ones, zeros);
        assertEquals(16.0, ones[0]);
        for (int k = 1; k < 16; k++) {
            assertEquals(0.0, ones[k], "real " + k);
            assertEquals(0.0, zeros[k], "imag " + k);
        }

        // An impulse at index 1 transforms to exp(-2*pi*i*k/8), whose values at multiples of pi/4 are exact.
        double[] impulse = new double[8];
        double[] impulseIm = new double[8];
        impulse[1] = 1.0;
        FastFourierTransform.of(8).forward(impulse, impulseIm);
        double h = Math.sqrt(0.5);
        assertArrayEquals(new double[]{1.0, h, 0.0, -h, -1.0, -h, 0.0, h}, impulse, 0.0);
        assertArrayEquals(new double[]{0.0, -h, -1.0, -h, 0.0, h, 1.0, h}, impulseIm, 0.0);
    }

    @Test
    void anImpulseAtOriginIsFlatAndAConstantIsAnImpulseForAnyLength() {
        for (int n : new int[]{1, 2, 3, 5, 12, 100, 128, 243}) {
            double[] re = new double[n];
            double[] im = new double[n];
            re[0] = 1.0;
            FastFourierTransform plan = FastFourierTransform.of(n);
            plan.forward(re, im);
            for (int k = 0; k < n; k++) {
                assertEquals(1.0, re[k], 1.0e-14, "flat real, n=" + n);
                assertEquals(0.0, im[k], 1.0e-14, "flat imag, n=" + n);
            }
            java.util.Arrays.fill(re, 1.0);
            java.util.Arrays.fill(im, 0.0);
            plan.forward(re, im);
            assertEquals(n, re[0], 1.0e-12);
            for (int k = 1; k < n; k++) assertEquals(0.0, Math.hypot(re[k], im[k]), 1.0e-12 * n, "n=" + n + " k=" + k);
        }
    }

    @Test
    void aComplexToneProducesASinglePeakOfHeightN() {
        for (int n : new int[]{64, 100, 243}) {
            int bin = 7;
            double[] re = new double[n];
            double[] im = new double[n];
            for (int j = 0; j < n; j++) {
                double angle = 2.0 * Math.PI * ((long) bin * j % n) / n;
                re[j] = Math.cos(angle);
                im[j] = Math.sin(angle);
            }
            FastFourierTransform.of(n).forward(re, im);
            for (int k = 0; k < n; k++) {
                double expected = k == bin ? n : 0.0;
                assertEquals(expected, Math.hypot(re[k], im[k]), 1.0e-12 * n, "n=" + n + " k=" + k);
            }
        }
    }

    @Test
    void parsevalsTheoremHolds() {
        Random random = new Random(82);
        for (int n : new int[]{1, 7, 64, 100, 127, 1000}) {
            double[] re = randomSignal(n, random);
            double[] im = randomSignal(n, random);
            double timeEnergy = 0.0;
            for (int i = 0; i < n; i++) timeEnergy += re[i] * re[i] + im[i] * im[i];
            FastFourierTransform.of(n).forward(re, im);
            double frequencyEnergy = 0.0;
            for (int i = 0; i < n; i++) frequencyEnergy += re[i] * re[i] + im[i] * im[i];

            assertEquals(timeEnergy, frequencyEnergy / n, 1.0e-12 * timeEnergy, "n=" + n);
        }
    }

    @Test
    void aCircularShiftMultipliesTheSpectrumByAPhaseRamp() {
        Random random = new Random(83);
        for (int n : new int[]{16, 30, 97}) {
            int shift = 5;
            double[] re = randomSignal(n, random);
            double[] im = randomSignal(n, random);
            double[] shiftedRe = new double[n];
            double[] shiftedIm = new double[n];
            for (int j = 0; j < n; j++) {
                shiftedRe[(j + shift) % n] = re[j];
                shiftedIm[(j + shift) % n] = im[j];
            }
            FastFourierTransform plan = FastFourierTransform.of(n);
            plan.forward(re, im);
            plan.forward(shiftedRe, shiftedIm);

            for (int k = 0; k < n; k++) {
                double angle = -2.0 * Math.PI * ((long) k * shift % n) / n;
                double expectedRe = re[k] * Math.cos(angle) - im[k] * Math.sin(angle);
                double expectedIm = re[k] * Math.sin(angle) + im[k] * Math.cos(angle);
                assertEquals(expectedRe, shiftedRe[k], 1.0e-12, "n=" + n + " k=" + k);
                assertEquals(expectedIm, shiftedIm[k], 1.0e-12, "n=" + n + " k=" + k);
            }
        }
    }

    @Test
    void multiplyingSpectraGivesCircularConvolution() {
        Random random = new Random(84);
        for (int n : new int[]{12, 16, 25}) {
            double[] a = randomSignal(n, random);
            double[] b = randomSignal(n, random);
            double[] direct = new double[n];
            for (int i = 0; i < n; i++)
                for (int j = 0; j < n; j++) direct[(i + j) % n] += a[i] * b[j];

            FastFourierTransform plan = FastFourierTransform.of(n);
            double[] ar = a.clone();
            double[] ai = new double[n];
            double[] br = b.clone();
            double[] bi = new double[n];
            plan.forward(ar, ai);
            plan.forward(br, bi);
            double[] pr = new double[n];
            double[] pi = new double[n];
            for (int k = 0; k < n; k++) {
                pr[k] = ar[k] * br[k] - ai[k] * bi[k];
                pi[k] = ar[k] * bi[k] + ai[k] * br[k];
            }
            plan.inverse(pr, pi);

            for (int i = 0; i < n; i++) {
                assertEquals(direct[i], pr[i], 1.0e-12, "n=" + n + " i=" + i);
                assertEquals(0.0, pi[i], 1.0e-12);
            }
        }
    }

    @Test
    void forwardIsLinear() {
        Random random = new Random(85);
        int n = 50;
        double[] ar = randomSignal(n, random);
        double[] ai = randomSignal(n, random);
        double[] br = randomSignal(n, random);
        double[] bi = randomSignal(n, random);
        double[] sumRe = new double[n];
        double[] sumIm = new double[n];
        for (int i = 0; i < n; i++) {
            sumRe[i] = 2.0 * ar[i] - 3.0 * br[i];
            sumIm[i] = 2.0 * ai[i] - 3.0 * bi[i];
        }
        FastFourierTransform plan = FastFourierTransform.of(n);
        plan.forward(ar, ai);
        plan.forward(br, bi);
        plan.forward(sumRe, sumIm);

        for (int k = 0; k < n; k++) {
            assertEquals(2.0 * ar[k] - 3.0 * br[k], sumRe[k], 1.0e-12);
            assertEquals(2.0 * ai[k] - 3.0 * bi[k], sumIm[k], 1.0e-12);
        }
    }

    @Test
    void inverseUndoesForwardForPowerOfTwoAndArbitrarySizes() {
        Random random = new Random(86);
        for (int n : new int[]{1, 2, 3, 5, 8, 12, 17, 64, 100, 243, 1000, 1024, 4096, 5000}) {
            double[] re = randomSignal(n, random);
            double[] im = randomSignal(n, random);
            double[] r = re.clone();
            double[] i = im.clone();
            FastFourierTransform plan = FastFourierTransform.of(n);

            plan.forward(r, i);
            plan.inverse(r, i);

            assertTrue(relativeError(re, im, r, i) < 2.0e-15, "round trip, n=" + n);
        }
    }

    @Test
    void realInputGivesAConjugateSymmetricSpectrum() {
        Random random = new Random(87);
        for (int n : new int[]{8, 15, 100}) {
            double[] re = randomSignal(n, random);
            double[] im = new double[n];
            FastFourierTransform.of(n).forward(re, im);
            for (int k = 1; k < n; k++) {
                assertEquals(re[k], re[n - k], 1.0e-12, "n=" + n + " k=" + k);
                assertEquals(im[k], -im[n - k], 1.0e-12, "n=" + n + " k=" + k);
            }
        }
    }

    @Test
    void aPlanCanBeSharedAcrossThreads() {
        int n = 400; // Bluestein: also exercises the per-call scratch buffers.
        FastFourierTransform plan = FastFourierTransform.of(n);
        double[][] inputs = new double[64][];
        double[][] expected = new double[64][];
        Random random = new Random(88);
        for (int t = 0; t < inputs.length; t++) {
            inputs[t] = randomSignal(n, random);
            double[] re = inputs[t].clone();
            plan.forward(re, new double[n]);
            expected[t] = re;
        }

        boolean allEqual = IntStream.range(0, inputs.length).parallel().allMatch(t -> {
            double[] re = inputs[t].clone();
            plan.forward(re, new double[n]);
            return java.util.Arrays.equals(expected[t], re);
        });

        assertTrue(allEqual, "concurrent transforms must be bit-identical to sequential ones");
    }

    @Test
    void aLargePrimeLengthMatchesDirectEvaluationOfSelectedBins() {
        int n = 30011; // prime, so Bluestein is the only possible path
        Random random = new Random(89);
        double[] re = randomSignal(n, random);
        double[] im = randomSignal(n, random);
        double[] r = re.clone();
        double[] i = im.clone();
        FastFourierTransform.of(n).forward(r, i);

        double scale = Math.sqrt(n);
        for (int k : new int[]{0, 1, 777, 15005, 30010}) {
            double sr = 0.0;
            double si = 0.0;
            for (int j = 0; j < n; j++) {
                double angle = -2.0 * Math.PI * ((long) j * k % n) / n;
                sr += re[j] * Math.cos(angle) - im[j] * Math.sin(angle);
                si += re[j] * Math.sin(angle) + im[j] * Math.cos(angle);
            }
            assertEquals(sr, r[k], 1.0e-12 * scale, "real bin " + k);
            assertEquals(si, i[k], 1.0e-12 * scale, "imag bin " + k);
        }
    }

    @Test
    void planMetadataAndTrivialSizes() {
        assertTrue(FastFourierTransform.of(1).isPowerOfTwo());
        assertTrue(FastFourierTransform.of(1024).isPowerOfTwo());
        assertFalse(FastFourierTransform.of(1000).isPowerOfTwo());
        assertEquals(400, FastFourierTransform.of(400).size());

        double[] re = {3.5};
        double[] im = {-1.25};
        FastFourierTransform.of(1).forward(re, im);
        assertEquals(3.5, re[0]);
        assertEquals(-1.25, im[0]);
    }

    @Test
    void invalidArgumentsAreRejected() {
        FastFourierTransform plan = FastFourierTransform.of(8);

        assertThrows(IllegalArgumentException.class, () -> FastFourierTransform.of(0));
        assertThrows(IllegalArgumentException.class, () -> FastFourierTransform.of(-4));
        assertThrows(IllegalArgumentException.class, () -> FastFourierTransform.of(Integer.MAX_VALUE));
        assertThrows(NullPointerException.class, () -> plan.forward(null, new double[8]));
        assertThrows(NullPointerException.class, () -> plan.inverse(new double[8], null));
        assertThrows(IllegalArgumentException.class, () -> plan.forward(new double[7], new double[8]));
        assertThrows(IllegalArgumentException.class, () -> plan.inverse(new double[8], new double[9]));
    }
}
