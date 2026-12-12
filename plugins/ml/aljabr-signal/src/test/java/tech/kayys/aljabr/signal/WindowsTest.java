package tech.kayys.aljabr.signal;

import static org.junit.jupiter.api.Assertions.*;

import org.junit.jupiter.api.Test;

/** Window values are numpy references ({@code numpy.hanning/hamming/blackman}) plus structural properties. */
class WindowsTest {

    private static final double[] HANN_8 = {0.0, 0.18825509907063326, 0.6112604669781572, 0.9504844339512095,
            0.9504844339512095, 0.6112604669781572, 0.18825509907063326, 0.0};
    private static final double[] HAMMING_7 = {0.08000000000000002, 0.31000000000000016, 0.7700000000000001, 1.0,
            0.7700000000000001, 0.31000000000000016, 0.08000000000000002};
    private static final double[] BLACKMAN_9 = {-1.3877787807814457e-17, 0.06644660940672624, 0.34, 0.7735533905932738,
            0.9999999999999999, 0.7735533905932738, 0.34, 0.06644660940672624, -1.3877787807814457e-17};
    private static final double[] HANN_8_PERIODIC = {0.0, 0.14644660940672627, 0.5, 0.8535533905932737, 1.0,
            0.8535533905932737, 0.5, 0.14644660940672627};
    private static final double[] HAMMING_8_PERIODIC = {0.08000000000000002, 0.21473088065418822, 0.54, 0.865269119345812,
            1.0, 0.865269119345812, 0.54, 0.21473088065418822};
    private static final double[] BLACKMAN_8_PERIODIC = {-1.3877787807814457e-17, 0.06644660940672624, 0.34,
            0.7735533905932738, 0.9999999999999999, 0.7735533905932738, 0.34, 0.06644660940672624};

    @Test
    void symmetricWindowsMatchNumpy() {
        assertArrayEquals(HANN_8, Windows.hann(8, false), 1.0e-15);
        assertArrayEquals(HAMMING_7, Windows.hamming(7, false), 1.0e-15);
        assertArrayEquals(BLACKMAN_9, Windows.blackman(9, false), 1.0e-15);
    }

    @Test
    void periodicWindowsAreTheSymmetricWindowOfOneMoreSampleWithTheLastDropped() {
        assertArrayEquals(HANN_8_PERIODIC, Windows.hann(8, true), 1.0e-15);
        assertArrayEquals(HAMMING_8_PERIODIC, Windows.hamming(8, true), 1.0e-15);
        assertArrayEquals(BLACKMAN_8_PERIODIC, Windows.blackman(8, true), 1.0e-15);
        for (int n : new int[]{2, 5, 16, 400}) {
            double[] longer = Windows.hann(n + 1, false);
            double[] periodic = Windows.hann(n, true);
            for (int i = 0; i < n; i++) assertEquals(longer[i], periodic[i], 1.0e-15, "n=" + n + " i=" + i);
        }
    }

    @Test
    void symmetricWindowsAreSymmetricAndHannHasExactZeroEnds() {
        for (int n : new int[]{2, 3, 8, 9, 100, 401}) {
            for (double[] w : new double[][]{Windows.hann(n, false), Windows.hamming(n, false), Windows.blackman(n, false)}) {
                for (int i = 0; i < n; i++) assertEquals(w[n - 1 - i], w[i], 1.0e-15, "n=" + n + " i=" + i);
            }
            double[] hann = Windows.hann(n, false);
            assertEquals(0.0, hann[0]);
            assertEquals(0.0, hann[n - 1]);
        }
    }

    @Test
    void periodicHannSumsToHalfTheLengthAndOverlapAddsToOne() {
        for (int n : new int[]{4, 8, 16, 400, 512}) {
            double[] w = Windows.hann(n, true);
            double sum = 0.0;
            for (double v : w) sum += v;
            assertEquals(n / 2.0, sum, 1.0e-12, "sum, n=" + n);
            // 50% overlap-add: w[i] + w[i + n/2] == 1 for every i (constant-overlap-add property).
            for (int i = 0; i < n / 2; i++) assertEquals(1.0, w[i] + w[i + n / 2], 1.0e-14, "COLA, n=" + n + " i=" + i);
        }
    }

    @Test
    void peakAndRangeProperties() {
        double[] hamming = Windows.hamming(101, false);
        double[] blackman = Windows.blackman(101, false);
        assertEquals(1.0, hamming[50], 1.0e-15);
        assertEquals(1.0, blackman[50], 1.0e-15);
        assertEquals(0.08, hamming[0], 1.0e-15);
        for (double v : hamming) assertTrue(v >= 0.08 - 1.0e-15 && v <= 1.0 + 1.0e-15);
    }

    @Test
    void lengthOneAndRectangularWindows() {
        assertArrayEquals(new double[]{1.0}, Windows.hann(1, false));
        assertArrayEquals(new double[]{1.0}, Windows.hamming(1, true));
        assertArrayEquals(new double[]{1.0}, Windows.blackman(1, false));
        assertArrayEquals(new double[]{1.0, 1.0, 1.0}, Windows.rectangular(3));
    }

    @Test
    void nonPositiveLengthsAreRejected() {
        assertThrows(IllegalArgumentException.class, () -> Windows.hann(0, true));
        assertThrows(IllegalArgumentException.class, () -> Windows.hamming(-1, false));
        assertThrows(IllegalArgumentException.class, () -> Windows.blackman(0, false));
        assertThrows(IllegalArgumentException.class, () -> Windows.rectangular(0));
    }
}
