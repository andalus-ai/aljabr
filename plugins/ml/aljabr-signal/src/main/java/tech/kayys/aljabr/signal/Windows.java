package tech.kayys.aljabr.signal;

/**
 * Standard tapering windows for spectral analysis.
 *
 * <p>Every factory takes a {@code periodic} flag. A <em>symmetric</em> window
 * (the {@code numpy.hanning}, {@code scipy.signal.get_window(..., fftbins=False)}
 * convention) reaches its end values at both ends and is the right choice for
 * filter design. A <em>periodic</em> window (the
 * {@code scipy.signal.get_window} default, {@code torch.hann_window} default,
 * and the one used for short-time Fourier analysis) is the symmetric window of
 * length {@code n + 1} with its last sample dropped, so consecutive frames
 * overlap-add to a constant for suitable hop sizes.</p>
 */
public final class Windows {
    private Windows() {}

    /** Returns the all-ones window of the given length. */
    public static double[] rectangular(int length) {
        requireLength(length);
        double[] window = new double[length];
        java.util.Arrays.fill(window, 1.0);
        return window;
    }

    /** Returns the Hann window {@code 0.5 - 0.5*cos(2*pi*i/(N-1))}, where {@code N} is {@code length} (symmetric) or {@code length + 1} (periodic). */
    public static double[] hann(int length, boolean periodic) {
        return cosineSum(length, periodic, 0.5, 0.5, 0.0);
    }

    /** Returns the Hamming window {@code 0.54 - 0.46*cos(2*pi*i/(N-1))}. */
    public static double[] hamming(int length, boolean periodic) {
        return cosineSum(length, periodic, 0.54, 0.46, 0.0);
    }

    /** Returns the Blackman window {@code 0.42 - 0.5*cos(2*pi*i/(N-1)) + 0.08*cos(4*pi*i/(N-1))}. */
    public static double[] blackman(int length, boolean periodic) {
        return cosineSum(length, periodic, 0.42, 0.5, 0.08);
    }

    /** {@code w[i] = a0 - a1*cos(2*pi*i/(N-1)) + a2*cos(4*pi*i/(N-1))}. */
    private static double[] cosineSum(int length, boolean periodic, double a0, double a1, double a2) {
        requireLength(length);
        double[] window = new double[length];
        if (length == 1) {
            window[0] = 1.0;
            return window;
        }
        int denominator = periodic ? length : length - 1;
        double[] cos = new double[1];
        double[] sin = new double[1];
        for (int i = 0; i < length; i++) {
            Twiddles.evaluate(i, denominator, cos, sin, 0);
            double first = cos[0];
            Twiddles.evaluate(2L * i, denominator, cos, sin, 0);
            window[i] = a0 - a1 * first + a2 * cos[0];
        }
        return window;
    }

    private static void requireLength(int length) {
        if (length <= 0) throw new IllegalArgumentException("window length must be positive, but was " + length);
    }
}
