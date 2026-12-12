package tech.kayys.aljabr.signal;

import java.util.Objects;

/**
 * A reusable plan for the discrete Fourier transform of a <em>real</em>
 * sequence of one fixed length, with the conventions of
 * {@code numpy.fft.rfft} and {@code numpy.fft.irfft}.
 *
 * <p>For {@code n} real samples the forward transform returns only the
 * non-redundant half of the spectrum, bins {@code 0 .. n/2} (that is
 * {@link #spectrumSize()} {@code = n/2 + 1} bins); the remaining bins are
 * their complex conjugates. Bin 0 is the sum of the samples and, for even
 * {@code n}, bin {@code n/2} (the Nyquist bin) is purely real.</p>
 *
 * <p>For even {@code n} the transform packs the samples into a complex
 * sequence of length {@code n/2}, performs one complex transform of that
 * length, and unscrambles the result, which is about twice as fast as
 * transforming the real signal as complex data. Odd lengths fall back to a
 * full complex transform. All lengths {@code n >= 1} are supported.</p>
 *
 * <p>A plan is immutable and may be shared between threads. The
 * implementation is pure Java and deterministic. Input values are not
 * validated; see {@link FastFourierTransform}.</p>
 */
public final class RealFastFourierTransform {
    private final int size;
    private final int spectrumSize;
    private final FastFourierTransform complex;   // length size/2 for even sizes, size for odd sizes
    private final double[] twiddleCos;            // cos(2*pi*k/size), k = 0 .. size/2 (even sizes only)
    private final double[] twiddleSin;

    private RealFastFourierTransform(int size) {
        this.size = size;
        this.spectrumSize = size / 2 + 1;
        if ((size & 1) == 0) {
            this.complex = FastFourierTransform.of(size / 2);
            this.twiddleCos = new double[size / 2 + 1];
            this.twiddleSin = new double[size / 2 + 1];
            Twiddles.fill(twiddleCos, twiddleSin, size);
        } else {
            this.complex = FastFourierTransform.of(size);
            this.twiddleCos = null;
            this.twiddleSin = null;
        }
    }

    /**
     * Creates a plan for real transforms of {@code size} samples.
     *
     * @throws IllegalArgumentException if {@code size} is not positive or is too large to plan
     */
    public static RealFastFourierTransform of(int size) {
        if (size <= 0) throw new IllegalArgumentException("size must be positive, but was " + size);
        return new RealFastFourierTransform(size);
    }

    /** Returns the number of real samples per transform. */
    public int size() { return size; }

    /** Returns the number of spectrum bins produced, {@code size/2 + 1}. */
    public int spectrumSize() { return spectrumSize; }

    /**
     * Computes the non-redundant half-spectrum of {@code input}.
     *
     * @param input {@code size()} real samples; not modified
     * @param realOut receives the real parts of bins {@code 0 .. size/2}; length {@link #spectrumSize()}
     * @param imaginaryOut receives the imaginary parts; length {@link #spectrumSize()}
     * @throws NullPointerException if an array is null
     * @throws IllegalArgumentException if an array has the wrong length
     */
    public void forward(double[] input, double[] realOut, double[] imaginaryOut) {
        requireLength(input, size, "input");
        requireLength(realOut, spectrumSize, "realOut");
        requireLength(imaginaryOut, spectrumSize, "imaginaryOut");

        if ((size & 1) != 0) {
            double[] re = input.clone();
            double[] im = new double[size];
            complex.forward(re, im);
            System.arraycopy(re, 0, realOut, 0, spectrumSize);
            System.arraycopy(im, 0, imaginaryOut, 0, spectrumSize);
            return;
        }

        int m = size / 2;
        double[] zr = new double[m];
        double[] zi = new double[m];
        for (int k = 0; k < m; k++) {
            zr[k] = input[2 * k];
            zi[k] = input[2 * k + 1];
        }
        complex.forward(zr, zi);
        for (int k = 0; k <= m; k++) {
            int a = k % m;
            int b = (m - k) % m;
            double ar = zr[a];
            double ai = zi[a];
            double br = zr[b];
            double bi = -zi[b];                      // conj(Z[m - k])
            double er = 0.5 * (ar + br);             // spectrum of the even samples
            double ei = 0.5 * (ai + bi);
            double or = 0.5 * (ai - bi);             // spectrum of the odd samples: (a - b) / (2i)
            double oi = -0.5 * (ar - br);
            double wr = twiddleCos[k];               // exp(-2*pi*i*k/size)
            double wi = -twiddleSin[k];
            realOut[k] = er + (wr * or - wi * oi);
            imaginaryOut[k] = ei + (wr * oi + wi * or);
        }
    }

    /**
     * Reconstructs the real signal from a half-spectrum, including the {@code 1/n}
     * normalization. The imaginary parts of bin 0 and, for even sizes, of the
     * Nyquist bin are ignored because they are zero for any real signal
     * (the same behavior as {@code numpy.fft.irfft}).
     *
     * @param real real parts of bins {@code 0 .. size/2}; length {@link #spectrumSize()}; not modified
     * @param imaginary imaginary parts; length {@link #spectrumSize()}; not modified
     * @return a new array of {@code size()} samples
     * @throws NullPointerException if an array is null
     * @throws IllegalArgumentException if an array has the wrong length
     */
    public double[] inverse(double[] real, double[] imaginary) {
        requireLength(real, spectrumSize, "real");
        requireLength(imaginary, spectrumSize, "imaginary");

        if ((size & 1) != 0) {
            double[] re = new double[size];
            double[] im = new double[size];
            re[0] = real[0];
            for (int k = 1; k < spectrumSize; k++) {
                re[k] = real[k];
                im[k] = imaginary[k];
                re[size - k] = real[k];
                im[size - k] = -imaginary[k];
            }
            complex.inverse(re, im);
            return re;
        }

        int m = size / 2;
        double[] zr = new double[m];
        double[] zi = new double[m];
        for (int k = 0; k < m; k++) {
            double ar = real[k];
            double ai = k == 0 ? 0.0 : imaginary[k];
            double br = real[m - k];
            double bi = (m - k == m) ? 0.0 : -imaginary[m - k];   // conj(X[m - k]); Nyquist imaginary ignored
            double er = 0.5 * (ar + br);
            double ei = 0.5 * (ai + bi);
            double dr = 0.5 * (ar - br);
            double di = 0.5 * (ai - bi);
            double wr = twiddleCos[k];                            // exp(+2*pi*i*k/size)
            double wi = twiddleSin[k];
            double or = dr * wr - di * wi;                        // odd-sample spectrum: (a - b) * exp(+...) / 2
            double oi = dr * wi + di * wr;
            zr[k] = er - oi;                                      // Z = E + i*O
            zi[k] = ei + or;
        }
        complex.inverse(zr, zi);
        double[] output = new double[size];
        for (int k = 0; k < m; k++) {
            output[2 * k] = zr[k];
            output[2 * k + 1] = zi[k];
        }
        return output;
    }

    private static void requireLength(double[] values, int expected, String name) {
        Objects.requireNonNull(values, name);
        if (values.length != expected)
            throw new IllegalArgumentException(name + " length " + values.length + " must be " + expected);
    }
}
