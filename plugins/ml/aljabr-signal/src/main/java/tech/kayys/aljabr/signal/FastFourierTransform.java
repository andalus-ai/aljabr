package tech.kayys.aljabr.signal;

import java.util.Objects;

/**
 * A reusable plan for the discrete Fourier transform of one fixed length.
 *
 * <p>The forward transform of a complex sequence {@code x} of length {@code n} is
 * {@code X[k] = sum_j x[j] * exp(-2*pi*i*j*k/n)}, unnormalized, and the inverse
 * transform uses {@code exp(+2*pi*i*j*k/n)} and divides by {@code n}, so
 * {@code inverse(forward(x)) == x} up to round-off. These are the same
 * conventions as {@code numpy.fft.fft} and {@code numpy.fft.ifft}.</p>
 *
 * <p>Complex data is held in separate real and imaginary arrays and is
 * transformed <em>in place</em>. Any length {@code n >= 1} is supported:</p>
 * <ul>
 *   <li>powers of two use an iterative radix-2 decimation-in-time algorithm,
 *       {@code O(n log n)};</li>
 *   <li>every other length uses Bluestein's chirp-z algorithm over a
 *       power-of-two convolution, also {@code O(n log n)} (with a larger
 *       constant, so prefer power-of-two lengths where you have a choice).</li>
 * </ul>
 *
 * <p>Twiddle factors and chirps are evaluated directly from octant-reduced
 * angles rather than by recurrence, so accuracy does not degrade with length
 * (see {@code docs}). A plan is immutable, so one instance may be shared
 * between threads; each call allocates its own scratch space where needed.
 * Create the plan once and reuse it for many transforms of the same length.</p>
 *
 * <p>Input values are not validated: a {@code NaN} or infinity in the input
 * propagates to (most of) the output, as with other FFT libraries. The
 * implementation is pure Java and deterministic.</p>
 */
public final class FastFourierTransform {
    /** Longest supported Bluestein convolution length, bounding memory use and int arithmetic. */
    private static final long MAX_CONVOLUTION_LENGTH = 1L << 30;

    private final int size;
    private final boolean powerOfTwo;

    // Power-of-two plan.
    private final double[] twiddleCos;      // cos(2*pi*t/size), t < size/2
    private final double[] twiddleNegSin;   // -sin(2*pi*t/size)
    private final int[] bitReversed;

    // Bluestein plan.
    private final FastFourierTransform convolution;
    private final double[] chirpRe;         // exp(-i*pi*j^2/size)
    private final double[] chirpIm;
    private final double[] kernelRe;        // FFT of the conjugate chirp, zero-padded cyclically
    private final double[] kernelIm;

    private FastFourierTransform(int size) {
        this.size = size;
        this.powerOfTwo = Integer.bitCount(size) == 1;
        if (powerOfTwo) {
            int half = Math.max(size / 2, 0);
            twiddleCos = new double[half];
            double[] sin = new double[half];
            Twiddles.fill(twiddleCos, sin, size);
            for (int i = 0; i < half; i++) sin[i] = -sin[i];
            twiddleNegSin = sin;
            bitReversed = bitReversal(size);
            convolution = null;
            chirpRe = chirpIm = kernelRe = kernelIm = null;
            return;
        }

        long required = 2L * size - 1L;
        long length = Long.highestOneBit(required);
        if (length < required) length <<= 1;
        if (length > MAX_CONVOLUTION_LENGTH)
            throw new IllegalArgumentException("transform size " + size + " is too large");
        int m = (int) length;
        convolution = new FastFourierTransform(m);
        twiddleCos = twiddleNegSin = null;
        bitReversed = null;

        chirpRe = new double[size];
        chirpIm = new double[size];
        double[] c = new double[1];
        double[] s = new double[1];
        kernelRe = new double[m];
        kernelIm = new double[m];
        for (int j = 0; j < size; j++) {
            // exp(-i*pi*j^2/size) = exp(-2*pi*i*(j^2 mod 2*size)/(2*size)); reducing j^2 first keeps angles small.
            Twiddles.evaluate((long) j * j, 2 * size, c, s, 0);
            chirpRe[j] = c[0];
            chirpIm[j] = -s[0];
            // The kernel is the conjugate chirp, symmetric in j.
            kernelRe[j] = c[0];
            kernelIm[j] = s[0];
            if (j != 0) {
                kernelRe[m - j] = c[0];
                kernelIm[m - j] = s[0];
            }
        }
        convolution.forward(kernelRe, kernelIm);
    }

    /**
     * Creates a plan for transforms of {@code size} points.
     *
     * @throws IllegalArgumentException if {@code size} is not positive or is too large to plan
     */
    public static FastFourierTransform of(int size) {
        if (size <= 0) throw new IllegalArgumentException("size must be positive, but was " + size);
        return new FastFourierTransform(size);
    }

    /** Returns the transform length. */
    public int size() { return size; }

    /** Returns whether this plan uses the radix-2 algorithm (the length is a power of two). */
    public boolean isPowerOfTwo() { return powerOfTwo; }

    /**
     * Replaces {@code (real, imaginary)} by its forward discrete Fourier transform.
     *
     * @throws NullPointerException if an array is null
     * @throws IllegalArgumentException if an array length differs from {@link #size()}
     */
    public void forward(double[] real, double[] imaginary) {
        requireLength(real, "real");
        requireLength(imaginary, "imaginary");
        if (powerOfTwo) {
            radix2(real, imaginary);
        } else {
            bluestein(real, imaginary);
        }
    }

    /**
     * Replaces {@code (real, imaginary)} by its inverse discrete Fourier transform,
     * including the {@code 1/n} normalization.
     *
     * @throws NullPointerException if an array is null
     * @throws IllegalArgumentException if an array length differs from {@link #size()}
     */
    public void inverse(double[] real, double[] imaginary) {
        requireLength(real, "real");
        requireLength(imaginary, "imaginary");
        // IDFT(x) = conj(DFT(conj(x))) / n.
        for (int i = 0; i < size; i++) imaginary[i] = -imaginary[i];
        forward(real, imaginary);
        for (int i = 0; i < size; i++) {
            real[i] /= size;
            imaginary[i] = -imaginary[i] / size;
        }
    }

    private void requireLength(double[] values, String name) {
        Objects.requireNonNull(values, name);
        if (values.length != size)
            throw new IllegalArgumentException(name + " length " + values.length + " must equal the plan size " + size);
    }

    private void radix2(double[] re, double[] im) {
        int n = size;
        for (int i = 0; i < n; i++) {
            int j = bitReversed[i];
            if (i < j) {
                double t = re[i]; re[i] = re[j]; re[j] = t;
                t = im[i]; im[i] = im[j]; im[j] = t;
            }
        }
        for (int length = 2; length <= n; length <<= 1) {
            int half = length >>> 1;
            int stride = n / length;
            for (int start = 0; start < n; start += length) {
                for (int offset = 0, t = 0; offset < half; offset++, t += stride) {
                    double wr = twiddleCos[t];
                    double wi = twiddleNegSin[t];
                    int even = start + offset;
                    int odd = even + half;
                    double xr = re[odd] * wr - im[odd] * wi;
                    double xi = re[odd] * wi + im[odd] * wr;
                    re[odd] = re[even] - xr;
                    im[odd] = im[even] - xi;
                    re[even] += xr;
                    im[even] += xi;
                }
            }
        }
    }

    /** Bluestein: X[k] = w[k] * sum_j (x[j] * w[j]) * conj(w[k - j]) with w[j] = exp(-i*pi*j^2/n). */
    private void bluestein(double[] re, double[] im) {
        int m = convolution.size;
        double[] workRe = new double[m];
        double[] workIm = new double[m];
        for (int j = 0; j < size; j++) {
            workRe[j] = re[j] * chirpRe[j] - im[j] * chirpIm[j];
            workIm[j] = re[j] * chirpIm[j] + im[j] * chirpRe[j];
        }
        convolution.radix2(workRe, workIm);
        for (int i = 0; i < m; i++) {
            double r = workRe[i] * kernelRe[i] - workIm[i] * kernelIm[i];
            double q = workRe[i] * kernelIm[i] + workIm[i] * kernelRe[i];
            workRe[i] = r;
            workIm[i] = q;
        }
        convolution.inverse(workRe, workIm);
        for (int k = 0; k < size; k++) {
            re[k] = workRe[k] * chirpRe[k] - workIm[k] * chirpIm[k];
            im[k] = workRe[k] * chirpIm[k] + workIm[k] * chirpRe[k];
        }
    }

    private static int[] bitReversal(int n) {
        int[] reversed = new int[n];
        if (n <= 1) return reversed;
        int bits = Integer.numberOfTrailingZeros(n);
        for (int i = 1; i < n; i++) {
            reversed[i] = (reversed[i >>> 1] >>> 1) | ((i & 1) << (bits - 1));
        }
        return reversed;
    }
}
