package tech.kayys.aljabr.signal;

/**
 * Accurate evaluation of the roots of unity {@code cos(2*pi*k/n)} and
 * {@code sin(2*pi*k/n)}.
 *
 * <p>Each angle is reduced by octant symmetry to {@code [0, pi/4]} before the
 * trigonometric call, so the argument is small, the result has near-ulp
 * accuracy for every {@code k}, and the exact values at multiples of
 * {@code pi/2} ({@code 0, +-1}) and {@code pi/4} ({@code +-sqrt(1/2)}) are
 * produced exactly. This is what makes transforms of structured inputs
 * (impulses, constants, pure tones) clean to the last bit instead of leaving
 * round-off residue, and it avoids the error growth of the common
 * {@code w *= step} recurrence.</p>
 */
final class Twiddles {
    private static final double QUARTER_PI = Math.PI / 4.0;
    private static final double SQRT_HALF = Math.sqrt(0.5);

    private Twiddles() {}

    /**
     * Fills {@code cos[k] = cos(2*pi*k/period)} and {@code sin[k] = sin(2*pi*k/period)}
     * for {@code k = 0, 1, ..., cos.length - 1}.
     *
     * @param period the number of equal angular steps in a full turn; must be positive
     */
    static void fill(double[] cos, double[] sin, int period) {
        for (int k = 0; k < cos.length; k++) {
            evaluate(k, period, cos, sin, k);
        }
    }

    /** Evaluates one pair for an arbitrary non-negative index {@code k}, reduced modulo {@code period}. */
    static void evaluate(long k, int period, double[] cos, double[] sin, int slot) {
        long reduced = k % period;
        long scaled = 8L * reduced;
        int octant = (int) (scaled / period);
        long remainder = scaled - (long) octant * period;
        // Odd octants mirror: the in-octant angle is measured from the far end.
        boolean mirrored = (octant & 1) != 0;
        long steps = mirrored ? period - remainder : remainder;

        double c;
        double s;
        if (steps == 0) {
            c = 1.0;
            s = 0.0;
        } else if (steps == period) {
            c = SQRT_HALF;
            s = SQRT_HALF;
        } else {
            double phi = QUARTER_PI * ((double) steps / period);
            c = Math.cos(phi);
            s = Math.sin(phi);
        }
        // (c, s) = (cos phi, sin phi) with phi in [0, pi/4]; map to the true octant.
        double x;
        double y;
        switch (octant) {
            case 0 -> { x = c; y = s; }
            case 1 -> { x = s; y = c; }
            case 2 -> { x = -s; y = c; }
            case 3 -> { x = -c; y = s; }
            case 4 -> { x = -c; y = -s; }
            case 5 -> { x = -s; y = -c; }
            case 6 -> { x = s; y = -c; }
            default -> { x = c; y = -s; }
        }
        // Adding 0.0 turns -0.0 into +0.0 so exact zeros never carry a sign.
        cos[slot] = x + 0.0;
        sin[slot] = y + 0.0;
    }
}
