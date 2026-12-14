package tech.kayys.aljabr.numerics;

/** Evaluation of Chebyshev series, shared by the fitted special-function approximations. */
final class Chebyshev {
    private Chebyshev() {}

    /**
     * Clenshaw evaluation of {@code c[0]/2 + sum_{k>=1} c[k] * T_k(s)} for {@code s} in {@code [-1, 1]}.
     */
    static double evaluate(double[] c, double s) {
        double twoS = 2.0 * s;
        double b1 = 0.0;
        double b2 = 0.0;
        for (int k = c.length - 1; k >= 1; k--) {
            double next = twoS * b1 - b2 + c[k];
            b2 = b1;
            b1 = next;
        }
        return s * b1 - b2 + 0.5 * c[0];
    }
}
