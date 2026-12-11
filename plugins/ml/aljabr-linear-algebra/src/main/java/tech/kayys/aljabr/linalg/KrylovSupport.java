package tech.kayys.aljabr.linalg;

import java.util.Objects;
import tech.kayys.aljabr.numerics.StableNorm;

/** Array-level helpers shared by {@link ConjugateGradient} and {@link Gmres}. Internal. */
final class KrylovSupport {
    private KrylovSupport() {}

    /** Validates a square system and returns its order. */
    static int requireSystem(LinearOperator a, Vector b, Vector initialGuess, LinearOperator preconditioner,
                             KrylovOptions options) {
        Objects.requireNonNull(a, "a");
        Objects.requireNonNull(b, "b");
        Objects.requireNonNull(options, "options");
        if (a.rows() != a.columns())
            throw new IllegalArgumentException("Krylov solvers require a square operator, but it is "
                    + a.rows() + "x" + a.columns());
        int n = a.rows();
        if (b.size() != n) throw new IllegalArgumentException("right-hand side size must equal operator size");
        if (initialGuess != null && initialGuess.size() != n)
            throw new IllegalArgumentException("initial guess size must equal operator size");
        if (preconditioner != null && (preconditioner.rows() != n || preconditioner.columns() != n))
            throw new IllegalArgumentException("preconditioner must be square with the operator's order");
        return n;
    }

    static double threshold(KrylovOptions options, double rhsNorm) {
        return Math.max(options.relativeTolerance() * rhsNorm, options.absoluteTolerance());
    }

    static double[] apply(LinearOperator operator, double[] x, int expectedSize) {
        Vector y = operator.apply(Vector.of(x));
        if (y == null || y.size() != expectedSize)
            throw new IllegalStateException("operator returned "
                    + (y == null ? "null" : "a vector of size " + y.size()) + ", expected size " + expectedSize);
        return y.toArray();
    }

    static double[] precondition(LinearOperator preconditioner, double[] x) {
        return preconditioner == null ? x.clone() : apply(preconditioner, x, x.length);
    }

    /** Returns {@code b - A*x}. */
    static double[] residual(LinearOperator a, double[] b, double[] x) {
        double[] ax = apply(a, x, b.length);
        double[] r = new double[b.length];
        for (int i = 0; i < r.length; i++) r[i] = b[i] - ax[i];
        return r;
    }

    static double dot(double[] u, double[] v) {
        double sum = 0.0;
        for (int i = 0; i < u.length; i++) sum = Math.fma(u[i], v[i], sum);
        return sum;
    }

    static double norm2(double[] v) {
        StableNorm norm = new StableNorm();
        for (double value : v) norm.add(value);
        return norm.value();
    }

    /** {@code y += alpha*x}. */
    static void axpy(double alpha, double[] x, double[] y) {
        for (int i = 0; i < y.length; i++) y[i] = Math.fma(alpha, x[i], y[i]);
    }

    static boolean allFinite(double[] v) {
        for (double value : v) if (!Double.isFinite(value)) return false;
        return true;
    }

    static KrylovResult result(double[] x, int iterations, KrylovResult.Termination termination,
                               double residualNorm, double rhsNorm) {
        double relative = rhsNorm == 0.0
                ? (residualNorm == 0.0 ? 0.0 : Double.POSITIVE_INFINITY)
                : residualNorm / rhsNorm;
        return new KrylovResult(Vector.of(x), iterations, termination, residualNorm, relative);
    }
}
