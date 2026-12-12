package tech.kayys.aljabr.linalg;

import static tech.kayys.aljabr.linalg.KrylovResult.Termination.BREAKDOWN;
import static tech.kayys.aljabr.linalg.KrylovResult.Termination.CONVERGED;
import static tech.kayys.aljabr.linalg.KrylovResult.Termination.MAX_ITERATIONS;

import java.util.Objects;

/**
 * Preconditioned conjugate gradient method for symmetric positive-definite
 * systems {@code A*x = b}.
 *
 * <p>The operator must be symmetric positive definite; this is not checked up
 * front (it cannot be, for a matrix-free operator). Non-positive curvature
 * {@code p^T*A*p <= 0} is detected during iteration and reported as
 * {@link KrylovResult.Termination#BREAKDOWN} rather than returning a wrong
 * answer. Use {@link Gmres} for general non-symmetric systems.</p>
 *
 * <p>A preconditioner is an operator that applies an approximation of
 * {@code A^-1}; it must also be symmetric positive definite. When the
 * recurrence residual meets the tolerance, the true residual
 * {@code b - A*x} is recomputed and the iteration restarts from it if it
 * does not (the recurrence residual can drift away from the true one in
 * floating point), so {@link KrylovResult#converged()} always refers to the
 * true residual.</p>
 *
 * <p>The implementation is a deterministic, sequential CPU reference.</p>
 */
public final class ConjugateGradient {
    private ConjugateGradient() {}

    /** Solves with default options, zero initial guess and no preconditioner. */
    public static KrylovResult solve(LinearOperator a, Vector b) {
        Objects.requireNonNull(a, "a");
        return solve(a, b, null, null, KrylovOptions.forSize(a.rows()));
    }

    /** Solves with a zero initial guess and no preconditioner. */
    public static KrylovResult solve(LinearOperator a, Vector b, KrylovOptions options) {
        return solve(a, b, null, null, options);
    }

    /**
     * Solves {@code A*x = b}.
     *
     * @param initialGuess starting iterate, or {@code null} for the zero vector
     * @param preconditioner operator applying an SPD approximation of {@code A^-1}, or {@code null} for none
     * @throws IllegalArgumentException if shapes are inconsistent
     * @throws IllegalStateException if an operator returns a vector of the wrong size
     */
    public static KrylovResult solve(LinearOperator a, Vector b, Vector initialGuess,
                                     LinearOperator preconditioner, KrylovOptions options) {
        int n = KrylovSupport.requireSystem(a, b, initialGuess, preconditioner, options);
        double[] rhs = b.toArray();
        double rhsNorm = KrylovSupport.norm2(rhs);
        double threshold = KrylovSupport.threshold(options, rhsNorm);
        double[] x = initialGuess == null ? new double[n] : initialGuess.toArray();

        double[] r = KrylovSupport.residual(a, rhs, x);
        double residualNorm = KrylovSupport.norm2(r);
        if (residualNorm <= threshold) return KrylovSupport.result(x, 0, CONVERGED, residualNorm, rhsNorm);

        double[] z = KrylovSupport.precondition(preconditioner, r);
        double[] p = z.clone();
        double rz = KrylovSupport.dot(r, z);
        int iterations = 0;
        if (!(rz > 0.0) || !Double.isFinite(rz))
            return KrylovSupport.result(x, iterations, BREAKDOWN, residualNorm, rhsNorm);

        while (iterations < options.maxIterations()) {
            double[] ap = KrylovSupport.apply(a, p, n);
            double curvature = KrylovSupport.dot(p, ap);
            if (!(curvature > 0.0) || !Double.isFinite(curvature))
                return KrylovSupport.result(x, iterations, BREAKDOWN, residualNorm, rhsNorm);
            double alpha = rz / curvature;

            double[] nextX = x.clone();
            KrylovSupport.axpy(alpha, p, nextX);
            double[] nextR = r.clone();
            KrylovSupport.axpy(-alpha, ap, nextR);
            iterations++;
            if (!Double.isFinite(alpha) || !KrylovSupport.allFinite(nextX) || !KrylovSupport.allFinite(nextR))
                return KrylovSupport.result(x, iterations, BREAKDOWN, residualNorm, rhsNorm);
            x = nextX;
            r = nextR;

            if (KrylovSupport.norm2(r) <= threshold) {
                // Verify against the true residual before declaring success.
                r = KrylovSupport.residual(a, rhs, x);
                residualNorm = KrylovSupport.norm2(r);
                if (residualNorm <= threshold)
                    return KrylovSupport.result(x, iterations, CONVERGED, residualNorm, rhsNorm);
                z = KrylovSupport.precondition(preconditioner, r);
                p = z.clone();
                rz = KrylovSupport.dot(r, z);
                if (!(rz > 0.0) || !Double.isFinite(rz))
                    return KrylovSupport.result(x, iterations, BREAKDOWN, residualNorm, rhsNorm);
                continue;
            }

            z = KrylovSupport.precondition(preconditioner, r);
            double nextRz = KrylovSupport.dot(r, z);
            if (!(nextRz > 0.0) || !Double.isFinite(nextRz)) {
                residualNorm = KrylovSupport.norm2(KrylovSupport.residual(a, rhs, x));
                return KrylovSupport.result(x, iterations, BREAKDOWN, residualNorm, rhsNorm);
            }
            double beta = nextRz / rz;
            for (int i = 0; i < n; i++) p[i] = Math.fma(beta, p[i], z[i]);
            rz = nextRz;
        }
        residualNorm = KrylovSupport.norm2(KrylovSupport.residual(a, rhs, x));
        return KrylovSupport.result(x, iterations, MAX_ITERATIONS, residualNorm, rhsNorm);
    }
}
