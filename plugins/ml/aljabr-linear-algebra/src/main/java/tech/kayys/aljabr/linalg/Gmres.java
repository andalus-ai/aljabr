package tech.kayys.aljabr.linalg;

import static tech.kayys.aljabr.linalg.KrylovResult.Termination.BREAKDOWN;
import static tech.kayys.aljabr.linalg.KrylovResult.Termination.CONVERGED;
import static tech.kayys.aljabr.linalg.KrylovResult.Termination.MAX_ITERATIONS;

import java.util.Arrays;
import java.util.Objects;

/**
 * Restarted GMRES(m) for general (non-symmetric) square systems {@code A*x = b}.
 *
 * <p>Each cycle builds an Arnoldi basis of up to {@code restart} vectors with
 * modified Gram-Schmidt (backward stable for GMRES without
 * re-orthogonalization), keeps the least-squares problem triangular through
 * Givens rotations, and updates the iterate. With a preconditioner
 * {@code M^-1} it uses <em>right</em> preconditioning, i.e. it solves
 * {@code A*M^-1*u = b}, {@code x = M^-1*u}, so the minimized residual is the
 * true residual {@code b - A*x}.</p>
 *
 * <p>Each cycle starts from the freshly computed true residual, so
 * {@link KrylovResult#converged()} always refers to the true residual. A
 * restarted method can stagnate on hard problems; that is reported as
 * {@link KrylovResult.Termination#MAX_ITERATIONS}. A singular projected
 * least-squares problem (for example a singular {@code A} with an
 * inconsistent right-hand side) is reported as
 * {@link KrylovResult.Termination#BREAKDOWN}.</p>
 *
 * <p>The implementation is a deterministic, sequential CPU reference. Memory
 * is {@code O(restart * n)}.</p>
 */
public final class Gmres {
    private static final double ULP = Math.ulp(1.0);

    private Gmres() {}

    /** Solves with {@code restart = min(n, 30)}, default options, zero initial guess and no preconditioner. */
    public static KrylovResult solve(LinearOperator a, Vector b) {
        Objects.requireNonNull(a, "a");
        return solve(a, b, null, null, KrylovOptions.forSize(a.rows()), Math.min(a.rows(), 30));
    }

    /** Solves with a zero initial guess and no preconditioner. */
    public static KrylovResult solve(LinearOperator a, Vector b, KrylovOptions options, int restart) {
        return solve(a, b, null, null, options, restart);
    }

    /**
     * Solves {@code A*x = b}.
     *
     * @param initialGuess starting iterate, or {@code null} for the zero vector
     * @param preconditioner operator applying an approximation of {@code A^-1}, or {@code null} for none
     * @param restart Krylov subspace dimension per cycle; positive, and clipped to the system order
     * @throws IllegalArgumentException if shapes are inconsistent or {@code restart} is not positive
     * @throws IllegalStateException if an operator returns a vector of the wrong size
     */
    public static KrylovResult solve(LinearOperator a, Vector b, Vector initialGuess,
                                     LinearOperator preconditioner, KrylovOptions options, int restart) {
        int n = KrylovSupport.requireSystem(a, b, initialGuess, preconditioner, options);
        if (restart <= 0) throw new IllegalArgumentException("restart must be positive");
        int m = Math.min(restart, n);

        double[] rhs = b.toArray();
        double rhsNorm = KrylovSupport.norm2(rhs);
        double threshold = KrylovSupport.threshold(options, rhsNorm);
        double[] x = initialGuess == null ? new double[n] : initialGuess.toArray();

        double[][] basis = new double[m + 1][];
        double[][] h = new double[m + 1][m];
        double[] cosines = new double[m];
        double[] sines = new double[m];
        double[] g = new double[m + 1];
        int iterations = 0;

        while (true) {
            double[] r = KrylovSupport.residual(a, rhs, x);
            double beta = KrylovSupport.norm2(r);
            if (beta <= threshold) return KrylovSupport.result(x, iterations, CONVERGED, beta, rhsNorm);
            if (iterations >= options.maxIterations())
                return KrylovSupport.result(x, iterations, MAX_ITERATIONS, beta, rhsNorm);
            if (!Double.isFinite(beta)) return KrylovSupport.result(x, iterations, BREAKDOWN, beta, rhsNorm);

            basis[0] = r;
            for (int i = 0; i < n; i++) basis[0][i] /= beta;
            Arrays.fill(g, 0.0);
            g[0] = beta;

            int steps = 0;
            boolean singularStep = false;
            for (int j = 0; j < m && iterations < options.maxIterations(); j++) {
                double[] z = KrylovSupport.precondition(preconditioner, basis[j]);
                double[] w = KrylovSupport.apply(a, z, n);

                for (int i = 0; i <= j; i++) {
                    h[i][j] = KrylovSupport.dot(w, basis[i]);
                    KrylovSupport.axpy(-h[i][j], basis[i], w);
                }
                double norm = KrylovSupport.norm2(w);
                h[j + 1][j] = norm;
                iterations++;
                if (!Double.isFinite(norm) || !finiteColumn(h, j)) {
                    singularStep = true;
                    break;
                }

                for (int i = 0; i < j; i++) {
                    double upper = cosines[i] * h[i][j] + sines[i] * h[i + 1][j];
                    h[i + 1][j] = -sines[i] * h[i][j] + cosines[i] * h[i + 1][j];
                    h[i][j] = upper;
                }
                double radius = Math.hypot(h[j][j], h[j + 1][j]);
                if (radius == 0.0) {
                    singularStep = true;
                    break;
                }
                cosines[j] = h[j][j] / radius;
                sines[j] = h[j + 1][j] / radius;
                h[j][j] = radius;
                h[j + 1][j] = 0.0;
                g[j + 1] = -sines[j] * g[j];
                g[j] = cosines[j] * g[j];
                steps = j + 1;

                // A zero Arnoldi norm means the Krylov subspace is invariant ("lucky" breakdown):
                // the rotation above then has sine 0, so the residual estimate is exactly zero and
                // the loop exits here without ever dividing by the zero norm.
                if (Math.abs(g[j + 1]) <= threshold) break;
                for (int i = 0; i < n; i++) w[i] /= norm;
                basis[j + 1] = w;
            }

            if (steps == 0) return finishBreakdown(a, rhs, x, iterations, rhsNorm);

            // A projected system whose triangular factor has a diagonal entry at round-off level
            // relative to the largest one is numerically singular: report breakdown instead of
            // dividing by noise.
            double largestDiagonal = 0.0;
            for (int i = 0; i < steps; i++) largestDiagonal = Math.max(largestDiagonal, Math.abs(h[i][i]));
            double singularityThreshold = steps * ULP * largestDiagonal;

            double[] y = new double[steps];
            for (int i = steps - 1; i >= 0; i--) {
                double sum = g[i];
                for (int l = i + 1; l < steps; l++) sum -= h[i][l] * y[l];
                if (Math.abs(h[i][i]) <= singularityThreshold || !Double.isFinite(sum / h[i][i]))
                    return finishBreakdown(a, rhs, x, iterations, rhsNorm);
                y[i] = sum / h[i][i];
            }
            double[] combination = new double[n];
            for (int l = 0; l < steps; l++) KrylovSupport.axpy(y[l], basis[l], combination);
            double[] update = KrylovSupport.precondition(preconditioner, combination);
            double[] next = x.clone();
            KrylovSupport.axpy(1.0, update, next);
            if (!KrylovSupport.allFinite(next)) return finishBreakdown(a, rhs, x, iterations, rhsNorm);
            x = next;

            if (singularStep) {
                // The step that failed produced no usable column; the partial update above is the best available.
                double[] check = KrylovSupport.residual(a, rhs, x);
                double checkNorm = KrylovSupport.norm2(check);
                if (checkNorm <= threshold) return KrylovSupport.result(x, iterations, CONVERGED, checkNorm, rhsNorm);
                return KrylovSupport.result(x, iterations, BREAKDOWN, checkNorm, rhsNorm);
            }
        }
    }

    private static boolean finiteColumn(double[][] h, int column) {
        for (int i = 0; i <= column + 1; i++) if (!Double.isFinite(h[i][column])) return false;
        return true;
    }

    private static KrylovResult finishBreakdown(LinearOperator a, double[] rhs, double[] x,
                                                int iterations, double rhsNorm) {
        double norm = KrylovSupport.norm2(KrylovSupport.residual(a, rhs, x));
        return KrylovSupport.result(x, iterations, BREAKDOWN, norm, rhsNorm);
    }
}
