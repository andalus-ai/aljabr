package tech.kayys.aljabr.linalg;

import java.util.List;
import java.util.Objects;
import tech.kayys.aljabr.numerics.StableNorm;

/**
 * Eigenvalues and right eigenvectors of a general real square matrix.
 *
 * <p>Each pair satisfies {@code A * v_j = lambda_j * v_j}. Because a real
 * matrix may have complex-conjugate eigenvalue pairs, eigenvalues are
 * {@link Eigenvalue} values and eigenvectors are {@link ComplexVector}s.</p>
 *
 * <h2>Algorithm</h2>
 * <p>The matrix is reduced to real Schur form {@code A = Q*T*Q^T} by
 * {@link RealSchurSolver} (Hessenberg reduction followed by Francis
 * double-shift QR iteration), eigenvalues are read from the diagonal blocks of
 * {@code T} through {@link RealSchurForm}, and eigenvectors are obtained by
 * back substitution on {@code T} followed by multiplication by {@code Q}
 * (the approach of LAPACK's {@code xGEEV}/{@code xTREVC}).</p>
 *
 * <h2>Conventions</h2>
 * <ul>
 *   <li>Eigenvalues appear in real-Schur block order; no sorting is implied.
 *       A complex-conjugate pair occupies two adjacent indices, the
 *       positive-imaginary eigenvalue first, and the second eigenvector is
 *       the conjugate of the first.</li>
 *   <li>Every eigenvector has unit Euclidean norm. For a complex eigenvalue
 *       the component of largest magnitude is real and positive; for a real
 *       eigenvalue the sign is not normalized.</li>
 * </ul>
 *
 * <h2>Limitations</h2>
 * <ul>
 *   <li>This is a transparent CPU reference implementation with {@code O(n^3)}
 *       work and dense storage, not an optimized LAPACK replacement.</li>
 *   <li>For a <em>defective</em> matrix (fewer independent eigenvectors than
 *       eigenvalues, e.g. a Jordan block) the returned eigenvectors for the
 *       repeated eigenvalue are numerically nearly parallel. The residual
 *       {@link #maxRelativeResidual(Matrix)} stays at round-off level because
 *       each vector is still an approximate eigenvector, so a small residual
 *       does <em>not</em> prove the eigenvectors are linearly independent or
 *       that a diagonalization {@code A = V*D*V^-1} is well conditioned.</li>
 *   <li>No eigenvalue or eigenvector condition numbers are provided; for
 *       strongly non-normal matrices eigenvalues can be sensitive to
 *       perturbations even though they are computed backward stably.</li>
 *   <li>For symmetric matrices prefer {@link SymmetricEigenDecomposition},
 *       which guarantees real eigenvalues and orthonormal eigenvectors.</li>
 * </ul>
 */
public final class EigenDecomposition {
    private final List<Eigenvalue> eigenvalues;
    private final Matrix vectorRealParts;
    private final Matrix vectorImaginaryParts;
    private final int schurIterations;

    private EigenDecomposition(List<Eigenvalue> eigenvalues, Matrix vectorRealParts,
                               Matrix vectorImaginaryParts, int schurIterations) {
        this.eigenvalues = eigenvalues;
        this.vectorRealParts = vectorRealParts;
        this.vectorImaginaryParts = vectorImaginaryParts;
        this.schurIterations = schurIterations;
    }

    /**
     * Computes eigenvalues and right eigenvectors.
     *
     * @throws IllegalArgumentException if the matrix is not square
     * @throws ArithmeticException if the Schur iteration does not converge, or an eigenvalue or
     *         eigenvector is not representable in double precision
     */
    public static EigenDecomposition factor(Matrix matrix) {
        Objects.requireNonNull(matrix, "matrix");
        if (matrix.rows() != matrix.columns())
            throw new IllegalArgumentException("eigendecomposition requires a square matrix");

        RealSchurSolver.Result schur = RealSchurSolver.decompose(matrix);
        if (!schur.converged())
            throw new ArithmeticException("real Schur iteration did not converge after "
                    + schur.iterations() + " QR steps; eigenvalues are not available");
        RealSchurForm form = schur.asSchurForm();
        List<Eigenvalue> eigenvalues = form.eigenvalues();
        SchurEigenvectors.Result vectors =
                SchurEigenvectors.compute(form.schur(), form.orthogonal(), eigenvalues);
        return new EigenDecomposition(eigenvalues, Matrix.of(vectors.real()),
                Matrix.of(vectors.imaginary()), schur.iterations());
    }

    /** Returns the order of the factored matrix. */
    public int size() { return eigenvalues.size(); }

    /**
     * Returns the eigenvalues in real-Schur block order. Complex-conjugate
     * pairs are adjacent with the positive-imaginary value first.
     */
    public List<Eigenvalue> eigenvalues() { return eigenvalues; }

    /** Returns whether at least one eigenvalue has a non-zero imaginary part. */
    public boolean hasComplexEigenvalues() {
        for (Eigenvalue value : eigenvalues) if (!value.isReal()) return true;
        return false;
    }

    /** Returns the spectral radius, the largest eigenvalue magnitude. */
    public double spectralRadius() {
        double radius = 0.0;
        for (Eigenvalue value : eigenvalues) radius = Math.max(radius, value.magnitude());
        return radius;
    }

    /** Returns the unit-norm right eigenvector for {@code eigenvalues().get(index)}. */
    public ComplexVector eigenvector(int index) {
        Objects.checkIndex(index, size());
        return new ComplexVector(vectorRealParts.column(index), vectorImaginaryParts.column(index));
    }

    /** Returns the real parts of all eigenvectors; column {@code j} belongs to eigenvalue {@code j}. */
    public Matrix eigenvectorRealParts() { return vectorRealParts; }

    /** Returns the imaginary parts of all eigenvectors; column {@code j} belongs to eigenvalue {@code j}. */
    public Matrix eigenvectorImaginaryParts() { return vectorImaginaryParts; }

    /** Returns the number of QR iteration steps the Schur reduction performed (a convergence diagnostic). */
    public int schurIterations() { return schurIterations; }

    /**
     * Returns, for each eigenpair, {@code ||A*v - lambda*v||_2 / ||A||_F} for the
     * unit-norm eigenvector {@code v}. Values on the order of machine epsilon
     * indicate backward-stable eigenpairs. For a zero matrix the residual is
     * zero when the pair is exact and positive infinity otherwise.
     *
     * @param original the matrix that was factored; its shape must match
     */
    public double[] relativeResiduals(Matrix original) {
        Objects.requireNonNull(original, "original");
        int n = size();
        if (original.rows() != n || original.columns() != n)
            throw new IllegalArgumentException("matrix shape must match the decomposition");

        double matrixNorm = original.normFrobenius();
        double[] residuals = new double[n];
        for (int j = 0; j < n; j++) {
            double wr = eigenvalues.get(j).real();
            double wi = eigenvalues.get(j).imaginary();
            StableNorm norm = new StableNorm();
            for (int i = 0; i < n; i++) {
                double avr = 0.0;
                double avi = 0.0;
                for (int k = 0; k < n; k++) {
                    avr = Math.fma(original.get(i, k), vectorRealParts.get(k, j), avr);
                    avi = Math.fma(original.get(i, k), vectorImaginaryParts.get(k, j), avi);
                }
                double vr = vectorRealParts.get(i, j);
                double vi = vectorImaginaryParts.get(i, j);
                norm.add(avr - Math.fma(wr, vr, -wi * vi));
                norm.add(avi - Math.fma(wr, vi, wi * vr));
            }
            double absolute = norm.value();
            residuals[j] = matrixNorm == 0.0
                    ? (absolute == 0.0 ? 0.0 : Double.POSITIVE_INFINITY)
                    : absolute / matrixNorm;
        }
        return residuals;
    }

    /** Returns the largest value of {@link #relativeResiduals(Matrix)}. */
    public double maxRelativeResidual(Matrix original) {
        double maximum = 0.0;
        for (double residual : relativeResiduals(original)) maximum = Math.max(maximum, residual);
        return maximum;
    }
}
