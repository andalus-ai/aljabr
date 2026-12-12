package tech.kayys.aljabr.linalg;

import java.util.Objects;

/**
 * A linear map {@code y = A*x} on real vectors, used by matrix-free solvers.
 *
 * <p>Implementations must be deterministic and side-effect free with respect
 * to their argument: {@link #apply(Vector)} must not retain or mutate state
 * that changes later results, and must return a vector of size
 * {@link #rows()}. Iterative solvers call it repeatedly and assume it
 * represents the same linear map on every call.</p>
 *
 * <p>A dense {@link Matrix} adapts through {@link #of(Matrix)}. The interface
 * is intentionally minimal so other storage formats (banded, sparse,
 * FFT-based convolution, ...) can implement it without depending on dense
 * matrices.</p>
 */
public interface LinearOperator {

    /** Returns the number of rows, that is, the size of {@code apply(x)}. */
    int rows();

    /** Returns the number of columns, that is, the required size of {@code x}. */
    int columns();

    /** Returns {@code A*x}. */
    Vector apply(Vector x);

    /** Adapts a dense matrix. */
    static LinearOperator of(Matrix matrix) {
        Objects.requireNonNull(matrix, "matrix");
        return new LinearOperator() {
            @Override public int rows() { return matrix.rows(); }
            @Override public int columns() { return matrix.columns(); }
            @Override public Vector apply(Vector x) { return matrix.multiply(x); }
        };
    }

    /** Returns the identity operator of the given order. */
    static LinearOperator identity(int size) {
        if (size <= 0) throw new IllegalArgumentException("size must be positive");
        return new LinearOperator() {
            @Override public int rows() { return size; }
            @Override public int columns() { return size; }
            @Override public Vector apply(Vector x) {
                if (x.size() != size) throw new IllegalArgumentException("vector size must equal operator size");
                return x;
            }
        };
    }

    /**
     * Returns the Jacobi (diagonal) preconditioner {@code D^-1}, where
     * {@code D} is the diagonal of a square matrix. It is symmetric positive
     * definite when every diagonal entry is positive, so it is safe to use
     * with {@link ConjugateGradient} for such matrices.
     *
     * @throws IllegalArgumentException if the matrix is not square or has a zero diagonal entry
     */
    static LinearOperator jacobiPreconditioner(Matrix matrix) {
        Objects.requireNonNull(matrix, "matrix");
        if (matrix.rows() != matrix.columns())
            throw new IllegalArgumentException("Jacobi preconditioner requires a square matrix");
        double[] diagonal = matrix.diagonal().toArray();
        for (int i = 0; i < diagonal.length; i++)
            if (diagonal[i] == 0.0)
                throw new IllegalArgumentException("Jacobi preconditioner requires a non-zero diagonal; entry " + i + " is zero");
        return new LinearOperator() {
            @Override public int rows() { return diagonal.length; }
            @Override public int columns() { return diagonal.length; }
            @Override public Vector apply(Vector x) {
                if (x.size() != diagonal.length) throw new IllegalArgumentException("vector size must equal operator size");
                double[] result = new double[diagonal.length];
                for (int i = 0; i < result.length; i++) result[i] = x.get(i) / diagonal[i];
                return Vector.of(result);
            }
        };
    }
}
