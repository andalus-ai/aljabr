package tech.kayys.aljabr.linalg;

import java.util.Objects;

/**
 * Applies a local orthogonal similarity to a dense matrix without materializing
 * an n-by-n identity-embedded orthogonal factor.
 *
 * <p>For {@code E = diag(I, U, I)}, computes {@code H' = E^T H E} and
 * accumulates {@code Q' = Q E}. Work is proportional to the active block
 * width rather than performing two full dense n-by-n matrix products.</p>
 */
final class SchurSimilarityUpdate {

    private SchurSimilarityUpdate() {
    }

    static Result apply(Matrix matrix, Matrix accumulatedOrthogonal,
                        int first, Matrix localOrthogonal) {
        Objects.requireNonNull(matrix, "matrix");
        Objects.requireNonNull(accumulatedOrthogonal, "accumulatedOrthogonal");
        Objects.requireNonNull(localOrthogonal, "localOrthogonal");

        int size = matrix.rows();
        if (matrix.columns() != size || accumulatedOrthogonal.rows() != size
                || accumulatedOrthogonal.columns() != size) {
            throw new IllegalArgumentException("Schur similarity requires matching square matrices");
        }
        int width = localOrthogonal.rows();
        if (localOrthogonal.columns() != width || first < 0 || first + width > size) {
            throw new IllegalArgumentException("local orthogonal block is outside the matrix");
        }

        double[][] h = matrix.toArray();
        double[][] q = accumulatedOrthogonal.toArray();
        double[][] u = localOrthogonal.toArray();

        // Right multiplication: H <- H*E. Only the active columns change.
        double[][] rightUpdated = copy(h);
        for (int row = 0; row < size; row++) {
            for (int column = 0; column < width; column++) {
                double value = 0.0;
                for (int k = 0; k < width; k++) {
                    value = Math.fma(h[row][first + k], u[k][column], value);
                }
                rightUpdated[row][first + column] = value;
            }
        }

        // Left multiplication: H <- E^T*H. Only the active rows change.
        double[][] transformed = copy(rightUpdated);
        for (int row = 0; row < width; row++) {
            for (int column = 0; column < size; column++) {
                double value = 0.0;
                for (int k = 0; k < width; k++) {
                    value = Math.fma(u[k][row], rightUpdated[first + k][column], value);
                }
                transformed[first + row][column] = value;
            }
        }

        // Accumulate Q <- Q*E, updating only the active columns.
        double[][] accumulated = copy(q);
        for (int row = 0; row < size; row++) {
            for (int column = 0; column < width; column++) {
                double value = 0.0;
                for (int k = 0; k < width; k++) {
                    value = Math.fma(q[row][first + k], u[k][column], value);
                }
                accumulated[row][first + column] = value;
            }
        }

        return new Result(Matrix.of(transformed), Matrix.of(accumulated));
    }

    private static double[][] copy(double[][] source) {
        double[][] copy = new double[source.length][];
        for (int row = 0; row < source.length; row++) {
            copy[row] = source[row].clone();
        }
        return copy;
    }

    record Result(Matrix transformed, Matrix orthogonal) {
        Result {
            Objects.requireNonNull(transformed, "transformed");
            Objects.requireNonNull(orthogonal, "orthogonal");
        }
    }
}
