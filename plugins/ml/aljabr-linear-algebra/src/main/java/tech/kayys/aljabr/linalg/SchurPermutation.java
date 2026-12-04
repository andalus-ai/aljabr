package tech.kayys.aljabr.linalg;

import java.util.Objects;

/**
 * Orthogonal permutation isolation for real Schur preprocessing.
 *
 * <p>Moves rows with no off-diagonal entries in the active range to the
 * trailing boundary and columns with no off-diagonal entries to the leading
 * boundary. The transformation is a permutation similarity
 * {@code B = P^T * A * P}; unlike diagonal scaling, it preserves orthogonality.</p>
 *
 * <p>The returned {@code low} and {@code high} delimit the remaining active
 * block. When every index is isolated, {@code low > high}.</p>
 */
public final class SchurPermutation {
    private SchurPermutation() {
    }

    /** Computes the permutation-isolated form of a finite real square matrix. */
    public static Result isolate(Matrix matrix) {
        Objects.requireNonNull(matrix, "matrix");
        if (matrix.rows() != matrix.columns()) {
            throw new IllegalArgumentException("Schur permutation requires a square matrix");
        }

        int n = matrix.rows();
        int[] permutation = new int[n];
        for (int i = 0; i < n; i++) {
            permutation[i] = i;
            for (int j = 0; j < n; j++) {
                if (!Double.isFinite(matrix.get(i, j))) {
                    throw new IllegalArgumentException("matrix entries must be finite");
                }
            }
        }

        int low = 0;
        int high = n - 1;
        boolean changed;
        do {
            changed = false;

            // A row isolated from the rest of the active block is a
            // trailing 1x1 block in the permuted matrix.
            int isolatedRow = -1;
            for (int row = high; row >= low && isolatedRow < 0; row--) {
                boolean isolated = true;
                for (int column = low; column <= high; column++) {
                    if (column != row && matrix.get(permutation[row], permutation[column]) != 0.0) {
                        isolated = false;
                        break;
                    }
                }
                if (isolated) isolatedRow = row;
            }
            if (isolatedRow >= 0) {
                swap(permutation, isolatedRow, high);
                high--;
                changed = true;
                continue;
            }

            // A column isolated from the rest of the active block is a
            // leading 1x1 block in the permuted matrix.
            int isolatedColumn = -1;
            for (int column = low; column <= high && isolatedColumn < 0; column++) {
                boolean isolated = true;
                for (int row = low; row <= high; row++) {
                    if (row != column && matrix.get(permutation[row], permutation[column]) != 0.0) {
                        isolated = false;
                        break;
                    }
                }
                if (isolated) isolatedColumn = column;
            }
            if (isolatedColumn >= 0) {
                swap(permutation, isolatedColumn, low);
                low++;
                changed = true;
            }
        } while (changed && low <= high);

        double[][] permuted = new double[n][n];
        double[][] orthogonal = new double[n][n];
        for (int row = 0; row < n; row++) {
            orthogonal[row][permutation[row]] = 1.0;
            for (int column = 0; column < n; column++) {
                permuted[row][column] = matrix.get(permutation[row], permutation[column]);
            }
        }

        return new Result(Matrix.of(permuted), Matrix.of(orthogonal), permutation, low, high);
    }

    private static void swap(int[] values, int first, int second) {
        int value = values[first];
        values[first] = values[second];
        values[second] = value;
    }

    /** Immutable permutation similarity and active-block boundaries. */
    public record Result(Matrix matrix, Matrix orthogonal, int[] permutation, int low, int high) {
        public Result {
            Objects.requireNonNull(matrix, "matrix");
            Objects.requireNonNull(orthogonal, "orthogonal");
            Objects.requireNonNull(permutation, "permutation");
            if (matrix.rows() != matrix.columns()
                    || orthogonal.rows() != matrix.rows()
                    || orthogonal.columns() != matrix.columns()
                    || permutation.length != matrix.rows()) {
                throw new IllegalArgumentException("permutation result dimensions must agree");
            }
            permutation = permutation.clone();
            boolean[] seen = new boolean[permutation.length];
            for (int index : permutation) {
                if (index < 0 || index >= permutation.length || seen[index]) {
                    throw new IllegalArgumentException("permutation must contain each index exactly once");
                }
                seen[index] = true;
            }
            if (low < 0 || low > permutation.length
                    || high < -1 || high >= permutation.length
                    || (low <= high && low > high + 1)
                    || (low > high && low != high + 1)) {
                throw new IllegalArgumentException("invalid active-block boundaries");
            }
        }

        /** Returns the original-index mapping for each permuted row/column. */
        @Override
        public int[] permutation() {
            return permutation.clone();
        }

        /** Reconstructs the original matrix as {@code P * B * P^T}. */
        public Matrix reconstruct() {
            return orthogonal.multiply(matrix).multiply(orthogonal.transpose());
        }

        /** Returns the maximum absolute reconstruction difference. */
        public double residualNorm(Matrix original) {
            Objects.requireNonNull(original, "original");
            if (original.rows() != matrix.rows() || original.columns() != matrix.columns()) {
                throw new IllegalArgumentException("matrix shape must match the permutation result");
            }
            double norm = 0.0;
            Matrix reconstructed = reconstruct();
            for (int row = 0; row < original.rows(); row++) {
                for (int column = 0; column < original.columns(); column++) {
                    norm = Math.hypot(norm, original.get(row, column) - reconstructed.get(row, column));
                }
            }
            return norm;
        }
    }
}
