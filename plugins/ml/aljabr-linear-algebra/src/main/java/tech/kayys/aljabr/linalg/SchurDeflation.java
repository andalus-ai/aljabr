package tech.kayys.aljabr.linalg;

import java.util.Objects;

/**
 * Scale-aware deflation tests for the subdiagonal entries of an upper
 * Hessenberg matrix during real Schur iteration.
 *
 * <p>A subdiagonal entry is negligible when it is small relative to the
 * magnitudes of the two adjacent diagonal entries. The comparison is scaled
 * before addition, avoiding overflow in the local diagonal scale.</p>
 */
public final class SchurDeflation {
    private static final double DEFAULT_RELATIVE_TOLERANCE = Math.ulp(1.0);

    private SchurDeflation() {
    }

    /**
     * Tests whether {@code H[index, index - 1]} can be treated as zero using
     * machine epsilon as the relative tolerance.
     *
     * @param hessenberg square upper Hessenberg matrix
     * @param index subdiagonal row index, in {@code [1, n)}
     * @return true when the subdiagonal entry is negligible
     */
    public static boolean isDeflatable(Matrix hessenberg, int index) {
        return isDeflatable(hessenberg, index, DEFAULT_RELATIVE_TOLERANCE);
    }

    /**
     * Tests the scale-aware criterion
     * {@code |h[i,i-1]| <= tolerance * (|h[i-1,i-1]| + |h[i,i]|)}.
     *
     * <p>The sum and comparison are normalized by the largest of the three
     * participating magnitudes, so finite inputs do not overflow while
     * forming the threshold. This method only classifies the entry; it does
     * not modify the supplied immutable matrix.</p>
     *
     * @param hessenberg square upper Hessenberg matrix
     * @param index subdiagonal row index, in {@code [1, n)}
     * @param relativeTolerance finite relative tolerance in {@code [0, 1]}
     * @return true when the subdiagonal entry is negligible
     */
    public static boolean isDeflatable(
            Matrix hessenberg, int index, double relativeTolerance) {
        Objects.requireNonNull(hessenberg, "hessenberg");
        if (hessenberg.rows() != hessenberg.columns()) {
            throw new IllegalArgumentException("deflation requires a square matrix");
        }
        if (index <= 0 || index >= hessenberg.rows()) {
            throw new IndexOutOfBoundsException("subdiagonal index must be in [1, n)");
        }
        if (!Double.isFinite(relativeTolerance)
                || relativeTolerance < 0.0 || relativeTolerance > 1.0) {
            throw new IllegalArgumentException("relative tolerance must be finite and in [0, 1]");
        }

        double subdiagonal = Math.abs(hessenberg.get(index, index - 1));
        double upperDiagonal = Math.abs(hessenberg.get(index - 1, index - 1));
        double lowerDiagonal = Math.abs(hessenberg.get(index, index));
        double scale = Math.max(subdiagonal, Math.max(upperDiagonal, lowerDiagonal));

        if (scale == 0.0) {
            return true;
        }

        double normalizedSubdiagonal = subdiagonal / scale;
        double normalizedDiagonalSum =
                upperDiagonal / scale + lowerDiagonal / scale;
        return normalizedSubdiagonal <= relativeTolerance * normalizedDiagonalSum;
    }

    /**
     * Returns a copy with the selected subdiagonal entry set to exact zero
     * when the deflation criterion is satisfied; otherwise returns the
     * original immutable matrix.
     */
    public static Matrix deflateIfNegligible(
            Matrix hessenberg, int index, double relativeTolerance) {
        if (!isDeflatable(hessenberg, index, relativeTolerance)) {
            return hessenberg;
        }
        double[][] values = hessenberg.toArray();
        values[index][index - 1] = 0.0;
        return Matrix.of(values);
    }

    /** Uses machine epsilon for {@link #deflateIfNegligible(Matrix, int, double)}. */
    public static Matrix deflateIfNegligible(Matrix hessenberg, int index) {
        return deflateIfNegligible(hessenberg, index, DEFAULT_RELATIVE_TOLERANCE);
    }
}
