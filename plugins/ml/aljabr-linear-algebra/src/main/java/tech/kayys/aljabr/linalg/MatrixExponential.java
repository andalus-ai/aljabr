package tech.kayys.aljabr.linalg;

import java.util.Objects;

/**
 * Matrix exponential {@code exp(A)} of a real square matrix by scaling and
 * squaring with a degree-13 Pade approximant (Higham, "The scaling and
 * squaring method for the matrix exponential revisited", SIAM J. Matrix
 * Anal. Appl. 26(4), 2005).
 *
 * <p>The matrix is scaled by {@code 2^-s} so that its 1-norm is at most
 * {@code theta_13 = 5.37...}, the Pade approximant {@code r_13(A/2^s)} is
 * evaluated with the standard even/odd splitting (six matrix products plus
 * one linear solve), and the result is squared {@code s} times. Only degree
 * 13 is used: it is valid for every norm after scaling, at slightly more
 * cost than the lower degrees for matrices of small norm.</p>
 *
 * <p>Accuracy follows the usual conditioning of the exponential: for
 * strongly non-normal matrices or large norms the result can lose digits
 * even though the algorithm is numerically stable in the sense of the cited
 * analysis. This is a transparent CPU reference implementation, not an
 * optimized library routine.</p>
 */
public final class MatrixExponential {
    /** Largest 1-norm for which the degree-13 approximant meets double-precision accuracy (Higham 2005, Table 2.3). */
    private static final double THETA_13 = 5.371920351148152;

    /** Coefficients b_0..b_13 of the degree-13 Pade approximant. */
    private static final double[] B = {
            64764752532480000.0, 32382376266240000.0, 7771770303897600.0, 1187353796428800.0,
            129060195264000.0, 10559470521600.0, 670442572800.0, 33522128640.0,
            1323241920.0, 40840800.0, 960960.0, 16380.0, 182.0, 1.0
    };

    private MatrixExponential() {}

    /**
     * Returns {@code exp(A)}.
     *
     * @throws IllegalArgumentException if the matrix is not square
     * @throws ArithmeticException if the exponential is not representable in double precision
     */
    public static Matrix of(Matrix matrix) {
        Objects.requireNonNull(matrix, "matrix");
        if (matrix.rows() != matrix.columns())
            throw new IllegalArgumentException("matrix exponential requires a square matrix");
        int n = matrix.rows();

        double norm = matrix.norm1();
        if (!Double.isFinite(norm))
            throw new ArithmeticException("matrix norm is not representable; the exponential cannot be computed");
        int squarings = 0;
        if (norm > THETA_13) {
            squarings = Math.max(0, Math.getExponent(norm / THETA_13) + 1);
        }
        Matrix a = matrix.scale(Math.scalb(1.0, -squarings));

        Matrix identity = Matrix.identity(n);
        Matrix a2 = a.multiply(a);
        Matrix a4 = a2.multiply(a2);
        Matrix a6 = a2.multiply(a4);

        Matrix uInner = a6.multiply(a6.scale(B[13]).add(a4.scale(B[11])).add(a2.scale(B[9])))
                .add(a6.scale(B[7])).add(a4.scale(B[5])).add(a2.scale(B[3])).add(identity.scale(B[1]));
        Matrix u = a.multiply(uInner);
        Matrix v = a6.multiply(a6.scale(B[12]).add(a4.scale(B[10])).add(a2.scale(B[8])))
                .add(a6.scale(B[6])).add(a4.scale(B[4])).add(a2.scale(B[2])).add(identity.scale(B[0]));

        Matrix result = LUDecomposition.factor(v.subtract(u)).solve(v.add(u));
        try {
            for (int i = 0; i < squarings; i++) result = result.multiply(result);
        } catch (IllegalArgumentException overflow) {
            throw new ArithmeticException("matrix exponential overflows the double range");
        }
        return result;
    }
}
