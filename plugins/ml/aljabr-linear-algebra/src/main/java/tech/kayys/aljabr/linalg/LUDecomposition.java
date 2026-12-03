package tech.kayys.aljabr.linalg;

import java.util.Objects;
import tech.kayys.aljabr.numerics.NumericalPrecision;
import tech.kayys.aljabr.numerics.Tolerance;

/**
 * Dense LU factorization with scaled partial pivoting (P*A = L*U).
 * This is a straightforward double-precision CPU reference implementation.
 */
public final class LUDecomposition {
    private final double[][] lu;
    private final int[] pivot;
    private final int pivotSign;

    private LUDecomposition(double[][] lu, int[] pivot, int pivotSign) {
        this.lu = lu;
        this.pivot = pivot;
        this.pivotSign = pivotSign;
    }

    public static LUDecomposition factor(Matrix matrix) {
        return factor(matrix, NumericalPrecision.FLOAT64.defaultFactorizationTolerance());
    }

    public static LUDecomposition factor(Matrix matrix, Tolerance tolerance) {
        Objects.requireNonNull(matrix, "matrix");
        Objects.requireNonNull(tolerance, "tolerance");
        if (matrix.rows() != matrix.columns()) throw new IllegalArgumentException("LU factorization requires a square matrix");
        int n = matrix.rows();
        double[][] lu = matrix.toArray();
        int[] pivot = new int[n];
        double[] rowScales = new double[n];
        for (int i = 0; i < n; i++) {
            pivot[i] = i;
            for (int j = 0; j < n; j++)
                rowScales[i] = Math.max(rowScales[i], Math.abs(lu[i][j]));
        }
        double threshold = tolerance.absolute() + matrix.scaledNormInfinity(tolerance.relative());
        int sign = 1;

        for (int column = 0; column < n; column++) {
            int best = column;
            double bestRatio = rowScales[column] == 0.0
                    ? 0.0 : Math.abs(lu[column][column]) / rowScales[column];
            for (int row = column + 1; row < n; row++) {
                double ratio = rowScales[row] == 0.0
                        ? 0.0 : Math.abs(lu[row][column]) / rowScales[row];
                if (ratio > bestRatio) { bestRatio = ratio; best = row; }
            }
            double largest = Math.abs(lu[best][column]);
            if (!Double.isFinite(largest) || largest <= threshold)
                throw new SingularMatrixException("matrix is singular or numerically rank-deficient at column " + column);

            if (best != column) {
                double[] row = lu[best]; lu[best] = lu[column]; lu[column] = row;
                int p = pivot[best]; pivot[best] = pivot[column]; pivot[column] = p;
                double scale = rowScales[best]; rowScales[best] = rowScales[column]; rowScales[column] = scale;
                sign = -sign;
            }

            for (int row = column + 1; row < n; row++) {
                lu[row][column] /= lu[column][column];
                requireFinite(lu[row][column], "LU multiplier at (" + row + ", " + column + ")");

                for (int k = column + 1; k < n; k++) {
                    lu[row][k] = Math.fma(-lu[row][column], lu[column][k], lu[row][k]);
                    requireFinite(lu[row][k], "LU update at (" + row + ", " + k + ")");
                }
            }
        }
        return new LUDecomposition(lu, pivot, sign);
    }

    private static void requireFinite(double value, String operation) {
        if (!Double.isFinite(value))
            throw new ArithmeticException(operation + " produced a non-finite value; "
                    + "the factorization is not representable in double precision");
    }

    public int size() { return pivot.length; }

    /**
     * Returns the sign of the determinant: {@code -1} or {@code 1}.
     * LU factorization rejects singular pivots, so a successful factorization
     * always has a non-zero determinant.
     */
    public int determinantSign() {
        int sign = pivotSign;
        for (int i = 0; i < size(); i++)
            if (lu[i][i] < 0.0) sign = -sign;
        return sign;
    }

    /**
     * Returns the natural logarithm of the determinant's absolute value.
     * Summing logarithms avoids overflowing or underflowing while forming
     * the determinant. The result is finite for every successful factorization.
     */
    public double logAbsDeterminant() {
        double sum = 0.0;
        double compensation = 0.0;
        for (int i = 0; i < size(); i++) {
            double term = Math.log(Math.abs(lu[i][i])) - compensation;
            double next = sum + term;
            compensation = (next - sum) - term;
            sum = next;
        }
        return sum;
    }

    /**
     * Returns the determinant without allowing intermediate products to
     * overflow or underflow. The returned value is infinite or signed zero
     * only when the final determinant is outside the {@code double} range.
     */
    public double determinant() {
        double mantissa = 1.0;
        int exponent = 0;
        int sign = pivotSign;
        for (int i = 0; i < size(); i++) {
            double diagonal = lu[i][i];
            if (diagonal < 0.0) sign = -sign;
            double factor = Math.abs(diagonal);
            int factorExponent = Math.getExponent(factor);
            if (factorExponent == Double.MIN_EXPONENT - 1) {
                factor = Math.scalb(factor, 54);
                factorExponent = Math.getExponent(factor) - 54;
            }
            mantissa *= Math.scalb(factor, -factorExponent);
            exponent += factorExponent;
            if (mantissa >= 2.0) {
                mantissa *= 0.5;
                exponent++;
            }
        }
        return sign * Math.scalb(mantissa, exponent);
    }

    /** Solves A*x=b using the stored pivoted factorization. */
    public Vector solve(Vector rightHandSide) {
        Objects.requireNonNull(rightHandSide, "rightHandSide");
        if (rightHandSide.size() != size()) throw new IllegalArgumentException("right-hand side size must equal matrix size");
        double[] x = new double[size()];
        for (int i = 0; i < size(); i++) x[i] = rightHandSide.get(pivot[i]);

        for (int column = 0; column < size(); column++) {
            for (int row = column + 1; row < size(); row++) {
                x[row] = Math.fma(-lu[row][column], x[column], x[row]);
                requireFinite(x[row], "LU forward substitution at row " + row);
            }
        }

        for (int column = size() - 1; column >= 0; column--) {
            x[column] /= lu[column][column];
            requireFinite(x[column], "LU diagonal solve at row " + column);
            for (int row = 0; row < column; row++) {
                x[row] = Math.fma(-lu[row][column], x[column], x[row]);
                requireFinite(x[row], "LU backward substitution at row " + row);
            }
        }
        return Vector.of(x);
    }

    /** Solves A*X=B for all columns of B using one factorization. */
    public Matrix solve(Matrix rightHandSides) {
        Objects.requireNonNull(rightHandSides, "rightHandSides");
        if (rightHandSides.rows() != size()) throw new IllegalArgumentException("right-hand side row count must equal matrix size");
        double[][] result = new double[size()][rightHandSides.columns()];
        for (int column = 0; column < rightHandSides.columns(); column++) {
            double[] values = new double[size()];
            for (int row = 0; row < size(); row++) values[row] = rightHandSides.get(row, column);
            Vector solution = solve(Vector.of(values));
            for (int row = 0; row < size(); row++) result[row][column] = solution.get(row);
        }
        return Matrix.of(result);
    }
}
