package tech.kayys.aljabr.linalg;

import java.util.Objects;
import tech.kayys.aljabr.numerics.NumericalPrecision;
import tech.kayys.aljabr.numerics.Tolerance;

/**
<<<<<<< HEAD
 * Dense LU factorization with partial pivoting (P*A = L*U).
=======
 * Dense LU factorization with scaled partial pivoting (P*A = L*U).
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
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
<<<<<<< HEAD
        return factor(matrix, NumericalPrecision.FLOAT64.defaultTolerance());
=======
        return factor(matrix, NumericalPrecision.FLOAT64.defaultFactorizationTolerance());
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    }

    public static LUDecomposition factor(Matrix matrix, Tolerance tolerance) {
        Objects.requireNonNull(matrix, "matrix");
        Objects.requireNonNull(tolerance, "tolerance");
        if (matrix.rows() != matrix.columns()) throw new IllegalArgumentException("LU factorization requires a square matrix");
        int n = matrix.rows();
        double[][] lu = matrix.toArray();
        int[] pivot = new int[n];
<<<<<<< HEAD
        for (int i = 0; i < n; i++) pivot[i] = i;
=======
        double[] rowScales = new double[n];
        for (int i = 0; i < n; i++) {
            pivot[i] = i;
            for (int j = 0; j < n; j++)
                rowScales[i] = Math.max(rowScales[i], Math.abs(lu[i][j]));
        }
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
        double threshold = tolerance.absolute() + tolerance.relative() * matrix.normInfinity();
        int sign = 1;

        for (int column = 0; column < n; column++) {
            int best = column;
<<<<<<< HEAD
            double largest = Math.abs(lu[column][column]);
            for (int row = column + 1; row < n; row++) {
                double candidate = Math.abs(lu[row][column]);
                if (candidate > largest) { largest = candidate; best = row; }
            }
=======
            double bestRatio = rowScales[column] == 0.0
                    ? 0.0 : Math.abs(lu[column][column]) / rowScales[column];
            for (int row = column + 1; row < n; row++) {
                double ratio = rowScales[row] == 0.0
                        ? 0.0 : Math.abs(lu[row][column]) / rowScales[row];
                if (ratio > bestRatio) { bestRatio = ratio; best = row; }
            }
            double largest = Math.abs(lu[best][column]);
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
            if (!Double.isFinite(largest) || largest <= threshold)
                throw new SingularMatrixException("matrix is singular or numerically rank-deficient at column " + column);

            if (best != column) {
                double[] row = lu[best]; lu[best] = lu[column]; lu[column] = row;
                int p = pivot[best]; pivot[best] = pivot[column]; pivot[column] = p;
<<<<<<< HEAD
=======
                double scale = rowScales[best]; rowScales[best] = rowScales[column]; rowScales[column] = scale;
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
                sign = -sign;
            }

            for (int row = column + 1; row < n; row++) {
                lu[row][column] /= lu[column][column];
                for (int k = column + 1; k < n; k++)
                    lu[row][k] = Math.fma(-lu[row][column], lu[column][k], lu[row][k]);
            }
        }
        return new LUDecomposition(lu, pivot, sign);
    }

    public int size() { return pivot.length; }

    public double determinant() {
        double determinant = pivotSign;
        for (int i = 0; i < size(); i++) determinant *= lu[i][i];
        return determinant;
    }

    /** Solves A*x=b using the stored pivoted factorization. */
    public Vector solve(Vector rightHandSide) {
        Objects.requireNonNull(rightHandSide, "rightHandSide");
        if (rightHandSide.size() != size()) throw new IllegalArgumentException("right-hand side size must equal matrix size");
        double[] x = new double[size()];
        for (int i = 0; i < size(); i++) x[i] = rightHandSide.get(pivot[i]);

        for (int column = 0; column < size(); column++)
            for (int row = column + 1; row < size(); row++)
                x[row] = Math.fma(-lu[row][column], x[column], x[row]);

        for (int column = size() - 1; column >= 0; column--) {
            x[column] /= lu[column][column];
            for (int row = 0; row < column; row++)
                x[row] = Math.fma(-lu[row][column], x[column], x[row]);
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
