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
    private final double matrixNormOne;

    private LUDecomposition(double[][] lu, int[] pivot, int pivotSign, double matrixNormOne) {
        this.lu = lu;
        this.pivot = pivot;
        this.pivotSign = pivotSign;
        this.matrixNormOne = matrixNormOne;
    }

    public static LUDecomposition factor(Matrix matrix) {
        return factor(matrix, NumericalPrecision.FLOAT64.defaultFactorizationTolerance());
    }

    public static LUDecomposition factor(Matrix matrix, Tolerance tolerance) {
        Objects.requireNonNull(matrix, "matrix");
        Objects.requireNonNull(tolerance, "tolerance");
        if (matrix.rows() != matrix.columns()) throw new IllegalArgumentException("LU factorization requires a square matrix");
        int n = matrix.rows();
        double matrixNormOne = oneNorm(matrix);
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
        return new LUDecomposition(lu, pivot, sign, matrixNormOne);
    }

    private static double oneNorm(Matrix matrix) {
        double maximum = 0.0;
        for (int column = 0; column < matrix.columns(); column++) {
            double sum = 0.0;
            for (int row = 0; row < matrix.rows(); row++)
                sum += Math.abs(matrix.get(row, column));
            maximum = Math.max(maximum, sum);
        }
        return maximum;
    }

    private static void requireFinite(double value, String operation) {
        if (!Double.isFinite(value))
            throw new ArithmeticException(operation + " produced a non-finite value; "
                    + "the factorization is not representable in double precision");
    }

    public int size() { return pivot.length; }

    public double determinant() {
        double determinant = pivotSign;
        for (int i = 0; i < size(); i++) determinant *= lu[i][i];
        return determinant;
    }

    /**
     * Computes the matrix 1-norm condition number {@code ||A||_1 * ||A^-1||_1}.
     *
     * <p>The inverse is not materialized: each inverse column is obtained by
     * solving against a unit vector. This direct calculation costs O(n^3)
     * after factorization and is intended for explicit diagnostics, not the
     * inner loop of a solver. Returns positive infinity if an inverse column
     * or either norm is not representable as a finite {@code double}.</p>
     */
    public double conditionNumber1() {
        double inverseNormOne = 0.0;
        for (int column = 0; column < size(); column++) {
            double[] unit = new double[size()];
            unit[column] = 1.0;
            final Vector inverseColumn;
            try {
                inverseColumn = solve(Vector.of(unit));
            } catch (ArithmeticException unrepresentable) {
                return Double.POSITIVE_INFINITY;
            }

            double columnSum = 0.0;
            for (int row = 0; row < size(); row++) {
                columnSum += Math.abs(inverseColumn.get(row));
                if (!Double.isFinite(columnSum)) return Double.POSITIVE_INFINITY;
            }
            inverseNormOne = Math.max(inverseNormOne, columnSum);
        }
        double condition = matrixNormOne * inverseNormOne;
        return Double.isFinite(condition) ? condition : Double.POSITIVE_INFINITY;
    }

    /**
     * Returns the reciprocal matrix 1-norm condition number.
     * A value near zero indicates an ill-conditioned system.
     */
    public double reciprocalConditionNumber1() {
        double condition = conditionNumber1();
        return condition == Double.POSITIVE_INFINITY ? 0.0 : 1.0 / condition;
    }

    /**
     * Estimates the matrix 1-norm condition number using a Hager-style
     * inverse-norm estimator. Unlike {@link #conditionNumber1()}, this uses
     * a bounded number of solves with A and A-transpose rather than solving
     * against every coordinate vector.
     *
     * <p>The estimate is intended for inexpensive diagnostics and may
     * underestimate the exact condition number. Its post-factorization cost
     * is O(k*n^2), where k is bounded by eight estimator iterations.</p>
     */
    public double estimateConditionNumber1() {
        if (!Double.isFinite(matrixNormOne)) return Double.POSITIVE_INFINITY;
        double inverseNormEstimate;
        try {
            inverseNormEstimate = estimateInverseNormOne();
        } catch (ArithmeticException unrepresentable) {
            return Double.POSITIVE_INFINITY;
        }
        double estimate = matrixNormOne * inverseNormEstimate;
        return Double.isFinite(estimate) ? estimate : Double.POSITIVE_INFINITY;
    }

    /** Returns the reciprocal of {@link #estimateConditionNumber1()}. */
    public double estimateReciprocalConditionNumber1() {
        double estimate = estimateConditionNumber1();
        return estimate == Double.POSITIVE_INFINITY ? 0.0 : 1.0 / estimate;
    }

    private double estimateInverseNormOne() {
        int n = size();
        double[] x = new double[n];
        java.util.Arrays.fill(x, 1.0 / n);
        double estimate = 0.0;
        int previousIndex = -1;

        for (int iteration = 0; iteration < 8; iteration++) {
            Vector y = solve(Vector.of(x));
            estimate = Math.max(estimate, oneNorm(y));
            double[] signs = new double[n];
            for (int i = 0; i < n; i++) signs[i] = y.get(i) < 0.0 ? -1.0 : 1.0;

            Vector z = solveTranspose(Vector.of(signs));
            int index = 0;
            double largest = Math.abs(z.get(0));
            for (int i = 1; i < n; i++) {
                double candidate = Math.abs(z.get(i));
                if (candidate > largest) {
                    largest = candidate;
                    index = i;
                }
            }
            double dualProduct = 0.0;
            for (int i = 0; i < n; i++)
                dualProduct = Math.fma(z.get(i), x[i], dualProduct);
            if (index == previousIndex || largest <= dualProduct) break;

            previousIndex = index;
            java.util.Arrays.fill(x, 0.0);
            x[index] = 1.0;
        }

        // A deterministic alternating probe improves estimates for matrices
        // where the standard positive starting vector misses a dominant column.
        double denominator = 0.0;
        for (int i = 0; i < n; i++) {
            x[i] = (i % 2 == 0 ? 1.0 : -1.0) * (1.0 + (double) i / Math.max(1, n - 1));
            denominator += Math.abs(x[i]);
        }
        for (int i = 0; i < n; i++) x[i] /= denominator;
        estimate = Math.max(estimate, oneNorm(solve(Vector.of(x))));
        return estimate;
    }

    private static double oneNorm(Vector vector) {
        double sum = 0.0;
        for (int i = 0; i < vector.size(); i++) {
            sum += Math.abs(vector.get(i));
            if (!Double.isFinite(sum)) return Double.POSITIVE_INFINITY;
        }
        return sum;
    }

    /**
     * Solves A-transpose*x=b from P*A=L*U, without constructing a transpose.
     * The final permutation is applied in reverse to recover the original
     * variable ordering.
     */
    private Vector solveTranspose(Vector rightHandSide) {
        if (rightHandSide.size() != size())
            throw new IllegalArgumentException("right-hand side size must equal matrix size");
        int n = size();
        double[] values = rightHandSide.toArray();

        // U-transpose * y = b (forward substitution).
        for (int row = 0; row < n; row++) {
            for (int column = 0; column < row; column++)
                values[row] = Math.fma(-lu[column][row], values[column], values[row]);
            values[row] /= lu[row][row];
            requireFinite(values[row], "LU transpose forward substitution at row " + row);
        }

        // L-transpose * z = y (unit-diagonal backward substitution).
        for (int row = n - 1; row >= 0; row--) {
            for (int column = row + 1; column < n; column++)
                values[row] = Math.fma(-lu[column][row], values[column], values[row]);
            requireFinite(values[row], "LU transpose backward substitution at row " + row);
        }

        double[] solution = new double[n];
        for (int row = 0; row < n; row++) solution[pivot[row]] = values[row];
        return Vector.of(solution);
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
