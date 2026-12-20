package tech.kayys.aljabr.linalg;

import java.math.BigDecimal;
import java.util.ArrayList;
import java.util.List;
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
    private final double logMatrixNormOne;
    private final Matrix originalMatrix;

    private LUDecomposition(double[][] lu, int[] pivot, int pivotSign,
            double logMatrixNormOne, Matrix originalMatrix) {
        this.lu = lu;
        this.pivot = pivot;
        this.pivotSign = pivotSign;
        this.logMatrixNormOne = logMatrixNormOne;
        this.originalMatrix = Objects.requireNonNull(originalMatrix, "originalMatrix");
    }

    public static LUDecomposition factor(Matrix matrix) {
        return factor(matrix, NumericalPrecision.FLOAT64.defaultFactorizationTolerance());
    }

    public static LUDecomposition factor(Matrix matrix, Tolerance tolerance) {
        Objects.requireNonNull(matrix, "matrix");
        Objects.requireNonNull(tolerance, "tolerance");
        if (matrix.rows() != matrix.columns()) throw new IllegalArgumentException("LU factorization requires a square matrix");
        int n = matrix.rows();
        double logMatrixNormOne = logOneNorm(matrix);
        double[][] lu = matrix.toArray();
        int[] pivot = new int[n];
        double[] rowScales = new double[n];
        for (int i = 0; i < n; i++) {
            pivot[i] = i;
            for (int j = 0; j < n; j++)
                rowScales[i] = Math.max(rowScales[i], Math.abs(lu[i][j]));
        }
        double threshold = Math.max(tolerance.absolute(),
                matrix.scaledNormInfinity(tolerance.relative()));
        int sign = 1;

        for (int column = 0; column < n; column++) {
            int best = column;
            double bestMagnitude = Math.abs(lu[column][column]);
            double bestRatio = scaledPivotRatio(bestMagnitude, rowScales[column]);
            double bestLogRatio = requiresLogPivotTieBreak(bestRatio)
                    ? scaledPivotLogRatio(bestMagnitude, rowScales[column])
                    : Double.NEGATIVE_INFINITY;
            for (int row = column + 1; row < n; row++) {
                double magnitude = Math.abs(lu[row][column]);
                double ratio = scaledPivotRatio(magnitude, rowScales[row]);
                if (ratio > bestRatio) {
                    bestRatio = ratio;
                    bestLogRatio = requiresLogPivotTieBreak(ratio)
                            ? scaledPivotLogRatio(magnitude, rowScales[row])
                            : Double.NEGATIVE_INFINITY;
                    best = row;
                } else if (ratio == bestRatio && requiresLogPivotTieBreak(ratio)) {
                    double logRatio = scaledPivotLogRatio(magnitude, rowScales[row]);
                    if (logRatio > bestLogRatio) {
                        bestLogRatio = logRatio;
                        best = row;
                    }
                }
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
        return new LUDecomposition(lu, pivot, sign, logMatrixNormOne, matrix);
    }

    /** Forms the ordinary scaled pivot ratio when it is representable. */
    private static double scaledPivotRatio(double pivotMagnitude, double rowScale) {
        return rowScale == 0.0 ? 0.0 : pivotMagnitude / rowScale;
    }

    /** Logarithmic comparison is reserved for ratios lost to underflow or overflow. */
    private static boolean requiresLogPivotTieBreak(double ratio) {
        return ratio == 0.0 || ratio == Double.POSITIVE_INFINITY;
    }

    /**
     * Returns a logarithmic tie-breaker for scaled pivot ratios.
     * Direct division remains the fast and more precise primary comparison;
     * this fallback distinguishes non-zero ratios that both underflow to zero
     * (and ratios that both overflow to infinity).
     */
    private static double scaledPivotLogRatio(double pivotMagnitude, double rowScale) {
        if (pivotMagnitude == 0.0 || rowScale == 0.0)
            return Double.NEGATIVE_INFINITY;
        return Math.log(pivotMagnitude) - Math.log(rowScale);
    }

    private static double logOneNorm(Matrix matrix) {
        double maximum = Double.NEGATIVE_INFINITY;
        for (int column = 0; column < matrix.columns(); column++) {
            double[] values = new double[matrix.rows()];
            for (int row = 0; row < matrix.rows(); row++) values[row] = matrix.get(row, column);
            maximum = Math.max(maximum, logSumAbs(values));
        }
        return maximum;
    }

    private static double logInfinityNorm(Matrix matrix) {
        double maximum = Double.NEGATIVE_INFINITY;
        for (int row = 0; row < matrix.rows(); row++) {
            double[] values = new double[matrix.columns()];
            for (int column = 0; column < matrix.columns(); column++) values[column] = matrix.get(row, column);
            maximum = Math.max(maximum, logSumAbs(values));
        }
        return maximum;
    }

    private static double logSumAbs(double[] values) {
        double maximum = 0.0;
        for (double value : values) maximum = Math.max(maximum, Math.abs(value));
        if (maximum == 0.0) return Double.NEGATIVE_INFINITY;
        double scaledSum = 0.0;
        for (double value : values) scaledSum += Math.abs(value) / maximum;
        return Math.log(maximum) + Math.log(scaledSum);
    }

    private static double conditionFromLogNorms(double logMatrixNorm, double logInverseNorm) {
        if (logInverseNorm == Double.NEGATIVE_INFINITY) return 0.0;
        double logCondition = logMatrixNorm + logInverseNorm;
        if (!Double.isFinite(logCondition) || logCondition > Math.log(Double.MAX_VALUE))
            return Double.POSITIVE_INFINITY;
        return Math.exp(logCondition);
    }

    private static void requireFinite(double value, String operation) {
        if (!Double.isFinite(value))
            throw new ArithmeticException(operation + " produced a non-finite value; "
                    + "the factorization is not representable in double precision");
    }


    /**
     * Returns the element growth factor of this LU factorization,
     * {@code max(1, max(abs(U)) / max(abs(A)))}.
     *
     * <p>The upper triangle of the packed factorization stores U, whose
     * entries are the Schur-complement values produced during elimination.
     * A large growth factor can indicate amplification of rounding errors
     * by the elimination process; it is distinct from the condition number,
     * which describes sensitivity of the mathematical problem.</p>
     *
     * <p>The ratio is scale invariant. Positive infinity is returned if the
     * ratio is not representable as a finite {@code double}.</p>
     */
    public double pivotGrowthFactor() {
        double maximumOriginal = 0.0;
        double maximumUpper = 0.0;
        for (int row = 0; row < size(); row++) {
            for (int column = 0; column < size(); column++) {
                maximumOriginal = Math.max(maximumOriginal,
                        Math.abs(originalMatrix.get(row, column)));
                if (row <= column) {
                    maximumUpper = Math.max(maximumUpper, Math.abs(lu[row][column]));
                }
            }
        }
        if (maximumOriginal == 0.0) return Double.POSITIVE_INFINITY;
        double ratio = maximumUpper / maximumOriginal;
        return Double.isFinite(ratio) ? Math.max(1.0, ratio) : Double.POSITIVE_INFINITY;
    }

    /**
     * Returns the unit lower-triangular factor {@code L} in {@code P*A = L*U}.
     * The returned matrix is an independent immutable value.
     */
    public Matrix lowerFactor() {
        double[][] values = new double[size()][size()];
        for (int row = 0; row < size(); row++) {
            values[row][row] = 1.0;
            for (int column = 0; column < row; column++)
                values[row][column] = lu[row][column];
        }
        return Matrix.of(values);
    }

    /**
     * Returns the upper-triangular factor {@code U} in {@code P*A = L*U}.
     * The returned matrix is an independent immutable value.
     */
    public Matrix upperFactor() {
        double[][] values = new double[size()][size()];
        for (int row = 0; row < size(); row++)
            for (int column = row; column < size(); column++)
                values[row][column] = lu[row][column];
        return Matrix.of(values);
    }

    /**
     * Returns the row permutation used by the factorization.
     * Row {@code i} of {@code P*A} is row {@code permutation[i]} of {@code A}.
     */
    public int[] permutation() {
        return pivot.clone();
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
                // Normalize subnormals using the exponent of the scaled value,
                // while retaining the 54-bit scale adjustment separately.
                factor = Math.scalb(factor, 54);
                factorExponent = Math.getExponent(factor);
                exponent += factorExponent - 54;
            } else {
                exponent += factorExponent;
            }
            mantissa *= Math.scalb(factor, -factorExponent);
            if (mantissa >= 2.0) {
                mantissa *= 0.5;
                exponent++;
            }
        }
        return sign * Math.scalb(mantissa, exponent);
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
        double logInverseNormOne = Double.NEGATIVE_INFINITY;
        for (int column = 0; column < size(); column++) {
            double[] unit = new double[size()];
            unit[column] = 1.0;
            final Vector inverseColumn;
            try {
                inverseColumn = solve(Vector.of(unit));
            } catch (ArithmeticException unrepresentable) {
                return Double.POSITIVE_INFINITY;
            }
            logInverseNormOne = Math.max(logInverseNormOne, logSumAbs(inverseColumn.toArray()));
        }
        if (logInverseNormOne == Double.NEGATIVE_INFINITY) return Double.POSITIVE_INFINITY;
        return conditionFromLogNorms(logMatrixNormOne, logInverseNormOne);
    }

    /**
     * Computes the matrix infinity-norm condition number
     * {@code ||A||_infinity * ||A^-1||_infinity}.
     *
     * <p>The inverse is not materialized. Rows of the inverse are obtained
     * from solves against A-transpose, keeping this explicit diagnostic
     * independent of an inverse matrix allocation. Returns positive
     * infinity if an inverse row or either norm is not representable.</p>
     */
    public double conditionNumberInfinity() {
        double logInverseNormInfinity = Double.NEGATIVE_INFINITY;
        for (int row = 0; row < size(); row++) {
            double[] unit = new double[size()];
            unit[row] = 1.0;
            final Vector inverseRow;
            try {
                inverseRow = solveTranspose(Vector.of(unit));
            } catch (ArithmeticException unrepresentable) {
                return Double.POSITIVE_INFINITY;
            }
            logInverseNormInfinity = Math.max(logInverseNormInfinity, logSumAbs(inverseRow.toArray()));
        }
        if (logInverseNormInfinity == Double.NEGATIVE_INFINITY) return Double.POSITIVE_INFINITY;
        return conditionFromLogNorms(logInfinityNorm(originalMatrix), logInverseNormInfinity);
    }

    /** Returns the reciprocal matrix infinity-norm condition number. */
    public double reciprocalConditionNumberInfinity() {
        double condition = conditionNumberInfinity();
        return condition == Double.POSITIVE_INFINITY ? 0.0 : 1.0 / condition;
    }

    /**
     * Estimates the matrix infinity-norm condition number using a bounded
     * Hager-style inverse-norm estimator. The inverse infinity norm is the
     * inverse one norm of the transposed matrix, evaluated through transpose
     * and ordinary solves without materializing an inverse.
     *
     * <p>This is an inexpensive diagnostic and may underestimate the exact
     * condition number. Its usual post-factorization cost is O((k+2)*n^2), with
     * at most eight estimator iterations. If an estimator probe is not representable,
     * it falls back to the exact O(n^3) diagnostic.</p>
     */
    public double estimateConditionNumberInfinity() {
        // For tiny systems the exact diagnostic is cheaper than the estimator's
        // setup and avoids probe-dependent underestimation in 1x1/2x2 cases.
        if (size() <= 2) return conditionNumberInfinity();
        double inverseNormEstimate;
        try {
            inverseNormEstimate = estimateInverseNormInfinity().value();
        } catch (ArithmeticException unrepresentable) {
            // Hager probes can overflow even when every inverse row is representable.
            // Preserve the estimator's useful result by falling back to the exact diagnostic.
            return conditionNumberInfinity();
        }
        return conditionFromLogNorms(logInfinityNorm(originalMatrix), Math.log(inverseNormEstimate));
    }

    /**
     * Returns condition-estimate provenance for the matrix infinity norm.
     * The estimate is diagnostic and is not a certified bound.
     */
    public ConditionNumberEstimate estimateConditionNumberInfinityWithDiagnostics() {
        if (size() <= 2) {
            return new ConditionNumberEstimate(ConditionNumberEstimate.Norm.INFINITY,
                    conditionNumberInfinity(), ConditionNumberEstimate.Method.EXACT_SMALL_SYSTEM,
                    0, ConditionNumberEstimate.Termination.NOT_APPLICABLE);
        }
        try {
            InverseNormEstimate inverseNorm = estimateInverseNormInfinity();
            return new ConditionNumberEstimate(ConditionNumberEstimate.Norm.INFINITY,
                    conditionFromLogNorms(logInfinityNorm(originalMatrix), Math.log(inverseNorm.value())),
                    ConditionNumberEstimate.Method.HAGER_STYLE, inverseNorm.iterations(),
                    inverseNorm.termination());
        } catch (ArithmeticException unrepresentable) {
            return new ConditionNumberEstimate(ConditionNumberEstimate.Norm.INFINITY,
                    conditionNumberInfinity(), ConditionNumberEstimate.Method.EXACT_FALLBACK,
                    0, ConditionNumberEstimate.Termination.NOT_APPLICABLE);
        }
    }

    /** Returns the reciprocal of {@link #estimateConditionNumberInfinity()}. */
    public double estimateReciprocalConditionNumberInfinity() {
        double estimate = estimateConditionNumberInfinity();
        return estimate == Double.POSITIVE_INFINITY ? 0.0 : 1.0 / estimate;
    }


    /** Estimates ||A^-T||_1 by applying the 1-norm estimator to A-transpose. */
    private InverseNormEstimate estimateInverseNormInfinity() {
        return estimateInverseNorm(true);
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
     * underestimate the exact condition number. Its usual post-factorization cost
     * is O((k+2)*n^2), where k is bounded by eight estimator iterations. If an
     * estimator probe is not representable, it falls back to the exact O(n^3)
     * diagnostic.</p>
     */
    public double estimateConditionNumber1() {
        // Keep small-system diagnostics exact and avoid estimator setup overhead.
        if (size() <= 2) return conditionNumber1();
        double inverseNormEstimate;
        try {
            inverseNormEstimate = estimateInverseNormOne().value();
        } catch (ArithmeticException unrepresentable) {
            // Hager probes can overflow even when every inverse column is representable.
            // Preserve the estimator's useful result by falling back to the exact diagnostic.
            return conditionNumber1();
        }
        return conditionFromLogNorms(logMatrixNormOne, Math.log(inverseNormEstimate));
    }

    /**
     * Returns condition-estimate provenance for the matrix 1-norm.
     * The estimate is diagnostic and is not a certified bound.
     */
    public ConditionNumberEstimate estimateConditionNumber1WithDiagnostics() {
        if (size() <= 2) {
            return new ConditionNumberEstimate(ConditionNumberEstimate.Norm.ONE,
                    conditionNumber1(), ConditionNumberEstimate.Method.EXACT_SMALL_SYSTEM,
                    0, ConditionNumberEstimate.Termination.NOT_APPLICABLE);
        }
        try {
            InverseNormEstimate inverseNorm = estimateInverseNormOne();
            return new ConditionNumberEstimate(ConditionNumberEstimate.Norm.ONE,
                    conditionFromLogNorms(logMatrixNormOne, Math.log(inverseNorm.value())),
                    ConditionNumberEstimate.Method.HAGER_STYLE, inverseNorm.iterations(),
                    inverseNorm.termination());
        } catch (ArithmeticException unrepresentable) {
            return new ConditionNumberEstimate(ConditionNumberEstimate.Norm.ONE,
                    conditionNumber1(), ConditionNumberEstimate.Method.EXACT_FALLBACK,
                    0, ConditionNumberEstimate.Termination.NOT_APPLICABLE);
        }
    }

    /** Returns the reciprocal of {@link #estimateConditionNumber1()}. */
    public double estimateReciprocalConditionNumber1() {
        double estimate = estimateConditionNumber1();
        return estimate == Double.POSITIVE_INFINITY ? 0.0 : 1.0 / estimate;
    }

    private InverseNormEstimate estimateInverseNormOne() {
        return estimateInverseNorm(false);
    }

    /**
     * Applies the bounded Hager-style 1-norm estimator to either A^-1 or A^-T.
     *
     * <p>When {@code transpose} is false, the primary probe solves with A and
     * the dual probe solves with A-transpose. When true, those directions are
     * reversed. Keeping the direction switch here ensures both condition
     * estimators share identical iteration, termination, and follow-up probes.</p>
     */
    private InverseNormEstimate estimateInverseNorm(boolean transpose) {
        int n = size();
        double[] x = new double[n];
        java.util.Arrays.fill(x, 1.0 / n);
        double estimate = 0.0;
        int previousIndex = -1;
        int iterations = 0;
        ConditionNumberEstimate.Termination termination = ConditionNumberEstimate.Termination.ITERATION_LIMIT;

        for (int iteration = 0; iteration < 8; iteration++) {
            iterations++;
            Vector y = solveForEstimator(Vector.of(x), transpose);
            estimate = Math.max(estimate, oneNorm(y));
            double[] signs = new double[n];
            for (int i = 0; i < n; i++) signs[i] = y.get(i) < 0.0 ? -1.0 : 1.0;

            Vector z = solveForEstimator(Vector.of(signs), !transpose);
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
            if (index == previousIndex) {
                termination = ConditionNumberEstimate.Termination.REPEATED_INDEX;
                break;
            }
            if (largest <= dualProduct) {
                termination = ConditionNumberEstimate.Termination.DUALITY_GAP;
                break;
            }

            previousIndex = index;
            java.util.Arrays.fill(x, 0.0);
            x[index] = 1.0;
        }

        // Deterministic probes reduce common underestimation cases for both norms.
        double denominator = 0.0;
        for (int i = 0; i < n; i++) {
            x[i] = (i % 2 == 0 ? 1.0 : -1.0) * (1.0 + (double) i / Math.max(1, n - 1));
            denominator += Math.abs(x[i]);
        }
        for (int i = 0; i < n; i++) x[i] /= denominator;
        estimate = Math.max(estimate, oneNorm(solveForEstimator(Vector.of(x), transpose)));

        denominator = 0.0;
        for (int i = 0; i < n; i++) {
            x[i] = (Integer.bitCount(i) & 1) == 0 ? 1.0 : -1.0;
            denominator += 1.0;
        }
        for (int i = 0; i < n; i++) x[i] /= denominator;
        estimate = Math.max(estimate, oneNorm(solveForEstimator(Vector.of(x), transpose)));
        return new InverseNormEstimate(estimate, iterations, termination);
    }

    /** Selects the primary inverse direction for the shared norm estimator. */
    private Vector solveForEstimator(Vector rightHandSide, boolean transpose) {
        return transpose ? solveTranspose(rightHandSide) : solve(rightHandSide);
    }

    private record InverseNormEstimate(
            double value, int iterations, ConditionNumberEstimate.Termination termination) { }

    private static double oneNorm(Vector vector) {
        double sum = 0.0;
        for (int i = 0; i < vector.size(); i++) {
            sum += Math.abs(vector.get(i));
            if (!Double.isFinite(sum))
                throw new ArithmeticException("inverse-norm estimator accumulation overflowed double precision");
        }
        return sum;
    }

    /**
     * Solves A-transpose*x=b from P*A=L*U, without constructing a transpose.
     * The final permutation is applied in reverse to recover the original
     * variable ordering.
     */
    /**
     * Solves A-transpose*x=b using this factorization, without constructing
     * a transposed matrix or refactoring A.
     */
    public Vector solveTranspose(Vector rightHandSide) {
        Objects.requireNonNull(rightHandSide, "rightHandSide");
        if (rightHandSide.size() != size())
            throw new IllegalArgumentException("right-hand side size must equal matrix size");
        int n = size();
        return Vector.of(solveTransposeInPlace(rightHandSide.toArray()));
    }

    /** Solves A*x=b using the stored pivoted factorization. */
    public Vector solve(Vector rightHandSide) {
        Objects.requireNonNull(rightHandSide, "rightHandSide");
        if (rightHandSide.size() != size()) throw new IllegalArgumentException("right-hand side size must equal matrix size");
        double[] x = new double[size()];
        for (int i = 0; i < size(); i++) x[i] = rightHandSide.get(pivot[i]);
        solveInPlace(x);
        return Vector.of(x);
    }

    /** Solves A*x=b in-place using the packed L and U factors. */
    private void solveInPlace(double[] x) {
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
    }

    /** Solves A-transpose*x=b in-place and restores the original variable order. */
    private double[] solveTransposeInPlace(double[] values) {
        int n = size();
        for (int row = 0; row < n; row++) {
            for (int column = 0; column < row; column++)
                values[row] = Math.fma(-lu[column][row], values[column], values[row]);
            values[row] /= lu[row][row];
            requireFinite(values[row], "LU transpose forward substitution at row " + row);
        }
        for (int row = n - 1; row >= 0; row--) {
            for (int column = row + 1; column < n; column++)
                values[row] = Math.fma(-lu[column][row], values[column], values[row]);
            requireFinite(values[row], "LU transpose backward substitution at row " + row);
        }
        double[] solution = new double[n];
        for (int row = 0; row < n; row++) solution[pivot[row]] = values[row];
        return solution;
    }

    /**
     * Refines an LU solve and reports why the refinement process terminated.
     *
     * <p>The legacy {@link #solveRefined(Vector, int, double)} method delegates
     * to this method and returns only its result, preserving its existing API.</p>
     */
    public IterativeRefinementOutcome solveRefinedWithDiagnostics(
            Vector rightHandSide, int maxIterations, double relativeTolerance) {
        Objects.requireNonNull(rightHandSide, "rightHandSide");
        if (maxIterations < 0) throw new IllegalArgumentException("maxIterations must be non-negative");
        if (!Double.isFinite(relativeTolerance) || relativeTolerance <= 0.0)
            throw new IllegalArgumentException("relativeTolerance must be finite and positive");
        if (rightHandSide.size() != size())
            throw new IllegalArgumentException("right-hand side size must equal matrix size");

        Vector solution = solve(rightHandSide);
        Vector currentResidual = residual(rightHandSide, solution);
        double initialError = backwardError(rightHandSide, solution, currentResidual);
        double initialComponentwiseError = componentwiseBackwardError(
                rightHandSide, solution, currentResidual);
        double currentError = initialError;
        double currentComponentwiseError = initialComponentwiseError;
        int iterations = 0;
        boolean stagnated = false;
        while (iterations < maxIterations
                && (currentError > relativeTolerance || currentComponentwiseError > relativeTolerance)) {
            Vector correction = solve(currentResidual);
            double[] updated = solution.toArray();
            for (int i = 0; i < updated.length; i++) {
                updated[i] += correction.get(i);
                requireFinite(updated[i], "LU refinement update at row " + i);
            }
            Vector candidate = Vector.of(updated);
            Vector candidateResidual = residual(rightHandSide, candidate);
            double candidateError = backwardError(rightHandSide, candidate, candidateResidual);
            double candidateComponentwiseError = componentwiseBackwardError(
                    rightHandSide, candidate, candidateResidual);
            iterations++;
            if (!isRefinementCandidateAcceptable(currentError, currentComponentwiseError,
                    candidateError, candidateComponentwiseError, relativeTolerance)) {
                stagnated = true;
                break;
            }
            solution = candidate;
            currentResidual = candidateResidual;
            currentError = candidateError;
            currentComponentwiseError = candidateComponentwiseError;
        }
        boolean converged = currentError <= relativeTolerance
                && currentComponentwiseError <= relativeTolerance;
        IterativeRefinementResult result = new IterativeRefinementResult(solution, iterations, initialError,
                currentError, initialComponentwiseError, currentComponentwiseError, converged);
        IterativeRefinementTermination termination = converged
                ? IterativeRefinementTermination.CONVERGED
                : stagnated ? IterativeRefinementTermination.STAGNATED
                : IterativeRefinementTermination.ITERATION_LIMIT;
        return new IterativeRefinementOutcome(result, termination);
    }

    /**
     * Refines each column of a matrix of right-hand sides using this
     * factorization and returns diagnostics in matching column order.
     *
     * <p>Each column is an independent system with the same coefficient
     * matrix. The returned list is immutable and contains one outcome for
     * every column in the supplied matrix.</p>
     *
     * @param rightHandSides matrix whose columns are right-hand-side vectors
     * @param maxIterations maximum correction attempts for each column
     * @param relativeTolerance stopping threshold for both backward-error metrics
     * @return one refinement outcome per right-hand-side column
     */
    public List<IterativeRefinementOutcome> solveRefinedWithDiagnostics(
            Matrix rightHandSides, int maxIterations, double relativeTolerance) {
        Objects.requireNonNull(rightHandSides, "rightHandSides");
        if (rightHandSides.rows() != size())
            throw new IllegalArgumentException("right-hand side row count must equal matrix size");
        List<IterativeRefinementOutcome> outcomes = new ArrayList<>(rightHandSides.columns());
        for (int column = 0; column < rightHandSides.columns(); column++) {
            double[] values = new double[size()];
            for (int row = 0; row < size(); row++)
                values[row] = rightHandSides.get(row, column);
            outcomes.add(solveRefinedWithDiagnostics(
                    Vector.of(values), maxIterations, relativeTolerance));
        }
        return List.copyOf(outcomes);
    }

    /**
     * Refines a solve and returns the legacy result shape.
     *
     * @param rightHandSide right-hand side vector
     * @param maxIterations maximum correction attempts (zero returns the initial solve)
     * @param relativeTolerance stopping threshold for normwise and componentwise backward error
     */
    public IterativeRefinementResult solveRefined(
            Vector rightHandSide, int maxIterations, double relativeTolerance) {
        return solveRefinedWithDiagnostics(rightHandSide, maxIterations, relativeTolerance).result();
    }

    /**
     * Accepts a correction when it makes progress on an unmet error metric
     * without allowing either metric to cross the requested tolerance.
     *
     * <p>A metric that already meets the tolerance may increase, but only
     * while remaining within tolerance. This avoids rejecting useful
     * componentwise progress solely because a satisfied normwise metric
     * changes slightly due to rounding (and vice versa).</p>
     */
    static boolean isRefinementCandidateAcceptable(
            double currentNormwiseError, double currentComponentwiseError,
            double candidateNormwiseError, double candidateComponentwiseError,
            double relativeTolerance) {
        boolean normwiseAcceptable = candidateNormwiseError <= currentNormwiseError
                || (currentNormwiseError <= relativeTolerance
                        && candidateNormwiseError <= relativeTolerance);
        boolean componentwiseAcceptable = candidateComponentwiseError <= currentComponentwiseError
                || (currentComponentwiseError <= relativeTolerance
                        && candidateComponentwiseError <= relativeTolerance);
        boolean improvesUnmetMetric = (currentNormwiseError > relativeTolerance
                    && candidateNormwiseError < currentNormwiseError)
                || (currentComponentwiseError > relativeTolerance
                    && candidateComponentwiseError < currentComponentwiseError);
        return normwiseAcceptable && componentwiseAcceptable && improvesUnmetMetric;
    }

    /**
     * Computes the compensated residual {@code b - A*x} for a solution vector.
     *
     * <p>The result is an independent vector. If a residual component cannot
     * be represented as a finite double, this method throws
     * {@link ArithmeticException} rather than returning a non-finite value.</p>
     *
     * @param rightHandSide right-hand side vector
     * @param solution candidate solution vector
     * @return the residual vector {@code b - A*x}
     */
    public Vector residual(Vector rightHandSide, Vector solution) {
        Objects.requireNonNull(rightHandSide, "rightHandSide");
        Objects.requireNonNull(solution, "solution");
        if (rightHandSide.size() != size() || solution.size() != size())
            throw new IllegalArgumentException("right-hand side and solution sizes must equal matrix size");
        double[] values = new double[size()];
        for (int row = 0; row < size(); row++) {
            double rhsValue = rightHandSide.get(row);
            requireFinite(rhsValue, "LU refinement right-hand side at row " + row);
            for (int column = 0; column < size(); column++)
                requireFinite(solution.get(column), "LU refinement solution at column " + column);

            double sum = rhsValue;
            double correction = 0.0;
            double absoluteMagnitudeSum = Math.abs(rhsValue);
            boolean exactFallbackRequired = false;
            for (int column = 0; column < size(); column++) {
                double matrixValue = originalMatrix.get(row, column);
                double solutionValue = solution.get(column);
                double product = matrixValue * solutionValue;
                if (!Double.isFinite(product)) {
                    exactFallbackRequired = true;
                    break;
                }

                double absoluteProduct = Math.abs(product);
                if (absoluteProduct > Double.MAX_VALUE - absoluteMagnitudeSum) {
                    exactFallbackRequired = true;
                    break;
                }
                absoluteMagnitudeSum += absoluteProduct;

                // Recover the product rounding error, then use Neumaier
                // accumulation for the signed dot product b - A*x.
                double productError = Math.fma(matrixValue, solutionValue, -product);
                double term = -product;
                double next = sum + term;
                if (!Double.isFinite(next)) {
                    exactFallbackRequired = true;
                    break;
                }
                if (Math.abs(sum) >= Math.abs(term))
                    correction += (sum - next) + term;
                else
                    correction += (term - next) + sum;
                correction -= productError;
                if (!Double.isFinite(correction)) {
                    exactFallbackRequired = true;
                    break;
                }
                sum = next;
            }

            double compensatedResidual = sum + correction;
            boolean severeCancellation = absoluteMagnitudeSum > 0.0
                    && Math.abs(compensatedResidual) / absoluteMagnitudeSum <= 1.0e-8;
            if (exactFallbackRequired || severeCancellation || !Double.isFinite(compensatedResidual)) {
                // Recompute rows exactly when products overflow or cancellation
                // has erased more than eight decimal digits of the dot product.
                values[row] = exactResidualComponent(row, rhsValue, solution);
            } else {
                values[row] = compensatedResidual;
            }
            requireFinite(values[row], "LU refinement residual at row " + row);
        }
        return Vector.of(values);
    }

    private double exactResidualComponent(int row, double rightHandSide, Vector solution) {
        BigDecimal exact = new BigDecimal(rightHandSide);
        for (int column = 0; column < size(); column++) {
            BigDecimal matrixValue = new BigDecimal(originalMatrix.get(row, column));
            BigDecimal solutionValue = new BigDecimal(solution.get(column));
            exact = exact.subtract(matrixValue.multiply(solutionValue));
        }
        return exact.doubleValue();
    }

    /**
     * Assesses a candidate solution using backward error, estimated conditioning,
     * and LU element growth diagnostics.
     *
     * <p>The condition-amplified backward error is a scale indicator, not a
     * certified forward-error bound: the Hager-style condition estimate may
     * underestimate the exact condition number. Pivot growth is reported
     * separately because it describes elimination stability, not problem
     * conditioning, and is not multiplied into the error indicator.</p>
     *
     * @param rightHandSide right-hand side vector
     * @param solution candidate solution vector
     * @return immutable solve-quality diagnostics
     */
    public LUSolveQuality assessSolve(Vector rightHandSide, Vector solution) {
        Objects.requireNonNull(rightHandSide, "rightHandSide");
        Objects.requireNonNull(solution, "solution");
        return assessSolve(rightHandSide, solution,
                estimateConditionNumber1(), pivotGrowthFactor());
    }

    /**
     * Assesses corresponding columns of multiple right-hand sides and candidate
     * solutions. Matrix columns are independent systems sharing this factorization.
     *
     * <p>The condition estimate and pivot growth are computed once and reused
     * across all columns. The returned list is immutable and preserves column order.</p>
     *
     * @param rightHandSides matrix whose columns are right-hand sides
     * @param solutions matrix whose columns are candidate solutions
     * @return one quality assessment per corresponding column
     */
    public List<LUSolveQuality> assessSolve(Matrix rightHandSides, Matrix solutions) {
        Objects.requireNonNull(rightHandSides, "rightHandSides");
        Objects.requireNonNull(solutions, "solutions");
        if (rightHandSides.rows() != size() || solutions.rows() != size())
            throw new IllegalArgumentException("right-hand side and solution row counts must equal matrix size");
        if (rightHandSides.columns() != solutions.columns())
            throw new IllegalArgumentException("right-hand side and solution column counts must match");

        double conditionEstimate = estimateConditionNumber1();
        double growth = pivotGrowthFactor();
        List<LUSolveQuality> assessments = new ArrayList<>(rightHandSides.columns());
        for (int column = 0; column < rightHandSides.columns(); column++) {
            double[] rhsValues = new double[size()];
            double[] solutionValues = new double[size()];
            for (int row = 0; row < size(); row++) {
                rhsValues[row] = rightHandSides.get(row, column);
                solutionValues[row] = solutions.get(row, column);
            }
            assessments.add(assessSolve(Vector.of(rhsValues), Vector.of(solutionValues),
                    conditionEstimate, growth));
        }
        return List.copyOf(assessments);
    }

    private LUSolveQuality assessSolve(
            Vector rightHandSide, Vector solution,
            double conditionEstimate, double growth) {
        Vector residual = residual(rightHandSide, solution);
        double normwiseError = backwardError(rightHandSide, solution, residual);
        double componentwiseError = componentwiseBackwardError(rightHandSide, solution, residual);
        double amplifiedError = multiplyNonNegative(conditionEstimate, normwiseError);
        return new LUSolveQuality(normwiseError, componentwiseError,
                conditionEstimate, growth, amplifiedError);
    }

    private static double multiplyNonNegative(double left, double right) {
        if (left == 0.0 || right == 0.0) return 0.0;
        if (left > Double.MAX_VALUE / right) return Double.POSITIVE_INFINITY;
        return left * right;
    }

    /**
     * Computes the maximum componentwise backward error
     * {@code max_i |r_i| / (|b_i| + sum_j |a_ij| |x_j|)}.
     *
     * <p>Denominators are accumulated in the log domain to avoid overflow
     * when absolute products or their sum exceed the double range.</p>
     *
     * @param rightHandSide right-hand side vector
     * @param solution candidate solution vector
     * @return maximum componentwise backward error
     */
    public double componentwiseBackwardError(Vector rightHandSide, Vector solution) {
        return componentwiseBackwardError(rightHandSide, solution,
                residual(rightHandSide, solution));
    }

    private double componentwiseBackwardError(
            Vector rightHandSide, Vector solution, Vector residual) {
        double maximum = 0.0;
        for (int row = 0; row < size(); row++) {
            double residualValue = Math.abs(residual.get(row));
            if (residualValue == 0.0) continue;
            double logDenominator = rightHandSide.get(row) == 0.0
                    ? Double.NEGATIVE_INFINITY : Math.log(Math.abs(rightHandSide.get(row)));
            for (int column = 0; column < size(); column++) {
                double matrixValue = Math.abs(originalMatrix.get(row, column));
                double solutionValue = Math.abs(solution.get(column));
                if (matrixValue == 0.0 || solutionValue == 0.0) continue;
                logDenominator = logAddExp(logDenominator,
                        Math.log(matrixValue) + Math.log(solutionValue));
            }
            if (logDenominator == Double.NEGATIVE_INFINITY) return Double.POSITIVE_INFINITY;
            double error = Math.exp(Math.log(residualValue) - logDenominator);
            maximum = Math.max(maximum, error);
        }
        return maximum;
    }

    private static double logAddExp(double left, double right) {
        if (left == Double.NEGATIVE_INFINITY) return right;
        if (right == Double.NEGATIVE_INFINITY) return left;
        double maximum = Math.max(left, right);
        return maximum + Math.log1p(Math.exp(Math.min(left, right) - maximum));
    }

    /**
     * Computes the normwise backward error
     * {@code ||b - A*x||_infinity / (||A||_infinity * ||x||_infinity + ||b||_infinity)}.
     *
     * <p>Norms and the denominator are evaluated in the log domain to retain
     * scale invariance when intermediate norm products exceed double range.</p>
     *
     * @param rightHandSide right-hand side vector
     * @param solution candidate solution vector
     * @return normwise backward error
     */
    public double backwardError(Vector rightHandSide, Vector solution) {
        return backwardError(rightHandSide, solution, residual(rightHandSide, solution));
    }

    private double backwardError(Vector rightHandSide, Vector solution, Vector residual) {
        double logResidualNorm = Double.NEGATIVE_INFINITY;
        double logRightHandSideNorm = Double.NEGATIVE_INFINITY;
        double logSolutionNorm = Double.NEGATIVE_INFINITY;
        double logMatrixNorm = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < size(); i++) {
            double residualValue = Math.abs(residual.get(i));
            double rhsValue = Math.abs(rightHandSide.get(i));
            double solutionValue = Math.abs(solution.get(i));
            if (residualValue > 0.0) logResidualNorm = Math.max(logResidualNorm, Math.log(residualValue));
            if (rhsValue > 0.0) logRightHandSideNorm = Math.max(logRightHandSideNorm, Math.log(rhsValue));
            if (solutionValue > 0.0) logSolutionNorm = Math.max(logSolutionNorm, Math.log(solutionValue));
        }
        for (int row = 0; row < size(); row++) {
            double rowLogSum = Double.NEGATIVE_INFINITY;
            for (int column = 0; column < size(); column++) {
                double value = Math.abs(originalMatrix.get(row, column));
                if (value > 0.0) rowLogSum = logAddExp(rowLogSum, Math.log(value));
            }
            logMatrixNorm = Math.max(logMatrixNorm, rowLogSum);
        }
        if (logResidualNorm == Double.NEGATIVE_INFINITY) return 0.0;
        double logDenominator = logAddExp(logRightHandSideNorm,
                logMatrixNorm + logSolutionNorm);
        if (logDenominator == Double.NEGATIVE_INFINITY) return Double.POSITIVE_INFINITY;
        return Math.exp(logResidualNorm - logDenominator);
    }

    /**
     * Solves A-transpose*X=B for multiple right-hand sides using this
     * factorization.
     */
    public Matrix solveTranspose(Matrix rightHandSides) {
        Objects.requireNonNull(rightHandSides, "rightHandSides");
        if (rightHandSides.rows() != size())
            throw new IllegalArgumentException("right-hand side row count must equal matrix size");
        int n = size();
        int columns = rightHandSides.columns();
        double[][] result = new double[n][columns];

        // Solve U-transpose*Y=B using forward substitution, sharing each
        // solved row across every right-hand side.
        for (int row = 0; row < n; row++) {
            for (int column = 0; column < columns; column++)
                result[row][column] = rightHandSides.get(row, column);
            for (int precedingRow = 0; precedingRow < row; precedingRow++) {
                double multiplier = lu[precedingRow][row];
                for (int column = 0; column < columns; column++) {
                    result[row][column] = Math.fma(
                            -multiplier, result[precedingRow][column], result[row][column]);
                    requireFinite(result[row][column],
                            "LU transpose matrix forward substitution at (" + row + ", " + column + ")");
                }
            }
            double diagonal = lu[row][row];
            for (int column = 0; column < columns; column++) {
                result[row][column] /= diagonal;
                requireFinite(result[row][column],
                        "LU transpose matrix diagonal solve at (" + row + ", " + column + ")");
            }
        }

        // Solve L-transpose*Z=Y (unit diagonal) from bottom to top.
        for (int row = n - 1; row >= 0; row--) {
            for (int followingRow = row + 1; followingRow < n; followingRow++) {
                double multiplier = lu[followingRow][row];
                for (int column = 0; column < columns; column++) {
                    result[row][column] = Math.fma(
                            -multiplier, result[followingRow][column], result[row][column]);
                    requireFinite(result[row][column],
                            "LU transpose matrix backward substitution at (" + row + ", " + column + ")");
                }
            }
        }

        // A-transpose = U-transpose*L-transpose*P, so X=P-transpose*Z.
        double[][] solution = new double[n][columns];
        for (int row = 0; row < n; row++)
            System.arraycopy(result[row], 0, solution[pivot[row]], 0, columns);
        return Matrix.of(solution);
    }

    /**
     * Solves A*X=B for multiple right-hand sides using the packed factors.
     * Each column is processed directly in a primitive array, avoiding
     * intermediate Vector objects.
     */
    public Matrix solve(Matrix rightHandSides) {
        Objects.requireNonNull(rightHandSides, "rightHandSides");
        if (rightHandSides.rows() != size())
            throw new IllegalArgumentException("right-hand side row count must equal matrix size");

        int n = size();
        int columns = rightHandSides.columns();
        double[][] result = new double[n][columns];

        // Apply the row permutation while copying the right-hand sides.
        for (int row = 0; row < n; row++) {
            int sourceRow = pivot[row];
            for (int column = 0; column < columns; column++)
                result[row][column] = rightHandSides.get(sourceRow, column);
        }

        // Solve L*Y = P*B. Each row update reuses the current pivot row
        // across every right-hand side, avoiding one Vector allocation per column.
        for (int pivotColumn = 0; pivotColumn < n; pivotColumn++) {
            for (int row = pivotColumn + 1; row < n; row++) {
                double multiplier = lu[row][pivotColumn];
                for (int column = 0; column < columns; column++) {
                    result[row][column] = Math.fma(
                            -multiplier, result[pivotColumn][column], result[row][column]);
                    requireFinite(result[row][column],
                            "LU matrix forward substitution at (" + row + ", " + column + ")");
                }
            }
        }

        // Solve U*X = Y, sharing each solved row across all right-hand sides.
        for (int row = n - 1; row >= 0; row--) {
            double diagonal = lu[row][row];
            for (int column = 0; column < columns; column++) {
                result[row][column] /= diagonal;
                requireFinite(result[row][column],
                        "LU matrix diagonal solve at (" + row + ", " + column + ")");
            }
            for (int precedingRow = 0; precedingRow < row; precedingRow++) {
                double multiplier = lu[precedingRow][row];
                for (int column = 0; column < columns; column++) {
                    result[precedingRow][column] = Math.fma(
                            -multiplier, result[row][column], result[precedingRow][column]);
                    requireFinite(result[precedingRow][column],
                            "LU matrix backward substitution at (" + precedingRow + ", " + column + ")");
                }
            }
        }
        return Matrix.of(result);
    }

    /**
     * Returns the explicit inverse by solving {@code A*X=I}.
     *
     * <p>Prefer {@link #solve(Vector)} or {@link #solve(Matrix)} when the
     * inverse is only applied to data: it is cheaper and avoids amplifying
     * round-off. Use {@link #conditionNumber1()} or the condition estimates to
     * judge how many digits of the inverse can be trusted.</p>
     *
     * @throws SingularMatrixException if the factorization is singular
     */
    public Matrix inverse() { return solve(Matrix.identity(size())); }
}
