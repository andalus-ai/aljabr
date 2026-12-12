package tech.kayys.aljabr.linalg;

import java.util.Objects;
import tech.kayys.aljabr.numerics.NumericalPrecision;
import tech.kayys.aljabr.numerics.Tolerance;

/**
 * Bunch-Kaufman factorization {@code P*A*P^T = L*D*L^T} of a real symmetric,
 * possibly indefinite, matrix.
 *
 * <p>{@code L} is unit lower triangular and {@code D} is block diagonal with
 * 1x1 and 2x2 blocks. {@code P} is a symmetric permutation chosen by the
 * Bunch-Kaufman partial-pivoting rule (the same pivot test as LAPACK's
 * {@code xSYTF2}), which bounds element growth without sacrificing symmetry.
 * Use {@link CholeskyDecomposition} when the matrix is known to be positive
 * definite (it is about twice as cheap), and {@link LUDecomposition} when the
 * matrix is not symmetric.</p>
 *
 * <p>Besides solving linear systems, the factorization reveals the
 * <em>inertia</em> of {@code A} (number of positive, negative and zero
 * eigenvalues) through Sylvester's law of inertia, and the determinant sign
 * and magnitude. Inertia is computed from the computed pivots, so for
 * numerically singular matrices the classification of near-zero eigenvalues
 * follows the sign of round-off-level pivots; an exactly zero pivot is
 * reported as a zero eigenvalue and makes the matrix {@linkplain #isSingular()
 * singular}.</p>
 *
 * <p>Instances are immutable. The algorithm is a transparent CPU reference
 * implementation with {@code O(n^3)} work and {@code O(n^2)} storage.</p>
 */
public final class LDLTDecomposition {
    /** Bunch-Kaufman threshold {@code (1 + sqrt(17)) / 8}, minimizing worst-case element growth. */
    private static final double ALPHA = (1.0 + Math.sqrt(17.0)) / 8.0;

    /** Numbers of positive, negative and zero eigenvalues of a symmetric matrix. */
    public record Inertia(int positive, int negative, int zero) {
        public Inertia {
            if (positive < 0 || negative < 0 || zero < 0)
                throw new IllegalArgumentException("inertia counts must be non-negative");
        }

        /** Returns whether every eigenvalue is strictly positive. */
        public boolean isPositiveDefinite() { return negative == 0 && zero == 0; }

        /** Returns whether every eigenvalue is strictly negative. */
        public boolean isNegativeDefinite() { return positive == 0 && zero == 0; }
    }

    private final int n;
    private final double[][] unitLower;
    private final double[] diagonal;
    private final double[] subdiagonal;
    /** 1 at the start of a 1x1 block, 2 at the start of a 2x2 block, 0 at the second index of a 2x2 block. */
    private final int[] blockSize;
    private final int[] permutation;

    private LDLTDecomposition(double[][] unitLower, double[] diagonal, double[] subdiagonal,
                              int[] blockSize, int[] permutation) {
        this.n = diagonal.length;
        this.unitLower = unitLower;
        this.diagonal = diagonal;
        this.subdiagonal = subdiagonal;
        this.blockSize = blockSize;
        this.permutation = permutation;
    }

    public static LDLTDecomposition factor(Matrix matrix) {
        return factor(matrix, NumericalPrecision.FLOAT64.defaultFactorizationTolerance());
    }

    /**
     * Factors a symmetric matrix. Only the lower triangle is used after the
     * symmetry check.
     *
     * @param tolerance bound on {@code |a(i,j) - a(j,i)|}, scaled by the infinity norm of the matrix
     * @throws IllegalArgumentException if the matrix is not square or not symmetric within {@code tolerance}
     * @throws ArithmeticException if the factorization overflows the double range
     */
    public static LDLTDecomposition factor(Matrix matrix, Tolerance tolerance) {
        Objects.requireNonNull(matrix, "matrix");
        Objects.requireNonNull(tolerance, "tolerance");
        if (matrix.rows() != matrix.columns())
            throw new IllegalArgumentException("LDL^T factorization requires a square matrix");
        if (!matrix.isSymmetric(tolerance))
            throw new IllegalArgumentException("matrix must be symmetric within the configured tolerance");

        int n = matrix.rows();
        double[][] w = new double[n][n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j <= i; j++) {
                w[i][j] = matrix.get(i, j);
                w[j][i] = w[i][j];
            }
        double[] diagonal = new double[n];
        double[] subdiagonal = new double[n];
        int[] blockSize = new int[n];
        int[] permutation = new int[n];
        for (int i = 0; i < n; i++) permutation[i] = i;

        int k = 0;
        while (k < n) {
            int[] pivot = selectPivot(w, k, n);
            int kp = pivot[0];
            int size = pivot[1];
            if (size == 1) {
                if (kp != k) symmetricSwap(w, permutation, k, kp, k);
                eliminateOneByOne(w, k, n);
                diagonal[k] = w[k][k];
                blockSize[k] = 1;
            } else {
                if (kp != k + 1) symmetricSwap(w, permutation, k + 1, kp, k);
                eliminateTwoByTwo(w, diagonal, subdiagonal, k, n);
                blockSize[k] = 2;
                blockSize[k + 1] = 0;
            }
            k += size;
        }

        double[][] unitLower = new double[n][n];
        for (int i = 0; i < n; i++) {
            unitLower[i][i] = 1.0;
            for (int j = 0; j < i; j++) unitLower[i][j] = w[i][j];
        }
        for (int i = 0; i < n; i++)
            if (blockSize[i] == 2) unitLower[i + 1][i] = 0.0;

        requireFiniteFactors(unitLower, diagonal, subdiagonal);
        return new LDLTDecomposition(unitLower, diagonal, subdiagonal, blockSize, permutation);
    }

    /** Returns {@code {pivotRow, blockSize}} for the elimination step at column {@code k}. */
    private static int[] selectPivot(double[][] w, int k, int n) {
        double absAkk = Math.abs(w[k][k]);
        int imax = k;
        double colMax = 0.0;
        for (int i = k + 1; i < n; i++) {
            double magnitude = Math.abs(w[i][k]);
            if (magnitude > colMax) {
                colMax = magnitude;
                imax = i;
            }
        }
        if (Math.max(absAkk, colMax) == 0.0) return new int[]{k, 1};
        if (absAkk >= ALPHA * colMax) return new int[]{k, 1};

        double rowMax = 0.0;
        for (int j = k; j < n; j++)
            if (j != imax) rowMax = Math.max(rowMax, Math.abs(w[imax][j]));
        // rowMax >= colMax > 0 because column k is among the scanned entries.
        if (absAkk >= ALPHA * colMax * (colMax / rowMax)) return new int[]{k, 1};
        if (Math.abs(w[imax][imax]) >= ALPHA * rowMax) return new int[]{imax, 1};
        return new int[]{imax, 2};
    }

    /**
     * Symmetrically swaps indices {@code a} and {@code b} ({@code a < b}) of the
     * trailing region starting at {@code regionStart}, and swaps the rows of
     * the already computed {@code L} columns so {@code L} stays consistent
     * with the final permutation.
     */
    private static void symmetricSwap(double[][] w, int[] permutation, int a, int b, int regionStart) {
        int n = w.length;
        for (int c = 0; c < regionStart; c++) {
            double t = w[a][c]; w[a][c] = w[b][c]; w[b][c] = t;
        }
        for (int j = regionStart; j < n; j++) {
            double t = w[a][j]; w[a][j] = w[b][j]; w[b][j] = t;
        }
        for (int i = regionStart; i < n; i++) {
            double t = w[i][a]; w[i][a] = w[i][b]; w[i][b] = t;
        }
        int t = permutation[a]; permutation[a] = permutation[b]; permutation[b] = t;
    }

    private static void eliminateOneByOne(double[][] w, int k, int n) {
        double d = w[k][k];
        if (d == 0.0) return; // Entire column is zero: singular; L column stays zero.
        double[] column = new double[n];
        for (int i = k + 1; i < n; i++) column[i] = w[i][k];
        for (int i = k + 1; i < n; i++) {
            double multiplier = column[i] / d;
            for (int j = k + 1; j <= i; j++) {
                w[i][j] = Math.fma(-multiplier, column[j], w[i][j]);
                w[j][i] = w[i][j];
            }
            w[i][k] = multiplier;
        }
    }

    private static void eliminateTwoByTwo(double[][] w, double[] diagonal, double[] subdiagonal, int k, int n) {
        double a = w[k][k];
        double b = w[k + 1][k];
        double c = w[k + 1][k + 1];
        diagonal[k] = a;
        diagonal[k + 1] = c;
        subdiagonal[k] = b;

        // Scaled inverse of the block, as in LAPACK xSYTF2, to avoid forming
        // a*c - b*b directly.
        double d11 = c / b;
        double d22 = a / b;
        double t = 1.0 / Math.fma(d11, d22, -1.0);
        double d21 = t / b;

        int m = n - (k + 2);
        double[] u = new double[m];
        double[] v = new double[m];
        double[] l1 = new double[m];
        double[] l2 = new double[m];
        for (int i = 0; i < m; i++) {
            u[i] = w[k + 2 + i][k];
            v[i] = w[k + 2 + i][k + 1];
            l1[i] = d21 * (d11 * u[i] - v[i]);
            l2[i] = d21 * (d22 * v[i] - u[i]);
        }
        for (int i = 0; i < m; i++) {
            for (int j = 0; j <= i; j++) {
                double updated = w[k + 2 + i][k + 2 + j] - (u[i] * l1[j] + v[i] * l2[j]);
                w[k + 2 + i][k + 2 + j] = updated;
                w[k + 2 + j][k + 2 + i] = updated;
            }
            w[k + 2 + i][k] = l1[i];
            w[k + 2 + i][k + 1] = l2[i];
        }
    }

    private static void requireFiniteFactors(double[][] unitLower, double[] diagonal, double[] subdiagonal) {
        for (int i = 0; i < diagonal.length; i++) {
            boolean finite = Double.isFinite(diagonal[i]) && Double.isFinite(subdiagonal[i]);
            for (int j = 0; j < i && finite; j++) finite = Double.isFinite(unitLower[i][j]);
            if (!finite) throw new ArithmeticException("LDL^T factorization overflowed the double range");
        }
    }

    /** Returns the order of the factored matrix. */
    public int size() { return n; }

    /** Returns the unit lower-triangular factor {@code L} for the permuted matrix. */
    public Matrix lower() { return Matrix.of(unitLower); }

    /** Returns the block-diagonal factor {@code D} (1x1 and symmetric 2x2 blocks) as a dense matrix. */
    public Matrix blockDiagonal() {
        double[][] d = new double[n][n];
        for (int i = 0; i < n; i++) {
            d[i][i] = diagonal[i];
            if (blockSize[i] == 2) {
                d[i + 1][i] = subdiagonal[i];
                d[i][i + 1] = subdiagonal[i];
            }
        }
        return Matrix.of(d);
    }

    /**
     * Returns the permutation as an index array {@code p} such that
     * {@code (P*A*P^T)(i,j) = A(p[i], p[j])}.
     */
    public int[] permutation() { return permutation.clone(); }

    /** Returns whether a 2x2 pivot block occupies rows {@code index} and {@code index + 1}. */
    public boolean isTwoByTwoBlockStart(int index) {
        Objects.checkIndex(index, n);
        return blockSize[index] == 2;
    }

    /** Returns the number of 2x2 pivot blocks in {@code D}. */
    public int twoByTwoBlockCount() {
        int count = 0;
        for (int size : blockSize) if (size == 2) count++;
        return count;
    }

    /** Returns {@code P^T * L * D * L^T * P}, which equals the factored matrix up to round-off. */
    public Matrix reconstruct() {
        Matrix ldl = lower().multiply(blockDiagonal()).multiply(lower().transpose());
        double[][] result = new double[n][n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) result[permutation[i]][permutation[j]] = ldl.get(i, j);
        return Matrix.of(result);
    }

    /**
     * Returns the inertia of the factored matrix by Sylvester's law of inertia.
     * Each 1x1 pivot contributes by its sign; each 2x2 block contributes by
     * the signs of its two eigenvalues (one of each sign when its determinant
     * is negative, which Bunch-Kaufman 2x2 pivots always satisfy in exact
     * arithmetic).
     */
    public Inertia inertia() {
        int positive = 0;
        int negative = 0;
        int zero = 0;
        for (int i = 0; i < n; i++) {
            if (blockSize[i] == 1) {
                double d = diagonal[i];
                if (d > 0.0) positive++; else if (d < 0.0) negative++; else zero++;
            } else if (blockSize[i] == 2) {
                double determinantSign = blockDeterminantSign(i);
                double trace = diagonal[i] + diagonal[i + 1];
                if (determinantSign < 0.0) {
                    positive++;
                    negative++;
                } else if (determinantSign > 0.0) {
                    if (trace > 0.0) positive += 2; else negative += 2;
                } else if (trace > 0.0) {
                    positive++;
                    zero++;
                } else if (trace < 0.0) {
                    negative++;
                    zero++;
                } else {
                    zero += 2;
                }
            }
        }
        return new Inertia(positive, negative, zero);
    }

    /** Returns whether any pivot block is exactly singular, which makes {@link #solve} impossible. */
    public boolean isSingular() {
        for (int i = 0; i < n; i++) {
            if (blockSize[i] == 1 && diagonal[i] == 0.0) return true;
            if (blockSize[i] == 2 && blockDeterminantSign(i) == 0.0) return true;
        }
        return false;
    }

    /** Returns {@code -1}, {@code 0} or {@code 1}: the sign of {@code det(A)}. */
    public int determinantSign() {
        int sign = 1;
        for (int i = 0; i < n; i++) {
            double blockSign;
            if (blockSize[i] == 1) blockSign = Math.signum(diagonal[i]);
            else if (blockSize[i] == 2) blockSign = blockDeterminantSign(i);
            else continue;
            if (blockSign == 0.0) return 0;
            if (blockSign < 0.0) sign = -sign;
        }
        return sign;
    }

    /**
     * Returns {@code log(abs(det(A)))}, or negative infinity for a singular
     * matrix. Computed as a sum of logarithms so it cannot overflow where the
     * determinant itself would.
     */
    public double logAbsDeterminant() {
        double sum = 0.0;
        for (int i = 0; i < n; i++) {
            if (blockSize[i] == 1) {
                if (diagonal[i] == 0.0) return Double.NEGATIVE_INFINITY;
                sum += Math.log(Math.abs(diagonal[i]));
            } else if (blockSize[i] == 2) {
                double a = diagonal[i];
                double b = subdiagonal[i];
                double c = diagonal[i + 1];
                double scale = Math.max(Math.abs(a), Math.max(Math.abs(b), Math.abs(c)));
                if (scale == 0.0) return Double.NEGATIVE_INFINITY;
                double an = a / scale;
                double bn = b / scale;
                double cn = c / scale;
                double determinant = Math.fma(an, cn, -bn * bn);
                if (determinant == 0.0) return Double.NEGATIVE_INFINITY;
                sum += Math.log(Math.abs(determinant)) + 2.0 * Math.log(scale);
            }
        }
        return sum;
    }

    /**
     * Returns {@code det(A)}. The result may overflow to an infinity or
     * underflow to zero; use {@link #determinantSign()} with
     * {@link #logAbsDeterminant()} when that matters.
     */
    public double determinant() {
        int sign = determinantSign();
        if (sign == 0) return 0.0;
        return sign * Math.exp(logAbsDeterminant());
    }

    /**
     * Solves {@code A*x=b}.
     *
     * @throws SingularMatrixException if a pivot block is exactly singular
     */
    public Vector solve(Vector rightHandSide) {
        Objects.requireNonNull(rightHandSide, "rightHandSide");
        if (rightHandSide.size() != n)
            throw new IllegalArgumentException("right-hand side size must equal matrix size");
        double[] x = rightHandSide.toArray();
        solveInPlace(x);
        return Vector.of(x);
    }

    /**
     * Solves {@code A*X=B} for every column of {@code B}.
     *
     * @throws SingularMatrixException if a pivot block is exactly singular
     */
    public Matrix solve(Matrix rightHandSides) {
        Objects.requireNonNull(rightHandSides, "rightHandSides");
        if (rightHandSides.rows() != n)
            throw new IllegalArgumentException("right-hand side row count must equal matrix size");
        double[][] result = new double[n][rightHandSides.columns()];
        double[] x = new double[n];
        for (int column = 0; column < rightHandSides.columns(); column++) {
            for (int row = 0; row < n; row++) x[row] = rightHandSides.get(row, column);
            solveInPlace(x);
            for (int row = 0; row < n; row++) result[row][column] = x[row];
        }
        return Matrix.of(result);
    }

    /**
     * Returns the explicit inverse by solving {@code A*X=I}. The result is
     * symmetric up to round-off. Prefer {@link #solve(Vector)} or
     * {@link #solve(Matrix)} when the inverse is only applied to data.
     *
     * @throws SingularMatrixException if a pivot block is exactly singular
     */
    public Matrix inverse() { return solve(Matrix.identity(n)); }

    private void solveInPlace(double[] b) {
        if (isSingular())
            throw new SingularMatrixException("LDL^T factorization is singular; cannot solve");
        double[] y = new double[n];
        for (int i = 0; i < n; i++) y[i] = b[permutation[i]];

        // L*z = y (unit lower triangular).
        for (int i = 0; i < n; i++) {
            double value = y[i];
            for (int j = 0; j < i; j++) value = Math.fma(-unitLower[i][j], y[j], value);
            y[i] = value;
        }

        // D*w = z, block by block.
        for (int i = 0; i < n;) {
            if (blockSize[i] == 1) {
                y[i] /= diagonal[i];
                i++;
            } else {
                double sub = subdiagonal[i];
                double a = diagonal[i] / sub;
                double c = diagonal[i + 1] / sub;
                double denominator = Math.fma(a, c, -1.0);
                double bk = y[i] / sub;
                double bk1 = y[i + 1] / sub;
                y[i] = (c * bk - bk1) / denominator;
                y[i + 1] = (a * bk1 - bk) / denominator;
                i += 2;
            }
        }

        // L^T*x = w.
        for (int i = n - 1; i >= 0; i--) {
            double value = y[i];
            for (int j = i + 1; j < n; j++) value = Math.fma(-unitLower[j][i], y[j], value);
            y[i] = value;
        }
        for (int i = 0; i < n; i++) b[permutation[i]] = y[i];
    }

    /** Sign of {@code a*c - b*b} for the 2x2 block starting at {@code index}, evaluated at unit scale. */
    private double blockDeterminantSign(int index) {
        double a = diagonal[index];
        double b = subdiagonal[index];
        double c = diagonal[index + 1];
        double scale = Math.max(Math.abs(a), Math.max(Math.abs(b), Math.abs(c)));
        if (scale == 0.0) return 0.0;
        return Math.signum(Math.fma(a / scale, c / scale, -(b / scale) * (b / scale)));
    }
}
