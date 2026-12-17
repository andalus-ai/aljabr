package tech.kayys.aljabr.linalg;

import java.util.Arrays;
import java.util.Objects;
import tech.kayys.aljabr.numerics.CompensatedSum;
import tech.kayys.aljabr.numerics.NumericalChecks;
import tech.kayys.aljabr.numerics.StableNorm;
import tech.kayys.aljabr.numerics.Tolerance;

/** Immutable dense row-major matrix with finite double-precision elements. */
public final class Matrix {
    private final int rows;
    private final int columns;
    private final double[][] values;

    private Matrix(double[][] values, int rows, int columns) {
        this.rows = rows;
        this.columns = columns;
        this.values = values;
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < columns; column++) {
                double value = values[row][column];
                if (!Double.isFinite(value)) {
                    throw new IllegalArgumentException(
                            "matrix[" + row + "][" + column + "] must be finite, but was " + value);
                }
            }
        }
    }

    /**
     * Creates a matrix by taking ownership of an exclusively owned array.
     *
     * <p>The caller must not retain or mutate the supplied array after this
     * method returns. Unlike {@link #of(double[][])}, this method does not
     * make a defensive copy and is intended for package-internal algorithms
     * that have just allocated their result storage.</p>
     */
    static Matrix fromOwnedArray(double[][] values) {
        Objects.requireNonNull(values, "values");
        if (values.length == 0) throw new IllegalArgumentException("matrix must have at least one row");
        Objects.requireNonNull(values[0], "row 0");
        int columns = values[0].length;
        if (columns == 0) throw new IllegalArgumentException("matrix must have at least one column");
        for (int row = 1; row < values.length; row++) {
            Objects.requireNonNull(values[row], "row " + row);
            if (values[row].length != columns) {
                throw new IllegalArgumentException("matrix rows must have equal length");
            }
        }
        return new Matrix(values, values.length, columns);
    }

    public static Matrix of(double[][] values) {
        Objects.requireNonNull(values, "values");
        if (values.length == 0) throw new IllegalArgumentException("matrix must have at least one row");
        Objects.requireNonNull(values[0], "row 0");
        int columns = values[0].length;
        if (columns == 0) throw new IllegalArgumentException("matrix must have at least one column");
        double[][] copy = new double[values.length][columns];
        for (int row = 0; row < values.length; row++) {
            Objects.requireNonNull(values[row], "row " + row);
            if (values[row].length != columns) throw new IllegalArgumentException("matrix rows must have equal length");
            copy[row] = values[row].clone();
        }
        return new Matrix(copy, values.length, columns);
    }

    public static Matrix identity(int size) {
        if (size <= 0) throw new IllegalArgumentException("size must be positive");
        double[][] values = new double[size][size];
        for (int i = 0; i < size; i++) values[i][i] = 1.0;
        return new Matrix(values, size, size);
    }

    /** Creates a square matrix with the supplied main diagonal and zeros elsewhere. */
    public static Matrix diagonal(double... entries) {
        Objects.requireNonNull(entries, "entries");
        if (entries.length == 0) throw new IllegalArgumentException("diagonal must have at least one entry");
        double[][] values = new double[entries.length][entries.length];
        for (int i = 0; i < entries.length; i++) values[i][i] = entries[i];
        return new Matrix(values, entries.length, entries.length);
    }

    /** Creates a square matrix with the supplied vector on its main diagonal. */
    public static Matrix diagonal(Vector diagonal) {
        Objects.requireNonNull(diagonal, "diagonal");
        return diagonal(diagonal.toArray());
    }

    /** Returns the outer product {@code left * right^T}, with shape {@code left.size() x right.size()}. */
    public static Matrix outer(Vector left, Vector right) {
        Objects.requireNonNull(left, "left");
        Objects.requireNonNull(right, "right");
        double[][] values = new double[left.size()][right.size()];
        for (int row = 0; row < left.size(); row++)
            for (int column = 0; column < right.size(); column++)
                values[row][column] = left.get(row) * right.get(column);
        return new Matrix(values, left.size(), right.size());
    }

    public int rows() { return rows; }
    public int columns() { return columns; }
    public double get(int row, int column) { return values[row][column]; }

    /** Returns a copy of one row. */
    public Vector row(int row) {
        Objects.checkIndex(row, rows);
        return Vector.of(values[row]);
    }

    /** Returns a copy of one column. */
    public Vector column(int column) {
        Objects.checkIndex(column, columns);
        double[] result = new double[rows];
        for (int row = 0; row < rows; row++) result[row] = values[row][column];
        return Vector.of(result);
    }

    /** Returns a copy of the main diagonal, of length {@code min(rows, columns)}. */
    public Vector diagonal() {
        int length = Math.min(rows, columns);
        double[] result = new double[length];
        for (int i = 0; i < length; i++) result[i] = values[i][i];
        return Vector.of(result);
    }

    /**
     * Returns a copy of a contiguous block. Row and column ranges are
     * half-open: {@code [rowStart, rowEnd)} and {@code [columnStart, columnEnd)}.
     *
     * @throws IndexOutOfBoundsException if a range lies outside the matrix
     * @throws IllegalArgumentException if a range is empty
     */
    public Matrix submatrix(int rowStart, int rowEnd, int columnStart, int columnEnd) {
        Objects.checkFromToIndex(rowStart, rowEnd, rows);
        Objects.checkFromToIndex(columnStart, columnEnd, columns);
        if (rowStart == rowEnd || columnStart == columnEnd)
            throw new IllegalArgumentException("submatrix must contain at least one row and one column");
        double[][] result = new double[rowEnd - rowStart][];
        for (int row = rowStart; row < rowEnd; row++)
            result[row - rowStart] = Arrays.copyOfRange(values[row], columnStart, columnEnd);
        return new Matrix(result, rowEnd - rowStart, columnEnd - columnStart);
    }

    /**
     * Returns the sum of the diagonal entries of a square matrix.
     *
     * @throws IllegalArgumentException if the matrix is not square
     * @throws ArithmeticException if the sum is not representable as a finite double
     */
    public double trace() {
        if (rows != columns) throw new IllegalArgumentException("trace requires a square matrix");
        double sum = 0.0;
        for (int i = 0; i < rows; i++) sum += values[i][i];
        if (!Double.isFinite(sum)) throw new ArithmeticException("trace is not representable in double precision");
        return sum;
    }

    /**
     * Returns whether this matrix is square and symmetric within {@code tolerance}.
     * Each mirrored pair is compared using {@link Tolerance#isClose(double, double)}.
     * Large diagonal entries therefore do not loosen the comparison of unrelated
     * off-diagonal entries.
     */
    public boolean isSymmetric(Tolerance tolerance) {
        Objects.requireNonNull(tolerance, "tolerance");
        if (rows != columns) return false;
        for (int row = 1; row < rows; row++)
            for (int column = 0; column < row; column++)
                if (!tolerance.isClose(values[row][column], values[column][row])) return false;
        return true;
    }

    public double[][] toArray() {
        double[][] copy = new double[rows][];
        for (int row = 0; row < rows; row++) copy[row] = values[row].clone();
        return copy;
    }

    public Matrix transpose() {
        double[][] result = new double[columns][rows];
        for (int row = 0; row < rows; row++)
            for (int column = 0; column < columns; column++) result[column][row] = values[row][column];
        return new Matrix(result, columns, rows);
    }

    public Matrix add(Matrix other) { return elementwise(other, false); }
    public Matrix subtract(Matrix other) { return elementwise(other, true); }

    private Matrix elementwise(Matrix other, boolean subtract) {
        requireSameShape(other);
        double[][] result = new double[rows][columns];
        for (int row = 0; row < rows; row++)
            for (int column = 0; column < columns; column++)
                result[row][column] = subtract ? values[row][column] - other.values[row][column]
                        : values[row][column] + other.values[row][column];
        return new Matrix(result, rows, columns);
    }

    public Matrix scale(double scalar) {
        NumericalChecks.requireFinite(scalar, "scalar");
        double[][] result = new double[rows][columns];
        for (int row = 0; row < rows; row++)
            for (int column = 0; column < columns; column++) result[row][column] = values[row][column] * scalar;
        return new Matrix(result, rows, columns);
    }

    public Matrix multiply(Matrix other) {
        Objects.requireNonNull(other, "other");
        if (columns != other.rows) throw new IllegalArgumentException("matrix dimensions do not conform for multiplication");
        double[][] result = new double[rows][other.columns];
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < other.columns; column++) {
                CompensatedSum sum = new CompensatedSum();
                for (int k = 0; k < columns; k++)
                    sum.addProduct(values[row][k], other.values[k][column]);
                result[row][column] = sum.value();
            }
        }
        return new Matrix(result, rows, other.columns);
    }

    public Vector multiply(Vector vector) {
        Objects.requireNonNull(vector, "vector");
        if (columns != vector.size()) throw new IllegalArgumentException("matrix columns must equal vector size");
        double[] result = new double[rows];
        for (int row = 0; row < rows; row++) {
            CompensatedSum sum = new CompensatedSum();
            for (int column = 0; column < columns; column++)
                sum.addProduct(values[row][column], vector.get(column));
            result[row] = sum.value();
        }
        return Vector.of(result);
    }

    /**
     * Maximum Euclidean column norm, computed with scaled sum-of-squares
     * accumulation to avoid avoidable intermediate overflow and underflow.
     */
    double maxColumnNorm() {
        double maximum = 0.0;
        for (int column = 0; column < columns; column++) {
            StableNorm norm = new StableNorm();
            for (int row = 0; row < rows; row++) norm.add(values[row][column]);
            maximum = Math.max(maximum, norm.value());
        }
        return maximum;
    }

    /** Maximum absolute column sum, the induced 1-norm. Infinite if the sum overflows. */
    public double norm1() {
        double maximum = 0.0;
        for (int column = 0; column < columns; column++) {
            double sum = 0.0;
            for (int row = 0; row < rows; row++) sum += Math.abs(values[row][column]);
            maximum = Math.max(maximum, sum);
        }
        return maximum;
    }

    /**
     * Frobenius norm, computed with scaled sum-of-squares accumulation so
     * intermediate squares cannot overflow or underflow. The result is
     * infinite only when the mathematical norm exceeds the double range.
     */
    public double normFrobenius() {
        StableNorm norm = new StableNorm();
        for (int row = 0; row < rows; row++)
            for (int column = 0; column < columns; column++) norm.add(values[row][column]);
        return norm.value();
    }

    /**
     * Raises a square matrix to a non-negative integer power by binary
     * exponentiation. {@code power(0)} is the identity. Negative exponents are
     * deliberately unsupported: form an inverse through a factorization such as
     * {@link LUDecomposition} so the conditioning policy stays explicit.
     *
     * @throws IllegalArgumentException if the matrix is not square or the exponent is negative
     * @throws IllegalArgumentException if an intermediate entry overflows the double range
     */
    public Matrix power(int exponent) {
        if (rows != columns) throw new IllegalArgumentException("matrix power requires a square matrix");
        if (exponent < 0) throw new IllegalArgumentException("exponent must be non-negative");
        Matrix result = identity(rows);
        Matrix base = this;
        int remaining = exponent;
        while (remaining > 0) {
            if ((remaining & 1) != 0) result = result.multiply(base);
            remaining >>= 1;
            if (remaining > 0) base = base.multiply(base);
        }
        return result;
    }

    /** Maximum absolute row sum, the induced infinity norm. */
    public double normInfinity() {
        double maximum = 0.0;
        for (int row = 0; row < rows; row++) {
            double sum = 0.0;
            for (int column = 0; column < columns; column++) sum += Math.abs(values[row][column]);
            maximum = Math.max(maximum, sum);
        }
        return maximum;
    }

    /**
     * Computes {@code scale * normInfinity()} without first forming an
     * unscaled row sum that may overflow. Package-private for factorization
     * thresholds; the result can still be infinite when the scaled norm
     * itself is not representable.
     */
    double scaledNormInfinity(double scale) {
        NumericalChecks.requireFinite(scale, "scale");
        if (scale < 0.0) throw new IllegalArgumentException("scale must be non-negative");
        double maximum = 0.0;
        for (int row = 0; row < rows; row++) {
            double sum = 0.0;
            for (int column = 0; column < columns; column++)
                sum += Math.abs(values[row][column]) * scale;
            maximum = Math.max(maximum, sum);
        }
        return maximum;
    }

    private void requireSameShape(Matrix other) {
        Objects.requireNonNull(other, "other");
        if (rows != other.rows || columns != other.columns) throw new IllegalArgumentException("matrix shapes differ");
    }
}
