package tech.kayys.aljabr.testing.numerics;

import java.util.Objects;

/**
 * Small, deliberately straightforward matrix operations for numerical tests.
 *
 * <p>This implementation uses ordinary Java arrays and a scalar triple loop.
 * It does not call Aljabr matrix kernels, vectorized operations, or execution
 * providers, so it can serve as an independent oracle for those paths.</p>
 *
 * <p>Only the operations needed by current conformance tests are provided.
 * This is test-fixture code, not a production numerical API.</p>
 */
public final class ReferenceMatrixOperations {

    private ReferenceMatrixOperations() {
    }

    /**
     * Computes {@code left * right} using a straightforward scalar dot product.
     * Inputs must be non-empty, rectangular, and dimensionally compatible.
     */
    public static double[][] multiply(double[][] left, double[][] right) {
        MatrixShape leftShape = shapeOf(left, "left");
        MatrixShape rightShape = shapeOf(right, "right");
        if (leftShape.columns() != rightShape.rows()) {
            throw new IllegalArgumentException(
                    "incompatible matrix dimensions: "
                            + leftShape.rows() + "x" + leftShape.columns() + " and "
                            + rightShape.rows() + "x" + rightShape.columns());
        }

        double[][] result = new double[leftShape.rows()][rightShape.columns()];
        for (int row = 0; row < leftShape.rows(); row++) {
            for (int column = 0; column < rightShape.columns(); column++) {
                double sum = 0.0;
                for (int inner = 0; inner < leftShape.columns(); inner++) {
                    sum += left[row][inner] * right[inner][column];
                }
                result[row][column] = sum;
            }
        }
        return result;
    }

    /** Returns the transpose without modifying the supplied matrix. */
    public static double[][] transpose(double[][] matrix) {
        MatrixShape shape = shapeOf(matrix, "matrix");
        double[][] result = new double[shape.columns()][shape.rows()];
        for (int row = 0; row < shape.rows(); row++) {
            for (int column = 0; column < shape.columns(); column++) {
                result[column][row] = matrix[row][column];
            }
        }
        return result;
    }

    /**
     * Computes a relative Frobenius residual between two equally-shaped
     * matrices. The denominator is max(1, ||expected||_F), making the metric
     * useful for both near-zero and ordinary-scale reference results.
     */
    public static double normalizedResidual(double[][] expected, double[][] actual) {
        MatrixShape expectedShape = shapeOf(expected, "expected");
        MatrixShape actualShape = shapeOf(actual, "actual");
        if (!expectedShape.equals(actualShape)) {
            throw new IllegalArgumentException("matrix shapes differ");
        }

        double differenceScale = 0.0;
        double differenceSquares = 1.0;
        double expectedScale = 0.0;
        double expectedSquares = 1.0;

        for (int row = 0; row < expectedShape.rows(); row++) {
            for (int column = 0; column < expectedShape.columns(); column++) {
                double difference = Math.abs(expected[row][column] - actual[row][column]);
                if (difference != 0.0) {
                    if (differenceScale < difference) {
                        double ratio = differenceScale / difference;
                        differenceSquares = 1.0 + differenceSquares * ratio * ratio;
                        differenceScale = difference;
                    } else {
                        double ratio = difference / differenceScale;
                        differenceSquares += ratio * ratio;
                    }
                }

                double magnitude = Math.abs(expected[row][column]);
                if (magnitude != 0.0) {
                    if (expectedScale < magnitude) {
                        double ratio = expectedScale / magnitude;
                        expectedSquares = 1.0 + expectedSquares * ratio * ratio;
                        expectedScale = magnitude;
                    } else {
                        double ratio = magnitude / expectedScale;
                        expectedSquares += ratio * ratio;
                    }
                }
            }
        }

        double differenceNorm = differenceScale == 0.0
                ? 0.0
                : differenceScale * Math.sqrt(differenceSquares);
        double expectedNorm = expectedScale == 0.0
                ? 0.0
                : expectedScale * Math.sqrt(expectedSquares);
        return differenceNorm / Math.max(1.0, expectedNorm);
    }

    private static MatrixShape shapeOf(double[][] matrix, String name) {
        Objects.requireNonNull(matrix, name);
        if (matrix.length == 0) {
            throw new IllegalArgumentException(name + " matrix must have at least one row");
        }
        Objects.requireNonNull(matrix[0], name + " row 0");
        int columns = matrix[0].length;
        if (columns == 0) {
            throw new IllegalArgumentException(name + " matrix must have at least one column");
        }
        for (int row = 0; row < matrix.length; row++) {
            Objects.requireNonNull(matrix[row], name + " row " + row);
            if (matrix[row].length != columns) {
                throw new IllegalArgumentException(name + " matrix must be rectangular");
            }
            for (int column = 0; column < columns; column++) {
                if (!Double.isFinite(matrix[row][column])) {
                    throw new IllegalArgumentException(
                            name + "[" + row + "][" + column + "] must be finite");
                }
            }
        }
        return new MatrixShape(matrix.length, columns);
    }

    private record MatrixShape(int rows, int columns) {
    }
}
