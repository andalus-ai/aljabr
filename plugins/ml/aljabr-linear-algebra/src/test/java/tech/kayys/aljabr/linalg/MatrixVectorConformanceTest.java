package tech.kayys.aljabr.linalg;

import static org.junit.jupiter.api.Assertions.*;

import org.junit.jupiter.api.Test;

/** Contract tests for the public dense Matrix and Vector value semantics. */
class MatrixVectorConformanceTest {

    @Test
    void matrixFactoriesAndArrayAccessAreDefensive() {
        double[][] source = {{1.0, 2.0}, {3.0, 4.0}};
        Matrix matrix = Matrix.of(source);
        source[0][0] = 99.0;
        double[][] exported = matrix.toArray();
        exported[1][1] = 99.0;
        assertEquals(1.0, matrix.get(0, 0));
        assertEquals(4.0, matrix.get(1, 1));
    }

    @Test
    void vectorFactoryAndArrayAccessAreDefensive() {
        double[] source = {1.0, 2.0, 3.0};
        Vector vector = Vector.of(source);
        source[0] = 99.0;
        double[] exported = vector.toArray();
        exported[2] = 99.0;
        assertEquals(1.0, vector.get(0));
        assertEquals(3.0, vector.get(2));
    }

    @Test
    void rectangularMatrixMultiplicationUsesConformingDimensions() {
        Matrix left = Matrix.of(new double[][]{{1, 2, 3}, {4, 5, 6}});
        Matrix right = Matrix.of(new double[][]{{7, 8}, {9, 10}, {11, 12}});
        Matrix product = left.multiply(right);

        assertEquals(2, product.rows());
        assertEquals(2, product.columns());
        assertEquals(58.0, product.get(0, 0));
        assertEquals(64.0, product.get(0, 1));
        assertEquals(139.0, product.get(1, 0));
        assertEquals(154.0, product.get(1, 1));
    }

    @Test
    void matrixVectorMultiplicationSupportsRectangularMatrices() {
        Matrix matrix = Matrix.of(new double[][]{{1, 2, 3}, {-1, 0, 2}});
        assertArrayEquals(new double[]{14.0, 5.0},
                matrix.multiply(Vector.of(1.0, 2.0, 3.0)).toArray());
    }

    @Test
    void vectorArithmeticAndDotProductMatchReferenceValues() {
        Vector left = Vector.of(1.0, -2.0, 3.0);
        Vector right = Vector.of(4.0, 5.0, -6.0);
        assertArrayEquals(new double[]{5.0, 3.0, -3.0}, left.add(right).toArray());
        assertArrayEquals(new double[]{-3.0, -7.0, 9.0}, left.subtract(right).toArray());
        assertArrayEquals(new double[]{2.5, -5.0, 7.5}, left.scale(2.5).toArray());
        assertEquals(-24.0, left.dot(right));
    }

    @Test
    void dotProductRetainsLowOrderTermsDuringCancellation() {
        Vector left = Vector.of(1.0e16, 1.0, -1.0e16);
        Vector right = Vector.of(1.0, 1.0, 1.0);

        assertEquals(1.0, left.dot(right));
    }

    @Test
    void matrixVectorAndMatrixProductsRetainLowOrderTermsDuringCancellation() {
        Matrix matrix = Matrix.of(new double[][]{{1.0e16, 1.0, -1.0e16}});
        Vector vector = Vector.of(1.0, 1.0, 1.0);
        assertEquals(1.0, matrix.multiply(vector).get(0));

        Matrix right = Matrix.of(new double[][]{{1.0}, {1.0}, {1.0}});
        assertEquals(1.0, matrix.multiply(right).get(0, 0));
    }

    @Test
    void euclideanNormsRemainStableAtExtremeScales() {
        Vector large = Vector.of(3.0e200, 4.0e200);
        Vector small = Vector.of(3.0e-200, 4.0e-200);
        assertEquals(5.0e200, large.norm2(), 5.0e200 * 1.0e-15);
        assertEquals(5.0e-200, small.norm2(), 5.0e-200 * 1.0e-15);
    }

    @Test
    void incompatibleShapesAreRejectedConsistently() {
        Matrix twoByThree = Matrix.of(new double[][]{{1, 2, 3}, {4, 5, 6}});
        Matrix twoByTwo = Matrix.identity(2);
        Vector lengthTwo = Vector.of(1, 2);
        Vector lengthThree = Vector.of(1, 2, 3);
        assertThrows(IllegalArgumentException.class, () -> twoByThree.add(twoByTwo));
        assertThrows(IllegalArgumentException.class, () -> twoByThree.multiply(twoByTwo));
        assertThrows(IllegalArgumentException.class, () -> twoByThree.multiply(lengthTwo));
        assertThrows(IllegalArgumentException.class, () -> lengthTwo.add(lengthThree));
        assertThrows(IllegalArgumentException.class, () -> lengthTwo.subtract(lengthThree));
        assertThrows(IllegalArgumentException.class, () -> lengthTwo.dot(lengthThree));
    }

    @Test
    void nonFiniteInputsAndUnrepresentableResultsAreRejected() {
        assertThrows(IllegalArgumentException.class,
                () -> Matrix.of(new double[][]{{Double.POSITIVE_INFINITY}}));
        assertThrows(IllegalArgumentException.class, () -> Vector.of(1.0, Double.NaN));
        assertThrows(IllegalArgumentException.class,
                () -> Vector.of(Double.MAX_VALUE, Double.MAX_VALUE).dot(Vector.of(2.0, 2.0)));
        assertThrows(IllegalArgumentException.class,
                () -> Matrix.of(new double[][]{{Double.MAX_VALUE}}).scale(2.0));
    }
}
