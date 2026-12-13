package tech.kayys.aljabr.linalg;

import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class MatrixTest {
    @Test void matrixMultiplicationAndTranspose() {
        Matrix a = Matrix.of(new double[][]{{1, 2, 3}, {4, 5, 6}});
        Matrix b = Matrix.of(new double[][]{{7, 8}, {9, 10}, {11, 12}});
        Matrix product = a.multiply(b);
        assertEquals(58.0, product.get(0, 0), 1e-12);
        assertEquals(154.0, product.get(1, 1), 1e-12);
        assertEquals(3, a.transpose().rows());
        assertEquals(2, a.transpose().columns());
    }

    @Test void copiesInputAndOutputArrays() {
        double[][] source = {{1, 2}, {3, 4}};
        Matrix matrix = Matrix.of(source);
        source[0][0] = 99;
        double[][] exported = matrix.toArray();
        exported[0][0] = 88;
        assertEquals(1.0, matrix.get(0, 0));
    }

    @Test void takesOwnershipOfInternalResultArraysWithoutChangingPublicCopyContract() {
        double[][] owned = {{1.0, 2.0}, {3.0, 4.0}};
        Matrix matrix = Matrix.fromOwnedArray(owned);
        owned[0][0] = 99.0;
        assertEquals(99.0, matrix.get(0, 0));

        double[][] source = {{5.0, 6.0}};
        Matrix copied = Matrix.of(source);
        source[0][0] = 88.0;
        assertEquals(5.0, copied.get(0, 0));
    }

    @Test void rejectsRaggedNonFiniteAndNonconformingValues() {
        assertThrows(IllegalArgumentException.class, () -> Matrix.of(new double[][]{{Double.NaN}}));
        assertThrows(IllegalArgumentException.class, () -> Vector.of(Double.POSITIVE_INFINITY));
        assertThrows(IllegalArgumentException.class, () -> Matrix.of(new double[][]{{1}, {2, 3}}));
        assertThrows(IllegalArgumentException.class,
                () -> Matrix.of(new double[][]{{1, 2}}).multiply(Matrix.of(new double[][]{{1, 2}})));
    }
    @Test void rejectsNonFiniteMatrixEntriesWithTheirCoordinates() {
        IllegalArgumentException nan = assertThrows(IllegalArgumentException.class,
                () -> Matrix.of(new double[][]{{1.0, Double.NaN}}));
        assertTrue(nan.getMessage().contains("matrix[0][1]"));

        IllegalArgumentException infinity = assertThrows(IllegalArgumentException.class,
                () -> Matrix.of(new double[][]{{1.0}, {Double.POSITIVE_INFINITY}}));
        assertTrue(infinity.getMessage().contains("matrix[1][0]"));
    }

    @Test void scaledInfinityNormAvoidsPrematureRowSumOverflow() {
        Matrix matrix = Matrix.of(new double[][]{{1.0e308, 9.0e307}});
        assertEquals(Double.POSITIVE_INFINITY, matrix.normInfinity());
        assertEquals(1.9e298, matrix.scaledNormInfinity(1.0e-10), 1.0e283);
    }

    @Test void vectorNormRemainsStableAtExtremeMagnitudes() {
        double largeNorm = Vector.of(1.0e308, 1.0e308).norm2();
        assertTrue(Double.isFinite(largeNorm));
        assertEquals(Math.sqrt(2.0) * 1.0e308, largeNorm, 1.0e292);

        double smallNorm = Vector.of(1.0e-308, 1.0e-308).norm2();
        assertTrue(smallNorm > 0.0);
        assertEquals(Math.sqrt(2.0) * 1.0e-308, smallNorm, 1.0e-323);
    }

    @Test void emptyVectorHasZeroNormAndDotProduct() {
        Vector empty = Vector.of();
        assertEquals(0, empty.size());
        assertEquals(0.0, empty.norm2());
        assertEquals(0.0, empty.dot(empty));
    }

}
