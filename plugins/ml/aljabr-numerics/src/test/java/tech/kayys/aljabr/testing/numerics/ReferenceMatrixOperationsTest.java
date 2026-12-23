package tech.kayys.aljabr.testing.numerics;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class ReferenceMatrixOperationsTest {

    @Test
    void multipliesRectangularMatricesWithScalarDotProducts() {
        double[][] left = {
                {1.0, 2.0, 3.0},
                {-1.0, 0.5, 4.0}
        };
        double[][] right = {
                {2.0, 0.0},
                {1.0, -2.0},
                {0.5, 3.0}
        };

        double[][] product = ReferenceMatrixOperations.multiply(left, right);

        assertArrayEquals(new double[] {5.5, 5.0}, product[0], 0.0);
        assertArrayEquals(new double[] {1.5, 11.0}, product[1], 0.0);
    }

    @Test
    void transposeHandlesRectangularMatrices() {
        double[][] transposed = ReferenceMatrixOperations.transpose(
                new double[][] {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}});

        assertArrayEquals(new double[] {1.0, 4.0}, transposed[0], 0.0);
        assertArrayEquals(new double[] {2.0, 5.0}, transposed[1], 0.0);
        assertArrayEquals(new double[] {3.0, 6.0}, transposed[2], 0.0);
    }

    @Test
    void normalizedResidualIsScaleAwareAndZeroForIdenticalMatrices() {
        double[][] expected = {{3.0e150, 4.0e150}, {0.0, -2.0e150}};
        assertEquals(0.0,
                ReferenceMatrixOperations.normalizedResidual(expected, expected), 0.0);

        double[][] perturbed = {{3.0e150, 4.0e150 * (1.0 + 1.0e-12)}, {0.0, -2.0e150}};
        assertTrue(ReferenceMatrixOperations.normalizedResidual(expected, perturbed) < 1.0e-12);
    }

    @Test
    void rejectsInvalidShapesAndNonFiniteInputs() {
        assertThrows(IllegalArgumentException.class,
                () -> ReferenceMatrixOperations.multiply(
                        new double[][] {{1.0, 2.0}}, new double[][] {{1.0, 2.0}}));
        assertThrows(IllegalArgumentException.class,
                () -> ReferenceMatrixOperations.transpose(new double[][] {{1.0}, {2.0, 3.0}}));
        assertThrows(IllegalArgumentException.class,
                () -> ReferenceMatrixOperations.transpose(new double[][] {{Double.NaN}}));
        assertThrows(IllegalArgumentException.class,
                () -> ReferenceMatrixOperations.normalizedResidual(
                        new double[][] {{1.0}}, new double[][] {{1.0, 2.0}}));
    }
}
