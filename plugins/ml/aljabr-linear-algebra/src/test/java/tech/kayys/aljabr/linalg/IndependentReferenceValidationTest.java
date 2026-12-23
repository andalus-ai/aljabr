package tech.kayys.aljabr.linalg;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.numerics.Tolerance;
import tech.kayys.aljabr.testing.numerics.NumericalAssertions;
import tech.kayys.aljabr.testing.numerics.ReferenceMatrixOperations;

import static org.junit.jupiter.api.Assertions.assertTrue;

class IndependentReferenceValidationTest {

    private static final Tolerance MATRIX_TOLERANCE = new Tolerance(1.0e-12, 1.0e-11);

    @Test
    void matrixMultiplicationMatchesIndependentScalarReferenceForRectangularShapes() {
        double[][] leftValues = {
                {1.0, -2.0, 3.0},
                {0.25, 4.0, -0.5}
        };
        double[][] rightValues = {
                {2.0, 1.0},
                {-1.0, 0.5},
                {3.0, -2.0}
        };

        double[][] expected = ReferenceMatrixOperations.multiply(leftValues, rightValues);
        double[][] actual = Matrix.of(leftValues).multiply(Matrix.of(rightValues)).toArray();

        NumericalAssertions.assertMatrixClose(expected, actual, MATRIX_TOLERANCE,
                "Aljabr matrix multiplication versus scalar reference");
    }

    @Test
    void matrixMultiplicationMatchesIndependentReferenceAcrossSeededInputs() {
        long seed = 0x4A4C4252L;
        java.util.Random random = new java.util.Random(seed);

        for (int trial = 0; trial < 40; trial++) {
            int rows = 1 + random.nextInt(7);
            int inner = 1 + random.nextInt(7);
            int columns = 1 + random.nextInt(7);
            double[][] left = randomMatrix(random, rows, inner);
            double[][] right = randomMatrix(random, inner, columns);

            double[][] expected = ReferenceMatrixOperations.multiply(left, right);
            double[][] actual = Matrix.of(left).multiply(Matrix.of(right)).toArray();

            try {
                NumericalAssertions.assertMatrixClose(expected, actual,
                        new Tolerance(2.0e-12, 2.0e-11));
            } catch (AssertionError failure) {
                throw new AssertionError(
                        "seed=" + seed + ", trial=" + trial
                                + ", shape=" + rows + "x" + inner + "x" + columns,
                        failure);
            }
        }
    }

    @Test
    void qrReconstructionAndOrthogonalitySatisfyIndependentResidualChecks() {
        Matrix input = Matrix.of(new double[][] {
                {12.0, -51.0, 4.0},
                {6.0, 167.0, -68.0},
                {-4.0, 24.0, -41.0},
                {1.0, 2.0, 3.0},
                {5.0, -2.0, 1.0}
        });

        QRDecomposition decomposition = QRDecomposition.factor(input);
        double[][] original = input.toArray();
        double[][] reconstructed = ReferenceMatrixOperations.multiply(
                decomposition.q().toArray(), decomposition.r().toArray());
        double[][] orthogonality = ReferenceMatrixOperations.multiply(
                ReferenceMatrixOperations.transpose(decomposition.q().toArray()),
                decomposition.q().toArray());

        assertTrue(ReferenceMatrixOperations.normalizedResidual(original, reconstructed) < 1.0e-12,
                "QR reconstruction residual");
        assertTrue(ReferenceMatrixOperations.normalizedResidual(
                identity(input.columns()), orthogonality) < 1.0e-12,
                "Q orthogonality residual");
    }

    private static double[][] randomMatrix(java.util.Random random, int rows, int columns) {
        double[][] values = new double[rows][columns];
        for (int row = 0; row < rows; row++) {
            for (int column = 0; column < columns; column++) {
                values[row][column] = random.nextDouble() * 2.0 - 1.0;
            }
        }
        return values;
    }

    private static double[][] identity(int size) {
        double[][] values = new double[size][size];
        for (int i = 0; i < size; i++) {
            values[i][i] = 1.0;
        }
        return values;
    }
}
