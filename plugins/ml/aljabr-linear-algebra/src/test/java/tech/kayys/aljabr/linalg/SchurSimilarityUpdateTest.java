package tech.kayys.aljabr.linalg;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class SchurSimilarityUpdateTest {

    @Test
    void matchesDenseEmbeddedSimilarityAndOrthogonalAccumulation() {
        Matrix matrix = Matrix.of(new double[][]{
                {2.0, -1.0, 3.0, 0.5},
                {4.0, 1.0, -2.0, 1.5},
                {0.0, 3.0, 2.0, -4.0},
                {1.0, 0.0, 2.0, 5.0}
        });
        Matrix accumulated = Matrix.of(new double[][]{
                {0.0, 1.0, 0.0, 0.0},
                {-1.0, 0.0, 0.0, 0.0},
                {0.0, 0.0, 1.0, 0.0},
                {0.0, 0.0, 0.0, 1.0}
        });
        double angle = 0.37;
        Matrix local = Matrix.of(new double[][]{
                {Math.cos(angle), -Math.sin(angle)},
                {Math.sin(angle), Math.cos(angle)}
        });
        int first = 1;

        double[][] embeddedValues = Matrix.identity(4).toArray();
        for (int row = 0; row < 2; row++) {
            for (int column = 0; column < 2; column++) {
                embeddedValues[first + row][first + column] = local.get(row, column);
            }
        }
        Matrix embedded = Matrix.of(embeddedValues);

        SchurSimilarityUpdate.Result actual =
                SchurSimilarityUpdate.apply(matrix, accumulated, first, local);

        Matrix expectedMatrix = embedded.transpose().multiply(matrix).multiply(embedded);
        Matrix expectedOrthogonal = accumulated.multiply(embedded);
        assertMatrixClose(expectedMatrix, actual.transformed(), 1.0e-12);
        assertMatrixClose(expectedOrthogonal, actual.orthogonal(), 1.0e-12);
    }

    @Test
    void supportsAnActiveBlockAtEitherMatrixBoundary() {
        Matrix matrix = Matrix.of(new double[][]{
                {1.0, 2.0, 3.0},
                {4.0, 5.0, 6.0},
                {7.0, 8.0, 9.0}
        });
        Matrix identity = Matrix.identity(3);
        Matrix local = Matrix.of(new double[][]{
                {0.0, -1.0},
                {1.0, 0.0}
        });

        SchurSimilarityUpdate.Result leading =
                SchurSimilarityUpdate.apply(matrix, identity, 0, local);
        SchurSimilarityUpdate.Result trailing =
                SchurSimilarityUpdate.apply(matrix, identity, 1, local);

        assertEquals(3, leading.transformed().rows());
        assertEquals(3, trailing.transformed().columns());
        assertMatrixClose(identity, leading.orthogonal().transpose().multiply(leading.orthogonal()), 1.0e-12);
        assertMatrixClose(identity, trailing.orthogonal().transpose().multiply(trailing.orthogonal()), 1.0e-12);
    }

    private static void assertMatrixClose(Matrix expected, Matrix actual, double tolerance) {
        assertEquals(expected.rows(), actual.rows());
        assertEquals(expected.columns(), actual.columns());
        for (int row = 0; row < expected.rows(); row++) {
            for (int column = 0; column < expected.columns(); column++) {
                assertEquals(expected.get(row, column), actual.get(row, column), tolerance,
                        "matrix entry (" + row + ", " + column + ")");
            }
        }
    }
}
