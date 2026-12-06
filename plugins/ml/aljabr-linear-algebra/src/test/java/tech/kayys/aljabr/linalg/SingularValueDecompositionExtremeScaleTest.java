package tech.kayys.aljabr.linalg;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Regression coverage for SVD input normalization at extreme finite scales. */
class SingularValueDecompositionExtremeScaleTest {

    @Test
    void preservesSpectrumAndOrthogonalityForVeryLargeFiniteInputs() {
        assertScaledRotationSpectrum(1.0e300);
    }

    @Test
    void preservesSpectrumAndOrthogonalityForVerySmallNormalInputs() {
        assertScaledRotationSpectrum(1.0e-300);
    }

    @Test
    void retainsRepresentableSubnormalSingularValues() {
        double unit = Double.MIN_VALUE;
        Matrix matrix = Matrix.of(new double[][]{
                {4.0 * unit, 0.0},
                {0.0, 2.0 * unit}
        });

        SingularValueDecomposition decomposition = SingularValueDecomposition.factor(matrix);
        double[] singularValues = decomposition.singularValues();

        assertEquals(4.0 * unit, singularValues[0], 0.0);
        assertEquals(2.0 * unit, singularValues[1], 0.0);
        assertEquals(2, decomposition.rank());
        assertEquals(1.0, decomposition.u().get(0, 0), 1.0e-14);
        assertEquals(1.0, decomposition.u().get(1, 1), 1.0e-14);
        assertTrue(Double.isFinite(singularValues[0]));
        assertTrue(Double.isFinite(singularValues[1]));
    }

    private static void assertScaledRotationSpectrum(double scale) {
        // Q * diag(2, 1), with Q orthogonal. The expected singular values
        // scale linearly even when the entries approach extreme magnitudes.
        Matrix matrix = Matrix.of(new double[][]{
                {1.6 * scale, -0.6 * scale},
                {1.2 * scale, 0.8 * scale}
        });

        SingularValueDecomposition decomposition = SingularValueDecomposition.factor(matrix);
        double[] singularValues = decomposition.singularValues();

        assertEquals(2.0, singularValues[0] / scale, 1.0e-12);
        assertEquals(1.0, singularValues[1] / scale, 1.0e-12);
        assertEquals(2, decomposition.rank());
        assertEquals(2.0, decomposition.conditionNumber(), 1.0e-12);

        Matrix identity = Matrix.identity(2);
        assertMatrixClose(identity,
                decomposition.u().transpose().multiply(decomposition.u()), 1.0e-12);
        assertMatrixClose(identity,
                decomposition.v().transpose().multiply(decomposition.v()), 1.0e-12);

        Matrix diagonal = Matrix.of(new double[][]{
                {singularValues[0], 0.0},
                {0.0, singularValues[1]}
        });
        Matrix reconstructed = decomposition.u().multiply(diagonal)
                .multiply(decomposition.v().transpose());
        for (int row = 0; row < matrix.rows(); row++) {
            for (int column = 0; column < matrix.columns(); column++) {
                assertEquals(matrix.get(row, column) / scale,
                        reconstructed.get(row, column) / scale, 1.0e-12);
            }
        }
    }

    private static void assertMatrixClose(Matrix expected, Matrix actual, double tolerance) {
        assertEquals(expected.rows(), actual.rows());
        assertEquals(expected.columns(), actual.columns());
        for (int row = 0; row < expected.rows(); row++) {
            for (int column = 0; column < expected.columns(); column++) {
                assertEquals(expected.get(row, column), actual.get(row, column), tolerance,
                        "mismatch at (" + row + ", " + column + ")");
            }
        }
    }
}
