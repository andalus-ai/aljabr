package tech.kayys.aljabr.linalg;

import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class SymmetricEigenDecompositionTest {
    @Test void reconstructsSymmetricMatrixAndReturnsOrthonormalEigenvectors() {
        Matrix a = Matrix.of(new double[][]{{4, 1, 1}, {1, 3, 0}, {1, 0, 2}});
        SymmetricEigenDecomposition eigen = SymmetricEigenDecomposition.factor(a);
        double[] values = eigen.eigenvalues();
        for (int i = 1; i < values.length; i++) assertTrue(values[i - 1] >= values[i]);
        assertMatrixClose(a, eigen.reconstruct(), 1e-9);
        assertMatrixClose(Matrix.identity(3),
                eigen.eigenvectors().transpose().multiply(eigen.eigenvectors()), 1e-9);
    }

    @Test void handlesDiagonalAndRepeatedEigenvalues() {
        Matrix a = Matrix.of(new double[][]{{5, 0, 0}, {0, 2, 0}, {0, 0, 2}});
        SymmetricEigenDecomposition eigen = SymmetricEigenDecomposition.factor(a);
        assertArrayEquals(new double[]{5, 2, 2}, eigen.eigenvalues(), 1e-12);
        assertMatrixClose(a, eigen.reconstruct(), 1e-12);
    }

    @Test void rejectsNonsquareAndNonsymmetricMatrices() {
        assertThrows(IllegalArgumentException.class,
                () -> SymmetricEigenDecomposition.factor(Matrix.of(new double[][]{{1, 2, 3}, {2, 3, 4}})));
        assertThrows(IllegalArgumentException.class,
                () -> SymmetricEigenDecomposition.factor(Matrix.of(new double[][]{{1, 2}, {0, 1}})));
    }

    @Test void handlesFiniteSpectrumWhenUnscaledInfinityNormOverflows() {
        Matrix a = Matrix.of(new double[][]{
                {0.0, 1.0e308, 1.0e308},
                {1.0e308, 0.0, 0.0},
                {1.0e308, 0.0, 0.0}
        });
        assertEquals(Double.POSITIVE_INFINITY, a.normInfinity());

        SymmetricEigenDecomposition eigen = SymmetricEigenDecomposition.factor(a);
        for (double value : eigen.eigenvalues()) assertTrue(Double.isFinite(value));
        Matrix reconstructed = eigen.reconstruct();
        for (int row = 0; row < reconstructed.rows(); row++)
            for (int column = 0; column < reconstructed.columns(); column++)
                assertTrue(Double.isFinite(reconstructed.get(row, column)),
                        "reconstruction must remain finite at (" + row + ", " + column + ")");
        // At this magnitude, reconstruction is limited by double-precision rounding.
        // Keep the check scale-aware rather than requiring near-sub-ulp absolute error.
        // The default relative convergence tolerance is 1e-12; allow the
        // corresponding reconstruction error at this extreme scale.
        assertMatrixClose(a, reconstructed, 1.0e296);
        assertMatrixClose(Matrix.identity(3),
                eigen.eigenvectors().transpose().multiply(eigen.eigenvectors()), 1.0e-12);
    }

    @Test void handlesLargeFiniteDiagonalDifferenceWithoutOverflowingRotationParameter() {
        Matrix a = Matrix.of(new double[][]{{-1.0e308, 1.0e308}, {1.0e308, 1.0e308}});
        SymmetricEigenDecomposition eigen = SymmetricEigenDecomposition.factor(a);
        for (double value : eigen.eigenvalues()) assertTrue(Double.isFinite(value));
        assertMatrixClose(a, eigen.reconstruct(), 1.0e293);
        assertMatrixClose(Matrix.identity(2),
                eigen.eigenvectors().transpose().multiply(eigen.eigenvectors()), 1.0e-12);
    }

    @Test void reportsSmallEigenpairResidualAndOrthogonalityError() {
        Matrix a = Matrix.of(new double[][]{
                {6.0, 2.0, -1.0},
                {2.0, 3.0, 0.5},
                {-1.0, 0.5, 2.0}
        });
        SymmetricEigenDecomposition eigen = SymmetricEigenDecomposition.factor(a);
        assertTrue(eigen.residualNorm(a) < 1.0e-10,
                "eigenpair residual should be small");
        assertTrue(eigen.orthogonalityError() < 1.0e-12,
                "eigenvectors should be orthonormal");
    }

    @Test void diagnosticsRejectMatricesWithMismatchedShape() {
        SymmetricEigenDecomposition eigen =
                SymmetricEigenDecomposition.factor(Matrix.identity(2));
        assertThrows(IllegalArgumentException.class,
                () -> eigen.residualNorm(Matrix.identity(3)));
    }

    @Test void allowsAnExplicitJacobiSweepLimit() {
        Matrix diagonal = Matrix.of(new double[][]{{3.0, 0.0}, {0.0, 1.0}});
        SymmetricEigenDecomposition eigen = SymmetricEigenDecomposition.factor(
                diagonal,
                tech.kayys.aljabr.numerics.NumericalPrecision.FLOAT64.defaultFactorizationTolerance(),
                1);
        assertArrayEquals(new double[]{3.0, 1.0}, eigen.eigenvalues(), 1e-12);
    }

    @Test void rejectsNonPositiveJacobiSweepLimit() {
        Matrix matrix = Matrix.identity(2);
        assertThrows(IllegalArgumentException.class, () -> SymmetricEigenDecomposition.factor(
                matrix,
                tech.kayys.aljabr.numerics.NumericalPrecision.FLOAT64.defaultFactorizationTolerance(),
                0));
    }

    @Test void reportsJacobiSweepCountAndFinalOffDiagonalMagnitude() {
        Matrix diagonal = Matrix.of(new double[][]{{4.0, 0.0}, {0.0, 2.0}});
        SymmetricEigenDecomposition diagonalEigen = SymmetricEigenDecomposition.factor(diagonal);
        assertEquals(0, diagonalEigen.sweepsPerformed());
        assertEquals(0.0, diagonalEigen.finalOffDiagonalMagnitude(), 0.0);

        Matrix coupled = Matrix.of(new double[][]{{2.0, 1.0}, {1.0, 2.0}});
        SymmetricEigenDecomposition coupledEigen = SymmetricEigenDecomposition.factor(coupled);
        assertTrue(coupledEigen.sweepsPerformed() > 0);
        assertTrue(coupledEigen.finalOffDiagonalMagnitude() <=
                tech.kayys.aljabr.numerics.NumericalPrecision.FLOAT64
                        .defaultFactorizationTolerance().absolute()
                + coupled.scaledNormInfinity(
                        tech.kayys.aljabr.numerics.NumericalPrecision.FLOAT64
                                .defaultFactorizationTolerance().relative()));
    }

    private static void assertMatrixClose(Matrix expected, Matrix actual, double tolerance) {
        assertEquals(expected.rows(), actual.rows());
        assertEquals(expected.columns(), actual.columns());
        for (int i = 0; i < expected.rows(); i++)
            for (int j = 0; j < expected.columns(); j++)
                assertEquals(expected.get(i, j), actual.get(i, j), tolerance,
                        "mismatch at (" + i + ", " + j + ")");
    }
    @Test void reconstructsSmallScaleSymmetricMatrixWithDefaultTolerance() {
        Matrix a = Matrix.of(new double[][]{{4e-15, 1e-15}, {1e-15, 3e-15}});
        SymmetricEigenDecomposition eigen = SymmetricEigenDecomposition.factor(a);
        assertMatrixClose(a, eigen.reconstruct(), 1e-27);
        assertMatrixClose(Matrix.identity(2),
                eigen.eigenvectors().transpose().multiply(eigen.eigenvectors()), 1e-10);
    }

    @Test void seededSymmetricMatricesReconstructWithOrthonormalEigenvectors() {
        java.util.Random random = new java.util.Random(0x454947L);
        int size = 6;
        double[][] values = new double[size][size];
        for (int row = 0; row < size; row++) {
            for (int column = row; column < size; column++) {
                double value = random.nextDouble() - 0.5;
                values[row][column] = value;
                values[column][row] = value;
            }
        }
        Matrix a = Matrix.of(values);
        SymmetricEigenDecomposition eigen = SymmetricEigenDecomposition.factor(a);
        assertMatrixClose(a, eigen.reconstruct(), 1e-9);
        assertMatrixClose(Matrix.identity(size),
                eigen.eigenvectors().transpose().multiply(eigen.eigenvectors()), 1e-9);
    }

}
