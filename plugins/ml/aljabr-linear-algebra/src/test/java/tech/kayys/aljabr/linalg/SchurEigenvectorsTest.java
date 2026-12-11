package tech.kayys.aljabr.linalg;

import static org.junit.jupiter.api.Assertions.*;

import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Test;

/**
 * Direct tests of the Schur back-substitution for inputs that
 * {@link RealSchurSolver} does not normally emit but {@link RealSchurForm}
 * accepts: 2x2 diagonal blocks whose eigenvalues are both real.
 */
class SchurEigenvectorsTest {

    private static Matrix randomOrthogonal(int n, long seed) {
        Random random = new Random(seed);
        double[][] g = new double[n][n];
        for (double[] row : g) for (int j = 0; j < n; j++) row[j] = random.nextGaussian();
        return QRDecomposition.factor(Matrix.of(g)).q();
    }

    private static void assertEigenpairs(Matrix schur, Matrix orthogonal) {
        RealSchurForm form = RealSchurForm.of(schur, orthogonal);
        List<Eigenvalue> eigenvalues = form.eigenvalues();
        SchurEigenvectors.Result vectors = SchurEigenvectors.compute(schur, orthogonal, eigenvalues);
        Matrix a = form.reconstruct();
        int n = schur.rows();

        for (int j = 0; j < n; j++) {
            double lambda = eigenvalues.get(j).real();
            assertEquals(0.0, eigenvalues.get(j).imaginary(), "eigenvalue " + j + " must be real");
            double norm = 0.0;
            double residual = 0.0;
            for (int i = 0; i < n; i++) {
                double av = 0.0;
                for (int k = 0; k < n; k++) av = Math.fma(a.get(i, k), vectors.real()[k][j], av);
                residual = Math.hypot(residual, av - lambda * vectors.real()[i][j]);
                norm = Math.hypot(norm, vectors.real()[i][j]);
                assertEquals(0.0, vectors.imaginary()[i][j], "real eigenvalue must give a real vector");
            }
            assertEquals(1.0, norm, 1.0e-14, "unit norm, column " + j);
            assertTrue(residual <= 1.0e-14 * a.normFrobenius(), "residual " + residual + " for eigenvalue " + lambda);
        }
    }

    @Test
    void twoByTwoBlockWithZeroUpperEntryStillGivesNonZeroEigenvectors() {
        // B = [[1, 0], [1, 2]] has eigenvalues 1 and 2; the first-row null
        // vector (b, lambda - a) is the zero vector for lambda = 1, so the
        // second-row candidate (lambda - d, c) = (-1, 1) must be used.
        Matrix schur = Matrix.of(new double[][]{{1, 0}, {1, 2}});
        assertEigenpairs(schur, Matrix.identity(2));

        SchurEigenvectors.Result vectors = SchurEigenvectors.compute(
                schur, Matrix.identity(2), RealSchurForm.of(schur, Matrix.identity(2)).eigenvalues());
        int indexOfOne = RealSchurForm.of(schur, Matrix.identity(2)).eigenvalues().get(0).real() == 1.0 ? 0 : 1;
        assertEquals(Math.sqrt(0.5), Math.abs(vectors.real()[0][indexOfOne]), 1.0e-15);
        assertEquals(Math.sqrt(0.5), Math.abs(vectors.real()[1][indexOfOne]), 1.0e-15);
        assertEquals(-Math.signum(vectors.real()[0][indexOfOne]), Math.signum(vectors.real()[1][indexOfOne]));
    }

    @Test
    void realEigenvalueBlocksBelowAnUpperTriangularPartAreBackSubstituted() {
        Matrix schur = Matrix.of(new double[][]{
                {4, 1, 2},
                {0, 1, 0},
                {0, 1, 2}});
        assertEigenpairs(schur, Matrix.identity(3));
        assertEigenpairs(schur, randomOrthogonal(3, 31));
    }

    @Test
    void realBlocksBetweenOtherBlocksAndWithGeneralEntriesAreAccurate() {
        Matrix schur = Matrix.of(new double[][]{
                {-3, 2, 1, 0.5, -1},
                {0, 0.5, 1.5, 2, 0.25},
                {0, -2, 4, 1, 3},
                {0, 0, 0, 7, 1},
                {0, 0, 0, 0, -1}});
        // The middle 2x2 block [[0.5, 1.5], [-2, 4]] has real eigenvalues 1 and 3.5.
        assertEigenpairs(schur, randomOrthogonal(5, 32));
    }

    @Test
    void zeroSchurFormReturnsTheOrthogonalFactorAsEigenvectors() {
        Matrix q = randomOrthogonal(4, 33);
        Matrix zero = Matrix.of(new double[4][4]);
        SchurEigenvectors.Result vectors = SchurEigenvectors.compute(zero, q,
                RealSchurForm.of(zero, q).eigenvalues());

        for (int i = 0; i < 4; i++)
            for (int j = 0; j < 4; j++) {
                assertEquals(q.get(i, j), vectors.real()[i][j], 0.0);
                assertEquals(0.0, vectors.imaginary()[i][j], 0.0);
            }
    }
}
