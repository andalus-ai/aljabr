package tech.kayys.aljabr.linalg;

import java.util.Random;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Deterministic numerical regression coverage for real Schur iteration.
 *
 * <p>These tests deliberately assert scale-relative invariants rather than
 * exact iteration counts or individual Schur entries.</p>
 */
class RealSchurSolverStressTest {

    private static final double RELATIVE_TOLERANCE = 1.0e-13;
    private static final double MAX_RELATIVE_RESIDUAL = 2.0e-10;
    private static final double MAX_ORTHOGONALITY_ERROR = 2.0e-11;

    @Test
    void preservesSimilarityAndOrthogonalityAcrossSizesAndScales() {
        int[] sizes = {3, 4, 6, 8};
        double[] scales = {1.0e-100, 1.0, 1.0e100};

        for (int size : sizes) {
            for (double scale : scales) {
                Matrix input = randomMatrix(size, seed(size, scale), scale);
                RealSchurSolver.Result result =
                        RealSchurSolver.decompose(input, 5000, RELATIVE_TOLERANCE);

                String context = "size=" + size + ", scale=" + scale;
                assertTrue(result.converged(), context + ": Schur iteration did not converge");
                assertTrue(relativeResidual(result, input) <= MAX_RELATIVE_RESIDUAL,
                        context + ": relative reconstruction residual was " + relativeResidual(result, input));
                assertTrue(result.orthogonalityError() <= MAX_ORTHOGONALITY_ERROR,
                        context + ": orthogonality error was " + result.orthogonalityError());
                assertTrue(result.eigenvalues().size() == size,
                        context + ": eigenvalue count did not match matrix dimension");
            }
        }
    }

    @Test
    void handlesNonnormalMatricesWithClusteredDiagonalSpectrum() {
        Matrix input = Matrix.of(new double[][]{
                {1.0000000, 4.0, -2.0, 0.5, 0.0},
                {0.0000010, 1.0000002, 3.0, -1.0, 0.25},
                {0.0, 0.0000008, 0.9999998, 2.0, -0.5},
                {0.0, 0.0, 0.0000006, 1.0000001, 1.5},
                {0.0, 0.0, 0.0, 0.0000004, 0.9999999}
        });

        RealSchurSolver.Result result =
                RealSchurSolver.decompose(input, 5000, RELATIVE_TOLERANCE);

        assertTrue(result.converged(), "clustered nonnormal matrix should converge");
        assertTrue(relativeResidual(result, input) <= MAX_RELATIVE_RESIDUAL);
        assertTrue(result.orthogonalityError() <= MAX_ORTHOGONALITY_ERROR);
        assertTrue(result.eigenvalues().size() == input.rows());
    }

    private static Matrix randomMatrix(int size, long seed, double scale) {
        Random random = new Random(seed);
        double[][] values = new double[size][size];
        for (int row = 0; row < size; row++) {
            for (int column = 0; column < size; column++) {
                values[row][column] = random.nextGaussian() * scale;
            }
        }
        return Matrix.of(values);
    }

    private static long seed(int size, double scale) {
        long scaleKey = scale == 1.0e-100 ? 1L : scale == 1.0 ? 2L : 3L;
        return 0x5EEDL + 31L * size + scaleKey;
    }

    private static double relativeResidual(RealSchurSolver.Result result, Matrix input) {
        double inputNorm = frobeniusNorm(input);
        return inputNorm == 0.0 ? result.residualNorm() : result.residualNorm() / inputNorm;
    }

    private static double frobeniusNorm(Matrix matrix) {
        double norm = 0.0;
        for (int row = 0; row < matrix.rows(); row++) {
            for (int column = 0; column < matrix.columns(); column++) {
                norm = Math.hypot(norm, matrix.get(row, column));
            }
        }
        return norm;
    }
}
