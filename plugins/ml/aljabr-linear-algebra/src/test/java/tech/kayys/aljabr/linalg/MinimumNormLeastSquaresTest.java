package tech.kayys.aljabr.linalg;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class MinimumNormLeastSquaresTest {
    @Test
    void computesMinimumNormSolutionForUnderdeterminedSystem() {
        Matrix a = Matrix.of(new double[][]{{1.0, 1.0}});
        MinimumNormLeastSquaresResult result =
                MinimumNormLeastSquares.solve(a, Vector.of(2.0));

        assertEquals(1, result.rank());
        assertEquals(1.0, result.solution().get(0), 1.0e-10);
        assertEquals(1.0, result.solution().get(1), 1.0e-10);
        assertEquals(0.0, result.residualNorm(), 1.0e-10);
        assertEquals(1.0, result.retainedConditionEstimate(), 1.0e-10);
    }

    @Test
    void computesMinimumNormSolutionForRankDeficientTallSystem() {
        Matrix a = Matrix.of(new double[][]{
                {1.0, 2.0},
                {2.0, 4.0},
                {3.0, 6.0}
        });
        MinimumNormLeastSquaresResult result =
                MinimumNormLeastSquares.solve(a, Vector.of(1.0, 2.0, 3.0));

        assertEquals(1, result.rank());
        assertEquals(0.2, result.solution().get(0), 1.0e-10);
        assertEquals(0.4, result.solution().get(1), 1.0e-10);
        assertEquals(0.0, result.residualNorm(), 1.0e-10);
    }

    @Test
    void reportsResidualForInconsistentRankDeficientSystem() {
        Matrix a = Matrix.of(new double[][]{
                {1.0, 2.0},
                {2.0, 4.0},
                {3.0, 6.0}
        });
        Vector b = Vector.of(1.0, 2.0, 4.0);
        MinimumNormLeastSquaresResult result = MinimumNormLeastSquares.solve(a, b);

        assertEquals(1, result.rank());
        // The least-squares projection uses all three observations:
        // (a^T b) / (a^T a) = 17 / 14 for a = [1, 2, 3]^T.
        assertEquals(17.0 / 70.0, result.solution().get(0), 1.0e-10);
        assertEquals(17.0 / 35.0, result.solution().get(1), 1.0e-10);
        assertEquals(Math.sqrt(5.0 / 14.0), result.residualNorm(), 1.0e-9);
        assertEquals(result.residualNorm(),
                a.multiply(result.solution()).subtract(b).norm2(), 1.0e-10);
    }

    @Test
    void zeroMatrixProducesZeroMinimumNormSolution() {
        Matrix a = Matrix.of(new double[][]{
                {0.0, 0.0},
                {0.0, 0.0}
        });
        MinimumNormLeastSquaresResult result =
                MinimumNormLeastSquares.solve(a, Vector.of(3.0, -4.0));

        assertEquals(0, result.rank());
        assertEquals(0.0, result.solution().get(0), 0.0);
        assertEquals(0.0, result.solution().get(1), 0.0);
        assertEquals(5.0, result.residualNorm(), 1.0e-12);
        assertEquals(Double.POSITIVE_INFINITY, result.retainedConditionEstimate());
    }

    @Test
    void validatesRightHandSideDimensions() {
        Matrix a = Matrix.of(new double[][]{{1.0, 2.0}});
        assertThrows(IllegalArgumentException.class,
                () -> MinimumNormLeastSquares.solve(a, Vector.of(1.0, 2.0)));
    }
}
