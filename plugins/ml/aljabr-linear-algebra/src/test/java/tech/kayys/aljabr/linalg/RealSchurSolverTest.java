package tech.kayys.aljabr.linalg;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class RealSchurSolverTest {

    @Test
    void decomposesMatrixWithRealAndComplexEigenvalueBlocks() {
        Matrix input = Matrix.of(new double[][]{
                {4.0, 1.0, -2.0, 2.0},
                {1.0, 2.0, 0.0, 1.0},
                {0.0, 3.0, 1.0, -1.0},
                {0.0, 0.0, 2.0, 1.0}
        });

        RealSchurSolver.Result result = RealSchurSolver.decompose(input, 2000, 1.0e-14);

        assertTrue(result.converged(), "iteration should converge");
        assertTrue(result.residualNorm() < 1.0e-10);
        assertTrue(result.orthogonalityError() < 1.0e-12);
        assertEquals(4, result.eigenvalues().size());
        assertDoesNotThrow(result::asSchurForm);
    }

    @Test
    void preservesAlreadyQuasiTriangularMatrixWithoutQrSteps() {
        Matrix input = Matrix.of(new double[][]{
                {2.0, 1.0, 3.0},
                {0.0, 1.0, -2.0},
                {0.0, 2.0, 1.0}
        });

        RealSchurSolver.Result result = RealSchurSolver.decompose(input, 10, 1.0e-14);

        assertTrue(result.converged());
        assertEquals(0, result.iterations());
        assertTrue(result.residualNorm() < 1.0e-12);
        assertEquals(3, result.eigenvalues().size());
    }

    @Test
    void isolatesLeadingAndTrailingEigenvalueBlocksBeforeSchurIteration() {
        Matrix input = Matrix.of(new double[][]{
                {2.0, 1.0, 3.0, 4.0},
                {0.0, 4.0, 1.0, 2.0},
                {0.0, 3.0, 4.0, 1.0},
                {0.0, 0.0, 0.0, 7.0}
        });

        RealSchurSolver.Result result = RealSchurSolver.decompose(input, 2000, 1.0e-14);

        assertTrue(result.converged(), "isolated blocks and active block should converge");
        assertTrue(result.residualNorm() < 1.0e-10);
        assertTrue(result.orthogonalityError() < 1.0e-12);
        assertEquals(4, result.eigenvalues().size());
        assertDoesNotThrow(result::asSchurForm);
    }

    @Test
    void handlesMatrixWhoseEigenvaluesAreAllPermutationIsolated() {
        Matrix input = Matrix.of(new double[][]{
                {1.0, 0.0, 0.0},
                {0.0, 2.0, 0.0},
                {0.0, 0.0, 3.0}
        });

        RealSchurSolver.Result result = RealSchurSolver.decompose(input);

        assertTrue(result.converged());
        assertEquals(0, result.iterations());
        assertTrue(result.residualNorm() < 1.0e-14);
        assertTrue(result.orthogonalityError() < 1.0e-14);
        assertEquals(3, result.eigenvalues().size());
    }

    @Test
    void reportsNonConvergenceWhenIterationBudgetIsZero() {
        Matrix input = Matrix.of(new double[][]{
                {1.0, 2.0, 3.0},
                {4.0, 5.0, 6.0},
                {0.0, 7.0, 8.0}
        });

        RealSchurSolver.Result result = RealSchurSolver.decompose(input, 0, 0.0);

        assertFalse(result.converged());
        assertThrows(IllegalStateException.class, result::asSchurForm);
    }

    @Test
    void exceptionalShiftIsDeterministicAndMovesAwayFromTrailingDiagonal() {
        double shift = SchurExceptionalShift.realShift(4.0, -2.0);
        assertEquals(5.5, shift, 0.0);
        assertEquals(shift, SchurExceptionalShift.realShift(4.0, -2.0), 0.0);
        assertEquals(-5.5, SchurExceptionalShift.realShift(-4.0, 2.0), 0.0);
    }

    @Test
    void exceptionalShiftRemainsFiniteWhenDisplacementWouldOverflow() {
        double diagonal = Double.MAX_VALUE;
        assertEquals(diagonal,
                SchurExceptionalShift.realShift(diagonal, Double.MAX_VALUE), 0.0);
    }

    @Test
    void exceptionalShiftRejectsNonFiniteInputs() {
        assertThrows(IllegalArgumentException.class,
                () -> SchurExceptionalShift.realShift(Double.NaN, 1.0));
        assertThrows(IllegalArgumentException.class,
                () -> SchurExceptionalShift.realShift(1.0, Double.POSITIVE_INFINITY));
    }

    @Test
    void rejectsInvalidIterationSettingsAndNonSquareInput() {
        assertThrows(IllegalArgumentException.class, () ->
                RealSchurSolver.decompose(Matrix.of(new double[][]{{1.0, 2.0}})));
        Matrix square = Matrix.identity(2);
        assertThrows(IllegalArgumentException.class, () ->
                RealSchurSolver.decompose(square, -1, 1.0e-12));
        assertThrows(IllegalArgumentException.class, () ->
                RealSchurSolver.decompose(square, 10, Double.NaN));
    }
}
