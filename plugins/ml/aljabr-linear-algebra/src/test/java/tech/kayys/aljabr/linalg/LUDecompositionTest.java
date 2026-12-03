package tech.kayys.aljabr.linalg;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.numerics.Tolerance;
import static org.junit.jupiter.api.Assertions.*;

class LUDecompositionTest {
    @Test void solvesSystemWithPivoting() {
        Matrix a = Matrix.of(new double[][]{{0, 2}, {1, 1}});
        Vector b = Vector.of(4, 3);
        Vector x = LUDecomposition.factor(a).solve(b);
        assertEquals(1.0, x.get(0), 1e-12);
        assertEquals(2.0, x.get(1), 1e-12);
        assertEquals(-2.0, LUDecomposition.factor(a).determinant(), 1e-12);
    }

    @Test void conditionNumberIsOneForIdentityAndScaleInvariantForUniformScaling() {
        LUDecomposition identity = LUDecomposition.factor(Matrix.identity(3));
        LUDecomposition scaledIdentity = LUDecomposition.factor(
                Matrix.identity(3).scale(1.0e-100));

        assertEquals(1.0, identity.conditionNumber1(), 1.0e-12);
        assertEquals(1.0, identity.reciprocalConditionNumber1(), 1.0e-12);
        assertEquals(1.0, scaledIdentity.conditionNumber1(), 1.0e-12);
    }

    @Test void conditionNumberUsesTheMatrixOneNormAndInverseSolves() {
        LUDecomposition decomposition = LUDecomposition.factor(
                Matrix.of(new double[][]{{1.0, 1.0}, {0.0, 1.0}}));

        assertEquals(4.0, decomposition.conditionNumber1(), 1.0e-12);
        assertEquals(0.25, decomposition.reciprocalConditionNumber1(), 1.0e-12);
    }

    @Test void conditionNumberHighlightsNearSingularSystems() {
        LUDecomposition decomposition = LUDecomposition.factor(
                Matrix.of(new double[][]{{1.0, 0.0}, {0.0, 1.0e-12}}),
                new Tolerance(0.0, 0.0));

        assertEquals(1.0e12, decomposition.conditionNumber1(), 1.0e-3);
        assertEquals(1.0e-12, decomposition.reciprocalConditionNumber1(), 1.0e-24);
    }

    @Test void conditionNumberReturnsInfinityWhenInverseNormIsUnrepresentable() {
        LUDecomposition decomposition = LUDecomposition.factor(
                Matrix.of(new double[][]{{1.0e-308, 0.0}, {0.0, 1.0e308}}),
                new Tolerance(0.0, 0.0));

        assertEquals(Double.POSITIVE_INFINITY, decomposition.conditionNumber1());
        assertEquals(0.0, decomposition.reciprocalConditionNumber1());
    @Test void determinantAvoidsIntermediateOverflowAndUnderflow() {
        Matrix matrix = Matrix.of(new double[][]{
                {1.0e308, 0.0, 0.0, 0.0},
                {0.0, 1.0e308, 0.0, 0.0},
                {0.0, 0.0, 1.0e-308, 0.0},
                {0.0, 0.0, 0.0, 1.0e-308}
        });
        LUDecomposition decomposition = LUDecomposition.factor(matrix, new Tolerance(0.0, 0.0));

        assertEquals(1.0, decomposition.determinant(), 1.0e-12);
        assertEquals(1, decomposition.determinantSign());
        assertEquals(0.0, decomposition.logAbsDeterminant(), 1.0e-12);
    }

    @Test void determinantReportsFinalOverflowAndUnderflowWithoutLosingLogMagnitude() {
        LUDecomposition overflowing = LUDecomposition.factor(
                Matrix.of(new double[][]{{1.0e200, 0.0}, {0.0, 1.0e200}}));
        LUDecomposition underflowing = LUDecomposition.factor(
                Matrix.of(new double[][]{{1.0e-200, 0.0}, {0.0, 1.0e-200}}));

        assertEquals(Double.POSITIVE_INFINITY, overflowing.determinant());
        assertTrue(Double.isFinite(overflowing.logAbsDeterminant()));
        assertEquals(2.0 * Math.log(1.0e200), overflowing.logAbsDeterminant(), 1.0e-12);

        assertEquals(0.0, underflowing.determinant());
        assertTrue(Double.isFinite(underflowing.logAbsDeterminant()));
        assertEquals(2.0 * Math.log(1.0e-200), underflowing.logAbsDeterminant(), 1.0e-12);
    }

    @Test void determinantSignIncludesRowSwapsAndNegativeDiagonalFactors() {
        LUDecomposition pivoted = LUDecomposition.factor(
                Matrix.of(new double[][]{{0.0, 2.0}, {1.0, 1.0}}));
        LUDecomposition negativeDiagonal = LUDecomposition.factor(
                Matrix.of(new double[][]{{-2.0, 0.0}, {0.0, 3.0}}));

        assertEquals(-1, pivoted.determinantSign());
        assertEquals(Math.log(2.0), pivoted.logAbsDeterminant(), 1.0e-12);
        assertEquals(-1, negativeDiagonal.determinantSign());
        assertEquals(Math.log(6.0), negativeDiagonal.logAbsDeterminant(), 1.0e-12);
    }

    @Test void determinantPreservesSubnormalRepresentableResult() {
        LUDecomposition decomposition = LUDecomposition.factor(
                Matrix.of(new double[][]{{Double.MIN_VALUE}}), new Tolerance(0.0, 0.0));

        assertEquals(Double.MIN_VALUE, decomposition.determinant());
        assertEquals(1, decomposition.determinantSign());
        assertTrue(Double.isFinite(decomposition.logAbsDeterminant()));
    }

    @Test void solvesMultipleRightHandSides() {
        Matrix a = Matrix.of(new double[][]{{3, 1}, {1, 2}});
        Matrix b = Matrix.of(new double[][]{{9, 1}, {8, 0}});
        Matrix x = LUDecomposition.factor(a).solve(b);
        Matrix reconstructed = a.multiply(x);
        assertEquals(9.0, reconstructed.get(0, 0), 1e-12);
        assertEquals(8.0, reconstructed.get(1, 0), 1e-12);
        assertEquals(1.0, reconstructed.get(0, 1), 1e-12);
        assertEquals(0.0, reconstructed.get(1, 1), 1e-12);
    }

    @Test void rejectsSingularAndNonsquareMatrices() {
        assertThrows(SingularMatrixException.class,
                () -> LUDecomposition.factor(Matrix.of(new double[][]{{1, 2}, {2, 4}})));
        assertThrows(IllegalArgumentException.class,
                () -> LUDecomposition.factor(Matrix.of(new double[][]{{1, 2, 3}})));
    }

    @Test void allowsExplicitTolerancePolicy() {
        assertThrows(SingularMatrixException.class,
                () -> LUDecomposition.factor(Matrix.of(new double[][]{{1, 0}, {0, 1e-9}}), new Tolerance(1e-8, 0)));
    }
    @Test void solvesWellConditionedSmallScaleSystemWithDefaultTolerance() {
        Matrix a = Matrix.of(new double[][]{{0, 2e-15}, {1e-15, 1e-15}});
        Vector b = Vector.of(4e-15, 3e-15);
        Vector x = LUDecomposition.factor(a).solve(b);
        assertEquals(1.0, x.get(0), 1e-12);
        assertEquals(2.0, x.get(1), 1e-12);
    }


    @Test void usesScaledPartialPivotingForRowsWithDifferentMagnitudes() {
        Matrix a = Matrix.of(new double[][]{{1.0e-4, 1.0e4}, {1.0e-5, 1.0}});
        Vector expected = Vector.of(2.0, -3.0);
        Vector rightHandSide = a.multiply(expected);

        Vector actual = LUDecomposition.factor(a).solve(rightHandSide);
        Vector residual = a.multiply(actual).subtract(rightHandSide);

        assertEquals(expected.get(0), actual.get(0), 1.0e-8);
        assertEquals(expected.get(1), actual.get(1), 1.0e-8);
        assertTrue(residual.norm2() / rightHandSide.norm2() < 1.0e-12,
                "scaled-pivoted LU should retain a small relative residual");
    }

    @Test void solvesRepresentableSystemAtExtremeFiniteMagnitude() {
        Matrix a = Matrix.of(new double[][]{
                {1.0e308, 1.0e308},
                {1.0e308, 0.0}
        });
        Vector expected = Vector.of(1.0, -0.5);
        Vector rightHandSide = Vector.of(5.0e307, 1.0e308);

        Vector actual = LUDecomposition.factor(a).solve(rightHandSide);

        assertEquals(expected.get(0), actual.get(0), 1.0e-12);
        assertEquals(expected.get(1), actual.get(1), 1.0e-12);
    }

    @Test void rejectsEliminationUpdateThatOverflowsDoublePrecision() {
        Matrix a = Matrix.of(new double[][]{
                {1.0e308, 1.0e308},
                {1.0e308, -1.0e308}
        });

        ArithmeticException error = assertThrows(ArithmeticException.class,
                () -> LUDecomposition.factor(a));
        assertTrue(error.getMessage().contains("LU update"));
        assertTrue(error.getMessage().contains("not representable"));
    }

    @Test void rejectsForwardSubstitutionOverflow() {
        Matrix a = Matrix.of(new double[][]{
                {1.0, 0.0},
                {1.0e308, 1.0}
        });
        Vector rightHandSide = Vector.of(-1.0, 1.0e308);
        LUDecomposition decomposition = LUDecomposition.factor(a, new Tolerance(0.0, 0.0));

        ArithmeticException error = assertThrows(ArithmeticException.class,
                () -> decomposition.solve(rightHandSide));
        assertTrue(error.getMessage().contains("forward substitution"));
    }

    @Test void rejectsUnrepresentableDiagonalSolveResult() {
        Matrix a = Matrix.of(new double[][]{{1.0e-308}});
        Vector rightHandSide = Vector.of(1.0e308);
        LUDecomposition decomposition = LUDecomposition.factor(a, new Tolerance(0.0, 0.0));

        ArithmeticException error = assertThrows(ArithmeticException.class,
                () -> decomposition.solve(rightHandSide));
        assertTrue(error.getMessage().contains("diagonal solve"));
    }

    @Test void seededDiagonallyDominantSystemsHaveSmallSolveResiduals() {
        java.util.Random random = new java.util.Random(0x4c554cL);
        int size = 6;
        double[][] values = new double[size][size];
        for (int row = 0; row < size; row++) {
            double offDiagonalSum = 0.0;
            for (int column = 0; column < size; column++) {
                if (row == column) continue;
                values[row][column] = random.nextDouble() - 0.5;
                offDiagonalSum += Math.abs(values[row][column]);
            }
            values[row][row] = offDiagonalSum + 1.0;
        }
        Matrix a = Matrix.of(values);
        double[] expected = new double[size];
        for (int i = 0; i < size; i++) expected[i] = random.nextDouble() - 0.5;
        Vector x = LUDecomposition.factor(a).solve(a.multiply(Vector.of(expected)));
        Vector residual = a.multiply(x).subtract(a.multiply(Vector.of(expected)));
        assertTrue(residual.norm2() < 1e-10, "LU solve residual should remain small");
    }


    @Test void refinedSolveReportsConvergenceForAnExactSystem() {
        Matrix a = Matrix.of(new double[][]{{4.0, 1.0}, {2.0, 3.0}});
        Vector expected = Vector.of(2.0, -1.0);
        Vector rhs = a.multiply(expected);

        IterativeRefinementResult result = LUDecomposition.factor(a)
                .solveRefined(rhs, 5, 1.0e-14);

        assertTrue(result.converged());
        assertEquals(0, result.iterations());
        assertEquals(0.0, result.finalBackwardError());
        assertEquals(expected.get(0), result.solution().get(0), 1.0e-12);
        assertEquals(expected.get(1), result.solution().get(1), 1.0e-12);
    }

    @Test void refinedSolveValidatesItsControls() {
        LUDecomposition decomposition = LUDecomposition.factor(Matrix.identity(2));
        assertThrows(IllegalArgumentException.class,
                () -> decomposition.solveRefined(Vector.of(1.0, 2.0), -1, 1.0e-12));
        assertThrows(IllegalArgumentException.class,
                () -> decomposition.solveRefined(Vector.of(1.0, 2.0), 2, 0.0));
    }


    @Test void refinedSolveReportsComponentwiseBackwardErrorForIllScaledSystem() {
        Matrix a = Matrix.of(new double[][]{{1.0e-100, 0.0}, {0.0, 1.0e100}});
        Vector expected = Vector.of(2.0, -3.0);
        Vector rhs = a.multiply(expected);

        IterativeRefinementResult result = LUDecomposition.factor(a,
                new Tolerance(0.0, 0.0)).solveRefined(rhs, 5, 1.0e-14);

        assertTrue(Double.isFinite(result.initialComponentwiseBackwardError()));
        assertTrue(Double.isFinite(result.finalComponentwiseBackwardError()));
        assertTrue(result.converged());
        assertEquals(expected.get(0), result.solution().get(0), 1.0e-12);
        assertEquals(expected.get(1), result.solution().get(1), 1.0e-12);
    }

    @Test void componentwiseBackwardErrorUsesPerEquationScaling() {
        Matrix a = Matrix.of(new double[][]{
                {1.0, 1.0e-12},
                {1.0e12, 1.0}
        });
        Vector expected = Vector.of(1.0, -1.0);
        Vector rhs = a.multiply(expected);

        IterativeRefinementResult result = LUDecomposition.factor(a,
                new Tolerance(0.0, 0.0)).solveRefined(rhs, 5, 1.0e-12);

        assertTrue(result.finalComponentwiseBackwardError() <= 1.0e-12);
        assertTrue(result.converged());
    }

}
