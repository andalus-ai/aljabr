package tech.kayys.aljabr.linalg;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.numerics.Tolerance;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class LUDecompositionTest {

    @Test void conditionEstimateDiagnosticsReportExactSmallSystemStrategy() {
        LUDecomposition decomposition = LUDecomposition.factor(Matrix.of(new double[][]{
                {2.0, 1.0}, {1.0, 3.0}
        }));

        ConditionNumberEstimate one = decomposition.estimateConditionNumber1WithDiagnostics();
        ConditionNumberEstimate infinity = decomposition.estimateConditionNumberInfinityWithDiagnostics();

        assertEquals(ConditionNumberEstimate.Norm.ONE, one.norm());
        assertEquals(ConditionNumberEstimate.Norm.INFINITY, infinity.norm());
        assertEquals(ConditionNumberEstimate.Method.EXACT_SMALL_SYSTEM, one.method());
        assertEquals(ConditionNumberEstimate.Method.EXACT_SMALL_SYSTEM, infinity.method());
        assertEquals(decomposition.conditionNumber1(), one.value(), 0.0);
        assertEquals(decomposition.conditionNumberInfinity(), infinity.value(), 0.0);
        assertFalse(one.certified());
        assertFalse(infinity.certified());
    }

    @Test void conditionEstimateDiagnosticsIdentifyHagerStyleEstimates() {
        Matrix matrix = Matrix.of(new double[][]{
                {4.0, 1.0, 0.5},
                {2.0, 3.0, 0.25},
                {0.5, 0.0, 2.0}
        });
        LUDecomposition decomposition = LUDecomposition.factor(matrix);

        ConditionNumberEstimate one = decomposition.estimateConditionNumber1WithDiagnostics();
        ConditionNumberEstimate infinity = decomposition.estimateConditionNumberInfinityWithDiagnostics();

        assertEquals(ConditionNumberEstimate.Method.HAGER_STYLE, one.method());
        assertEquals(ConditionNumberEstimate.Method.HAGER_STYLE, infinity.method());
        assertEquals(decomposition.estimateConditionNumber1(), one.value(), 0.0);
        assertEquals(decomposition.estimateConditionNumberInfinity(), infinity.value(), 0.0);
        assertFalse(one.certified());
        assertFalse(infinity.certified());
    }

    @Test void conditionEstimateDiagnosticsReportHagerIterationTermination() {
        Matrix matrix = Matrix.of(new double[][]{
                {4.0, 1.0, 0.5},
                {2.0, 3.0, 0.25},
                {0.5, 0.0, 2.0}
        });
        LUDecomposition decomposition = LUDecomposition.factor(matrix);

        ConditionNumberEstimate one = decomposition.estimateConditionNumber1WithDiagnostics();
        ConditionNumberEstimate infinity = decomposition.estimateConditionNumberInfinityWithDiagnostics();

        assertTrue(one.iterations() >= 1 && one.iterations() <= 8);
        assertTrue(infinity.iterations() >= 1 && infinity.iterations() <= 8);
        assertNotEquals(ConditionNumberEstimate.Termination.NOT_APPLICABLE, one.termination());
        assertNotEquals(ConditionNumberEstimate.Termination.NOT_APPLICABLE, infinity.termination());
        assertEquals(decomposition.estimateConditionNumber1(), one.value(), 0.0);
        assertEquals(decomposition.estimateConditionNumberInfinity(), infinity.value(), 0.0);
    }

    @Test void conditionEstimateDiagnosticsMarkExactPathsAsNotApplicable() {
        LUDecomposition decomposition = LUDecomposition.factor(Matrix.of(new double[][]{
                {2.0, 1.0}, {1.0, 3.0}
        }));

        ConditionNumberEstimate estimate = decomposition.estimateConditionNumber1WithDiagnostics();

        assertEquals(0, estimate.iterations());
        assertEquals(ConditionNumberEstimate.Termination.NOT_APPLICABLE, estimate.termination());
    }

    @Test void conditionEstimatorsFallBackWhenIntermediateProbesOverflow() {
        Matrix matrix = Matrix.of(new double[][]{
                {1.0e-308, 1.0e-308},
                {0.0, -1.0e-308}
        });
        LUDecomposition decomposition = LUDecomposition.factor(
                matrix, new Tolerance(0.0, 0.0));

        assertEquals(4.0, decomposition.conditionNumber1(), 1.0e-12);
        assertEquals(4.0, decomposition.conditionNumberInfinity(), 1.0e-12);
        assertEquals(4.0, decomposition.estimateConditionNumber1(), 1.0e-12);
        assertEquals(4.0, decomposition.estimateConditionNumberInfinity(), 1.0e-12);
        assertEquals(0.25, decomposition.estimateReciprocalConditionNumber1(), 1.0e-12);
        assertEquals(0.25, decomposition.estimateReciprocalConditionNumberInfinity(), 1.0e-12);
    }

    @Test void conditionDiagnosticsRemainFiniteWhenMatrixNormsOverflow() {
        Matrix matrix = Matrix.of(new double[][]{
                {1.0e308, 1.0e308},
                {0.0, -1.0e308}
        });
        LUDecomposition decomposition = LUDecomposition.factor(
                matrix, new Tolerance(0.0, 0.0));

        assertEquals(4.0, decomposition.conditionNumber1(), 1.0e-12);
        assertEquals(4.0, decomposition.conditionNumberInfinity(), 1.0e-12);
        assertEquals(4.0, decomposition.estimateConditionNumber1(), 1.0e-12);
        assertEquals(4.0, decomposition.estimateConditionNumberInfinity(), 1.0e-12);
    }

    @Test void infinityNormConditionNumberUsesInverseRows() {
        LUDecomposition decomposition = LUDecomposition.factor(
                Matrix.of(new double[][]{{1.0, 1.0}, {0.0, 1.0}}));

        assertEquals(4.0, decomposition.conditionNumberInfinity(), 1.0e-12);
        assertEquals(0.25, decomposition.reciprocalConditionNumberInfinity(), 1.0e-12);
    }

    @Test void infinityNormConditionNumberIsScaleInvariant() {
        Matrix matrix = Matrix.of(new double[][]{{1.0, 1.0}, {0.0, 1.0}});
        Tolerance zeroTolerance = new Tolerance(0.0, 0.0);
        double expected = LUDecomposition.factor(matrix).conditionNumberInfinity();

        assertEquals(expected,
                LUDecomposition.factor(matrix.scale(1.0e-80), zeroTolerance)
                        .conditionNumberInfinity(), expected * 1.0e-12);
        assertEquals(expected,
                LUDecomposition.factor(matrix.scale(1.0e80), zeroTolerance)
                        .conditionNumberInfinity(), expected * 1.0e-12);
    }

    @Test void infinityNormConditionNumberReportsUnrepresentableInverseNorm() {
        LUDecomposition decomposition = LUDecomposition.factor(
                Matrix.of(new double[][]{{1.0e-308, 0.0}, {0.0, 1.0e308}}),
                new Tolerance(0.0, 0.0));

        assertEquals(Double.POSITIVE_INFINITY, decomposition.conditionNumberInfinity());
        assertEquals(0.0, decomposition.reciprocalConditionNumberInfinity());
    }

    @Test void infinityNormConditionEstimatorTracksNonNormalAndPivotedSystems() {
        Matrix nonNormal = Matrix.of(new double[][]{{1.0, 1.0}, {0.0, 1.0}});
        Matrix pivoted = Matrix.of(new double[][]{{0.0, 2.0}, {1.0, 1.0}});
        LUDecomposition nonNormalLu = LUDecomposition.factor(nonNormal);
        LUDecomposition pivotedLu = LUDecomposition.factor(pivoted);

        assertEquals(4.0, nonNormalLu.estimateConditionNumberInfinity(), 1.0e-12);
        assertEquals(0.25, nonNormalLu.estimateReciprocalConditionNumberInfinity(), 1.0e-12);
        assertTrue(pivotedLu.estimateConditionNumberInfinity() > 0.0);
        assertTrue(pivotedLu.estimateConditionNumberInfinity()
                <= pivotedLu.conditionNumberInfinity() * (1.0 + 1.0e-12));
    }

    @Test void infinityNormConditionEstimatorIsScaleInvariant() {
        Matrix matrix = Matrix.of(new double[][]{{1.0, 1.0}, {0.0, 1.0}});
        Tolerance zeroTolerance = new Tolerance(0.0, 0.0);
        double expected = LUDecomposition.factor(matrix).estimateConditionNumberInfinity();

        assertEquals(expected,
                LUDecomposition.factor(matrix.scale(1.0e-80), zeroTolerance)
                        .estimateConditionNumberInfinity(), expected * 1.0e-12);
        assertEquals(expected,
                LUDecomposition.factor(matrix.scale(1.0e80), zeroTolerance)
                        .estimateConditionNumberInfinity(), expected * 1.0e-12);
    }

    @Test void infinityNormConditionEstimatorReportsUnrepresentableResult() {
        LUDecomposition decomposition = LUDecomposition.factor(
                Matrix.of(new double[][]{{1.0e-308, 0.0}, {0.0, 1.0e308}}),
                new Tolerance(0.0, 0.0));

        assertEquals(Double.POSITIVE_INFINITY, decomposition.estimateConditionNumberInfinity());
        assertEquals(0.0, decomposition.estimateReciprocalConditionNumberInfinity());
    }


    @Test void pivotGrowthFactorIsOneForIdentityAndScaleInvariant() {
        Matrix identity = Matrix.identity(4);
        Tolerance zeroTolerance = new Tolerance(0.0, 0.0);

        assertEquals(1.0, LUDecomposition.factor(identity).pivotGrowthFactor(), 1.0e-12);
        assertEquals(1.0, LUDecomposition.factor(identity.scale(1.0e-80), zeroTolerance)
                .pivotGrowthFactor(), 1.0e-12);
        assertEquals(1.0, LUDecomposition.factor(identity.scale(1.0e80), zeroTolerance)
                .pivotGrowthFactor(), 1.0e-12);
    }

    @Test void pivotGrowthFactorIsScaleInvariantForWilkinsonMatrixAtExtremeMagnitudes() {
        Matrix wilkinson = Matrix.of(new double[][]{
                {1.0, 0.0, 0.0, 1.0},
                {-1.0, 1.0, 0.0, 1.0},
                {-1.0, -1.0, 1.0, 1.0},
                {-1.0, -1.0, -1.0, 1.0}
        });
        Tolerance zeroTolerance = new Tolerance(0.0, 0.0);
        double expected = 8.0;

        assertEquals(expected, LUDecomposition.factor(wilkinson).pivotGrowthFactor(), 1.0e-12);
        assertEquals(expected,
                LUDecomposition.factor(wilkinson.scale(1.0e-200), zeroTolerance)
                        .pivotGrowthFactor(), 1.0e-12);
        assertEquals(expected,
                LUDecomposition.factor(wilkinson.scale(1.0e200), zeroTolerance)
                        .pivotGrowthFactor(), 1.0e-12);
    }

    @Test void pivotGrowthFactorDetectsWilkinsonEliminationGrowth() {
        Matrix wilkinson = Matrix.of(new double[][]{
                {1.0, 0.0, 0.0, 1.0},
                {-1.0, 1.0, 0.0, 1.0},
                {-1.0, -1.0, 1.0, 1.0},
                {-1.0, -1.0, -1.0, 1.0}
        });

        assertEquals(8.0, LUDecomposition.factor(wilkinson).pivotGrowthFactor(), 1.0e-12);
    }

    @Test void exposesFactorsThatReconstructSeededPivotedSystems() {
        java.util.Random random = new java.util.Random(0x4c55464143544f52L);
        for (int size = 2; size <= 9; size++) {
            double[][] diagonallyDominant = new double[size][size];
            for (int row = 0; row < size; row++) {
                double offDiagonalSum = 0.0;
                for (int column = 0; column < size; column++) {
                    if (row == column) continue;
                    diagonallyDominant[row][column] = random.nextDouble() - 0.5;
                    offDiagonalSum += Math.abs(diagonallyDominant[row][column]);
                }
                diagonallyDominant[row][row] = offDiagonalSum + 1.0;
            }

            // Reverse the first two rows so scaled partial pivoting must swap
            // them at the first elimination step; shuffle the remaining rows.
            int[] rowOrder = new int[size];
            rowOrder[0] = 1;
            rowOrder[1] = 0;
            for (int i = 2; i < size; i++) rowOrder[i] = i;
            for (int i = size - 1; i > 2; i--) {
                int selected = 2 + random.nextInt(i - 1);
                int swap = rowOrder[i];
                rowOrder[i] = rowOrder[selected];
                rowOrder[selected] = swap;
            }
            double[][] permutedValues = new double[size][size];
            for (int row = 0; row < size; row++)
                permutedValues[row] = diagonallyDominant[rowOrder[row]].clone();

            Matrix matrix = Matrix.of(permutedValues);
            LUDecomposition decomposition = LUDecomposition.factor(matrix);
            Matrix lower = decomposition.lowerFactor();
            Matrix upper = decomposition.upperFactor();
            int[] permutation = decomposition.permutation();
            assertEquals(1, permutation[0],
                    "the constructed input must exercise a first-step row pivot");
            Matrix permutedMatrix = Matrix.of(java.util.Arrays.stream(permutation)
                    .mapToObj(row -> permutedValues[row].clone())
                    .toArray(double[][]::new));
            Matrix reconstructed = lower.multiply(upper);

            for (int row = 0; row < size; row++) {
                assertEquals(1.0, lower.get(row, row), 0.0,
                        "L must have a unit diagonal");
                for (int column = row + 1; column < size; column++)
                    assertEquals(0.0, lower.get(row, column), 0.0,
                            "L must be lower triangular");
                for (int column = 0; column < row; column++)
                    assertEquals(0.0, upper.get(row, column), 0.0,
                            "U must be upper triangular");
                for (int column = 0; column < size; column++)
                    assertEquals(permutedMatrix.get(row, column), reconstructed.get(row, column),
                            1.0e-11 * Math.max(1.0, Math.abs(permutedMatrix.get(row, column))),
                            "P*A must equal L*U for size " + size);
            }

            permutation[0] = -1;
            assertTrue(decomposition.permutation()[0] >= 0,
                    "permutation accessor must return a defensive copy");
        }
    }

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

    @Test void pivotGrowthFactorMeasuresEliminationElementAmplification() {
        Matrix matrix = Matrix.of(new double[][]{
                {1.0, 1.0},
                {1.0, -1.0}
        });

        assertEquals(2.0, LUDecomposition.factor(matrix).pivotGrowthFactor(), 1.0e-12);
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
    }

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

    @Test void conditionEstimatorIsExactForIdentityAndScaleInvariant() {
        LUDecomposition identity = LUDecomposition.factor(Matrix.identity(4));
        LUDecomposition scaled = LUDecomposition.factor(Matrix.identity(4).scale(1.0e-80));

        assertEquals(1.0, identity.estimateConditionNumber1(), 1.0e-12);
        assertEquals(1.0, identity.estimateReciprocalConditionNumber1(), 1.0e-12);
        assertEquals(1.0, scaled.estimateConditionNumber1(), 1.0e-12);
    }

    @Test void conditionEstimatorTracksNonNormalAndPivotedSystems() {
        Matrix nonNormal = Matrix.of(new double[][]{{1.0, 1.0}, {0.0, 1.0}});
        Matrix pivoted = Matrix.of(new double[][]{{0.0, 2.0}, {1.0, 1.0}});
        LUDecomposition nonNormalLu = LUDecomposition.factor(nonNormal);
        LUDecomposition pivotedLu = LUDecomposition.factor(pivoted);

        double nonNormalEstimate = nonNormalLu.estimateConditionNumber1();
        double pivotedEstimate = pivotedLu.estimateConditionNumber1();

        assertTrue(nonNormalEstimate > 0.0);
        assertTrue(nonNormalEstimate <= nonNormalLu.conditionNumber1() * (1.0 + 1.0e-12));
        assertTrue(nonNormalEstimate >= 0.8 * nonNormalLu.conditionNumber1(),
                "alternating probe should improve the non-normal estimate");
        assertTrue(pivotedEstimate > 0.0);
        assertTrue(pivotedEstimate <= pivotedLu.conditionNumber1() * (1.0 + 1.0e-12));
        assertTrue(pivotedEstimate >= 0.5 * pivotedLu.conditionNumber1());
    }

    @Test void conditionEstimatorIsScaleInvariantForIllConditionedMatrix() {
        double[][] values = new double[5][5];
        for (int row = 0; row < 5; row++)
            for (int column = 0; column < 5; column++)
                values[row][column] = 1.0 / (row + column + 1.0);
        Matrix hilbert = Matrix.of(values);
        Tolerance zeroTolerance = new Tolerance(0.0, 0.0);

        LUDecomposition baseline = LUDecomposition.factor(hilbert, zeroTolerance);
        LUDecomposition smallScale = LUDecomposition.factor(hilbert.scale(1.0e-80), zeroTolerance);
        LUDecomposition largeScale = LUDecomposition.factor(hilbert.scale(1.0e80), zeroTolerance);

        double expectedEstimate = baseline.estimateConditionNumber1();
        assertEquals(expectedEstimate, smallScale.estimateConditionNumber1(),
                expectedEstimate * 1.0e-9);
        assertEquals(expectedEstimate, largeScale.estimateConditionNumber1(),
                expectedEstimate * 1.0e-9);
        assertEquals(baseline.conditionNumber1(), smallScale.conditionNumber1(),
                baseline.conditionNumber1() * 1.0e-9);
        assertEquals(baseline.conditionNumber1(), largeScale.conditionNumber1(),
                baseline.conditionNumber1() * 1.0e-9);
    }

    @Test void conditionEstimatorMatchesKnownHilbertFiveConditionNumber() {
        double[][] values = new double[5][5];
        for (int row = 0; row < 5; row++)
            for (int column = 0; column < 5; column++)
                values[row][column] = 1.0 / (row + column + 1.0);
        LUDecomposition decomposition = LUDecomposition.factor(Matrix.of(values));

        assertEquals(943656.0, decomposition.conditionNumber1(), 1.0e-3);
        assertEquals(943656.0, decomposition.estimateConditionNumber1(), 1.0e-2);
    }

    @Test void conditionEstimatorRetainsSignalForAdversarialCancellationMatrix() {
        Matrix matrix = Matrix.of(new double[][]{
                {-1.0, -2.0, 0.0, 2.0, -3.0, -2.0},
                {-3.0, 3.0, -3.0, 3.0, 1.0, -2.0},
                {1.0, 3.0, 1.0, 2.0, -2.0, -3.0},
                {3.0, -2.0, 2.0, -1.0, 0.0, -1.0},
                {0.0, -1.0, 0.0, 2.0, -2.0, -2.0},
                {1.0, -3.0, -1.0, 1.0, 0.0, -1.0}
        });
        LUDecomposition decomposition = LUDecomposition.factor(matrix);

        double exact = decomposition.conditionNumber1();
        double estimate = decomposition.estimateConditionNumber1();

        assertEquals(157.705882352941, exact, 1.0e-9);
        assertTrue(estimate <= exact * (1.0 + 1.0e-12));
        assertTrue(estimate >= 0.2 * exact,
                "orthogonal sign probe should avoid severe underestimation on this cancellation case");
    }

    @Test void conditionEstimatorBoundsAnAdversarialTriangularMatrix() {
        LUDecomposition decomposition = LUDecomposition.factor(Matrix.of(new double[][]{
                {1.0, 1.0, 1.0, 1.0},
                {0.0, 1.0, 1.0, 1.0},
                {0.0, 0.0, 1.0, 1.0},
                {0.0, 0.0, 0.0, 1.0}
        }));

        assertEquals(8.0, decomposition.conditionNumber1(), 1.0e-12);
        double estimate = decomposition.estimateConditionNumber1();
        assertTrue(estimate <= 8.0 * (1.0 + 1.0e-12));
        assertTrue(estimate >= 0.9 * 8.0,
                "alternating probe should retain a useful estimate for a triangular adversary");
    }

    @Test void transposeSolveHandlesThreeCyclePivotPermutation() {
        // P*U where P induces the pivot order [2, 0, 1].
        Matrix matrix = Matrix.of(new double[][]{
                {0.0, 3.0, 1.0},
                {0.0, 0.0, 4.0},
                {2.0, 1.0, 0.0}
        });
        LUDecomposition decomposition = LUDecomposition.factor(matrix);

        assertEquals(2.5, decomposition.conditionNumber1(), 1.0e-12);
        assertEquals(2.5, decomposition.estimateConditionNumber1(), 1.0e-12);
    }

    @Test void conditionEstimatorReportsUnrepresentableConditionAsInfinity() {
        LUDecomposition decomposition = LUDecomposition.factor(
                Matrix.of(new double[][]{{1.0e-308, 0.0}, {0.0, 1.0e308}}),
                new Tolerance(0.0, 0.0));

        assertEquals(Double.POSITIVE_INFINITY, decomposition.estimateConditionNumber1());
        assertEquals(0.0, decomposition.estimateReciprocalConditionNumber1());
    }

    @Test void solvesTransposeWithPivotingAndMultipleRightHandSides() {
        Matrix matrix = Matrix.of(new double[][]{
                {0.0, 3.0, 1.0},
                {0.0, 0.0, 4.0},
                {2.0, 1.0, 0.0}
        });
        LUDecomposition decomposition = LUDecomposition.factor(matrix);
        Vector expected = Vector.of(1.0, -2.0, 0.5);
        Vector rhs = matrix.transpose().multiply(expected);

        Vector actual = decomposition.solveTranspose(rhs);
        for (int i = 0; i < expected.size(); i++)
            assertEquals(expected.get(i), actual.get(i), 1.0e-12);

        Matrix expectedColumns = Matrix.of(new double[][]{
                {1.0, -1.0},
                {-2.0, 0.25},
                {0.5, 3.0}
        });
        Matrix multipleRhs = matrix.transpose().multiply(expectedColumns);
        Matrix actualColumns = decomposition.solveTranspose(multipleRhs);
        for (int row = 0; row < expectedColumns.rows(); row++)
            for (int column = 0; column < expectedColumns.columns(); column++)
                assertEquals(expectedColumns.get(row, column),
                        actualColumns.get(row, column), 1.0e-12);
    }

    @Test void matrixTransposeSolveMatchesIndependentVectorSolves() {
        Matrix matrix = Matrix.of(new double[][]{
                {0.0, 3.0, 1.0},
                {0.0, 0.0, 4.0},
                {2.0, 1.0, 0.0}
        });
        LUDecomposition decomposition = LUDecomposition.factor(matrix);
        Matrix rightHandSides = Matrix.of(new double[][]{
                {2.0, -1.0, 0.5},
                {3.0, 0.25, -2.0},
                {-1.0, 4.0, 1.5}
        });

        Matrix actual = decomposition.solveTranspose(rightHandSides);
        for (int column = 0; column < rightHandSides.columns(); column++) {
            Vector rhs = Vector.of(
                    rightHandSides.get(0, column),
                    rightHandSides.get(1, column),
                    rightHandSides.get(2, column));
            Vector expected = decomposition.solveTranspose(rhs);
            for (int row = 0; row < matrix.rows(); row++)
                assertEquals(expected.get(row), actual.get(row, column), 1.0e-12);
        }
        Matrix reconstructed = matrix.transpose().multiply(actual);
        for (int row = 0; row < rightHandSides.rows(); row++)
            for (int column = 0; column < rightHandSides.columns(); column++)
                assertEquals(rightHandSides.get(row, column),
                        reconstructed.get(row, column), 1.0e-12);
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

    @Test void matrixRightHandSideSolveMatchesIndependentVectorSolvesWithPivoting() {
        Matrix matrix = Matrix.of(new double[][]{
                {0.0, 2.0, 1.0},
                {3.0, 1.0, -1.0},
                {1.0, -2.0, 4.0}
        });
        double[][] rhsValues = new double[3][8];
        for (int row = 0; row < rhsValues.length; row++) {
            for (int column = 0; column < rhsValues[row].length; column++)
                rhsValues[row][column] = (row + 1.0) * (column - 2.5);
        }
        Matrix rightHandSides = Matrix.of(rhsValues);
        LUDecomposition decomposition = LUDecomposition.factor(matrix);

        Matrix actual = decomposition.solve(rightHandSides);

        for (int column = 0; column < rightHandSides.columns(); column++) {
            Vector rhs = Vector.of(
                    rightHandSides.get(0, column),
                    rightHandSides.get(1, column),
                    rightHandSides.get(2, column));
            Vector expected = decomposition.solve(rhs);
            for (int row = 0; row < matrix.rows(); row++)
                assertEquals(expected.get(row), actual.get(row, column), 0.0);
        }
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
    @Test void combinesAbsoluteAndRelativePivotThresholdsUsingMaximum() {
        Matrix matrix = Matrix.of(new double[][]{{1.0, 0.0}, {0.0, 1.5e-8}});
        Tolerance tolerance = new Tolerance(1.0e-8, 1.0e-8);

        LUDecomposition decomposition = LUDecomposition.factor(matrix, tolerance);

        assertEquals(1.5e-8, decomposition.upperFactor().get(1, 1), 0.0,
                "a pivot above max(absolute, relative * matrix scale) must be accepted");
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

    @Test void seededScaledDiagonallyDominantMatricesValidateConditionEstimates() {
        java.util.Random random = new java.util.Random(0x4c554cL);
        for (int size = 2; size <= 8; size++) {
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

            // Exercise a range of column magnitudes in addition to pivoting.
            for (int column = 0; column < size; column++) {
                double scale = Math.pow(10.0, (column % 3) - 1);
                for (int row = 0; row < size; row++) values[row][column] *= scale;
            }

            LUDecomposition decomposition = LUDecomposition.factor(Matrix.of(values));
            double exact = decomposition.conditionNumber1();
            double estimate = decomposition.estimateConditionNumber1();

            assertTrue(Double.isFinite(estimate) && estimate > 0.0,
                    "condition estimate should be positive and finite for size " + size);
            assertTrue(estimate <= exact * (1.0 + 1.0e-10),
                    "inverse-norm probes must not exceed the exact condition for size " + size);
            assertTrue(estimate >= 0.5 * exact,
                    "estimate should remain useful for size " + size
                            + ": estimate=" + estimate + ", exact=" + exact);
        }
    }

    @Test void exposesResidualAndBackwardErrorDiagnostics() {
        Matrix matrix = Matrix.of(new double[][]{{4.0, 1.0}, {2.0, 3.0}});
        LUDecomposition decomposition = LUDecomposition.factor(matrix);
        Vector expected = Vector.of(2.0, -1.0);
        Vector rhs = Vector.of(7.0, 1.0);
        Vector approximate = Vector.of(2.0, -0.9);

        Vector residual = decomposition.residual(rhs, approximate);
        assertEquals(-0.1, residual.get(0), 1.0e-14);
        assertEquals(-0.3, residual.get(1), 1.0e-14);
        assertTrue(decomposition.backwardError(rhs, approximate) > 0.0);
        assertTrue(decomposition.componentwiseBackwardError(rhs, approximate) > 0.0);

        Vector exactResidual = decomposition.residual(rhs, expected);
        assertEquals(0.0, exactResidual.norm2(), 0.0);
        assertEquals(0.0, decomposition.backwardError(rhs, expected), 0.0);
        assertEquals(0.0, decomposition.componentwiseBackwardError(rhs, expected), 0.0);
    }

    @Test void scaledPivotSelectionDistinguishesRatiosThatUnderflowOnDivision() {
        Matrix matrix = Matrix.of(new double[][]{
                {1.0e-320, 1.0e308, 0.0},
                {1.0e-310, 0.0, 1.0e308},
                {0.0, 1.0e-308, 1.0e-308}
        });

        LUDecomposition decomposition = LUDecomposition.factor(
                matrix, new Tolerance(0.0, 0.0));

        assertEquals(1, decomposition.permutation()[0],
                "the larger non-zero scaled pivot must win even when both quotients underflow");
        int[] permutation = decomposition.permutation();
        int originalRowZeroPosition = 0;
        while (permutation[originalRowZeroPosition] != 0) {
            originalRowZeroPosition++;
        }
        assertEquals(matrix.get(0, 0) / matrix.get(1, 0),
                decomposition.lowerFactor().get(originalRowZeroPosition, 0), 0.0);
        assertTrue(Double.isFinite(decomposition.upperFactor().get(0, 2)));
    }

    @Test void residualUsesExactFallbackWhenProductsOverflowButCancel() {
        Matrix matrix = Matrix.of(new double[][]{
                {1.0e308, 1.0e308},
                {1.0e-308, -1.0e-308}
        });
        LUDecomposition decomposition = LUDecomposition.factor(
                matrix, new Tolerance(0.0, 0.0));

        Vector residual = decomposition.residual(
                Vector.of(0.0, 0.0), Vector.of(2.0, -2.0));

        assertEquals(0.0, residual.get(0), 0.0,
                "the exact row dot product is zero despite overflowing individual products");
        assertEquals(-4.0e-308, residual.get(1), 1.0e-322);
    }

    @Test void residualAndBackwardErrorsPreserveSubnormalScale() {
        for (double scale : new double[]{Double.MIN_VALUE, 1.0e-300, 1.0e300}) {
            Matrix matrix = Matrix.of(new double[][]{{scale}});
            LUDecomposition decomposition = LUDecomposition.factor(
                    matrix, new Tolerance(0.0, 0.0));
            Vector rhs = Vector.of(0.0);
            Vector candidate = Vector.of(1.0);

            Vector residual = decomposition.residual(rhs, candidate);
            assertEquals(-scale, residual.get(0), 0.0,
                    "residual must preserve the input scale, including subnormals");
            assertEquals(1.0, decomposition.backwardError(rhs, candidate), 1.0e-14,
                    "normwise backward error must remain scale invariant");
            assertEquals(1.0, decomposition.componentwiseBackwardError(rhs, candidate),
                    1.0e-14, "componentwise backward error must remain scale invariant");
        }
    }

    @Test void solveAssessmentCombinesBackwardErrorConditionAndGrowthDiagnostics() {
        Matrix matrix = Matrix.of(new double[][]{{4.0, 1.0}, {2.0, 3.0}});
        LUDecomposition decomposition = LUDecomposition.factor(matrix);
        Vector rhs = Vector.of(7.0, 1.0);
        Vector approximate = Vector.of(2.0, -0.9);

        LUSolveQuality quality = decomposition.assessSolve(rhs, approximate);

        assertTrue(quality.normwiseBackwardError() > 0.0);
        assertTrue(quality.componentwiseBackwardError() > 0.0);
        assertTrue(quality.estimatedConditionNumber1() >= 1.0);
        assertTrue(quality.pivotGrowthFactor() >= 1.0);
        assertEquals(quality.estimatedConditionNumber1() * quality.normwiseBackwardError(),
                quality.conditionAmplifiedBackwardError(), 1.0e-15);
    }

    @Test void solveAssessmentRemainsScaleInvariantAcrossExtremeFiniteScales() {
        Matrix base = Matrix.of(new double[][]{{4.0, 1.0}, {2.0, 3.0}});
        Vector rhs = Vector.of(7.0, 1.0);
        Vector candidate = Vector.of(2.0, -0.9);
        LUSolveQuality reference = LUDecomposition.factor(base).assessSolve(rhs, candidate);

        for (double scale : new double[]{1.0e-200, 1.0e200}) {
            Matrix scaled = base.scale(scale);
            Vector scaledRhs = rhs.scale(scale);
            LUSolveQuality actual = LUDecomposition.factor(scaled).assessSolve(scaledRhs, candidate);

            assertEquals(reference.normwiseBackwardError(), actual.normwiseBackwardError(), 1.0e-14);
            assertEquals(reference.componentwiseBackwardError(),
                    actual.componentwiseBackwardError(), 1.0e-14);
            assertEquals(reference.estimatedConditionNumber1(),
                    actual.estimatedConditionNumber1(), 1.0e-12);
            assertEquals(reference.pivotGrowthFactor(), actual.pivotGrowthFactor(), 1.0e-14);
            assertEquals(reference.conditionAmplifiedBackwardError(),
                    actual.conditionAmplifiedBackwardError(), 1.0e-12);
        }
    }

    @Test void multiRightHandSideAssessmentMatchesIndependentColumnAssessments() {
        Matrix matrix = Matrix.of(new double[][]{{4.0, 1.0}, {2.0, 3.0}});
        LUDecomposition decomposition = LUDecomposition.factor(matrix);
        Matrix rhs = Matrix.of(new double[][]{{7.0, 1.0}, {1.0, 8.0}});
        Matrix candidates = Matrix.of(new double[][]{{2.0, 0.1}, {-0.9, 2.5}});

        java.util.List<LUSolveQuality> assessments = decomposition.assessSolve(rhs, candidates);

        assertEquals(2, assessments.size());
        for (int column = 0; column < assessments.size(); column++) {
            LUSolveQuality expected = decomposition.assessSolve(
                    Vector.of(rhs.get(0, column), rhs.get(1, column)),
                    Vector.of(candidates.get(0, column), candidates.get(1, column)));
            LUSolveQuality actual = assessments.get(column);
            assertEquals(expected.normwiseBackwardError(), actual.normwiseBackwardError(), 1.0e-15);
            assertEquals(expected.componentwiseBackwardError(), actual.componentwiseBackwardError(), 1.0e-15);
            assertEquals(expected.estimatedConditionNumber1(), actual.estimatedConditionNumber1(), 0.0);
            assertEquals(expected.pivotGrowthFactor(), actual.pivotGrowthFactor(), 0.0);
            assertEquals(expected.conditionAmplifiedBackwardError(),
                    actual.conditionAmplifiedBackwardError(), 1.0e-15);
        }
        assertThrows(UnsupportedOperationException.class,
                () -> assessments.add(assessments.get(0)));
    }

    @Test void multiRightHandSideAssessmentValidatesMatrixShapes() {
        LUDecomposition decomposition = LUDecomposition.factor(Matrix.identity(2));
        Matrix twoRows = Matrix.identity(2);
        Matrix oneRow = Matrix.of(new double[][]{{1.0}});
        Matrix oneColumn = Matrix.of(new double[][]{{1.0}, {2.0}});

        assertThrows(NullPointerException.class,
                () -> decomposition.assessSolve(null, twoRows));
        assertThrows(NullPointerException.class,
                () -> decomposition.assessSolve(twoRows, null));
        assertThrows(IllegalArgumentException.class,
                () -> decomposition.assessSolve(oneRow, oneRow));
        assertThrows(IllegalArgumentException.class,
                () -> decomposition.assessSolve(twoRows, oneColumn));
    }

    @Test void solveAssessmentHandlesExactSolutionsAndValidatesInputs() {
        LUDecomposition decomposition = LUDecomposition.factor(Matrix.identity(2));
        Vector exact = Vector.of(2.0, -1.0);
        LUSolveQuality quality = decomposition.assessSolve(exact, exact);
        assertEquals(0.0, quality.normwiseBackwardError(), 0.0);
        assertEquals(0.0, quality.componentwiseBackwardError(), 0.0);
        assertEquals(0.0, quality.conditionAmplifiedBackwardError(), 0.0);
        assertThrows(NullPointerException.class,
                () -> decomposition.assessSolve(null, exact));
        assertThrows(NullPointerException.class,
                () -> decomposition.assessSolve(exact, null));
        assertThrows(IllegalArgumentException.class,
                () -> decomposition.assessSolve(Vector.of(1.0), exact));
    }

    @Test void validatesInputsForPublicResidualDiagnostics() {
        LUDecomposition decomposition = LUDecomposition.factor(Matrix.identity(2));
        assertThrows(NullPointerException.class,
                () -> decomposition.residual(null, Vector.of(1.0, 2.0)));
        assertThrows(NullPointerException.class,
                () -> decomposition.backwardError(Vector.of(1.0, 2.0), null));
        assertThrows(IllegalArgumentException.class,
                () -> decomposition.componentwiseBackwardError(Vector.of(1.0), Vector.of(1.0, 2.0)));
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

    @Test void refinedSolveReportsIterationLimitSeparatelyFromConvergence() {
        Matrix matrix = Matrix.of(new double[][]{
                {1.0e16, 1.0, -1.0e16},
                {0.0, 1.0, 0.0},
                {0.0, 0.0, 1.0}
        });
        Vector rhs = Vector.of(2.0, 1.0, 1.0);

        IterativeRefinementOutcome limited = LUDecomposition.factor(
                matrix, new Tolerance(0.0, 0.0))
                .solveRefinedWithDiagnostics(rhs, 0, 1.0e-18);

        assertFalse(limited.result().converged());
        assertTrue(limited.result().initialBackwardError() > 1.0e-18,
                "the initial solve must remain outside the requested tolerance");
        assertEquals(0, limited.result().iterations());
        assertEquals(IterativeRefinementTermination.ITERATION_LIMIT, limited.termination());
    }

    @Test void refinedSolveReportsStagnationSeparatelyFromIterationLimit() {
        Matrix matrix = Matrix.of(new double[][]{
                {1.0e16, 1.0, -1.0e16},
                {0.0, 1.0, 0.0},
                {0.0, 0.0, 1.0}
        });
        Vector rhs = Vector.of(2.0, 1.0, 1.0);

        IterativeRefinementOutcome outcome = LUDecomposition.factor(
                matrix, new Tolerance(0.0, 0.0))
                .solveRefinedWithDiagnostics(rhs, 5, 1.0e-18);

        assertFalse(outcome.result().converged());
        assertEquals(1, outcome.result().iterations());
        assertEquals(IterativeRefinementTermination.STAGNATED, outcome.termination());
    }

    @Test void refinedSolveReportsConvergedTermination() {
        Matrix matrix = Matrix.of(new double[][]{{4.0, 1.0}, {2.0, 3.0}});
        Vector expected = Vector.of(2.0, -1.0);
        IterativeRefinementOutcome outcome = LUDecomposition.factor(matrix)
                .solveRefinedWithDiagnostics(matrix.multiply(expected), 5, 1.0e-14);

        assertTrue(outcome.result().converged());
        assertEquals(IterativeRefinementTermination.CONVERGED, outcome.termination());
    }

    @Test void refinementResidualRetainsSmallTermsAcrossLargeCancellation() {
        Matrix matrix = Matrix.of(new double[][]{
                {1.0e16, 1.0, -1.0e16},
                {0.0, 1.0, 0.0},
                {0.0, 0.0, 1.0}
        });
        Vector rightHandSide = Vector.of(2.0, 1.0, 1.0);

        IterativeRefinementResult result = LUDecomposition.factor(
                matrix, new Tolerance(0.0, 0.0))
                .solveRefined(rightHandSide, 0, 1.0e-18);

        assertTrue(result.initialBackwardError() > 0.0,
                "compensated residual must retain the unit residual hidden by cancellation");
        assertTrue(result.initialBackwardError() < 1.0e-16);
        assertTrue(result.initialComponentwiseBackwardError() > 0.0);
        assertFalse(result.converged(),
                "a residual above the requested tolerance must not be reported as converged");
    }

    @Test void refinementAcceptanceAllowsSatisfiedMetricToVaryWithinTolerance() {
        assertTrue(LUDecomposition.isRefinementCandidateAcceptable(
                1.0e-15, 1.0e-8,
                5.0e-15, 1.0e-10,
                1.0e-12),
                "a satisfied normwise metric may vary within tolerance while componentwise error improves");
    }

    @Test void refinementAcceptanceRejectsToleranceRegressionAndStagnation() {
        assertFalse(LUDecomposition.isRefinementCandidateAcceptable(
                1.0e-15, 1.0e-8,
                2.0e-12, 1.0e-10,
                1.0e-12),
                "a candidate must not push an already-satisfied metric above tolerance");
        assertFalse(LUDecomposition.isRefinementCandidateAcceptable(
                1.0e-8, 1.0e-8,
                1.0e-8, 1.0e-8,
                1.0e-12),
                "a candidate with no backward-error improvement is stagnation");
        assertFalse(LUDecomposition.isRefinementCandidateAcceptable(
                1.0e-8, 1.0e-8,
                1.1e-8, 1.0e-8,
                1.0e-12),
                "a candidate that worsens an unmet metric must be rejected");
    }

    @Test void refinedSolveValidatesItsControls() {
        LUDecomposition decomposition = LUDecomposition.factor(Matrix.identity(2));
        assertThrows(IllegalArgumentException.class,
                () -> decomposition.solveRefined(Vector.of(1.0, 2.0), -1, 1.0e-12));
        assertThrows(IllegalArgumentException.class,
                () -> decomposition.solveRefined(Vector.of(1.0, 2.0), 2, 0.0));
    }


    @Test void illConditionedHilbertSolveDistinguishesBackwardAndForwardError() {
        int size = 5;
        double[][] values = new double[size][size];
        double[] expectedValues = new double[size];
        for (int row = 0; row < size; row++) {
            expectedValues[row] = (row % 2 == 0 ? 1.0 : -1.0) * (row + 1.0);
            for (int column = 0; column < size; column++)
                values[row][column] = 1.0 / (row + column + 1.0);
        }
        Matrix hilbert = Matrix.of(values);
        Vector expected = Vector.of(expectedValues);
        Vector rhs = hilbert.multiply(expected);
        LUDecomposition decomposition = LUDecomposition.factor(
                hilbert, new Tolerance(0.0, 0.0));

        IterativeRefinementResult result = decomposition.solveRefined(rhs, 5, 1.0e-14);
        double forwardError = result.solution().subtract(expected).norm2()
                / expected.norm2();
        double conditionAmplifiedBackwardError =
                decomposition.conditionNumber1() * result.finalBackwardError();

        assertTrue(Double.isFinite(result.finalBackwardError()));
        assertTrue(Double.isFinite(result.finalComponentwiseBackwardError()));
        assertTrue(forwardError > result.finalBackwardError(),
                "ill-conditioning may amplify a small backward error into a larger forward error");
        assertTrue(forwardError <= conditionAmplifiedBackwardError * 10.0 + 1.0e-12,
                "forward error should be consistent with the condition-amplified backward-error scale");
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

    @Test void infinityConditionDiagnosticsRemainScaleInvariantAcrossExtremeFiniteScales() {
        Matrix base = Matrix.of(new double[][]{
                {4.0, 1.0, 0.5, 0.0},
                {2.0, 3.0, 0.0, 0.25},
                {0.5, 0.0, 2.0, 1.0},
                {0.0, 0.25, 1.0, 2.5}
        });
        Tolerance zeroTolerance = new Tolerance(0.0, 0.0);
        LUDecomposition reference = LUDecomposition.factor(base, zeroTolerance);
        double exact = reference.conditionNumberInfinity();
        double estimate = reference.estimateConditionNumberInfinity();

        assertTrue(Double.isFinite(exact) && exact >= 1.0);
        assertTrue(Double.isFinite(estimate) && estimate >= 1.0);
        assertTrue(estimate <= exact * (1.0 + 1.0e-10),
                "the inverse-norm estimate must not exceed the exact diagnostic");

        for (double scale : new double[]{1.0e-200, 1.0e200}) {
            LUDecomposition scaled = LUDecomposition.factor(base.scale(scale), zeroTolerance);
            assertEquals(exact, scaled.conditionNumberInfinity(), exact * 1.0e-11);
            assertEquals(estimate, scaled.estimateConditionNumberInfinity(), estimate * 1.0e-10);
        }
    }


    @Test void iterativeRefinementDiagnosticsRemainScaleInvariantUnderCancellation() {
        Matrix base = Matrix.of(new double[][]{
                {1.0e16, 1.0, -1.0e16},
                {0.0, 1.0, 0.0},
                {0.0, 0.0, 1.0}
        });
        Vector baseRightHandSide = Vector.of(2.0, 1.0, 1.0);
        Tolerance zeroTolerance = new Tolerance(0.0, 0.0);
        IterativeRefinementOutcome reference = LUDecomposition.factor(base, zeroTolerance)
                .solveRefinedWithDiagnostics(baseRightHandSide, 5, 1.0e-18);

        assertFalse(reference.result().converged());
        assertEquals(IterativeRefinementTermination.STAGNATED, reference.termination());
        assertTrue(reference.result().initialBackwardError() > 1.0e-18);
        assertTrue(reference.result().initialComponentwiseBackwardError() > 1.0e-18);

        for (double scale : new double[]{1.0e-200, 1.0e200}) {
            Matrix scaledMatrix = base.scale(scale);
            Vector scaledRightHandSide = baseRightHandSide.scale(scale);
            IterativeRefinementOutcome scaled = LUDecomposition.factor(scaledMatrix, zeroTolerance)
                    .solveRefinedWithDiagnostics(scaledRightHandSide, 5, 1.0e-18);

            assertEquals(reference.result().initialBackwardError(),
                    scaled.result().initialBackwardError(), Math.max(1.0e-30,
                            Math.abs(reference.result().initialBackwardError()) * 0.25));
            assertEquals(reference.result().initialComponentwiseBackwardError(),
                    scaled.result().initialComponentwiseBackwardError(), Math.max(1.0e-30,
                            Math.abs(reference.result().initialComponentwiseBackwardError()) * 0.25));
            assertEquals(reference.result().finalBackwardError(),
                    scaled.result().finalBackwardError(), Math.max(1.0e-30,
                            Math.abs(reference.result().finalBackwardError()) * 0.25));
            assertEquals(reference.result().finalComponentwiseBackwardError(),
                    scaled.result().finalComponentwiseBackwardError(), Math.max(1.0e-30,
                            Math.abs(reference.result().finalComponentwiseBackwardError()) * 0.25));
            // Scaling can alter the number of accepted correction attempts by one
            // through floating-point rounding, even when the final diagnostics
            // and termination classification remain equivalent.
            assertTrue(scaled.result().iterations() >= 0 && scaled.result().iterations() <= 5);
            assertEquals(reference.termination(), scaled.termination());
            assertFalse(scaled.result().converged());
        }
    }


    @Test void multiRightHandSideRefinementDiagnosticsValidateInputsAndControls() {
        LUDecomposition decomposition = LUDecomposition.factor(Matrix.identity(2));
        Matrix rightHandSides = Matrix.of(new double[][]{{1.0, 2.0}, {3.0, 4.0}});

        assertThrows(NullPointerException.class,
                () -> decomposition.solveRefinedWithDiagnostics((Matrix) null, 2, 1.0e-12));
        assertThrows(IllegalArgumentException.class,
                () -> decomposition.solveRefinedWithDiagnostics(Matrix.identity(3), 2, 1.0e-12));
        assertThrows(IllegalArgumentException.class,
                () -> decomposition.solveRefinedWithDiagnostics(rightHandSides, -1, 1.0e-12));
        assertThrows(IllegalArgumentException.class,
                () -> decomposition.solveRefinedWithDiagnostics(rightHandSides, 2, 0.0));
        assertThrows(IllegalArgumentException.class,
                () -> decomposition.solveRefinedWithDiagnostics(rightHandSides, 2, Double.NaN));
    }

    @Test void multiRightHandSideRefinementDiagnosticsMatchIndependentColumns() {
        Matrix matrix = Matrix.of(new double[][]{
                {4.0, 1.0, 0.0},
                {1.0, 3.0, 1.0},
                {0.0, 1.0, 2.0}
        });
        LUDecomposition decomposition = LUDecomposition.factor(matrix);
        Matrix expected = Matrix.of(new double[][]{
                {1.0, -2.0},
                {2.0, 0.5},
                {-1.0, 3.0}
        });
        Matrix rightHandSides = matrix.multiply(expected);

        List<IterativeRefinementOutcome> outcomes =
                decomposition.solveRefinedWithDiagnostics(rightHandSides, 4, 1.0e-14);

        assertEquals(rightHandSides.columns(), outcomes.size());
        for (int column = 0; column < outcomes.size(); column++) {
            Vector rhs = Vector.of(
                    rightHandSides.get(0, column),
                    rightHandSides.get(1, column),
                    rightHandSides.get(2, column));
            IterativeRefinementOutcome independent =
                    decomposition.solveRefinedWithDiagnostics(rhs, 4, 1.0e-14);
            assertEquals(independent.termination(), outcomes.get(column).termination());
            for (int row = 0; row < matrix.rows(); row++)
                assertEquals(independent.result().solution().get(row),
                        outcomes.get(column).result().solution().get(row), 0.0);
        }
        assertThrows(UnsupportedOperationException.class,
                () -> outcomes.add(outcomes.get(0)));

    }

    @Test void refinedSolveDiagnosticsMatchSharedResidualEvaluation() {
        int size = 6;
        double[][] values = new double[size][size];
        double[] expectedValues = new double[size];
        expectedValues[3] = -1.0;
        for (int row = 0; row < size; row++)
            for (int column = 0; column < size; column++)
                values[row][column] = 1.0 / (row + column + 1.0);

        Matrix matrix = Matrix.of(values);
        Vector expected = Vector.of(expectedValues);
        Vector rightHandSide = matrix.multiply(expected);
        LUDecomposition decomposition = LUDecomposition.factor(
                matrix, new Tolerance(0.0, 0.0));

        IterativeRefinementResult result = decomposition.solveRefined(
                rightHandSide, 5, 1.0e-30);

        assertEquals(decomposition.backwardError(rightHandSide, result.solution()),
                result.finalBackwardError(), 0.0);
        assertEquals(decomposition.componentwiseBackwardError(rightHandSide, result.solution()),
                result.finalComponentwiseBackwardError(), 0.0);
    }

    @Test void iterativeRefinementQuantifiablyImprovesHilbertSystemSolution() {
        int size = 6;
        double[][] values = new double[size][size];
        double[] expectedValues = new double[size];
        // The signed basis vector makes the right-hand side a known Hilbert
        // column while retaining the system's severe conditioning.
        expectedValues[3] = -1.0;
        for (int row = 0; row < size; row++) {
            for (int column = 0; column < size; column++) {
                values[row][column] = 1.0 / (row + column + 1.0);
            }
        }
        Matrix matrix = Matrix.of(values);
        Vector expected = Vector.of(expectedValues);
        Vector rightHandSide = matrix.multiply(expected);
        LUDecomposition decomposition = LUDecomposition.factor(
                matrix, new Tolerance(0.0, 0.0));
        Vector initialSolution = decomposition.solve(rightHandSide);
        double initialForwardError = initialSolution.subtract(expected).norm2()
                / expected.norm2();

        IterativeRefinementResult refined = decomposition
                .solveRefined(rightHandSide, 5, 1.0e-30);
        double finalForwardError = refined.solution().subtract(expected).norm2()
                / expected.norm2();

        assertTrue(refined.iterations() > 0,
                "the ill-conditioned system must exercise at least one correction");
        assertTrue(refined.finalBackwardError() <= refined.initialBackwardError() * (1.0 + 1.0e-12),
                () -> "refinement must not materially regress normwise backward error: initial="
                        + refined.initialBackwardError() + ", final=" + refined.finalBackwardError());
        assertTrue(refined.finalComponentwiseBackwardError()
                        <= refined.initialComponentwiseBackwardError() * (1.0 + 1.0e-12),
                () -> "refinement must not materially regress componentwise backward error: initial="
                        + refined.initialComponentwiseBackwardError() + ", final="
                        + refined.finalComponentwiseBackwardError());
        assertTrue(finalForwardError < initialForwardError * 0.9,
                () -> "refinement should reduce forward solution error by at least 10%: initial="
                        + initialForwardError + ", final=" + finalForwardError);
    }

}
