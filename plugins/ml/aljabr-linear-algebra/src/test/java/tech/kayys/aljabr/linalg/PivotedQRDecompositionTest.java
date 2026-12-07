package tech.kayys.aljabr.linalg;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.numerics.Tolerance;
import static org.junit.jupiter.api.Assertions.*;

class PivotedQRDecompositionTest {
    @Test
    void usesLargestColumnNormForRankCutoff() {
        Matrix matrix = Matrix.of(new double[][]{{1.0, 1.0}, {1.0, -1.0}});
        Tolerance tolerance = Tolerance.relativeOnly(0.9);

        PivotedQRDecomposition decomposition = PivotedQRDecomposition.factor(matrix, tolerance);

        assertEquals(2, decomposition.rank());
        assertEquals(0.9 * Math.sqrt(2.0), decomposition.rankThreshold(), 1.0e-12);
    }

    @Test
    void rankThresholdUsesLargestOriginalColumnTwoNorm() {
        Matrix matrix = Matrix.of(new double[][]{
                {3.0, 0.0},
                {4.0, 0.0},
                {0.0, 2.0}
        });
        Tolerance tolerance = Tolerance.relativeOnly(0.1);

        PivotedQRDecomposition decomposition = PivotedQRDecomposition.factor(matrix, tolerance);

        assertEquals(0.5, decomposition.rankThreshold(), 1.0e-12);
        assertNotEquals(tolerance.relative() * matrix.normInfinity(),
                decomposition.rankThreshold(), 1.0e-12);
    }

    @Test
    void exposesNumericalRankDiagnostics() {
        Tolerance tolerance = Tolerance.relativeOnly(1.0e-10);
        Matrix fullRankMatrix = Matrix.of(new double[][]{
                {3.0, 0.0},
                {0.0, 2.0},
                {0.0, 0.0}
        });
        PivotedQRDecomposition fullRank = PivotedQRDecomposition.factor(fullRankMatrix, tolerance);
        assertEquals(2, fullRank.rank());
        assertTrue(fullRank.isFullColumnRank());
        assertEquals(0, fullRank.nullity());
        assertEquals(tolerance.relative() * fullRankMatrix.normInfinity(),
                fullRank.rankThreshold(), 1.0e-15);

        Matrix rankDeficientMatrix = Matrix.of(new double[][]{
                {1.0, 2.0},
                {2.0, 4.0},
                {3.0, 6.0}
        });
        PivotedQRDecomposition rankDeficient = PivotedQRDecomposition.factor(rankDeficientMatrix, tolerance);
        assertEquals(1, rankDeficient.rank());
        assertFalse(rankDeficient.isFullColumnRank());
        assertEquals(1, rankDeficient.nullity());
    }

    @Test
    void reportsLargestDiscardedColumnNormAtRankBoundary() {
        Tolerance tolerance = Tolerance.relativeOnly(1.0e-6);
        Matrix belowThreshold = Matrix.of(new double[][]{
                {1.0, 0.0},
                {0.0, 0.5e-6},
                {0.0, 0.0},
                {0.0, 0.0}
        });

        PivotedQRDecomposition truncated = PivotedQRDecomposition.factor(belowThreshold, tolerance);

        assertEquals(1, truncated.rank());
        assertEquals(1.0e-6, truncated.rankThreshold(), 1.0e-18);
        assertEquals(0.5e-6, truncated.largestDiscardedColumnNorm(), 1.0e-18);
        assertTrue(truncated.largestDiscardedColumnNorm() <= truncated.rankThreshold());

        Matrix aboveThreshold = Matrix.of(new double[][]{
                {1.0, 0.0},
                {0.0, 2.0e-6},
                {0.0, 0.0},
                {0.0, 0.0}
        });
        PivotedQRDecomposition fullRank = PivotedQRDecomposition.factor(aboveThreshold, tolerance);
        assertEquals(2, fullRank.rank());
        assertEquals(0.0, fullRank.largestDiscardedColumnNorm());
    }

    @Test
    void discardedColumnNormDiagnosticScalesWithInput() {
        Tolerance tolerance = Tolerance.relativeOnly(1.0e-6);
        for (double scale : new double[]{1.0e-100, 1.0, 1.0e100}) {
            Matrix matrix = Matrix.of(new double[][]{
                    {scale, 0.0},
                    {0.0, scale * 0.5e-6},
                    {0.0, 0.0}
            });
            PivotedQRDecomposition decomposition = PivotedQRDecomposition.factor(matrix, tolerance);

            assertEquals(1, decomposition.rank());
            assertEquals(scale * 0.5e-6, decomposition.largestDiscardedColumnNorm(),
                    Math.abs(scale * 0.5e-6) * 1.0e-12);
            assertTrue(decomposition.largestDiscardedColumnNorm() <= decomposition.rankThreshold());
        }
    }

    @Test
    void reconstructsColumnPermutedMatrix() {
        Matrix a = Matrix.of(new double[][]{
                {1.0, 100.0, 2.0},
                {2.0, 201.0, -1.0},
                {3.0, 298.0, 4.0},
                {4.0, 405.0, 1.0},
                {5.0, 497.0, -2.0}
        });
        PivotedQRDecomposition decomposition = PivotedQRDecomposition.factor(a);
        Matrix q = decomposition.q();
        Matrix r = decomposition.r();
        int[] permutation = decomposition.permutation();

        assertEquals(3, decomposition.rank());
        assertEquals(1, permutation[0], "largest-norm column should be pivoted first");
        for (int row = 0; row < a.rows(); row++) {
            for (int column = 0; column < a.columns(); column++) {
                double reconstructed = 0.0;
                for (int k = 0; k < a.columns(); k++)
                    reconstructed = Math.fma(q.get(row, k), r.get(k, column), reconstructed);
                assertEquals(a.get(row, permutation[column]), reconstructed, 1.0e-9);
            }
        }
        Matrix orthogonality = q.transpose().multiply(q);
        for (int i = 0; i < orthogonality.rows(); i++)
            for (int j = 0; j < orthogonality.columns(); j++)
                assertEquals(i == j ? 1.0 : 0.0, orthogonality.get(i, j), 1.0e-10);
    }

    @Test
    void estimatesRankAndRejectsRankDeficientSolve() {
        Matrix a = Matrix.of(new double[][]{
                {1.0, 2.0, 3.0},
                {2.0, 4.0, 6.0},
                {3.0, 6.0, 9.0},
                {4.0, 8.0, 12.0}
        });
        PivotedQRDecomposition decomposition = PivotedQRDecomposition.factor(a);
        assertEquals(1, decomposition.rank());
        assertThrows(SingularMatrixException.class,
                () -> decomposition.solveLeastSquares(Vector.of(1.0, 2.0, 3.0, 4.0)));
    }

    @Test
    void restoresOriginalColumnOrderAfterLeastSquaresSolve() {
        Matrix a = Matrix.of(new double[][]{
                {1.0, 100.0},
                {2.0, 201.0},
                {3.0, 298.0},
                {5.0, 405.0}
        });
        Vector expected = Vector.of(2.0, -0.5);
        Vector b = a.multiply(expected);
        Vector actual = PivotedQRDecomposition.factor(a).solveLeastSquares(b);
        assertEquals(expected.get(0), actual.get(0), 1.0e-10);
        assertEquals(expected.get(1), actual.get(1), 1.0e-10);
    }

    @Test
    void solvesMultipleRightHandSidesAndRestoresOriginalColumnOrder() {
        Matrix a = Matrix.of(new double[][]{
                {1.0, 100.0, 2.0},
                {2.0, 201.0, -1.0},
                {3.0, 298.0, 4.0},
                {4.0, 405.0, 1.0},
                {5.0, 497.0, -2.0}
        });
        Matrix expected = Matrix.of(new double[][]{
                {1.0, -2.0},
                {-0.5, 0.25},
                {2.0, 3.0}
        });
        Matrix rightHandSides = a.multiply(expected);

        Matrix actual = PivotedQRDecomposition.factor(a).solveLeastSquares(rightHandSides);

        assertEquals(expected.rows(), actual.rows());
        assertEquals(expected.columns(), actual.columns());
        for (int row = 0; row < expected.rows(); row++)
            for (int column = 0; column < expected.columns(); column++)
                assertEquals(expected.get(row, column), actual.get(row, column), 1.0e-9);
    }

    @Test
    void rejectsInvalidMultipleRightHandSideDimensionsAndRankDeficiency() {
        PivotedQRDecomposition decomposition = PivotedQRDecomposition.factor(
                Matrix.of(new double[][]{{1.0, 2.0}, {2.0, 1.0}, {3.0, 4.0}}));
        assertThrows(IllegalArgumentException.class,
                () -> decomposition.solveLeastSquares(Matrix.of(new double[][]{{1.0}, {2.0}})));

        PivotedQRDecomposition rankDeficient = PivotedQRDecomposition.factor(
                Matrix.of(new double[][]{{1.0, 2.0}, {2.0, 4.0}, {3.0, 6.0}}));
        assertThrows(SingularMatrixException.class,
                () -> rankDeficient.solveLeastSquares(
                        Matrix.of(new double[][]{{1.0, 2.0}, {2.0, 3.0}, {3.0, 4.0}})));
    }

    @Test
    void reportsIndependentResidualNormsForMultipleRightHandSides() {
        Matrix a = Matrix.of(new double[][]{
                {1.0, 0.0},
                {0.0, 1.0},
                {1.0, 0.0},
                {0.0, 1.0}
        });
        Matrix rightHandSides = Matrix.of(new double[][]{
                {1.0, 0.0},
                {2.0, 0.0},
                {1.0, 3.0},
                {2.0, 0.0}
        });

        LeastSquaresMatrixResult result = PivotedQRDecomposition.factor(a)
                .solveLeastSquaresWithDiagnostics(rightHandSides);

        assertEquals(1.0, result.solution().get(0, 0), 1.0e-12);
        assertEquals(2.0, result.solution().get(1, 0), 1.0e-12);
        assertEquals(1.5, result.solution().get(0, 1), 1.0e-12);
        assertEquals(0.0, result.solution().get(1, 1), 1.0e-12);
        double[] residuals = result.residualNorms();
        assertEquals(2, residuals.length);
        assertEquals(0.0, residuals[0], 1.0e-12);
        assertEquals(Math.sqrt(4.5), residuals[1], 1.0e-12);
        assertEquals(2, result.rank());

        residuals[0] = 99.0;
        assertEquals(0.0, result.residualNorms()[0], 1.0e-12);
    }

    @Test
    void rejectsRankDeficiencyForMultipleRightHandSideDiagnostics() {
        PivotedQRDecomposition decomposition = PivotedQRDecomposition.factor(
                Matrix.of(new double[][]{{1.0, 2.0}, {2.0, 4.0}, {3.0, 6.0}}));
        assertThrows(SingularMatrixException.class,
                () -> decomposition.solveLeastSquaresWithDiagnostics(
                        Matrix.of(new double[][]{{1.0}, {2.0}, {3.0}})));
    }

    @Test
    void agreesWithSvdRankAcrossVeryLargeAndSmallScales() {
        Matrix base = Matrix.of(new double[][]{
                {1.0, 2.0, 3.0},
                {2.0, 1.0, 3.0},
                {3.0, 4.0, 7.0},
                {4.0, -1.0, 3.0},
                {5.0, 2.0, 7.0}
        });

        for (double scale : new double[]{1.0e-150, 1.0, 1.0e150}) {
            Matrix scaled = scale(base, scale);
            int qrRank = PivotedQRDecomposition.factor(scaled).rank();
            int svdRank = SingularValueDecomposition.factor(scaled).rank();
            assertEquals(2, qrRank, "CPQR rank at scale " + scale);
            assertEquals(svdRank, qrRank, "CPQR and SVD should agree at scale " + scale);
        }
    }

    @Test
    void agreesWithSvdForFullRankMatricesAcrossScales() {
        Matrix base = Matrix.of(new double[][]{
                {1.0, 0.0, 2.0},
                {0.0, 2.0, 1.0},
                {2.0, 1.0, 0.0},
                {1.0, -1.0, 3.0},
                {3.0, 2.0, 1.0}
        });

        for (double scale : new double[]{1.0e-150, 1.0, 1.0e150}) {
            Matrix scaled = scale(base, scale);
            int qrRank = PivotedQRDecomposition.factor(scaled).rank();
            int svdRank = SingularValueDecomposition.factor(scaled).rank();
            assertEquals(3, qrRank);
            assertEquals(svdRank, qrRank);
        }
    }

    @Test
    void reconstructsAndPreservesOrthogonalityAcrossExtremeScales() {
        Matrix base = Matrix.of(new double[][]{
                {1.0, 0.0, 2.0},
                {0.0, 2.0, 1.0},
                {2.0, 1.0, 0.0},
                {1.0, -1.0, 3.0},
                {3.0, 2.0, 1.0}
        });

        for (double scale : new double[]{1.0e-150, 1.0, 1.0e150}) {
            Matrix scaled = scale(base, scale);
            PivotedQRDecomposition decomposition = PivotedQRDecomposition.factor(scaled);
            Matrix q = decomposition.q();
            Matrix r = decomposition.r();
            int[] permutation = decomposition.permutation();

            assertEquals(3, decomposition.rank(), "rank at scale " + scale);
            for (int row = 0; row < scaled.rows(); row++) {
                for (int column = 0; column < scaled.columns(); column++) {
                    double reconstructed = 0.0;
                    for (int k = 0; k < scaled.columns(); k++) {
                        reconstructed = Math.fma(q.get(row, k), r.get(k, column), reconstructed);
                    }
                    double expected = scaled.get(row, permutation[column]);
                    assertEquals(expected / scale, reconstructed / scale, 1.0e-10,
                            "reconstruction at scale " + scale);
                }
            }

            Matrix orthogonality = q.transpose().multiply(q);
            for (int row = 0; row < orthogonality.rows(); row++) {
                for (int column = 0; column < orthogonality.columns(); column++) {
                    assertEquals(row == column ? 1.0 : 0.0,
                            orthogonality.get(row, column), 1.0e-10,
                            "orthogonality at scale " + scale);
                }
            }
        }
    }

    @Test
    void documentsTallOrSquareFactorizationDomain() {
        Matrix wide = Matrix.of(new double[][]{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}});
        assertThrows(IllegalArgumentException.class, () -> PivotedQRDecomposition.factor(wide));
    }

    @Test
    void validatesDimensionsAndReturnsDefensivePermutationCopy() {
        PivotedQRDecomposition decomposition = PivotedQRDecomposition.factor(
                Matrix.of(new double[][]{{2.0, 1.0}, {1.0, 3.0}, {4.0, -1.0}}));
        assertThrows(IllegalArgumentException.class,
                () -> decomposition.applyQ(Vector.of(1.0, 2.0, 3.0)));
        assertThrows(IllegalArgumentException.class,
                () -> decomposition.applyQTranspose(Vector.of(1.0, 2.0)));
        int[] permutation = decomposition.permutation();
        permutation[0] = -1;
        assertNotEquals(-1, decomposition.permutation()[0]);
    }

    @Test
    void agreesWithSvdAroundExplicitRelativeRankThresholdAcrossScales() {
        double relativeTolerance = 1.0e-6;
        Tolerance tolerance = Tolerance.relativeOnly(relativeTolerance);

        // Keep the singular directions orthogonal so the expected rank
        // boundary is controlled by their magnitudes, not column geometry.
        for (double scale : new double[]{1.0e-100, 1.0, 1.0e100}) {
            for (double secondaryDirection : new double[]{0.5e-6, 2.0e-6}) {
                Matrix matrix = nearRankBoundaryMatrix(scale, secondaryDirection);

                int qrRank = PivotedQRDecomposition.factor(matrix, tolerance).rank();
                int svdRank = SingularValueDecomposition.factor(matrix, tolerance).rank();
                int expectedRank = secondaryDirection < relativeTolerance ? 1 : 2;

                assertEquals(expectedRank, qrRank,
                        "CPQR rank for secondary direction " + secondaryDirection
                                + " at scale " + scale);
                assertEquals(expectedRank, svdRank,
                        "SVD rank for secondary direction " + secondaryDirection
                                + " at scale " + scale);
                assertEquals(svdRank, qrRank,
                        "CPQR and SVD rank agreement at scale " + scale
                                + " for secondary direction " + secondaryDirection);
            }
        }
    }

    @Test
    void vectorResidualDiagnosticMatchesExplicitResidualAfterColumnPivoting() {
        Matrix a = Matrix.of(new double[][]{
                {1.0, 100.0, 2.0},
                {2.0, 201.0, -1.0},
                {3.0, 298.0, 4.0},
                {4.0, 405.0, 1.0},
                {5.0, 497.0, -2.0}
        });
        Vector rightHandSide = Vector.of(1.0, -2.0, 4.0, 3.0, 8.0);
        PivotedQRDecomposition decomposition = PivotedQRDecomposition.factor(a);

        LeastSquaresResult result = decomposition.solveLeastSquaresWithDiagnostics(rightHandSide);
        double explicitResidual = a.multiply(result.solution()).subtract(rightHandSide).norm2();

        assertEquals(1, decomposition.permutation()[0],
                "fixture must exercise nontrivial column pivoting");
        assertEquals(explicitResidual, result.residualNorm(),
                Math.max(1.0e-12, explicitResidual * 1.0e-10));
        assertEquals(decomposition.rank(), result.rank());
        assertTrue(result.diagonalConditionEstimate() >= 1.0);
    }

    @Test
    void multipleRightHandSideResidualDiagnosticsMatchExplicitResidualsAfterPivoting() {
        Matrix a = Matrix.of(new double[][]{
                {1.0, 100.0, 2.0},
                {2.0, 201.0, -1.0},
                {3.0, 298.0, 4.0},
                {4.0, 405.0, 1.0},
                {5.0, 497.0, -2.0}
        });
        Matrix rightHandSides = Matrix.of(new double[][]{
                {1.0, 2.0},
                {-2.0, 1.0},
                {4.0, -3.0},
                {3.0, 5.0},
                {8.0, -1.0}
        });

        LeastSquaresMatrixResult result = PivotedQRDecomposition.factor(a)
                .solveLeastSquaresWithDiagnostics(rightHandSides);
        Matrix reconstructed = a.multiply(result.solution());
        double[] residualNorms = result.residualNorms();

        assertEquals(1, PivotedQRDecomposition.factor(a).permutation()[0],
                "fixture must exercise nontrivial column pivoting");
        assertEquals(rightHandSides.columns(), residualNorms.length);
        for (int column = 0; column < rightHandSides.columns(); column++) {
            double explicitResidual = 0.0;
            for (int row = 0; row < rightHandSides.rows(); row++) {
                explicitResidual = Math.hypot(explicitResidual,
                        reconstructed.get(row, column) - rightHandSides.get(row, column));
            }
            assertEquals(explicitResidual, residualNorms[column],
                    Math.max(1.0e-12, explicitResidual * 1.0e-10),
                    "residual norm for right-hand-side column " + column);
        }
        assertEquals(3, result.rank());
        assertTrue(result.diagonalConditionEstimate() >= 1.0);
    }

    private static Matrix nearRankBoundaryMatrix(double scale, double secondaryDirection) {
        return Matrix.of(new double[][]{
                {scale, 0.0, 0.0},
                {0.0, scale * secondaryDirection, 0.0},
                {0.0, 0.0, 0.0},
                {0.0, 0.0, 0.0}
        });
    }

    private static Matrix scale(Matrix matrix, double scalar) {
        double[][] values = matrix.toArray();
        for (int row = 0; row < values.length; row++)
            for (int column = 0; column < values[row].length; column++)
                values[row][column] *= scalar;
        return Matrix.of(values);
    }

    @Test
    void pivotsAndEstimatesRankAcrossWidelySeparatedColumnScales() {
        Matrix matrix = Matrix.of(new double[][]{
                {1.0e140, 0.0, 0.0},
                {0.0, 1.0e150, 0.0},
                {0.0, 0.0, 1.0e-150},
                {0.0, 0.0, 0.0}
        });
        Tolerance tolerance = Tolerance.relativeOnly(1.0e-12);

        PivotedQRDecomposition decomposition = PivotedQRDecomposition.factor(matrix, tolerance);

        assertEquals(2, decomposition.rank());
        assertArrayEquals(new int[]{1, 0, 2}, decomposition.permutation());
        assertEquals(1.0e10, decomposition.diagonalConditionEstimate(), 1.0e-5);

        Matrix q = decomposition.q();
        Matrix r = decomposition.r();
        int[] permutation = decomposition.permutation();
        for (int row = 0; row < matrix.rows(); row++) {
            for (int column = 0; column < matrix.columns(); column++) {
                double reconstructed = 0.0;
                for (int k = 0; k < matrix.columns(); k++) {
                    reconstructed = Math.fma(q.get(row, k), r.get(k, column), reconstructed);
                }
                double expected = matrix.get(row, permutation[column]);
                if (expected == 0.0) {
                    assertEquals(0.0, reconstructed, 1.0e-12);
                } else {
                    assertEquals(expected / 1.0e150, reconstructed / 1.0e150, 1.0e-12);
                }
            }
        }
    }


    @Test
    void agreesWithSvdForNearlyDependentColumnsAcrossScales() {
        Tolerance tolerance = Tolerance.relativeOnly(1.0e-10);
        for (double scale : new double[]{1.0e-100, 1.0, 1.0e100}) {
            for (double separation : new double[]{1.0e-6, 1.0e-14}) {
                Matrix matrix = nearlyDependentColumns(scale, separation);
                PivotedQRDecomposition qr = PivotedQRDecomposition.factor(matrix, tolerance);
                SingularValueDecomposition svd = SingularValueDecomposition.factor(matrix, tolerance);
                int expectedRank = separation > 1.0e-10 ? 3 : 2;

                assertEquals(expectedRank, qr.rank(),
                        "CPQR rank for separation " + separation + " at scale " + scale);
                assertEquals(expectedRank, svd.rank(),
                        "SVD rank for separation " + separation + " at scale " + scale);
                assertEquals(svd.rank(), qr.rank(),
                        "CPQR/SVD rank agreement for separation " + separation + " at scale " + scale);
            }
        }
    }

    private static Matrix nearlyDependentColumns(double scale, double separation) {
        // u, v and w are mutually orthogonal. The second column approaches
        // the first as separation decreases, while the third remains independent.
        double[][] values = new double[4][3];
        double[] u = {1.0, 1.0, 1.0, 1.0};
        double[] v = {1.0, -1.0, 1.0, -1.0};
        double[] w = {1.0, 1.0, -1.0, -1.0};
        for (int row = 0; row < 4; row++) {
            values[row][0] = scale * u[row];
            values[row][1] = scale * (u[row] + separation * v[row]);
            values[row][2] = scale * w[row];
        }
        return Matrix.of(values);
    }

    @Test
    void exposesRetainedPivotMagnitudeRange() {
        Matrix matrix = Matrix.of(new double[][]{
                {1.0e6, 0.0},
                {0.0, 1.0},
                {0.0, 0.0}
        });
        PivotedQRDecomposition decomposition = PivotedQRDecomposition.factor(
                matrix, Tolerance.relativeOnly(1.0e-12));

        assertEquals(1.0e6, decomposition.largestRetainedDiagonalMagnitude(), 1.0e-9);
        assertEquals(1.0, decomposition.smallestRetainedDiagonalMagnitude(), 1.0e-12);
        assertEquals(1.0e6, decomposition.diagonalConditionEstimate(), 1.0e-6);
    }

    @Test
    void retainedPivotMagnitudesHaveDefinedZeroRankValues() {
        PivotedQRDecomposition decomposition = PivotedQRDecomposition.factor(
                Matrix.of(new double[][]{{0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}}));

        assertEquals(0, decomposition.rank());
        assertEquals(0.0, decomposition.largestRetainedDiagonalMagnitude());
        assertEquals(0.0, decomposition.smallestRetainedDiagonalMagnitude());
        assertEquals(Double.POSITIVE_INFINITY, decomposition.diagonalConditionEstimate());
    }

    @Test
    void reportsRankBoundaryRatioForTruncatedFactorization() {
        Matrix matrix = Matrix.of(new double[][]{
                {1.0, 0.0},
                {0.0, 0.5e-6},
                {0.0, 0.0},
                {0.0, 0.0}
        });
        PivotedQRDecomposition decomposition = PivotedQRDecomposition.factor(
                matrix, Tolerance.relativeOnly(1.0e-6));

        assertEquals(1, decomposition.rank());
        assertEquals(0.5e-6, decomposition.discardedToRetainedPivotRatio(), 1.0e-12);
        assertTrue(decomposition.discardedToRetainedPivotRatio() < 1.0);
    }

    @Test
    void rankBoundaryRatioDefinesFullAndZeroRankCases() {
        PivotedQRDecomposition fullRank = PivotedQRDecomposition.factor(
                Matrix.of(new double[][]{{2.0, 0.0}, {0.0, 1.0}, {0.0, 0.0}}));
        assertEquals(0.0, fullRank.discardedToRetainedPivotRatio());

        PivotedQRDecomposition zeroRank = PivotedQRDecomposition.factor(
                Matrix.of(new double[][]{{0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}}));
        assertEquals(Double.POSITIVE_INFINITY, zeroRank.discardedToRetainedPivotRatio());
    }

}
