package tech.kayys.aljabr.linalg;

import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class SingularValueDecompositionTest {
    @Test void reconstructsTallMatrixAndReturnsOrthonormalVectors() {
        Matrix a = Matrix.of(new double[][]{{3, 1}, {1, 3}, {1, 1}});
        SingularValueDecomposition svd = SingularValueDecomposition.factor(a);
        double[] s = svd.singularValues();
        assertTrue(s[0] >= s[1]);
        Matrix reconstructed = svd.u().multiply(Matrix.of(new double[][]{{s[0], 0}, {0, s[1]}}))
                .multiply(svd.v().transpose());
        assertMatrixClose(a, reconstructed, 1e-9);
        assertMatrixClose(Matrix.identity(2), svd.u().transpose().multiply(svd.u()), 1e-9);
        assertMatrixClose(Matrix.identity(2), svd.v().transpose().multiply(svd.v()), 1e-9);
    }

    @Test void supportsWideMatrices() {
        Matrix a = Matrix.of(new double[][]{{1, 2, 3}, {4, 5, 6}});
        SingularValueDecomposition svd = SingularValueDecomposition.factor(a);
        double[] s = svd.singularValues();
        Matrix diagonal = Matrix.of(new double[][]{{s[0], 0}, {0, s[1]}});
        Matrix reconstructed = svd.u().multiply(diagonal).multiply(svd.v().transpose());
        assertMatrixClose(a, reconstructed, 1e-9);
        assertEquals(2, svd.u().rows());
        assertEquals(2, svd.u().columns());
        assertEquals(3, svd.v().rows());
        assertEquals(2, svd.v().columns());
    }

    @Test void computesRankAndMinimumNormSolutionForRankDeficientMatrix() {
        Matrix a = Matrix.of(new double[][]{{1, 2}, {2, 4}, {3, 6}});
        SingularValueDecomposition svd = SingularValueDecomposition.factor(a);
        assertEquals(1, svd.rank());
        assertMatrixClose(Matrix.identity(2), svd.u().transpose().multiply(svd.u()), 1e-9);
        assertMatrixClose(Matrix.identity(2), svd.v().transpose().multiply(svd.v()), 1e-9);
        Vector x = svd.solve(Vector.of(1, 2, 3));
        Vector residual = a.multiply(x).subtract(Vector.of(1, 2, 3));
        assertTrue(residual.norm2() < 1e-9);
        assertEquals(0.2, x.get(0), 1e-8);
        assertEquals(0.4, x.get(1), 1e-8);
    }

    @Test void remainsStableAcrossVeryLargeAndSmallFiniteScales() {
        Matrix base = Matrix.of(new double[][]{{3, 1}, {1, 3}, {1, 1}});
        SingularValueDecomposition reference = SingularValueDecomposition.factor(base);
        double[] expectedSingularValues = reference.singularValues();

        for (double scale : new double[]{1.0e200, 1.0e-200}) {
            double[][] scaledValues = base.toArray();
            for (int row = 0; row < scaledValues.length; row++)
                for (int column = 0; column < scaledValues[row].length; column++)
                    scaledValues[row][column] *= scale;
            Matrix scaled = Matrix.of(scaledValues);

            SingularValueDecomposition decomposition = SingularValueDecomposition.factor(scaled);
            double[] actualSingularValues = decomposition.singularValues();
            assertEquals(2, decomposition.rank());
            for (int i = 0; i < expectedSingularValues.length; i++)
                assertEquals(expectedSingularValues[i], actualSingularValues[i] / scale, 1.0e-9);

            Matrix diagonal = Matrix.of(new double[][]{
                    {actualSingularValues[0], 0}, {0, actualSingularValues[1]}});
            Matrix reconstructed = decomposition.u().multiply(diagonal)
                    .multiply(decomposition.v().transpose());
            for (int row = 0; row < base.rows(); row++)
                for (int column = 0; column < base.columns(); column++)
                    assertEquals(base.get(row, column), reconstructed.get(row, column) / scale, 1.0e-9);

            assertMatrixClose(Matrix.identity(2),
                    decomposition.u().transpose().multiply(decomposition.u()), 1.0e-9);
            assertMatrixClose(Matrix.identity(2),
                    decomposition.v().transpose().multiply(decomposition.v()), 1.0e-9);
        }
    }

    @Test void preservesLeftVectorNormalizationWhenSingularValuesUnderflow() {
        Matrix tiny = Matrix.of(new double[][]{{1.0e-300, 0.0}, {0.0, 1.0e-300}, {0.0, 0.0}});
        SingularValueDecomposition svd = SingularValueDecomposition.factor(tiny);
        assertMatrixClose(Matrix.identity(2), svd.u().transpose().multiply(svd.u()), 1.0e-12);
    }

    @Test void handlesRepeatedSingularValuesWithoutLosingOrthogonality() {
        Matrix a = Matrix.of(new double[][]{
                {3.0, 0.0, 0.0},
                {0.0, 3.0, 0.0},
                {0.0, 0.0, 0.75},
                {0.0, 0.0, 0.0}
        });

        SingularValueDecomposition svd = SingularValueDecomposition.factor(a);
        double[] singular = svd.singularValues();
        assertEquals(3.0, singular[0], 1.0e-12);
        assertEquals(3.0, singular[1], 1.0e-12);
        assertEquals(0.75, singular[2], 1.0e-12);

        Matrix diagonal = Matrix.of(new double[][]{
                {singular[0], 0.0, 0.0},
                {0.0, singular[1], 0.0},
                {0.0, 0.0, singular[2]}
        });
        Matrix reconstructed = svd.u().multiply(diagonal).multiply(svd.v().transpose());
        assertMatrixClose(a, reconstructed, 1.0e-12);
        assertMatrixClose(Matrix.identity(3), svd.u().transpose().multiply(svd.u()), 1.0e-12);
        assertMatrixClose(Matrix.identity(3), svd.v().transpose().multiply(svd.v()), 1.0e-12);
    }

    @Test void preservesRepresentableSmallSingularDirections() {
        Matrix a = Matrix.of(new double[][]{
                {1.0, 0.0, 0.0},
                {0.0, 1.0e-8, 0.0},
                {0.0, 0.0, 1.0e-13},
                {0.0, 0.0, 0.0}
        });

        SingularValueDecomposition svd = SingularValueDecomposition.factor(a);
        double[] singular = svd.singularValues();
        assertEquals(1.0, singular[0], 1.0e-14);
        assertEquals(1.0e-8, singular[1], 1.0e-20);
        assertEquals(1.0e-13, singular[2], 1.0e-25);

        Matrix diagonal = Matrix.of(new double[][]{
                {singular[0], 0.0, 0.0},
                {0.0, singular[1], 0.0},
                {0.0, 0.0, singular[2]}
        });
        Matrix reconstructed = svd.u().multiply(diagonal).multiply(svd.v().transpose());
        assertEquals(1.0, reconstructed.get(0, 0), 1.0e-14);
        assertEquals(1.0e-8, reconstructed.get(1, 1), 1.0e-20);
        assertEquals(1.0e-13, reconstructed.get(2, 2), 1.0e-25);
        assertMatrixClose(Matrix.identity(3), svd.u().transpose().multiply(svd.u()), 1.0e-12);
        assertMatrixClose(Matrix.identity(3), svd.v().transpose().multiply(svd.v()), 1.0e-12);
    }

    @Test void recoversPrescribedSpectrumFromDenseOrthogonalFactors() {
        double[][] orthogonal = {
                {0.8, -0.36, 0.48},
                {0.6, 0.48, -0.64},
                {0.0, 0.8, 0.6}
        };
        double[][] left = {
                {orthogonal[0][0], orthogonal[0][1], orthogonal[0][2]},
                {orthogonal[1][0], orthogonal[1][1], orthogonal[1][2]},
                {orthogonal[2][0], orthogonal[2][1], orthogonal[2][2]},
                {0.0, 0.0, 0.0}
        };
        Matrix q = Matrix.of(left);
        Matrix p = Matrix.of(orthogonal);
        double[] expected = {1.0, 1.0e-4, 1.0e-8};
        Matrix a = q.multiply(Matrix.of(new double[][]{
                {expected[0], 0.0, 0.0},
                {0.0, expected[1], 0.0},
                {0.0, 0.0, expected[2]}
        })).multiply(p.transpose());

        SingularValueDecomposition svd = SingularValueDecomposition.factor(a);
        double[] actual = svd.singularValues();
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i], actual[i], expected[i] * 1.0e-6 + 1.0e-14);
        }
        assertEquals(3, svd.rank());
        assertMatrixClose(Matrix.identity(3), svd.u().transpose().multiply(svd.u()), 1.0e-10);
        assertMatrixClose(Matrix.identity(3), svd.v().transpose().multiply(svd.v()), 1.0e-10);

        Matrix diagonal = Matrix.of(new double[][]{
                {actual[0], 0.0, 0.0},
                {0.0, actual[1], 0.0},
                {0.0, 0.0, actual[2]}
        });
        assertMatrixClose(a, svd.u().multiply(diagonal).multiply(svd.v().transpose()), 1.0e-10);
    }

    @Test void detectsRankDeficiencyAfterDenseOrthogonalTransformations() {
        double[][] orthogonal = {
                {0.8, -0.36, 0.48},
                {0.6, 0.48, -0.64},
                {0.0, 0.8, 0.6}
        };
        Matrix rotation = Matrix.of(orthogonal);
        Matrix a = rotation.multiply(Matrix.of(new double[][]{
                {1.0, 0.0, 0.0},
                {0.0, 0.5, 0.0},
                {0.0, 0.0, 0.0}
        })).multiply(rotation.transpose());

        SingularValueDecomposition svd = SingularValueDecomposition.factor(a);
        double[] singular = svd.singularValues();
        assertEquals(1.0, singular[0], 1.0e-10);
        assertEquals(0.5, singular[1], 1.0e-10);
        assertTrue(singular[2] < 1.0e-12);
        assertEquals(2, svd.rank());
        assertMatrixClose(Matrix.identity(3), svd.u().transpose().multiply(svd.u()), 1.0e-10);
        assertMatrixClose(Matrix.identity(3), svd.v().transpose().multiply(svd.v()), 1.0e-10);
    }

    @Test void exposesJacobiConvergenceDiagnostics() {
        Matrix a = Matrix.of(new double[][]{
                {3.0, 0.0, 0.0},
                {0.0, 3.0, 0.0},
                {0.0, 0.0, 0.75},
                {0.0, 0.0, 0.0}
        });
        SingularValueDecomposition svd = SingularValueDecomposition.factor(a);

        assertTrue(svd.sweeps() > 0);
        assertTrue(svd.sweeps() <= 100);
        assertTrue(Double.isFinite(svd.finalMaxCorrelation()));
        assertTrue(svd.finalMaxCorrelation() >= 0.0);
        assertTrue(svd.finalMaxCorrelation() <= svd.convergenceTolerance());
        assertTrue(svd.convergenceTolerance() > 0.0);
    }

    @Test void preservesConvergenceDiagnosticsForWideMatrices() {
        Matrix a = Matrix.of(new double[][]{{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}});
        SingularValueDecomposition direct = SingularValueDecomposition.factor(a);
        SingularValueDecomposition transposed = SingularValueDecomposition.factor(a.transpose());

        assertEquals(transposed.sweeps(), direct.sweeps());
        assertEquals(transposed.finalMaxCorrelation(), direct.finalMaxCorrelation(), 0.0);
        assertEquals(transposed.convergenceTolerance(), direct.convergenceTolerance(), 0.0);
    }

    @Test void reportsNoJacobiSweepsForSingleColumnMatrix() {
        SingularValueDecomposition svd = SingularValueDecomposition.factor(
                Matrix.of(new double[][]{{3.0}, {4.0}, {0.0}}));
        assertEquals(0, svd.sweeps());
        assertEquals(0.0, svd.finalMaxCorrelation(), 0.0);
        assertEquals(Math.max(1.0e-15, tech.kayys.aljabr.numerics.NumericalPrecision.FLOAT64
                .defaultFactorizationTolerance().relative()), svd.convergenceTolerance(), 0.0);
    }

    @Test void materializesMoorePenroseInverseForTallFullRankMatrix() {
        Matrix a = Matrix.of(new double[][]{{1.0, 0.0}, {0.0, 2.0}, {1.0, 1.0}});
        SingularValueDecomposition svd = SingularValueDecomposition.factor(a);
        Matrix inverse = svd.pseudoInverse();

        assertEquals(2, inverse.rows());
        assertEquals(3, inverse.columns());
        assertMatrixClose(Matrix.identity(2), inverse.multiply(a), 1.0e-9);
        assertMatrixClose(a, a.multiply(inverse).multiply(a), 1.0e-9);
        assertMatrixClose(inverse, svd.pseudoInverse(), 0.0);
        assertMatrixClose(svd.solve(Matrix.identity(3)), inverse, 1.0e-9);
    }

    @Test void materializesMoorePenroseInverseForWideFullRowRankMatrix() {
        Matrix a = Matrix.of(new double[][]{{1.0, 0.0, 1.0}, {0.0, 1.0, 1.0}});
        Matrix inverse = SingularValueDecomposition.factor(a).pseudoInverse();

        assertEquals(3, inverse.rows());
        assertEquals(2, inverse.columns());
        assertMatrixClose(a.multiply(inverse), Matrix.identity(2), 1.0e-9);
        assertMatrixClose(inverse.multiply(a).multiply(inverse), inverse, 1.0e-9);
        assertMatrixClose(a, a.multiply(inverse).multiply(a), 1.0e-9);
    }

    @Test void materializesMoorePenroseInverseForRankDeficientMatrix() {
        Matrix a = Matrix.of(new double[][]{{1.0, 2.0}, {2.0, 4.0}, {3.0, 6.0}});
        Matrix inverse = SingularValueDecomposition.factor(a).pseudoInverse();

        assertEquals(2, inverse.rows());
        assertEquals(3, inverse.columns());
        assertMatrixClose(a, a.multiply(inverse).multiply(a), 1.0e-9);
        assertMatrixClose(inverse, inverse.multiply(a).multiply(inverse), 1.0e-9);
        assertMatrixClose(a.multiply(inverse),
                a.multiply(inverse).transpose(), 1.0e-9);
        assertMatrixClose(inverse.multiply(a),
                inverse.multiply(a).transpose(), 1.0e-9);
    }

    @Test void zeroMatrixHasZeroPseudoinverse() {
        Matrix zero = Matrix.of(new double[][]{{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}});
        Matrix inverse = SingularValueDecomposition.factor(zero).pseudoInverse();
        assertEquals(3, inverse.rows());
        assertEquals(2, inverse.columns());
        assertMatrixClose(Matrix.of(new double[][]{{0.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}}),
                inverse, 0.0);
    }

    @Test void preservesClusteredSingularSpectrumAfterDenseRotations() {
        double[][] orthogonal = {
                {0.8, -0.36, 0.48},
                {0.6, 0.48, -0.64},
                {0.0, 0.8, 0.6}
        };
        Matrix q = Matrix.of(orthogonal);
        Matrix left = Matrix.of(new double[][]{
                {0.8, -0.36, 0.48},
                {0.6, 0.48, -0.64},
                {0.0, 0.8, 0.6},
                {0.0, 0.0, 0.0}
        });
        double[] expected = {1.0 + 1.0e-10, 1.0, 1.0 - 1.0e-10};
        Matrix diagonal = Matrix.of(new double[][]{
                {expected[0], 0.0, 0.0},
                {0.0, expected[1], 0.0},
                {0.0, 0.0, expected[2]}
        });
        Matrix a = left.multiply(diagonal).multiply(q.transpose());

        SingularValueDecomposition svd = SingularValueDecomposition.factor(a);
        double[] actual = svd.singularValues();
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i], actual[i], 2.0e-10);
        }

        Matrix reconstructed = svd.u().multiply(Matrix.of(new double[][]{
                {actual[0], 0.0, 0.0},
                {0.0, actual[1], 0.0},
                {0.0, 0.0, actual[2]}
        })).multiply(svd.v().transpose());
        assertMatrixClose(a, reconstructed, 1.0e-10);
        assertMatrixClose(Matrix.identity(3), svd.u().transpose().multiply(svd.u()), 1.0e-10);
        assertMatrixClose(Matrix.identity(3), svd.v().transpose().multiply(svd.v()), 1.0e-10);
    }

    @Test void rejectsNonFiniteEntriesWithOriginalMatrixCoordinates() {
        Matrix nan = Matrix.of(new double[][]{{1.0, Double.NaN}, {2.0, 3.0}});
        IllegalArgumentException nanError = assertThrows(IllegalArgumentException.class,
                () -> SingularValueDecomposition.factor(nan));
        assertTrue(nanError.getMessage().contains("NaN"));
        assertTrue(nanError.getMessage().contains("(0, 1)"));

        Matrix positiveInfinity = Matrix.of(new double[][]{{1.0}, {Double.POSITIVE_INFINITY}});
        IllegalArgumentException positiveInfinityError = assertThrows(IllegalArgumentException.class,
                () -> SingularValueDecomposition.factor(positiveInfinity));
        assertTrue(positiveInfinityError.getMessage().contains("Infinity"));
        assertTrue(positiveInfinityError.getMessage().contains("(1, 0)"));

        Matrix negativeInfinity = Matrix.of(new double[][]{{Double.NEGATIVE_INFINITY, 1.0}});
        IllegalArgumentException negativeInfinityError = assertThrows(IllegalArgumentException.class,
                () -> SingularValueDecomposition.factor(negativeInfinity));
        assertTrue(negativeInfinityError.getMessage().contains("-Infinity"));
        assertTrue(negativeInfinityError.getMessage().contains("(0, 0)"));
    }

    @Test void reportsNonFiniteWideMatrixCoordinatesBeforeTranspose() {
        Matrix wide = Matrix.of(new double[][]{
                {1.0, 2.0, 3.0},
                {4.0, Double.NaN, 6.0}
        });

        IllegalArgumentException error = assertThrows(IllegalArgumentException.class,
                () -> SingularValueDecomposition.factor(wide));

        assertTrue(error.getMessage().contains("(1, 1)"));
    }

    @Test void rejectsNullMatrixAndToleranceArguments() {
        assertThrows(NullPointerException.class,
                () -> SingularValueDecomposition.factor(null));
        assertThrows(NullPointerException.class,
                () -> SingularValueDecomposition.factor(
                        Matrix.of(new double[][]{{1.0}}), null));
    }

    private static void assertMatrixClose(Matrix expected, Matrix actual, double tolerance) {
        assertEquals(expected.rows(), actual.rows());
        assertEquals(expected.columns(), actual.columns());
        for (int i = 0; i < expected.rows(); i++)
            for (int j = 0; j < expected.columns(); j++)
                assertEquals(expected.get(i, j), actual.get(i, j), tolerance,
                        "mismatch at (" + i + ", " + j + ")");
    }
    @Test void retainsRankForWellConditionedSmallScaleMatrix() {
        Matrix a = Matrix.of(new double[][]{{3e-15, 1e-15}, {1e-15, 3e-15}, {1e-15, 1e-15}});
        SingularValueDecomposition svd = SingularValueDecomposition.factor(a);
        assertEquals(2, svd.rank());
        Matrix diagonal = Matrix.of(new double[][]{{svd.singularValues()[0], 0},
                {0, svd.singularValues()[1]}});
        assertMatrixClose(a, svd.u().multiply(diagonal).multiply(svd.v().transpose()), 1e-24);
    }


    @Test void completesNumericallyNegligibleSingularDirectionsForTallAndWideMatrices() {
        Matrix tall = Matrix.of(new double[][]{
                {1.0, 0.0}, {0.0, 1.0e-14}, {0.0, 0.0}});
        SingularValueDecomposition tallSvd =
                SingularValueDecomposition.factor(tall, tech.kayys.aljabr.numerics.Tolerance.relativeOnly(1.0e-12));
        assertEquals(1, tallSvd.rank());
        assertMatrixClose(Matrix.identity(2),
                tallSvd.u().transpose().multiply(tallSvd.u()), 1.0e-12);
        assertMatrixClose(Matrix.identity(2),
                tallSvd.v().transpose().multiply(tallSvd.v()), 1.0e-12);

        Matrix wide = Matrix.of(new double[][]{
                {1.0, 0.0, 0.0}, {0.0, 1.0e-14, 0.0}});
        SingularValueDecomposition wideSvd =
                SingularValueDecomposition.factor(wide, tech.kayys.aljabr.numerics.Tolerance.relativeOnly(1.0e-12));
        assertEquals(1, wideSvd.rank());
        assertMatrixClose(Matrix.identity(2),
                wideSvd.u().transpose().multiply(wideSvd.u()), 1.0e-12);
        assertMatrixClose(Matrix.identity(2),
                wideSvd.v().transpose().multiply(wideSvd.v()), 1.0e-12);
    }

    @Test void zeroMatrixStillProducesOrthonormalThinLeftSingularVectors() {
        Matrix zero = Matrix.of(new double[][]{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}});
        SingularValueDecomposition svd = SingularValueDecomposition.factor(zero);
        assertEquals(0, svd.rank());
        assertMatrixClose(Matrix.identity(3), svd.u().transpose().multiply(svd.u()), 1e-12);
        assertMatrixClose(Matrix.identity(3), svd.v().transpose().multiply(svd.v()), 1e-12);
        assertMatrixClose(zero, svd.u().multiply(Matrix.of(new double[][]{
                {0, 0, 0}, {0, 0, 0}, {0, 0, 0}})).multiply(svd.v().transpose()), 0.0);
    }


    @Test void seededRectangularMatricesReconstructWithOrthonormalFactors() {
        java.util.Random random = new java.util.Random(0x535644L);
        int rows = 7, columns = 4;
        double[][] values = new double[rows][columns];
        for (int row = 0; row < rows; row++)
            for (int column = 0; column < columns; column++)
                values[row][column] = random.nextDouble() - 0.5;
        Matrix a = Matrix.of(values);
        SingularValueDecomposition svd = SingularValueDecomposition.factor(a);
        double[] singular = svd.singularValues();
        double[][] diagonalValues = new double[columns][columns];
        for (int i = 0; i < columns; i++) diagonalValues[i][i] = singular[i];
        Matrix reconstructed = svd.u().multiply(Matrix.of(diagonalValues)).multiply(svd.v().transpose());
        assertMatrixClose(a, reconstructed, 1e-9);
        assertMatrixClose(Matrix.identity(columns), svd.u().transpose().multiply(svd.u()), 1e-9);
        assertMatrixClose(Matrix.identity(columns), svd.v().transpose().multiply(svd.v()), 1e-9);
    }

    @Test void solvesMultipleRightHandSidesWithRankDeficientMinimumNormSolutions() {
        Matrix a = Matrix.of(new double[][]{{1, 2}, {2, 4}, {3, 6}});
        Matrix b = Matrix.of(new double[][]{{1, 0}, {2, 0}, {3, 1}});
        SvdLeastSquaresMatrixResult result = SingularValueDecomposition.factor(a).solveWithDiagnostics(b);

        assertEquals(2, result.solution().rows());
        assertEquals(2, result.solution().columns());
        assertEquals(1, result.rank());
        assertEquals(1.0, result.conditionEstimate(), 1.0e-9);
        assertEquals(0.2, result.solution().get(0, 0), 1.0e-8);
        assertEquals(0.4, result.solution().get(1, 0), 1.0e-8);
        assertEquals(3.0 / 70.0, result.solution().get(0, 1), 1.0e-8);
        assertEquals(6.0 / 70.0, result.solution().get(1, 1), 1.0e-8);
        double[] residuals = result.residualNorms();
        assertEquals(0.0, residuals[0], 1.0e-8);
        assertEquals(Math.sqrt(5.0 / 14.0), residuals[1], 1.0e-8);

        residuals[0] = 99.0;
        assertEquals(0.0, result.residualNorms()[0], 1.0e-8);
    }

    @Test void solvesWideMultipleRightHandSidesWithMinimumNormSolutions() {
        Matrix a = Matrix.of(new double[][]{{1, 0, 1}, {0, 1, 1}});
        Matrix b = Matrix.of(new double[][]{{2, 1}, {3, -1}});
        SvdLeastSquaresMatrixResult result = SingularValueDecomposition.factor(a).solveWithDiagnostics(b);

        assertEquals(3, result.solution().rows());
        assertEquals(2, result.solution().columns());
        assertEquals(2, result.rank());
        assertMatrixClose(b, a.multiply(result.solution()), 1.0e-9);
        assertEquals(0.0, result.residualNorms()[0], 1.0e-9);
        assertEquals(0.0, result.residualNorms()[1], 1.0e-9);
        assertMatrixClose(result.solution(),
                SingularValueDecomposition.factor(a).solve(b), 0.0);
    }

    @Test void rejectsMultipleRightHandSidesWithIncorrectRowCount() {
        SingularValueDecomposition svd = SingularValueDecomposition.factor(
                Matrix.of(new double[][]{{1, 0}, {0, 1}, {1, 1}}));
        assertThrows(IllegalArgumentException.class,
                () -> svd.solve(Matrix.of(new double[][]{{1}, {2}})));
    }


    @Test void exposesRankThresholdAndSpectralConditionDiagnostics() {
        Matrix fullRank = Matrix.of(new double[][]{
                {4.0, 0.0}, {0.0, 2.0}, {0.0, 0.0}
        });
        SingularValueDecomposition full = SingularValueDecomposition.factor(
                fullRank, tech.kayys.aljabr.numerics.Tolerance.relativeOnly(1.0e-12));
        assertEquals(2, full.rank());
        assertTrue(full.isFullRank());
        assertEquals(4.0e-12, full.rankThreshold(), 1.0e-24);
        assertEquals(4.0, full.largestRetainedSingularValue(), 1.0e-12);
        assertEquals(2.0, full.smallestRetainedSingularValue(), 1.0e-12);
        assertEquals(2.0, full.conditionNumber(), 1.0e-12);
        assertEquals(2.0, full.effectiveConditionNumber(), 1.0e-12);
        assertEquals(0, full.nullity());

        Matrix rankDeficient = Matrix.of(new double[][]{
                {4.0, 0.0}, {0.0, 1.0e-14}, {0.0, 0.0}
        });
        SingularValueDecomposition deficient = SingularValueDecomposition.factor(
                rankDeficient, tech.kayys.aljabr.numerics.Tolerance.relativeOnly(1.0e-12));
        assertEquals(1, deficient.rank());
        assertFalse(deficient.isFullRank());
        assertEquals(1, deficient.nullity());
        assertTrue(Double.isInfinite(deficient.conditionNumber()));
        assertEquals(4.0, deficient.largestRetainedSingularValue(), 1.0e-12);
        assertEquals(4.0, deficient.smallestRetainedSingularValue(), 1.0e-12);
        assertEquals(1.0, deficient.effectiveConditionNumber(), 1.0e-12);
    }

    @Test void zeroSpectrumReportsInfiniteConditionAndFullRightNullity() {
        SingularValueDecomposition zero = SingularValueDecomposition.factor(
                Matrix.of(new double[][]{{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}}));
        assertEquals(0, zero.rank());
        assertEquals(3, zero.nullity());
        assertFalse(zero.isFullRank());
        assertTrue(Double.isInfinite(zero.conditionNumber()));
        assertEquals(0.0, zero.largestRetainedSingularValue());
        assertEquals(0.0, zero.smallestRetainedSingularValue());
        assertTrue(Double.isInfinite(zero.effectiveConditionNumber()));
    }

}
