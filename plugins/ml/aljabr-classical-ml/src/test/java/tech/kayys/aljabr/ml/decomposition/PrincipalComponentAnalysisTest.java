package tech.kayys.aljabr.ml.decomposition;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.linalg.Matrix;

class PrincipalComponentAnalysisTest {
    @Test
    void fitsPrincipalDirectionAndExplainedVariance() {
        Matrix observations = Matrix.of(new double[][]{
                {2.0, 0.0},
                {-2.0, 0.0},
                {0.0, 1.0},
                {0.0, -1.0}
        });

        PrincipalComponentAnalysis pca = PrincipalComponentAnalysis.fit(observations, 2);

        assertEquals(0.0, pca.mean().get(0), 0.0);
        assertEquals(0.0, pca.mean().get(1), 0.0);
        assertEquals(0.8, pca.explainedVarianceRatios()[0], 1.0e-12);
        assertEquals(0.2, pca.explainedVarianceRatios()[1], 1.0e-12);
        assertEquals(1.0, pca.totalExplainedVarianceRatio(), 1.0e-12);
        assertEquals(2, pca.components().rows());
        assertEquals(2, pca.components().columns());
        assertEquals(1.0, Math.abs(pca.components().get(0, 0)), 1.0e-12);
    }

    @Test
    void canonicalizesComponentSignsAcrossBatchAndStreamingFits() {
        double[][] values = {
                {3.0, -2.0, 0.5}, {-3.0, 2.0, -0.5},
                {1.0, 1.0, -2.0}, {-1.0, -1.0, 2.0},
                {2.0, -1.0, -1.0}, {-2.0, 1.0, 1.0}
        };
        Matrix observations = Matrix.of(values);
        PrincipalComponentAnalysis batch = PrincipalComponentAnalysis.fit(observations, 3);
        PrincipalComponentAnalysis repeated = PrincipalComponentAnalysis.fit(observations, 3);
        PrincipalComponentAnalysis streaming = new StreamingPrincipalComponentAnalysis(3)
                .addAll(values).fit(3);

        assertCanonicalSigns(batch.components());
        assertCanonicalSigns(repeated.components());
        assertCanonicalSigns(streaming.components());
        for (int row = 0; row < batch.components().rows(); row++) {
            for (int component = 0; component < batch.components().columns(); component++) {
                assertEquals(batch.components().get(row, component),
                        repeated.components().get(row, component), 1.0e-12);
            }
        }
        // Distinct eigenvalues make the directions comparable up to numerical error.
        for (int component = 0; component < batch.components().columns(); component++) {
            double dot = 0.0;
            for (int feature = 0; feature < batch.components().rows(); feature++) {
                dot += batch.components().get(feature, component)
                        * streaming.components().get(feature, component);
            }
            assertTrue(dot > 0.999999);
        }
    }

    private static void assertCanonicalSigns(Matrix components) {
        for (int component = 0; component < components.columns(); component++) {
            int pivot = 0;
            for (int feature = 1; feature < components.rows(); feature++) {
                if (Math.abs(components.get(feature, component))
                        > Math.abs(components.get(pivot, component))) {
                    pivot = feature;
                }
            }
            assertTrue(components.get(pivot, component) >= 0.0,
                    "largest-magnitude loading must be non-negative");
        }
    }

    @Test
    void transformAndInverseTransformReconstructFullRankObservations() {
        Matrix observations = Matrix.of(new double[][]{
                {2.0, 0.0},
                {-2.0, 0.0},
                {0.0, 1.0},
                {0.0, -1.0}
        });
        PrincipalComponentAnalysis pca = PrincipalComponentAnalysis.fit(observations, 2);

        Matrix reconstructed = pca.inverseTransform(pca.transform(observations));

        assertMatrixClose(observations, reconstructed, 1.0e-10);
    }

    @Test
    void oneComponentProducesScoresInReducedFeatureSpace() {
        Matrix observations = Matrix.of(new double[][]{
                {2.0, 0.0},
                {-2.0, 0.0},
                {0.0, 1.0},
                {0.0, -1.0}
        });
        PrincipalComponentAnalysis pca = PrincipalComponentAnalysis.fit(observations, 1);

        Matrix scores = pca.transform(observations);
        Matrix reconstructed = pca.inverseTransform(scores);

        assertEquals(4, scores.rows());
        assertEquals(1, scores.columns());
        assertEquals(2, reconstructed.columns());
        assertTrue(pca.totalExplainedVarianceRatio() > 0.79);
        assertTrue(pca.totalExplainedVarianceRatio() < 0.81);
    }

    @Test
    void constantObservationsHaveZeroExplainedVarianceRatios() {
        Matrix observations = Matrix.of(new double[][]{
                {3.0, -4.0},
                {3.0, -4.0},
                {3.0, -4.0}
        });

        PrincipalComponentAnalysis pca = PrincipalComponentAnalysis.fit(observations, 2);

        assertEquals(0.0, pca.explainedVarianceRatios()[0], 0.0);
        assertEquals(0.0, pca.explainedVarianceRatios()[1], 0.0);
        assertEquals(0.0, pca.totalExplainedVarianceRatio(), 0.0);
        assertMatrixClose(observations, pca.inverseTransform(pca.transform(observations)), 1.0e-12);
    }

    @Test
    void rejectsInvalidComponentCountAndFeatureShapes() {
        Matrix observations = Matrix.of(new double[][]{{1.0, 2.0}, {3.0, 4.0}});

        assertThrows(IllegalArgumentException.class,
                () -> PrincipalComponentAnalysis.fit(observations, 0));
        assertThrows(IllegalArgumentException.class,
                () -> PrincipalComponentAnalysis.fit(observations, 3));
        assertThrows(IllegalArgumentException.class,
                () -> PrincipalComponentAnalysis.fit(Matrix.of(new double[][]{{1.0, 2.0}}), 1));

        PrincipalComponentAnalysis pca = PrincipalComponentAnalysis.fit(observations, 1);
        assertThrows(IllegalArgumentException.class,
                () -> pca.transform(Matrix.of(new double[][]{{1.0, 2.0, 3.0}})));
        assertThrows(IllegalArgumentException.class,
                () -> pca.inverseTransform(Matrix.of(new double[][]{{1.0, 2.0}})));
    }

    @Test
    void rejectsNonFiniteObservationsWithCoordinatesDuringFitAndTransform() {
        Matrix valid = Matrix.of(new double[][] {
                {1.0, 2.0}, {3.0, 4.0}, {5.0, 6.0}
        });
        PrincipalComponentAnalysis model = PrincipalComponentAnalysis.fit(valid, 2);

        for (double invalid : new double[] {Double.NaN, Double.POSITIVE_INFINITY,
                Double.NEGATIVE_INFINITY}) {
            Matrix invalidFit = Matrix.of(new double[][] {
                    {1.0, 2.0}, {3.0, invalid}, {5.0, 6.0}
            });
            IllegalArgumentException fitFailure = assertThrows(IllegalArgumentException.class,
                    () -> PrincipalComponentAnalysis.fit(invalidFit, 2));
            assertTrue(fitFailure.getMessage().contains("(1, 1)"));

            Matrix invalidTransform = Matrix.of(new double[][] {
                    {1.0, 2.0}, {3.0, 4.0}, {invalid, 6.0}
            });
            IllegalArgumentException transformFailure = assertThrows(IllegalArgumentException.class,
                    () -> model.transform(invalidTransform));
            assertTrue(transformFailure.getMessage().contains("(2, 0)"));
        }
    }

    @Test
    void remainsScaleInvariantForLargeAndSmallFiniteInputs() {
        for (double scale : new double[]{1.0e100, 1.0e-100}) {
            Matrix observations = Matrix.of(new double[][]{
                    {2.0 * scale, 0.0},
                    {-2.0 * scale, 0.0},
                    {0.0, scale},
                    {0.0, -scale}
            });

            PrincipalComponentAnalysis pca = PrincipalComponentAnalysis.fit(observations, 2);

            assertEquals(0.8, pca.explainedVarianceRatios()[0], 1.0e-12);
            assertEquals(0.2, pca.explainedVarianceRatios()[1], 1.0e-12);
            assertMatrixClose(observations,
                    pca.inverseTransform(pca.transform(observations)), Math.abs(scale) * 1.0e-10);
        }
    }

    @Test
    void standardizationMakesFeatureUnitsComparableAndHandlesConstantColumns() {
        Matrix observations = Matrix.of(new double[][] {
                {0.0, 0.0, 7.0}, {1.0, 1000.0, 7.0}, {2.0, 2000.0, 7.0},
                {3.0, 3000.0, 7.0}, {4.0, 4000.0, 7.0}
        });
        PrincipalComponentAnalysis model = PrincipalComponentAnalysis.fit(
                observations, 3, PrincipalComponentAnalysisOptions.standardized());
        assertEquals(1.0, model.explainedVarianceRatios()[0], 1e-12);
        assertMatrixClose(observations,
                model.inverseTransform(model.transform(observations)), 1e-9);
        assertTrue(model.standardized());
    }

    @Test
    void whiteningProducesUnitSampleVarianceAndCanBeInverted() {
        Matrix observations = Matrix.of(new double[][] {
                {2.0, 0.0}, {-2.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}
        });
        PrincipalComponentAnalysis model = PrincipalComponentAnalysis.fit(
                observations, 2, PrincipalComponentAnalysisOptions.whitened());
        Matrix scores = model.transform(observations);
        for (int column = 0; column < scores.columns(); column++) {
            double mean = 0.0;
            for (int row = 0; row < scores.rows(); row++) mean += scores.get(row, column) / scores.rows();
            double variance = 0.0;
            for (int row = 0; row < scores.rows(); row++) {
                double delta = scores.get(row, column) - mean;
                variance += delta * delta / (scores.rows() - 1.0);
            }
            assertEquals(1.0, variance, 1e-10);
        }
        assertTrue(model.whitened());
        assertMatrixClose(observations, model.inverseTransform(scores), 1e-10);
    }

    @Test
    void standardizedAndWhitenedOptionsCompose() {
        Matrix observations = Matrix.of(new double[][] {
                {0.0, 0.0}, {1.0, 100.0}, {2.0, 0.0}, {3.0, -100.0}
        });
        PrincipalComponentAnalysis model = PrincipalComponentAnalysis.fit(
                observations, 2, PrincipalComponentAnalysisOptions.standardizedAndWhitened());
        assertMatrixClose(observations,
                model.inverseTransform(model.transform(observations)), 1e-9);
    }

    @Test
    void reportsRankDeficiencyAndEffectiveConditioning() {
        Matrix observations = Matrix.of(new double[][] {
                {1.0, 2.0, 3.0}, {2.0, 4.0, 6.0}, {3.0, 6.0, 9.0},
                {4.0, 8.0, 12.0}, {5.0, 10.0, 15.0}
        });
        PrincipalComponentAnalysis model = PrincipalComponentAnalysis.fit(observations, 3);
        PrincipalComponentAnalysisDiagnostics diagnostics = model.diagnostics();

        assertEquals(1, diagnostics.numericalRank());
        assertEquals(3, diagnostics.retainedComponentCount());
        assertTrue(diagnostics.rankDeficient());
        assertEquals(Double.POSITIVE_INFINITY, diagnostics.conditionNumber());
        assertTrue(Double.isFinite(diagnostics.effectiveConditionNumber()));
        assertTrue(diagnostics.rankThreshold() >= 0.0);
    }

    @Test
    void reportsWellConditionedFullRankInput() {
        Matrix observations = Matrix.of(new double[][] {
                {1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}
        });
        PrincipalComponentAnalysisDiagnostics diagnostics =
                PrincipalComponentAnalysis.fit(observations, 2).diagnostics();

        assertEquals(2, diagnostics.numericalRank());
        assertEquals(2, diagnostics.retainedComponentCount());
        assertTrue(!diagnostics.rankDeficient());
        assertTrue(Double.isFinite(diagnostics.conditionNumber()));
        assertEquals(diagnostics.conditionNumber(), diagnostics.effectiveConditionNumber(), 1e-12);
    }

    @Test
    void selectsSmallestComponentCountForCumulativeExplainedVariance() {
        Matrix observations = Matrix.of(new double[][] {
                {2.0, 0.0}, {-2.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}
        });
        PrincipalComponentAnalysis one = PrincipalComponentAnalysis.fitForExplainedVariance(
                observations, 0.75);
        PrincipalComponentAnalysis all = PrincipalComponentAnalysis.fitForExplainedVariance(
                observations, 0.95);
        PrincipalComponentAnalysis complete = PrincipalComponentAnalysis.fitForExplainedVariance(
                observations, 1.0);

        assertEquals(1, one.components().columns());
        assertEquals(0.8, one.totalExplainedVarianceRatio(), 1e-12);
        assertEquals(2, all.components().columns());
        assertEquals(2, complete.components().columns());
        assertEquals(2, complete.componentCountForExplainedVariance(1.0));
        assertEquals(1.0, complete.cumulativeExplainedVarianceRatios()[1], 1e-12);
        assertEquals(1, complete.componentCountForExplainedVariance(0.75));
        assertEquals(2, complete.diagnostics().retainedComponentCount());
    }

    @Test
    void varianceSelectionHonorsPreprocessingAndRejectsInvalidOrZeroVarianceTargets() {
        Matrix observations = Matrix.of(new double[][] {
                {0.0, 0.0}, {1.0, 100.0}, {2.0, 0.0}, {3.0, -100.0},
                {4.0, 50.0}, {5.0, -50.0}
        });
        PrincipalComponentAnalysis standardized = PrincipalComponentAnalysis.fitForExplainedVariance(
                observations, 0.9, PrincipalComponentAnalysisOptions.standardizedAndWhitened());
        assertTrue(standardized.standardized());
        assertTrue(standardized.whitened());
        assertTrue(standardized.totalExplainedVarianceRatio() >= 0.9);
        assertMatrixClose(observations,
                standardized.inverseTransform(standardized.transform(observations)), 1e-9);

        assertThrows(IllegalArgumentException.class,
                () -> PrincipalComponentAnalysis.fitForExplainedVariance(observations, 0.0));
        assertThrows(IllegalArgumentException.class,
                () -> PrincipalComponentAnalysis.fitForExplainedVariance(observations, Double.NaN));
        Matrix constant = Matrix.of(new double[][] {{2.0, 3.0}, {2.0, 3.0}, {2.0, 3.0}});
        PrincipalComponentAnalysis zeroVariance = PrincipalComponentAnalysis.fit(constant, 2);
        assertThrows(IllegalStateException.class,
                () -> zeroVariance.componentCountForExplainedVariance(0.8));
        assertThrows(IllegalStateException.class,
                () -> PrincipalComponentAnalysis.fitForExplainedVariance(constant, 0.8));
    }

    @Test
    void doesNotClaimUnavailableExplainedVarianceFromTruncatedModels() {
        Matrix observations = Matrix.of(new double[][] {
                {2.0, 0.0}, {-2.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}
        });
        PrincipalComponentAnalysis oneComponent = PrincipalComponentAnalysis.fit(observations, 1);
        assertEquals(1, oneComponent.componentCountForExplainedVariance(0.75));
        assertThrows(IllegalStateException.class,
                () -> oneComponent.componentCountForExplainedVariance(0.95));
        assertThrows(IllegalStateException.class,
                () -> oneComponent.componentCountForExplainedVariance(1.0));

        PrincipalComponentAnalysis twoComponents = PrincipalComponentAnalysis.fit(observations, 2);
        assertEquals(2, twoComponents.componentCountForExplainedVariance(1.0));
    }

    @Test
    void inverseTransformRejectsNonFiniteScoresWithCoordinates() {
        Matrix observations = Matrix.of(new double[][] {
                {2.0, 0.0}, {-2.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}
        });
        PrincipalComponentAnalysis model = PrincipalComponentAnalysis.fit(observations, 2);

        for (double invalid : new double[] {
                Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY
        }) {
            Matrix invalidScores = Matrix.of(new double[][] {
                    {0.0, 0.0}, {1.0, invalid}
            });
            IllegalArgumentException failure = assertThrows(IllegalArgumentException.class,
                    () -> model.inverseTransform(invalidScores));
            assertTrue(failure.getMessage().contains("scores must be finite"));
            assertTrue(failure.getMessage().contains("(1, 1)"));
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
