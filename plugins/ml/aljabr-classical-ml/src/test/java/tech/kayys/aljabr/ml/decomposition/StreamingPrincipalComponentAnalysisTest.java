package tech.kayys.aljabr.ml.decomposition;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.linalg.Matrix;

class StreamingPrincipalComponentAnalysisTest {
    @Test
    void matchesBatchPcaAndReconstructsWithAllComponents() {
        double[][] values = {
                {2.0, 0.0}, {-2.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}
        };
        Matrix observations = Matrix.of(values);
        PrincipalComponentAnalysis batch = PrincipalComponentAnalysis.fit(observations, 2);
        PrincipalComponentAnalysis streaming = new StreamingPrincipalComponentAnalysis(2)
                .addAll(values)
                .fit(2);

        assertEquals(batch.mean().get(0), streaming.mean().get(0), 1e-12);
        assertEquals(batch.mean().get(1), streaming.mean().get(1), 1e-12);
        for (int i = 0; i < 2; i++) {
            assertEquals(batch.explainedVarianceRatios()[i],
                    streaming.explainedVarianceRatios()[i], 1e-12);
            assertEquals(batch.singularValues()[i], streaming.singularValues()[i], 1e-12);
        }
        assertMatrixClose(observations,
                streaming.inverseTransform(streaming.transform(observations)), 1e-10);
    }

    @Test
    void mergesWorkerLocalStreamsWithoutRetainingObservations() {
        double[][] values = {
                {1.0, 4.0, 2.0}, {2.0, 3.0, 1.0}, {3.0, 2.0, 4.0},
                {4.0, 1.0, 3.0}, {5.0, 0.0, 5.0}, {6.0, -1.0, 0.0}
        };
        StreamingPrincipalComponentAnalysis left = new StreamingPrincipalComponentAnalysis(3)
                .addAll(new double[][] {values[0], values[1], values[2]});
        StreamingPrincipalComponentAnalysis right = new StreamingPrincipalComponentAnalysis(3)
                .addAll(new double[][] {values[3], values[4], values[5]});
        StreamingPrincipalComponentAnalysis merged = new StreamingPrincipalComponentAnalysis(3)
                .merge(left).merge(right);
        PrincipalComponentAnalysis actual = merged.fit(2);
        PrincipalComponentAnalysis expected = PrincipalComponentAnalysis.fit(Matrix.of(values), 2);

        assertEquals(6, merged.count());
        for (int i = 0; i < 3; i++) {
            assertEquals(expected.mean().get(i), actual.mean().get(i), 1e-12);
        }
        for (int i = 0; i < 2; i++) {
            assertEquals(expected.explainedVarianceRatios()[i],
                    actual.explainedVarianceRatios()[i], 1e-12);
        }
    }

    @Test
    void supportsReducedComponentCountAndConstantData() {
        StreamingPrincipalComponentAnalysis trainer = new StreamingPrincipalComponentAnalysis(2)
                .add(new double[] {3.0, -4.0})
                .add(new double[] {3.0, -4.0})
                .add(new double[] {3.0, -4.0});
        PrincipalComponentAnalysis model = trainer.fit(1);

        assertEquals(1, model.components().columns());
        assertEquals(0.0, model.totalExplainedVarianceRatio(), 0.0);
        Matrix observations = Matrix.of(new double[][] {
                {3.0, -4.0}, {3.0, -4.0}, {3.0, -4.0}
        });
        assertMatrixClose(observations,
                model.inverseTransform(model.transform(observations)), 1e-12);
    }

    @Test
    void validatesSampleCountFeatureCountAndMergeCompatibility() {
        StreamingPrincipalComponentAnalysis empty = new StreamingPrincipalComponentAnalysis(2);
        assertThrows(IllegalStateException.class, () -> empty.fit(1));
        assertThrows(IllegalArgumentException.class,
                () -> new StreamingPrincipalComponentAnalysis(0));
        assertThrows(IllegalArgumentException.class,
                () -> empty.add(new double[] {1.0}));
        assertThrows(IllegalArgumentException.class,
                () -> empty.merge(new StreamingPrincipalComponentAnalysis(3)));

        empty.add(new double[] {1.0, 2.0});
        assertThrows(IllegalStateException.class, () -> empty.fit(1));
        empty.add(new double[] {2.0, 3.0});
        IllegalArgumentException tooMany = assertThrows(
                IllegalArgumentException.class, () -> empty.fit(3));
        assertEquals("componentCount must be between 1 and 2", tooMany.getMessage());
        IllegalArgumentException tooFew = assertThrows(
                IllegalArgumentException.class, () -> empty.fit(0));
        assertEquals("componentCount must be between 1 and 2", tooFew.getMessage());

        IllegalArgumentException batchTooMany = assertThrows(
                IllegalArgumentException.class, () -> PrincipalComponentAnalysis.fit(
                        Matrix.of(new double[][] {{1.0, 2.0}, {2.0, 3.0}}), 3));
        assertEquals(batchTooMany.getMessage(), tooMany.getMessage());
        assertTrue(empty.fit(1).totalExplainedVarianceRatio() >= 0.0);
    }

    @Test
    void explicitRankToleranceMatchesBatchAndStreamingDiagnostics() {
        double[][] values = {
                {1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0e-5}, {0.0, -1.0e-5}
        };
        Matrix observations = Matrix.of(values);
        tech.kayys.aljabr.numerics.Tolerance tolerance =
                new tech.kayys.aljabr.numerics.Tolerance(1.0e-3, 0.0);
        PrincipalComponentAnalysis batch = PrincipalComponentAnalysis.fit(
                observations, 2, tolerance);
        PrincipalComponentAnalysis streaming = new StreamingPrincipalComponentAnalysis(2)
                .addAll(values).fit(2, tolerance);

        assertEquals(1, batch.diagnostics().numericalRank());
        assertEquals(batch.diagnostics().numericalRank(), streaming.diagnostics().numericalRank());
        assertEquals(batch.diagnostics().rankThreshold(),
                streaming.diagnostics().rankThreshold(), 1.0e-12);
        assertEquals(batch.diagnostics().rankDeficient(), streaming.diagnostics().rankDeficient());
        assertEquals(batch.diagnostics().effectiveConditionNumber(),
                streaming.diagnostics().effectiveConditionNumber(), 1.0e-8);
    }

    @Test
    void varianceSelectionSupportsExplicitRankTolerance() {
        double[][] values = {
                {1.0, 0.0}, {-1.0, 0.0}, {0.0, 1.0e-5}, {0.0, -1.0e-5}
        };
        tech.kayys.aljabr.numerics.Tolerance tolerance =
                new tech.kayys.aljabr.numerics.Tolerance(1.0e-3, 0.0);
        PrincipalComponentAnalysis batch = PrincipalComponentAnalysis.fitForExplainedVariance(
                Matrix.of(values), 0.9, tolerance);
        PrincipalComponentAnalysis selected = new StreamingPrincipalComponentAnalysis(2)
                .addAll(values).fitForExplainedVariance(0.9, tolerance);
        assertEquals(1, batch.components().columns());
        assertEquals(batch.components().columns(), selected.components().columns());
        assertTrue(selected.totalExplainedVarianceRatio() >= 0.9);
    }

    @Test
    void preprocessingOptionsMatchBatchPca() {
        double[][] values = {
                {0.0, 0.0}, {1.0, 100.0}, {2.0, 0.0}, {3.0, -100.0},
                {4.0, 50.0}, {5.0, -50.0}
        };
        Matrix observations = Matrix.of(values);
        PrincipalComponentAnalysisOptions options =
                PrincipalComponentAnalysisOptions.standardizedAndWhitened();
        PrincipalComponentAnalysis batch = PrincipalComponentAnalysis.fit(observations, 2, options);
        PrincipalComponentAnalysis streaming = new StreamingPrincipalComponentAnalysis(2)
                .addAll(values).fit(2, options);

        for (int i = 0; i < 2; i++) {
            assertEquals(batch.explainedVarianceRatios()[i],
                    streaming.explainedVarianceRatios()[i], 1e-10);
        }
        assertMatrixClose(batch.transform(observations),
                streaming.transform(observations), 1e-9);
        assertMatrixClose(observations,
                streaming.inverseTransform(streaming.transform(observations)), 1e-9);
    }

    @Test
    void streamingDiagnosticsMatchBatchRankAndConditioning() {
        double[][] values = {
                {1.0, 2.0, 3.0}, {2.0, 4.0, 6.0}, {3.0, 6.0, 9.0},
                {4.0, 8.0, 12.0}, {5.0, 10.0, 15.0}
        };
        PrincipalComponentAnalysis batch = PrincipalComponentAnalysis.fit(Matrix.of(values), 3);
        PrincipalComponentAnalysis streaming = new StreamingPrincipalComponentAnalysis(3)
                .addAll(values).fit(3, tech.kayys.aljabr.numerics.Tolerance.relativeOnly(1.0e-7));

        assertEquals(batch.diagnostics().numericalRank(), streaming.diagnostics().numericalRank());
        assertEquals(batch.diagnostics().rankDeficient(), streaming.diagnostics().rankDeficient());
        assertEquals(batch.diagnostics().conditionNumber(), streaming.diagnostics().conditionNumber());
        assertEquals(batch.diagnostics().effectiveConditionNumber(),
                streaming.diagnostics().effectiveConditionNumber(), 1e-8);
    }

    @Test
    void selectsComponentsByExplainedVarianceAndMatchesBatchPca() {
        double[][] values = {
                {2.0, 0.0}, {-2.0, 0.0}, {0.0, 1.0}, {0.0, -1.0}
        };
        Matrix observations = Matrix.of(values);
        PrincipalComponentAnalysis batch = PrincipalComponentAnalysis.fitForExplainedVariance(
                observations, 0.75);
        PrincipalComponentAnalysis streaming = new StreamingPrincipalComponentAnalysis(2)
                .addAll(values).fitForExplainedVariance(0.75);
        PrincipalComponentAnalysis streamingFull = new StreamingPrincipalComponentAnalysis(2)
                .addAll(values).fitForExplainedVariance(1.0);

        assertEquals(1, batch.components().columns());
        assertEquals(batch.components().columns(), streaming.components().columns());
        assertEquals(batch.totalExplainedVarianceRatio(),
                streaming.totalExplainedVarianceRatio(), 1e-12);
        assertEquals(2, streamingFull.components().columns());
        assertMatrixClose(batch.transform(observations), streaming.transform(observations), 1e-10);
    }

    @Test
    void validatesExplainedVarianceTargetBeforeCheckingStreamState() {
        StreamingPrincipalComponentAnalysis empty = new StreamingPrincipalComponentAnalysis(2);

        assertThrows(IllegalArgumentException.class, () -> empty.fitForExplainedVariance(0.0));
        assertThrows(IllegalArgumentException.class, () -> empty.fitForExplainedVariance(1.01));
        assertThrows(IllegalArgumentException.class,
                () -> empty.fitForExplainedVariance(Double.POSITIVE_INFINITY));
        assertThrows(IllegalStateException.class, () -> empty.fitForExplainedVariance(0.8));
    }

    @Test
    void varianceSelectionHonorsOptionsAndRejectsInvalidTargets() {
        double[][] values = {
                {0.0, 0.0}, {1.0, 100.0}, {2.0, 0.0}, {3.0, -100.0},
                {4.0, 50.0}, {5.0, -50.0}
        };
        PrincipalComponentAnalysis selected = new StreamingPrincipalComponentAnalysis(2)
                .addAll(values)
                .fitForExplainedVariance(0.9, PrincipalComponentAnalysisOptions.standardizedAndWhitened());
        assertTrue(selected.standardized());
        assertTrue(selected.whitened());
        assertTrue(selected.totalExplainedVarianceRatio() >= 0.9);

        StreamingPrincipalComponentAnalysis invalid = new StreamingPrincipalComponentAnalysis(2)
                .addAll(values);
        assertThrows(IllegalArgumentException.class, () -> invalid.fitForExplainedVariance(1.1));
        assertThrows(IllegalArgumentException.class, () -> invalid.fitForExplainedVariance(Double.NaN));
        assertThrows(IllegalStateException.class,
                () -> new StreamingPrincipalComponentAnalysis(2)
                        .addAll(new double[][] {{1.0, 2.0}, {1.0, 2.0}})
                        .fitForExplainedVariance(0.8));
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
