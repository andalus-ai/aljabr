package tech.kayys.aljabr.ml.modelselection;

import java.util.BitSet;
import java.util.List;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.linalg.Matrix;
import tech.kayys.aljabr.linalg.Vector;
import tech.kayys.aljabr.ml.classification.LogisticRegression;
import tech.kayys.aljabr.ml.pipeline.ClassificationEstimator;
import tech.kayys.aljabr.ml.pipeline.MatrixTransformer;
import tech.kayys.aljabr.ml.pipeline.MlPipeline;
import tech.kayys.aljabr.ml.pipeline.RegressionEstimator;
import tech.kayys.aljabr.ml.preprocessing.StandardScaler;
import tech.kayys.aljabr.ml.regression.RidgeRegression;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class CrossValidationTest {

    @Test
    void kFoldPartitionsEveryObservationOnceWithEvenDistribution() {
        List<KFold.Fold> folds = KFold.split(10, 3);
        assertEquals(3, folds.size());
        assertArrayEquals(new int[]{ 0, 1, 2, 3 }, folds.get(0).validationIndices());
        assertArrayEquals(new int[]{ 4, 5, 6 }, folds.get(1).validationIndices());
        assertArrayEquals(new int[]{ 7, 8, 9 }, folds.get(2).validationIndices());

        BitSet seen = new BitSet(10);
        for (KFold.Fold fold : folds) {
            BitSet foldSet = new BitSet(10);
            for (int idx : fold.trainIndices()) {
                foldSet.set(idx);
            }
            for (int idx : fold.validationIndices()) {
                assertTrue(!foldSet.get(idx), "index cannot be in both train and validation");
                assertTrue(!seen.get(idx), "index must appear in exactly one validation fold");
                seen.set(idx);
            }
        }
        assertEquals(10, seen.cardinality());
    }

    @Test
    void shuffledKFoldIsDeterministicAndValidatesBounds() {
        List<KFold.Fold> first = KFold.split(12, 4, 99L);
        List<KFold.Fold> second = KFold.split(12, 4, 99L);
        for (int i = 0; i < 4; i++) {
            assertArrayEquals(first.get(i).validationIndices(), second.get(i).validationIndices());
            assertArrayEquals(first.get(i).trainIndices(), second.get(i).trainIndices());
        }
        assertThrows(IllegalArgumentException.class, () -> KFold.split(10, 1));
        assertThrows(IllegalArgumentException.class, () -> KFold.split(3, 4));
    }

    @Test
    void crossValidatesRegressionPipelineWithLeakFreeScaling() {
        int n = 20;
        double[][] x = new double[n][2];
        double[] y = new double[n];
        for (int i = 0; i < n; i++) {
            x[i][0] = i * 1.0;
            x[i][1] = (i % 5) * 0.5;
            y[i] = 2.0 * x[i][0] - 3.0 * x[i][1] + 5.0;
        }
        MatrixTransformer scaler = features -> {
            StandardScaler fitted = StandardScaler.fit(features);
            return fitted::transform;
        };
        RegressionEstimator ridge = (features, targets) -> {
            RidgeRegression model = RidgeRegression.fit(features, targets, 1.0e-6);
            return model::predict;
        };
        MlPipeline.RegressionPipeline pipeline = MlPipeline.regression(List.of(scaler), ridge);

        CrossValidation.Result result = CrossValidation.evaluate(pipeline, Matrix.of(x), Vector.of(y), 5, 7L);
        assertEquals(5, result.foldCount());
        assertTrue(result.mean() > 0.999, "Expected near-perfect R2, got " + result.mean());
        assertTrue(result.stdDev() < 1.0e-3, "Expected low variance, got " + result.stdDev());
    }

    @Test
    void crossValidatesClassificationPipeline() {
        double[][] x = {
                { -3.0, -2.0 }, { -2.5, -1.5 }, { -2.0, -2.5 }, { -1.8, -1.2 },
                { -1.5, -2.0 }, { -2.2, -1.0 },
                { 2.0, 1.5 }, { 2.5, 2.0 }, { 3.0, 1.8 }, { 1.8, 2.2 },
                { 2.2, 2.8 }, { 2.7, 1.4 }
        };
        int[] labels = { 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1 };

        MatrixTransformer scaler = features -> {
            StandardScaler fitted = StandardScaler.fit(features);
            return fitted::transform;
        };
        ClassificationEstimator logistic = (features, y) -> {
            LogisticRegression model = LogisticRegression.fit(features, y, 0.1, true, 100, 1.0e-8);
            return model::predict;
        };
        MlPipeline.ClassificationPipeline pipeline = MlPipeline.classification(List.of(scaler), logistic);

        CrossValidation.Result result = CrossValidation.evaluate(pipeline, Matrix.of(x), labels, 3, 13L);
        assertEquals(3, result.foldCount());
        assertEquals(1.0, result.mean(), 1.0e-12);
        assertEquals(0.0, result.stdDev(), 1.0e-12);
    }
}
