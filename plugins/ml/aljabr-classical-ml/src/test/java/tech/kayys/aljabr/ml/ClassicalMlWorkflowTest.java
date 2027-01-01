package tech.kayys.aljabr.ml;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.linalg.Matrix;
import tech.kayys.aljabr.linalg.Vector;
import tech.kayys.aljabr.ml.metrics.ClassificationMetrics;
import tech.kayys.aljabr.ml.metrics.RegressionMetrics;
import tech.kayys.aljabr.ml.modelselection.TrainTestSplit;
import tech.kayys.aljabr.ml.preprocessing.StandardScaler;
import tech.kayys.aljabr.ml.regression.LinearRegression;
import tech.kayys.aljabr.ml.regression.RidgeRegression;

import static org.junit.jupiter.api.Assertions.*;

class ClassicalMlWorkflowTest {

    @Test
    void standardScalerCentersScalesHandlesConstantColumnsAndRoundTrips() {
        Matrix x = Matrix.of(new double[][]{
                {1.0, 5.0},
                {3.0, 5.0},
                {5.0, 5.0}
        });
        var result = StandardScaler.fitTransform(x);
        StandardScaler scaler = result.scaler();
        Matrix z = result.transformed();

        assertEquals(3.0, scaler.means().get(0), 1.0e-12);
        assertEquals(Math.sqrt(8.0 / 3.0), scaler.scales().get(0), 1.0e-12);
        assertEquals(1.0, scaler.scales().get(1), 1.0e-12);
        assertEquals(0.0, z.get(0, 1), 1.0e-12);

        Matrix roundTrip = scaler.inverseTransform(z);
        for (int r = 0; r < x.rows(); r++) {
            for (int c = 0; c < x.columns(); c++) {
                assertEquals(x.get(r, c), roundTrip.get(r, c), 1.0e-12);
            }
        }
    }

    @Test
    void trainTestSplitIsDeterministicAndPreservesAllIndices() {
        Matrix x = Matrix.of(new double[][]{
                {0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}, {9}
        });
        Vector y = Vector.of(0, 1, 2, 3, 4, 5, 6, 7, 8, 9);

        var split1 = TrainTestSplit.split(x, y, 0.3, 42L);
        var split2 = TrainTestSplit.split(x, y, 0.3, 42L);
        assertArrayEquals(split1.trainIndices(), split2.trainIndices());
        assertArrayEquals(split1.testIndices(), split2.testIndices());
        assertEquals(7, split1.trainFeatures().rows());
        assertEquals(3, split1.testFeatures().rows());

        boolean[] seen = new boolean[10];
        for (int i : split1.trainIndices()) seen[i] = true;
        for (int i : split1.testIndices()) seen[i] = true;
        for (boolean b : seen) assertTrue(b);
    }

    @Test
    void ridgeAlphaZeroMatchesOlsAndPositiveAlphaShrinksCoefficients() {
        Matrix x = Matrix.of(new double[][]{
                {1.0, 2.0},
                {2.0, 3.0},
                {3.0, 5.0},
                {4.0, 7.0},
                {5.0, 11.0}
        });
        Vector y = Vector.of(3.5, 6.2, 10.1, 13.8, 19.4);

        LinearRegression ols = LinearRegression.fit(x, y);
        RidgeRegression ridge0 = RidgeRegression.fit(x, y, 0.0);
        assertEquals(ols.intercept(), ridge0.intercept(), 1.0e-10);
        assertEquals(ols.coefficients().get(0), ridge0.coefficients().get(0), 1.0e-10);
        assertEquals(ols.coefficients().get(1), ridge0.coefficients().get(1), 1.0e-10);

        RidgeRegression ridge10 = RidgeRegression.fit(x, y, 10.0);
        assertTrue(ridge10.coefficients().norm2() < ridge0.coefficients().norm2());
        assertTrue(ridge0.score(x, y) > 0.99);
    }

    @Test
    void regressionMetricsMatchExactValues() {
        Vector actual = Vector.of(3.0, -0.5, 2.0, 7.0);
        Vector pred = Vector.of(2.5, 0.0, 2.0, 8.0);
        assertEquals(0.375, RegressionMetrics.mse(actual, pred), 1.0e-12);
        assertEquals(Math.sqrt(0.375), RegressionMetrics.rmse(actual, pred), 1.0e-12);
        assertEquals(0.5, RegressionMetrics.mae(actual, pred), 1.0e-12);
        assertEquals(0.9486081370449679, RegressionMetrics.r2(actual, pred), 1.0e-12);
        assertEquals(1.0, RegressionMetrics.r2(Vector.of(5.0, 5.0), Vector.of(5.0, 5.0)));
    }

    @Test
    void classificationMetricsAndTieAwareRocAuc() {
        int[] yTrue = {0, 0, 1, 1, 1};
        int[] yPred = {0, 1, 1, 1, 0};
        assertEquals(0.6, ClassificationMetrics.accuracy(yTrue, yPred), 1.0e-12);
        int[][] cm = ClassificationMetrics.confusionMatrix(yTrue, yPred, 2);
        assertArrayEquals(new int[]{1, 1}, cm[0]);
        assertArrayEquals(new int[]{1, 2}, cm[1]);
        assertEquals(2.0 / 3.0, ClassificationMetrics.precision(yTrue, yPred, 1), 1.0e-12);
        assertEquals(2.0 / 3.0, ClassificationMetrics.recall(yTrue, yPred, 1), 1.0e-12);
        assertEquals(2.0 / 3.0, ClassificationMetrics.f1(yTrue, yPred, 1), 1.0e-12);
        assertEquals(0.5833333333333333, ClassificationMetrics.macroF1(yTrue, yPred, 2), 1.0e-12);

        // Perfect ranking = 1.0, tied scores = 0.5
        assertEquals(1.0, ClassificationMetrics.rocAuc(
                new int[]{0, 0, 1, 1}, new double[]{0.1, 0.2, 0.8, 0.9}), 1.0e-12);
        assertEquals(0.5, ClassificationMetrics.rocAuc(
                new int[]{0, 1, 0, 1}, new double[]{0.5, 0.5, 0.5, 0.5}), 1.0e-12);
        // Partial tie: 0@0.1, 0@0.5, 1@0.5, 1@0.9 -> ranks 1, 2.5, 2.5, 4 -> posSum=6.5, U=3.5, AUC=0.875
        assertEquals(0.875, ClassificationMetrics.rocAuc(
                new int[]{0, 0, 1, 1}, new double[]{0.1, 0.5, 0.5, 0.9}), 1.0e-12);
    }
}
