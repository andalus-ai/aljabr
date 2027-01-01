package tech.kayys.aljabr.ml;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.linalg.Matrix;
import tech.kayys.aljabr.ml.classification.LogisticRegression;
import tech.kayys.aljabr.ml.metrics.ClassificationMetrics;
import tech.kayys.aljabr.ml.preprocessing.MinMaxScaler;
import tech.kayys.aljabr.ml.preprocessing.OneHotEncoder;

import static org.junit.jupiter.api.Assertions.*;

class ClassificationAndPreprocessingTest {

    @Test
    void logisticRegressionSeparatesLinearlySeparableData() {
        Matrix x = Matrix.of(new double[][]{
                {-2.0, -1.0},
                {-1.5, -0.5},
                {-1.0, -1.2},
                {-0.5, -0.8},
                {1.0, 1.2},
                {1.5, 0.8},
                {2.0, 1.5},
                {2.5, 1.0}
        });
        int[] y = {0, 0, 0, 0, 1, 1, 1, 1};

        LogisticRegression model = LogisticRegression.fit(x, y, 0.1, true, 50, 1.0e-8);
        assertEquals(1.0, model.score(x, y), 1.0e-12);
        double[] probs = model.predictProba(x);
        assertEquals(1.0, ClassificationMetrics.rocAuc(y, probs), 1.0e-12);
        assertTrue(probs[0] < 0.2);
        assertTrue(probs[7] > 0.8);
    }

    @Test
    void minMaxScalerHandlesCustomRangeConstantColumnAndRoundTrip() {
        Matrix x = Matrix.of(new double[][]{
                {10.0, 7.0},
                {20.0, 7.0},
                {30.0, 7.0}
        });
        MinMaxScaler scaler = MinMaxScaler.fit(x, -1.0, 1.0);
        Matrix scaled = scaler.transform(x);
        assertEquals(-1.0, scaled.get(0, 0), 1.0e-12);
        assertEquals(0.0, scaled.get(1, 0), 1.0e-12);
        assertEquals(1.0, scaled.get(2, 0), 1.0e-12);
        assertEquals(-1.0, scaled.get(0, 1), 1.0e-12);

        Matrix roundTrip = scaler.inverseTransform(scaled);
        for (int r = 0; r < x.rows(); r++) {
            for (int c = 0; c < x.columns(); c++) {
                assertEquals(x.get(r, c), roundTrip.get(r, c), 1.0e-12);
            }
        }
    }

    @Test
    void oneHotEncoderSortsCategoriesAndHandlesUnknowns() {
        OneHotEncoder encoder = OneHotEncoder.fit(
                new String[]{"cat", "dog", "bird", "cat"}, OneHotEncoder.UnknownPolicy.IGNORE);
        assertEquals(java.util.List.of("bird", "cat", "dog"), encoder.categories());

        Matrix m = encoder.transform(new String[]{"dog", "unknown", "bird"});
        assertEquals(1.0, m.get(0, 2));
        assertEquals(0.0, m.get(1, 0) + m.get(1, 1) + m.get(1, 2));
        assertEquals(1.0, m.get(2, 0));

        OneHotEncoder strict = OneHotEncoder.fit(new String[]{"a", "b"});
        assertThrows(IllegalArgumentException.class, () -> strict.transform(new String[]{"c"}));
    }
}
