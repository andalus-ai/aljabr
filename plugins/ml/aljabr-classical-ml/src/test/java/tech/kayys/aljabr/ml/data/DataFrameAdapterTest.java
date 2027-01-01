package tech.kayys.aljabr.ml.data;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.dataframe.DataFrame;
import tech.kayys.aljabr.dataframe.Series;
import tech.kayys.aljabr.linalg.Matrix;
import tech.kayys.aljabr.linalg.Vector;
import tech.kayys.aljabr.ml.metrics.RegressionMetrics;
import tech.kayys.aljabr.ml.modelselection.TrainTestSplit;
import tech.kayys.aljabr.ml.preprocessing.StandardScaler;
import tech.kayys.aljabr.ml.regression.RidgeRegression;

import static org.junit.jupiter.api.Assertions.*;

class DataFrameAdapterTest {

    @Test
    void endToEndTabularWorkflowFromDataFrameToRidgePrediction() {
        DataFrame df = DataFrame.of(
                Series.of("id", "r1", "r2", "r3", "r4", "r5", "r6", "r7", "r8"),
                Series.of("x1", 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0),
                Series.of("x2", 2L, 3L, 5L, 4L, 6L, 8L, 7L, 9L),
                Series.of("y", 5.0, 8.0, 13.0, 12.0, 17.0, 22.0, 21.0, 26.0)
        );

        Matrix features = DataFrameAdapter.toMatrix(df, "x1", "x2");
        Vector target = DataFrameAdapter.toVector(df, "y");

        var split = TrainTestSplit.split(features, target, 0.25, 7L);
        var scaledTrain = StandardScaler.fitTransform(split.trainFeatures());
        Matrix scaledTest = scaledTrain.scaler().transform(split.testFeatures());

        RidgeRegression model = RidgeRegression.fit(scaledTrain.transformed(), split.trainTargets(), 1.0e-6);
        Vector predictions = model.predict(scaledTest);
        assertEquals(1.0, RegressionMetrics.r2(split.testTargets(), predictions), 1.0e-4);

        DataFrame out = DataFrameAdapter.toDataFrame(features, "x1", "x2");
        assertEquals(8, out.rowCount());
        assertEquals(2, out.columnCount());
    }

    @Test
    void convertsBinaryLabelsAndRejectsNonNumericOrInvalidValues() {
        assertArrayEquals(new int[]{0, 1, 0},
                DataFrameAdapter.toBinaryLabels(Series.of("flag", false, true, false)));
        assertArrayEquals(new int[]{1, 0, 1},
                DataFrameAdapter.toBinaryLabels(Series.of("label", 1L, 0L, 1L)));

        assertThrows(IllegalArgumentException.class,
                () -> DataFrameAdapter.toBinaryLabels(Series.of("bad", 0L, 2L)));
        assertThrows(IllegalArgumentException.class,
                () -> DataFrameAdapter.toVector(Series.of("text", "a", "b")));
    }
}
