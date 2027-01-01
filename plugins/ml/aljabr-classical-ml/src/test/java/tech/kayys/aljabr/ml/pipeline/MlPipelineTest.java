package tech.kayys.aljabr.ml.pipeline;

import java.util.List;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.dataframe.CsvDataFrameIO;
import tech.kayys.aljabr.dataframe.DataFrame;
import tech.kayys.aljabr.linalg.Matrix;
import tech.kayys.aljabr.linalg.Vector;
import tech.kayys.aljabr.ml.classification.LogisticRegression;
import tech.kayys.aljabr.ml.data.DataFrameAdapter;
import tech.kayys.aljabr.ml.modelselection.TrainTestSplit;
import tech.kayys.aljabr.ml.preprocessing.MinMaxScaler;
import tech.kayys.aljabr.ml.preprocessing.StandardScaler;
import tech.kayys.aljabr.ml.regression.RidgeRegression;

import static org.junit.jupiter.api.Assertions.*;

class MlPipelineTest {

    @Test
    void regressionPipelineComposesCsvDataFrameScalerAndRidge() {
        String csv = "x1,x2,y\n"
                + "1.0,2.0,5.0\n"
                + "2.0,3.0,8.0\n"
                + "3.0,5.0,13.0\n"
                + "4.0,4.0,12.0\n"
                + "5.0,6.0,17.0\n"
                + "6.0,8.0,22.0\n"
                + "7.0,7.0,21.0\n"
                + "8.0,9.0,26.0\n";
        DataFrame df = CsvDataFrameIO.parse(csv);
        Matrix x = DataFrameAdapter.toMatrix(df, "x1", "x2");
        Vector y = DataFrameAdapter.toVector(df, "y");
        var split = TrainTestSplit.split(x, y, 0.25, 11L);

        var pipeline = MlPipeline.regression(
                List.of(f -> {
                    StandardScaler scaler = StandardScaler.fit(f);
                    return scaler::transform;
                }),
                (f, t) -> {
                    RidgeRegression model = RidgeRegression.fit(f, t, 1.0e-6);
                    return model::predict;
                });

        var fitted = pipeline.fit(split.trainFeatures(), split.trainTargets());
        assertEquals(1.0, fitted.score(split.testFeatures(), split.testTargets()), 1.0e-4);
    }

    @Test
    void classificationPipelineComposesMinMaxScalerAndLogisticRegression() {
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

        var pipeline = MlPipeline.classification(
                List.of(f -> {
                    MinMaxScaler scaler = MinMaxScaler.fit(f);
                    return scaler::transform;
                }),
                (f, labels) -> {
                    LogisticRegression model = LogisticRegression.fit(f, labels, 0.1, true, 50, 1.0e-8);
                    return model::predict;
                });

        var fitted = pipeline.fit(x, y);
        assertEquals(1.0, fitted.score(x, y), 1.0e-12);
    }
}
