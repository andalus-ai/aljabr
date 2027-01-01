///usr/bin/env jbang "$0" "$@" ; exit $?
//JAVA 25
//REPOS mavencentral,andalus=https://maven.pkg.github.com/andalus-ai/aljabr
//DEPS tech.kayys.aljabr:aljabr-classical-ml:0.2.0-alpha.3
//DEPS tech.kayys.aljabr:aljabr-dataframe:0.2.0-alpha.3
//DEPS tech.kayys.aljabr:aljabr-linear-algebra:0.2.0-alpha.3
//DEPS tech.kayys.aljabr:aljabr-numerics:0.2.0-alpha.3

import java.util.List;
import tech.kayys.aljabr.dataframe.CsvDataFrameIO;
import tech.kayys.aljabr.dataframe.DataFrame;
import tech.kayys.aljabr.linalg.Matrix;
import tech.kayys.aljabr.linalg.Vector;
import tech.kayys.aljabr.ml.data.DataFrameAdapter;
import tech.kayys.aljabr.ml.metrics.RegressionMetrics;
import tech.kayys.aljabr.ml.modelselection.TrainTestSplit;
import tech.kayys.aljabr.ml.pipeline.MlPipeline;
import tech.kayys.aljabr.ml.preprocessing.StandardScaler;
import tech.kayys.aljabr.ml.regression.RidgeRegression;

/**
 * Minimal end-to-end scikit-learn-style workflow in a single Java file.
 *
 * Run with:
 *   jbang examples/jbang/TabularRegressionQuickstart.java
 *
 * Requires GitHub Packages credentials in ~/.m2/settings.xml or env when
 * resolving from GitHub Packages.
 */
public class TabularRegressionQuickstart {
    public static void main(String[] args) {
        String csv = """
                x1,x2,y
                1.0,2.0,5.0
                2.0,3.0,8.0
                3.0,5.0,13.0
                4.0,4.0,12.0
                5.0,6.0,17.0
                6.0,8.0,22.0
                7.0,7.0,21.0
                8.0,9.0,26.0
                """;

        DataFrame df = CsvDataFrameIO.parse(csv);
        Matrix features = DataFrameAdapter.toMatrix(df, "x1", "x2");
        Vector target = DataFrameAdapter.toVector(df, "y");

        var split = TrainTestSplit.split(features, target, 0.25, 42L);
        var pipeline = MlPipeline.regression(
                List.of(f -> StandardScaler.fit(f)::transform),
                (f, y) -> RidgeRegression.fit(f, y, 1.0e-6)::predict);

        var fitted = pipeline.fit(split.trainFeatures(), split.trainTargets());
        Vector predictions = fitted.predict(split.testFeatures());

        System.out.printf("Test R^2  = %.6f%n", fitted.score(split.testFeatures(), split.testTargets()));
        System.out.printf("Test RMSE = %.6f%n", RegressionMetrics.rmse(split.testTargets(), predictions));
    }
}
