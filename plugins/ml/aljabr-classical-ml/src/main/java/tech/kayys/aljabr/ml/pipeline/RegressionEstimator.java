package tech.kayys.aljabr.ml.pipeline;

import tech.kayys.aljabr.linalg.Matrix;
import tech.kayys.aljabr.linalg.Vector;

/** Unfitted regression estimator stage. */
@FunctionalInterface
public interface RegressionEstimator {
    FittedRegressor fit(Matrix features, Vector targets);

    /** Immutable fitted regression model. */
    @FunctionalInterface
    interface FittedRegressor {
        Vector predict(Matrix features);
    }
}
