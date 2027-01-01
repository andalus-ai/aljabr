package tech.kayys.aljabr.ml.pipeline;

import tech.kayys.aljabr.linalg.Matrix;

/** Unfitted binary classification estimator stage. */
@FunctionalInterface
public interface ClassificationEstimator {
    FittedClassifier fit(Matrix features, int[] labels);

    /** Immutable fitted binary classification model. */
    @FunctionalInterface
    interface FittedClassifier {
        int[] predict(Matrix features);
    }
}
