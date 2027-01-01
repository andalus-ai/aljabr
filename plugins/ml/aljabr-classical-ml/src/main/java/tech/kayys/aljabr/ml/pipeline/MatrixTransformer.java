package tech.kayys.aljabr.ml.pipeline;

import tech.kayys.aljabr.linalg.Matrix;

/**
 * Unfitted feature transformation stage (analogous to scikit-learn's
 * {@code TransformerMixin} before {@code fit}).
 */
@FunctionalInterface
public interface MatrixTransformer {
    /** Fits this stage on {@code features} and returns an immutable fitted transform. */
    FittedTransformer fit(Matrix features);

    /** Immutable fitted feature transformation stage. */
    @FunctionalInterface
    interface FittedTransformer {
        Matrix transform(Matrix features);
    }
}
