package tech.kayys.aljabr.ml.pipeline;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

import tech.kayys.aljabr.linalg.Matrix;
import tech.kayys.aljabr.linalg.Vector;
import tech.kayys.aljabr.ml.metrics.ClassificationMetrics;
import tech.kayys.aljabr.ml.metrics.RegressionMetrics;

/**
 * Composes zero or more {@link MatrixTransformer} stages with a final
 * regression or classification estimator, preventing train/test data leakage
 * by fitting every transform strictly on the training split.
 */
public final class MlPipeline {
    private MlPipeline() {}

    /** Builds a regression pipeline from ordered transforms and a final estimator. */
    public static RegressionPipeline regression(
            List<MatrixTransformer> transforms, RegressionEstimator estimator) {
        return new RegressionPipeline(transforms, estimator);
    }

    /** Builds a classification pipeline from ordered transforms and a final estimator. */
    public static ClassificationPipeline classification(
            List<MatrixTransformer> transforms, ClassificationEstimator estimator) {
        return new ClassificationPipeline(transforms, estimator);
    }

    public static final class RegressionPipeline {
        private final List<MatrixTransformer> transforms;
        private final RegressionEstimator estimator;

        private RegressionPipeline(
                List<MatrixTransformer> transforms, RegressionEstimator estimator) {
            this.transforms = List.copyOf(Objects.requireNonNull(transforms, "transforms"));
            this.estimator = Objects.requireNonNull(estimator, "estimator");
        }

        public FittedRegressionPipeline fit(Matrix features, Vector targets) {
            Objects.requireNonNull(features, "features");
            Objects.requireNonNull(targets, "targets");
            Matrix current = features;
            List<MatrixTransformer.FittedTransformer> fitted = new ArrayList<>(transforms.size());
            for (MatrixTransformer stage : transforms) {
                MatrixTransformer.FittedTransformer t = stage.fit(current);
                fitted.add(t);
                current = t.transform(current);
            }
            return new FittedRegressionPipeline(fitted, estimator.fit(current, targets));
        }
    }

    public static final class FittedRegressionPipeline {
        private final List<MatrixTransformer.FittedTransformer> transforms;
        private final RegressionEstimator.FittedRegressor model;

        private FittedRegressionPipeline(
                List<MatrixTransformer.FittedTransformer> transforms,
                RegressionEstimator.FittedRegressor model) {
            this.transforms = List.copyOf(transforms);
            this.model = model;
        }

        public Vector predict(Matrix features) {
            Matrix current = Objects.requireNonNull(features, "features");
            for (MatrixTransformer.FittedTransformer stage : transforms) {
                current = stage.transform(current);
            }
            return model.predict(current);
        }

        public double score(Matrix features, Vector targets) {
            return RegressionMetrics.r2(targets, predict(features));
        }
    }

    public static final class ClassificationPipeline {
        private final List<MatrixTransformer> transforms;
        private final ClassificationEstimator estimator;

        private ClassificationPipeline(
                List<MatrixTransformer> transforms, ClassificationEstimator estimator) {
            this.transforms = List.copyOf(Objects.requireNonNull(transforms, "transforms"));
            this.estimator = Objects.requireNonNull(estimator, "estimator");
        }

        public FittedClassificationPipeline fit(Matrix features, int[] labels) {
            Objects.requireNonNull(features, "features");
            Objects.requireNonNull(labels, "labels");
            Matrix current = features;
            List<MatrixTransformer.FittedTransformer> fitted = new ArrayList<>(transforms.size());
            for (MatrixTransformer stage : transforms) {
                MatrixTransformer.FittedTransformer t = stage.fit(current);
                fitted.add(t);
                current = t.transform(current);
            }
            return new FittedClassificationPipeline(fitted, estimator.fit(current, labels));
        }
    }

    public static final class FittedClassificationPipeline {
        private final List<MatrixTransformer.FittedTransformer> transforms;
        private final ClassificationEstimator.FittedClassifier model;

        private FittedClassificationPipeline(
                List<MatrixTransformer.FittedTransformer> transforms,
                ClassificationEstimator.FittedClassifier model) {
            this.transforms = List.copyOf(transforms);
            this.model = model;
        }

        public int[] predict(Matrix features) {
            Matrix current = Objects.requireNonNull(features, "features");
            for (MatrixTransformer.FittedTransformer stage : transforms) {
                current = stage.transform(current);
            }
            return model.predict(current);
        }

        public double score(Matrix features, int[] labels) {
            return ClassificationMetrics.accuracy(labels, predict(features));
        }
    }
}
