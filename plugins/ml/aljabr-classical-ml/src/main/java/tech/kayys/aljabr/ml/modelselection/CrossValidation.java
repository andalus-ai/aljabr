package tech.kayys.aljabr.ml.modelselection;

import java.util.List;
import java.util.Objects;

import tech.kayys.aljabr.linalg.Matrix;
import tech.kayys.aljabr.linalg.Vector;
import tech.kayys.aljabr.ml.pipeline.MlPipeline;
import tech.kayys.aljabr.numerics.CompensatedSum;

/**
 * K-Fold cross-validation runner for {@link MlPipeline} regression and
 * classification pipelines. Every transformer stage is refit strictly on each
 * fold's training split to prevent data leakage.
 */
public final class CrossValidation {
    private CrossValidation() {}

    /** Evaluates a regression pipeline across {@code nSplits} unshuffled folds using R². */
    public static Result evaluate(
            MlPipeline.RegressionPipeline pipeline,
            Matrix features,
            Vector targets,
            int nSplits) {
        return evaluateRegression(pipeline, features, targets, KFold.split(requireAligned(features, targets), nSplits));
    }

    /** Evaluates a regression pipeline across {@code nSplits} shuffled folds using R². */
    public static Result evaluate(
            MlPipeline.RegressionPipeline pipeline,
            Matrix features,
            Vector targets,
            int nSplits,
            long seed) {
        return evaluateRegression(
                pipeline, features, targets, KFold.split(requireAligned(features, targets), nSplits, seed));
    }

    /** Evaluates a classification pipeline across {@code nSplits} unshuffled folds using accuracy. */
    public static Result evaluate(
            MlPipeline.ClassificationPipeline pipeline,
            Matrix features,
            int[] labels,
            int nSplits) {
        return evaluateClassification(
                pipeline, features, labels, KFold.split(requireAligned(features, labels), nSplits));
    }

    /** Evaluates a classification pipeline across {@code nSplits} shuffled folds using accuracy. */
    public static Result evaluate(
            MlPipeline.ClassificationPipeline pipeline,
            Matrix features,
            int[] labels,
            int nSplits,
            long seed) {
        return evaluateClassification(
                pipeline, features, labels, KFold.split(requireAligned(features, labels), nSplits, seed));
    }

    private static Result evaluateRegression(
            MlPipeline.RegressionPipeline pipeline,
            Matrix features,
            Vector targets,
            List<KFold.Fold> folds) {
        Objects.requireNonNull(pipeline, "pipeline");
        double[] scores = new double[folds.size()];
        for (int i = 0; i < folds.size(); i++) {
            KFold.Fold fold = folds.get(i);
            int[] trainIdx = fold.trainIndices();
            int[] valIdx = fold.validationIndices();
            MlPipeline.FittedRegressionPipeline fitted = pipeline.fit(
                    KFold.sliceRows(features, trainIdx),
                    KFold.sliceVector(targets, trainIdx));
            scores[i] = fitted.score(
                    KFold.sliceRows(features, valIdx),
                    KFold.sliceVector(targets, valIdx));
        }
        return summarize(scores);
    }

    private static Result evaluateClassification(
            MlPipeline.ClassificationPipeline pipeline,
            Matrix features,
            int[] labels,
            List<KFold.Fold> folds) {
        Objects.requireNonNull(pipeline, "pipeline");
        double[] scores = new double[folds.size()];
        for (int i = 0; i < folds.size(); i++) {
            KFold.Fold fold = folds.get(i);
            int[] trainIdx = fold.trainIndices();
            int[] valIdx = fold.validationIndices();
            MlPipeline.FittedClassificationPipeline fitted = pipeline.fit(
                    KFold.sliceRows(features, trainIdx),
                    KFold.sliceInts(labels, trainIdx));
            scores[i] = fitted.score(
                    KFold.sliceRows(features, valIdx),
                    KFold.sliceInts(labels, valIdx));
        }
        return summarize(scores);
    }

    private static int requireAligned(Matrix features, Vector targets) {
        Objects.requireNonNull(features, "features");
        Objects.requireNonNull(targets, "targets");
        if (features.rows() != targets.size()) {
            throw new IllegalArgumentException(
                    "target count (" + targets.size() + ") must equal feature row count (" + features.rows() + ")");
        }
        return features.rows();
    }

    private static int requireAligned(Matrix features, int[] labels) {
        Objects.requireNonNull(features, "features");
        Objects.requireNonNull(labels, "labels");
        if (features.rows() != labels.length) {
            throw new IllegalArgumentException(
                    "label count (" + labels.length + ") must equal feature row count (" + features.rows() + ")");
        }
        return features.rows();
    }

    private static Result summarize(double[] scores) {
        CompensatedSum sum = new CompensatedSum();
        for (double score : scores) {
            sum.add(score);
        }
        double mean = sum.value() / scores.length;

        CompensatedSum sqDiff = new CompensatedSum();
        for (double score : scores) {
            double d = score - mean;
            sqDiff.add(d * d);
        }
        double stdDev = scores.length > 1 ? Math.sqrt(sqDiff.value() / (scores.length - 1)) : 0.0;
        return new Result(scores, mean, stdDev);
    }

    /** Per-fold scores and summary statistics across folds. */
    public static final class Result {
        private final double[] foldScores;
        private final double mean;
        private final double stdDev;

        Result(double[] foldScores, double mean, double stdDev) {
            this.foldScores = foldScores.clone();
            this.mean = mean;
            this.stdDev = stdDev;
        }

        public double[] foldScores() {
            return foldScores.clone();
        }

        public double mean() {
            return mean;
        }

        public double stdDev() {
            return stdDev;
        }

        public int foldCount() {
            return foldScores.length;
        }
    }
}
