package tech.kayys.aljabr.ml.metrics;

import java.util.Arrays;
import java.util.Objects;

/**
 * Common classification evaluation metrics (accuracy, confusion matrix,
 * precision/recall/F1, and exact tie-aware binary ROC-AUC).
 */
public final class ClassificationMetrics {
    private ClassificationMetrics() {}

    public static double accuracy(int[] actual, int[] predicted) {
        validateLabels(actual, predicted);
        int correct = 0;
        for (int i = 0; i < actual.length; i++) {
            if (actual[i] == predicted[i]) correct++;
        }
        return (double) correct / actual.length;
    }

    /** Returns matrix {@code C[trueClass][predictedClass]}. */
    public static int[][] confusionMatrix(int[] actual, int[] predicted, int numClasses) {
        validateLabels(actual, predicted);
        if (numClasses < 2) {
            throw new IllegalArgumentException("numClasses must be >= 2");
        }
        int[][] matrix = new int[numClasses][numClasses];
        for (int i = 0; i < actual.length; i++) {
            int t = actual[i];
            int p = predicted[i];
            if (t < 0 || t >= numClasses || p < 0 || p >= numClasses) {
                throw new IllegalArgumentException(
                        "class label out of range [0, " + numClasses + "): true=" + t + ", pred=" + p);
            }
            matrix[t][p]++;
        }
        return matrix;
    }

    public static double precision(int[] actual, int[] predicted, int positiveClass) {
        validateLabels(actual, predicted);
        int tp = 0, fp = 0;
        for (int i = 0; i < actual.length; i++) {
            if (predicted[i] == positiveClass) {
                if (actual[i] == positiveClass) tp++;
                else fp++;
            }
        }
        return tp + fp == 0 ? 0.0 : (double) tp / (tp + fp);
    }

    public static double recall(int[] actual, int[] predicted, int positiveClass) {
        validateLabels(actual, predicted);
        int tp = 0, fn = 0;
        for (int i = 0; i < actual.length; i++) {
            if (actual[i] == positiveClass) {
                if (predicted[i] == positiveClass) tp++;
                else fn++;
            }
        }
        return tp + fn == 0 ? 0.0 : (double) tp / (tp + fn);
    }

    public static double f1(int[] actual, int[] predicted, int positiveClass) {
        double p = precision(actual, predicted, positiveClass);
        double r = recall(actual, predicted, positiveClass);
        return p + r == 0.0 ? 0.0 : (2.0 * p * r) / (p + r);
    }

    public static double macroF1(int[] actual, int[] predicted, int numClasses) {
        validateLabels(actual, predicted);
        if (numClasses < 2) {
            throw new IllegalArgumentException("numClasses must be >= 2");
        }
        double sum = 0.0;
        for (int c = 0; c < numClasses; c++) {
            sum += f1(actual, predicted, c);
        }
        return sum / numClasses;
    }

    /**
     * Exact binary ROC-AUC using the Mann-Whitney U rank-sum statistic with
     * average ranks assigned to tied scores.
     */
    public static double rocAuc(int[] actualBinary, double[] scores) {
        Objects.requireNonNull(actualBinary, "actualBinary");
        Objects.requireNonNull(scores, "scores");
        int n = actualBinary.length;
        if (n != scores.length || n == 0) {
            throw new IllegalArgumentException("actualBinary and scores must be non-empty and equal length");
        }
        long positives = 0;
        long negatives = 0;
        Integer[] order = new Integer[n];
        for (int i = 0; i < n; i++) {
            if (actualBinary[i] == 1) positives++;
            else if (actualBinary[i] == 0) negatives++;
            else throw new IllegalArgumentException("binary labels must be 0 or 1 at index " + i);
            if (!Double.isFinite(scores[i])) {
                throw new IllegalArgumentException("scores must be finite at index " + i);
            }
            order[i] = i;
        }
        if (positives == 0 || negatives == 0) {
            throw new IllegalArgumentException("ROC-AUC requires at least one positive and one negative sample");
        }

        Arrays.sort(order, (a, b) -> Double.compare(scores[a], scores[b]));
        double positiveRankSum = 0.0;
        int i = 0;
        while (i < n) {
            int j = i + 1;
            double score = scores[order[i]];
            while (j < n && scores[order[j]] == score) j++;
            double avgRank = (i + 1 + j) * 0.5;
            for (int k = i; k < j; k++) {
                if (actualBinary[order[k]] == 1) {
                    positiveRankSum += avgRank;
                }
            }
            i = j;
        }
        double u = positiveRankSum - (positives * (positives + 1.0)) * 0.5;
        return u / ((double) positives * negatives);
    }

    private static void validateLabels(int[] actual, int[] predicted) {
        Objects.requireNonNull(actual, "actual");
        Objects.requireNonNull(predicted, "predicted");
        if (actual.length != predicted.length) {
            throw new IllegalArgumentException("actual and predicted must have the same length");
        }
        if (actual.length == 0) {
            throw new IllegalArgumentException("metric inputs must not be empty");
        }
    }
}
