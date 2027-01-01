package tech.kayys.aljabr.ml.modelselection;

import java.util.Objects;

import tech.kayys.aljabr.linalg.Matrix;
import tech.kayys.aljabr.linalg.Vector;
import tech.kayys.aljabr.numerics.SplitMix64;

/**
 * Deterministic train/test splitting backed by {@link SplitMix64}.
 */
public final class TrainTestSplit {
    private TrainTestSplit() {}

    /**
     * Splits aligned {@code features} and {@code targets} into reproducible train
     * and test partitions using a Fisher-Yates shuffle seeded with {@code seed}.
     *
     * @param testFraction fraction in {@code (0, 1)} allocated to the test split
     */
    public static Split split(Matrix features, Vector targets, double testFraction, long seed) {
        Objects.requireNonNull(features, "features");
        Objects.requireNonNull(targets, "targets");
        int n = features.rows();
        if (n != targets.size()) {
            throw new IllegalArgumentException("target count must equal feature row count");
        }
        if (n < 2) {
            throw new IllegalArgumentException("at least two observations are required to split");
        }
        if (!Double.isFinite(testFraction) || testFraction <= 0.0 || testFraction >= 1.0) {
            throw new IllegalArgumentException("testFraction must be strictly between 0 and 1");
        }

        int testCount = Math.max(1, Math.min(n - 1, (int) Math.ceil(n * testFraction)));
        int trainCount = n - testCount;

        int[] indices = new int[n];
        for (int i = 0; i < n; i++) indices[i] = i;

        SplitMix64 rng = new SplitMix64(seed);
        for (int i = n - 1; i > 0; i--) {
            int j = (int) (Math.floorMod(rng.nextLong(), (long) (i + 1)));
            int tmp = indices[i];
            indices[i] = indices[j];
            indices[j] = tmp;
        }

        int[] trainIdx = new int[trainCount];
        int[] testIdx = new int[testCount];
        System.arraycopy(indices, 0, trainIdx, 0, trainCount);
        System.arraycopy(indices, trainCount, testIdx, 0, testCount);

        return new Split(
                sliceRows(features, trainIdx),
                sliceRows(features, testIdx),
                sliceVector(targets, trainIdx),
                sliceVector(targets, testIdx),
                trainIdx,
                testIdx);
    }

    private static Matrix sliceRows(Matrix matrix, int[] indices) {
        int cols = matrix.columns();
        double[][] out = new double[indices.length][cols];
        for (int i = 0; i < indices.length; i++) {
            int srcRow = indices[i];
            for (int col = 0; col < cols; col++) {
                out[i][col] = matrix.get(srcRow, col);
            }
        }
        return Matrix.of(out);
    }

    private static Vector sliceVector(Vector vector, int[] indices) {
        double[] out = new double[indices.length];
        for (int i = 0; i < indices.length; i++) {
            out[i] = vector.get(indices[i]);
        }
        return Vector.of(out);
    }

    /** Immutable result of a train/test split. */
    public record Split(
            Matrix trainFeatures,
            Matrix testFeatures,
            Vector trainTargets,
            Vector testTargets,
            int[] trainIndices,
            int[] testIndices) {
        public Split {
            trainIndices = trainIndices.clone();
            testIndices = testIndices.clone();
        }

        @Override
        public int[] trainIndices() {
            return trainIndices.clone();
        }

        @Override
        public int[] testIndices() {
            return testIndices.clone();
        }
    }
}
