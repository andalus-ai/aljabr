package tech.kayys.aljabr.ml.modelselection;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

import tech.kayys.aljabr.linalg.Matrix;
import tech.kayys.aljabr.linalg.Vector;
import tech.kayys.aljabr.numerics.SplitMix64;

/**
 * Deterministic K-Fold cross-validation splitter matching scikit-learn's
 * {@code KFold} index distribution: the first {@code n % nSplits} folds receive
 * one extra validation sample so every observation appears in exactly one
 * validation fold.
 */
public final class KFold {
    private KFold() {}

    /** Creates {@code nSplits} deterministic contiguous folds without shuffling. */
    public static List<Fold> split(int sampleCount, int nSplits) {
        return createFolds(sampleCount, nSplits, false, 0L);
    }

    /** Creates {@code nSplits} deterministic folds shuffled via {@link SplitMix64}. */
    public static List<Fold> split(int sampleCount, int nSplits, long seed) {
        return createFolds(sampleCount, nSplits, true, seed);
    }

    private static List<Fold> createFolds(int sampleCount, int nSplits, boolean shuffle, long seed) {
        if (nSplits < 2) {
            throw new IllegalArgumentException("nSplits must be at least 2, got " + nSplits);
        }
        if (sampleCount < nSplits) {
            throw new IllegalArgumentException(
                    "sampleCount (" + sampleCount + ") must be >= nSplits (" + nSplits + ")");
        }

        int[] indices = new int[sampleCount];
        for (int i = 0; i < sampleCount; i++) {
            indices[i] = i;
        }
        if (shuffle) {
            SplitMix64 rng = new SplitMix64(seed);
            for (int i = sampleCount - 1; i > 0; i--) {
                int j = (int) Math.floorMod(rng.nextLong(), (long) (i + 1));
                int tmp = indices[i];
                indices[i] = indices[j];
                indices[j] = tmp;
            }
        }

        int baseSize = sampleCount / nSplits;
        int remainder = sampleCount % nSplits;
        List<Fold> folds = new ArrayList<>(nSplits);
        int offset = 0;
        for (int f = 0; f < nSplits; f++) {
            int valSize = baseSize + (f < remainder ? 1 : 0);
            int[] valIdx = new int[valSize];
            System.arraycopy(indices, offset, valIdx, 0, valSize);

            int trainSize = sampleCount - valSize;
            int[] trainIdx = new int[trainSize];
            System.arraycopy(indices, 0, trainIdx, 0, offset);
            System.arraycopy(indices, offset + valSize, trainIdx, offset, sampleCount - (offset + valSize));

            folds.add(new Fold(f, trainIdx, valIdx));
            offset += valSize;
        }
        return List.copyOf(folds);
    }

    /** Selects rows from {@code matrix} in the order given by {@code indices}. */
    static Matrix sliceRows(Matrix matrix, int[] indices) {
        Objects.requireNonNull(matrix, "matrix");
        Objects.requireNonNull(indices, "indices");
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

    /** Selects elements from {@code vector} in the order given by {@code indices}. */
    static Vector sliceVector(Vector vector, int[] indices) {
        Objects.requireNonNull(vector, "vector");
        Objects.requireNonNull(indices, "indices");
        double[] out = new double[indices.length];
        for (int i = 0; i < indices.length; i++) {
            out[i] = vector.get(indices[i]);
        }
        return Vector.of(out);
    }

    /** Selects elements from {@code labels} in the order given by {@code indices}. */
    static int[] sliceInts(int[] labels, int[] indices) {
        Objects.requireNonNull(labels, "labels");
        Objects.requireNonNull(indices, "indices");
        int[] out = new int[indices.length];
        for (int i = 0; i < indices.length; i++) {
            out[i] = labels[indices[i]];
        }
        return out;
    }

    /** Single train/validation index partition with defensive copies. */
    public static final class Fold {
        private final int foldIndex;
        private final int[] trainIndices;
        private final int[] validationIndices;

        Fold(int foldIndex, int[] trainIndices, int[] validationIndices) {
            this.foldIndex = foldIndex;
            this.trainIndices = trainIndices.clone();
            this.validationIndices = validationIndices.clone();
        }

        public int foldIndex() {
            return foldIndex;
        }

        public int[] trainIndices() {
            return trainIndices.clone();
        }

        public int[] validationIndices() {
            return validationIndices.clone();
        }
    }
}
