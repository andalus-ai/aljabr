package tech.kayys.aljabr.models.whisper;

import java.util.Objects;

/**
 * Deterministic dense CPU reference implementation of scaled dot-product
 * attention for Whisper encoder self-attention.
 *
 * <p>Queries, keys and values use {@code [batch, heads, sequence, headWidth]}
 * layout. An optional key mask uses {@code [batch, keySequence]} layout, where
 * {@code true} means the key is visible. Fully masked query rows produce zero
 * vectors rather than NaN values. This is a correctness oracle, not an
 * optimized production kernel.</p>
 */
public final class WhisperAttentionCpuKernels {
    private WhisperAttentionCpuKernels() {
    }

    /**
     * Computes softmax(Q K^T / sqrt(headWidth)) V independently per head.
     *
     * @param query query tensor [batch, heads, querySequence, headWidth]
     * @param key key tensor [batch, heads, keySequence, headWidth]
     * @param value value tensor [batch, heads, keySequence, valueWidth]
     * @param keyMask optional visibility mask [batch, keySequence], true = visible
     * @return attention output [batch, heads, querySequence, valueWidth]
     */
    public static float[][][][] scaledDotProductAttention(
            float[][][][] query,
            float[][][][] key,
            float[][][][] value,
            boolean[][] keyMask) {
        Objects.requireNonNull(query, "query");
        Objects.requireNonNull(key, "key");
        Objects.requireNonNull(value, "value");

        int batch = query.length;
        if (batch == 0) {
            throw new IllegalArgumentException("query batch must not be empty");
        }
        int heads = requireNonEmpty(query[0], "query heads");
        int queryLength = requireNonEmpty(query[0][0], "query sequence");
        int headWidth = requireNonEmpty(query[0][0][0], "query head width");

        int keyBatch = key.length;
        if (keyBatch != batch) {
            throw new IllegalArgumentException("query and key batch dimensions must match");
        }
        int keyHeads = requireNonEmpty(key[0], "key heads");
        int keyLength = requireNonEmpty(key[0][0], "key sequence");
        int keyWidth = requireNonEmpty(key[0][0][0], "key head width");
        if (keyHeads != heads || keyWidth != headWidth) {
            throw new IllegalArgumentException("query and key head dimensions must match");
        }

        if (value.length != batch) {
            throw new IllegalArgumentException("key and value batch dimensions must match");
        }
        int valueHeads = requireNonEmpty(value[0], "value heads");
        int valueLength = requireNonEmpty(value[0][0], "value sequence");
        int valueWidth = requireNonEmpty(value[0][0][0], "value width");
        if (valueHeads != heads || valueLength != keyLength) {
            throw new IllegalArgumentException("key and value head/sequence dimensions must match");
        }

        validateRectangular(query, batch, heads, queryLength, headWidth, "query");
        validateRectangular(key, batch, heads, keyLength, headWidth, "key");
        validateRectangular(value, batch, heads, keyLength, valueWidth, "value");
        if (keyMask != null) {
            if (keyMask.length != batch) {
                throw new IllegalArgumentException("key mask batch dimension must match");
            }
            for (boolean[] row : keyMask) {
                if (row == null || row.length != keyLength) {
                    throw new IllegalArgumentException("key mask rows must match key sequence length");
                }
            }
        }

        float[][][][] output = new float[batch][heads][queryLength][valueWidth];
        double scale = 1.0 / Math.sqrt(headWidth);
        double[] scores = new double[keyLength];

        for (int b = 0; b < batch; b++) {
            for (int h = 0; h < heads; h++) {
                for (int q = 0; q < queryLength; q++) {
                    double maxScore = Double.NEGATIVE_INFINITY;
                    for (int k = 0; k < keyLength; k++) {
                        if (keyMask != null && !keyMask[b][k]) {
                            scores[k] = Double.NEGATIVE_INFINITY;
                            continue;
                        }
                        double dot = 0.0;
                        for (int d = 0; d < headWidth; d++) {
                            dot += (double) query[b][h][q][d] * key[b][h][k][d];
                        }
                        scores[k] = dot * scale;
                        maxScore = Math.max(maxScore, scores[k]);
                    }

                    // A fully masked row has no probability mass and maps to zero.
                    if (maxScore == Double.NEGATIVE_INFINITY) {
                        continue;
                    }

                    double denominator = 0.0;
                    for (int k = 0; k < keyLength; k++) {
                        if (scores[k] != Double.NEGATIVE_INFINITY) {
                            scores[k] = Math.exp(scores[k] - maxScore);
                            denominator += scores[k];
                        } else {
                            scores[k] = 0.0;
                        }
                    }
                    if (!(denominator > 0.0) || !Double.isFinite(denominator)) {
                        throw new ArithmeticException("attention softmax normalization is not finite");
                    }

                    for (int k = 0; k < keyLength; k++) {
                        double probability = scores[k] / denominator;
                        if (probability == 0.0) {
                            continue;
                        }
                        for (int d = 0; d < valueWidth; d++) {
                            output[b][h][q][d] += (float) (probability * value[b][h][k][d]);
                        }
                    }
                }
            }
        }
        return output;
    }

    private static int requireNonEmpty(float[][][] values, String name) {
        if (values == null || values.length == 0 || values[0] == null) {
            throw new IllegalArgumentException(name + " must not be empty");
        }
        return values.length;
    }

    private static int requireNonEmpty(float[][] values, String name) {
        if (values == null || values.length == 0 || values[0] == null) {
            throw new IllegalArgumentException(name + " must not be empty");
        }
        return values.length;
    }

    private static int requireNonEmpty(float[] values, String name) {
        if (values == null || values.length == 0) {
            throw new IllegalArgumentException(name + " must not be empty");
        }
        return values.length;
    }

    private static void validateRectangular(
            float[][][][] tensor, int batch, int heads, int sequence, int width, String name) {
        for (int b = 0; b < batch; b++) {
            if (tensor[b] == null || tensor[b].length != heads) {
                throw new IllegalArgumentException(name + " head dimensions must be rectangular");
            }
            for (int h = 0; h < heads; h++) {
                if (tensor[b][h] == null || tensor[b][h].length != sequence) {
                    throw new IllegalArgumentException(name + " sequence dimensions must be rectangular");
                }
                for (int s = 0; s < sequence; s++) {
                    if (tensor[b][h][s] == null || tensor[b][h][s].length != width) {
                        throw new IllegalArgumentException(name + " feature dimensions must be rectangular");
                    }
                }
            }
        }
    }
}
