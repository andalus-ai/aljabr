package tech.kayys.aljabr.models.whisper;

import java.util.Objects;

/**
 * One pre-normalized Whisper encoder layer composed from the dense CPU
 * reference kernels. This is a correctness oracle, not an optimized runtime.
 *
 * <p>Hidden states use {@code [batch, sequence, hidden]} layout. Projection
 * matrices use {@code [output, input]} layout. The layer follows the Whisper
 * encoder ordering: normalize, self-attend, residual; normalize, feed-forward
 * (GELU), residual.</p>
 */
public final class WhisperEncoderLayerCpuReference {
    private WhisperEncoderLayerCpuReference() {
    }

    /**
     * Immutable snapshot of one layer's parameters. All supplied arrays are
     * defensively copied so callers cannot mutate parameters after creation.
     */
    public static final class Weights {
        private final int attentionHeads;
        private final float[][] queryWeight;
        private final float[] queryBias;
        private final float[][] keyWeight;
        private final float[] keyBias;
        private final float[][] valueWeight;
        private final float[] valueBias;
        private final float[][] attentionOutputWeight;
        private final float[] attentionOutputBias;
        private final float[] attentionNormWeight;
        private final float[] attentionNormBias;
        private final float[][] feedForwardInputWeight;
        private final float[] feedForwardInputBias;
        private final float[][] feedForwardOutputWeight;
        private final float[] feedForwardOutputBias;
        private final float[] feedForwardNormWeight;
        private final float[] feedForwardNormBias;
        private final float epsilon;

        public Weights(
                int attentionHeads,
                float[][] queryWeight, float[] queryBias,
                float[][] keyWeight, float[] keyBias,
                float[][] valueWeight, float[] valueBias,
                float[][] attentionOutputWeight, float[] attentionOutputBias,
                float[] attentionNormWeight, float[] attentionNormBias,
                float[][] feedForwardInputWeight, float[] feedForwardInputBias,
                float[][] feedForwardOutputWeight, float[] feedForwardOutputBias,
                float[] feedForwardNormWeight, float[] feedForwardNormBias,
                float epsilon) {
            if (attentionHeads <= 0) {
                throw new IllegalArgumentException("attentionHeads must be positive");
            }
            if (!(epsilon > 0.0f) || !Float.isFinite(epsilon)) {
                throw new IllegalArgumentException("epsilon must be finite and positive");
            }
            this.attentionHeads = attentionHeads;
            this.queryWeight = copy(queryWeight, "queryWeight");
            this.queryBias = copy(queryBias, "queryBias");
            this.keyWeight = copy(keyWeight, "keyWeight");
            this.keyBias = copy(keyBias, "keyBias");
            this.valueWeight = copy(valueWeight, "valueWeight");
            this.valueBias = copy(valueBias, "valueBias");
            this.attentionOutputWeight = copy(attentionOutputWeight, "attentionOutputWeight");
            this.attentionOutputBias = copy(attentionOutputBias, "attentionOutputBias");
            this.attentionNormWeight = copy(attentionNormWeight, "attentionNormWeight");
            this.attentionNormBias = copy(attentionNormBias, "attentionNormBias");
            this.feedForwardInputWeight = copy(feedForwardInputWeight, "feedForwardInputWeight");
            this.feedForwardInputBias = copy(feedForwardInputBias, "feedForwardInputBias");
            this.feedForwardOutputWeight = copy(feedForwardOutputWeight, "feedForwardOutputWeight");
            this.feedForwardOutputBias = copy(feedForwardOutputBias, "feedForwardOutputBias");
            this.feedForwardNormWeight = copy(feedForwardNormWeight, "feedForwardNormWeight");
            this.feedForwardNormBias = copy(feedForwardNormBias, "feedForwardNormBias");
            this.epsilon = epsilon;
        }

        private static float[][] copy(float[][] source, String name) {
            Objects.requireNonNull(source, name);
            float[][] result = new float[source.length][];
            for (int i = 0; i < source.length; i++) {
                result[i] = copy(source[i], name + "[" + i + "]");
            }
            return result;
        }

        private static float[] copy(float[] source, String name) {
            Objects.requireNonNull(source, name);
            return source.clone();
        }
    }

    /**
     * Executes one Whisper encoder layer.
     *
     * @param hiddenStates input [batch, sequence, hidden]
     * @param keyMask optional [batch, sequence] mask; true means visible
     * @param weights layer parameters
     * @return output [batch, sequence, hidden]
     */
    public static float[][][] forward(
            float[][][] hiddenStates, boolean[][] keyMask, Weights weights) {
        Objects.requireNonNull(hiddenStates, "hiddenStates");
        Objects.requireNonNull(weights, "weights");
        Shape shape = shapeOf(hiddenStates);
        if (shape.hidden % weights.attentionHeads != 0) {
            throw new IllegalArgumentException(
                    "hidden width must be divisible by attention head count");
        }
        int headWidth = shape.hidden / weights.attentionHeads;

        float[][][] attentionInput = WhisperEncoderCpuKernels.layerNorm(
                hiddenStates, weights.attentionNormWeight,
                weights.attentionNormBias, weights.epsilon);
        float[][][] query = WhisperEncoderCpuKernels.linear(
                attentionInput, weights.queryWeight, weights.queryBias);
        float[][][] key = WhisperEncoderCpuKernels.linear(
                attentionInput, weights.keyWeight, weights.keyBias);
        float[][][] value = WhisperEncoderCpuKernels.linear(
                attentionInput, weights.valueWeight, weights.valueBias);

        requireHiddenProjection(query, shape, "query");
        requireHiddenProjection(key, shape, "key");
        requireHiddenProjection(value, shape, "value");

        float[][][][] attended = WhisperAttentionCpuKernels.scaledDotProductAttention(
                splitHeads(query, weights.attentionHeads, headWidth),
                splitHeads(key, weights.attentionHeads, headWidth),
                splitHeads(value, weights.attentionHeads, headWidth),
                keyMask);
        float[][][] attentionOutput = WhisperEncoderCpuKernels.linear(
                mergeHeads(attended, shape), weights.attentionOutputWeight,
                weights.attentionOutputBias);
        requireHiddenProjection(attentionOutput, shape, "attention output");
        float[][][] attentionResidual = add(hiddenStates, attentionOutput);

        float[][][] feedForwardInput = WhisperEncoderCpuKernels.layerNorm(
                attentionResidual, weights.feedForwardNormWeight,
                weights.feedForwardNormBias, weights.epsilon);
        float[][][] expanded = WhisperEncoderCpuKernels.linear(
                feedForwardInput, weights.feedForwardInputWeight,
                weights.feedForwardInputBias);
        float[][][] activated = WhisperEncoderCpuKernels.gelu(expanded);
        float[][][] feedForwardOutput = WhisperEncoderCpuKernels.linear(
                activated, weights.feedForwardOutputWeight,
                weights.feedForwardOutputBias);
        requireHiddenProjection(feedForwardOutput, shape, "feed-forward output");
        return add(attentionResidual, feedForwardOutput);
    }

    private static float[][][][] splitHeads(float[][][] input, int heads, int headWidth) {
        int batch = input.length;
        int sequence = input[0].length;
        float[][][][] result = new float[batch][heads][sequence][headWidth];
        for (int b = 0; b < batch; b++) {
            for (int t = 0; t < sequence; t++) {
                for (int h = 0; h < heads; h++) {
                    System.arraycopy(input[b][t], h * headWidth, result[b][h][t], 0, headWidth);
                }
            }
        }
        return result;
    }

    private static float[][][] mergeHeads(float[][][][] input, Shape shape) {
        float[][][] result = new float[shape.batch][shape.sequence][shape.hidden];
        for (int b = 0; b < shape.batch; b++) {
            for (int h = 0; h < input[b].length; h++) {
                for (int t = 0; t < shape.sequence; t++) {
                    System.arraycopy(input[b][h][t], 0, result[b][t],
                            h * input[b][h][t].length, input[b][h][t].length);
                }
            }
        }
        return result;
    }

    private static float[][][] add(float[][][] left, float[][][] right) {
        float[][][] result = new float[left.length][left[0].length][left[0][0].length];
        for (int b = 0; b < left.length; b++) {
            for (int t = 0; t < left[b].length; t++) {
                for (int h = 0; h < left[b][t].length; h++) {
                    result[b][t][h] = left[b][t][h] + right[b][t][h];
                }
            }
        }
        return result;
    }

    private static void requireHiddenProjection(float[][][] tensor, Shape expected, String name) {
        if (tensor.length != expected.batch) {
            throw new IllegalArgumentException(name + " batch dimension mismatch");
        }
        for (float[][] sample : tensor) {
            if (sample == null || sample.length != expected.sequence) {
                throw new IllegalArgumentException(name + " sequence dimension mismatch");
            }
            for (float[] token : sample) {
                if (token == null || token.length != expected.hidden) {
                    throw new IllegalArgumentException(name + " hidden dimension mismatch");
                }
            }
        }
    }

    private static Shape shapeOf(float[][][] tensor) {
        if (tensor.length == 0 || tensor[0] == null || tensor[0].length == 0
                || tensor[0][0] == null || tensor[0][0].length == 0) {
            throw new IllegalArgumentException("hidden states must have non-empty dimensions");
        }
        int sequence = tensor[0].length;
        int hidden = tensor[0][0].length;
        for (float[][] sample : tensor) {
            if (sample == null || sample.length != sequence) {
                throw new IllegalArgumentException("hidden-state sequence dimensions must be rectangular");
            }
            for (float[] token : sample) {
                if (token == null || token.length != hidden) {
                    throw new IllegalArgumentException("hidden-state feature dimensions must be rectangular");
                }
            }
        }
        return new Shape(tensor.length, sequence, hidden);
    }

    private record Shape(int batch, int sequence, int hidden) {
    }
}
