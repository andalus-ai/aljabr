package tech.kayys.aljabr.models.whisper;

import java.util.List;
import java.util.Objects;

/**
 * End-to-end dense Java reference for the Whisper audio encoder stack.
 *
 * <p>Input features use [batch, melBin, frame]. The two convolution layers
 * project features to [batch, sequence, hidden], learned positional embeddings
 * are added, and each supplied pre-norm encoder layer is applied in order.
 * This implementation is a correctness oracle, not an optimized runtime.</p>
 */
public final class WhisperEncoderCpuReference {
    private WhisperEncoderCpuReference() {
    }

    /** Immutable snapshot of the two convolutional frontend layers and positions. */
    public static final class Weights {
        private final float[][][] conv1Weight;
        private final float[] conv1Bias;
        private final float[][][] conv2Weight;
        private final float[] conv2Bias;
        private final float[][] positionalEmbedding;

        public Weights(
                float[][][] conv1Weight, float[] conv1Bias,
                float[][][] conv2Weight, float[] conv2Bias,
                float[][] positionalEmbedding) {
            this.conv1Weight = copy(conv1Weight, "conv1Weight");
            this.conv1Bias = copy(conv1Bias, "conv1Bias");
            this.conv2Weight = copy(conv2Weight, "conv2Weight");
            this.conv2Bias = copy(conv2Bias, "conv2Bias");
            this.positionalEmbedding = copy(positionalEmbedding, "positionalEmbedding");
            validateConvolution(this.conv1Weight, this.conv1Bias, "conv1");
            validateConvolution(this.conv2Weight, this.conv2Bias, "conv2");
            if (this.conv2Weight[0].length != this.conv1Weight.length) {
                throw new IllegalArgumentException("conv2 input channels must match conv1 output channels");
            }
            if (this.positionalEmbedding.length == 0 || this.positionalEmbedding[0].length == 0) {
                throw new IllegalArgumentException("positional embeddings must be non-empty");
            }
            int hidden = this.positionalEmbedding[0].length;
            for (float[] position : this.positionalEmbedding) {
                if (position == null || position.length != hidden) {
                    throw new IllegalArgumentException("positional embeddings must be rectangular");
                }
            }
            if (this.conv2Weight.length != hidden) {
                throw new IllegalArgumentException("conv2 output channels must match positional hidden width");
            }
        }

        private static void validateConvolution(float[][][] weight, float[] bias, String name) {
            if (weight.length == 0 || weight[0].length == 0 || weight[0][0].length == 0
                    || bias.length != weight.length) {
                throw new IllegalArgumentException(name + " weights and bias must be non-empty and compatible");
            }
        }

        private static float[][][] copy(float[][][] source, String name) {
            Objects.requireNonNull(source, name);
            float[][][] result = new float[source.length][][];
            for (int i = 0; i < source.length; i++) {
                Objects.requireNonNull(source[i], name + "[" + i + "]");
                result[i] = new float[source[i].length][];
                for (int j = 0; j < source[i].length; j++) {
                    result[i][j] = Objects.requireNonNull(source[i][j], name + "[" + i + "][" + j + "]").clone();
                }
            }
            return result;
        }

        private static float[][] copy(float[][] source, String name) {
            Objects.requireNonNull(source, name);
            float[][] result = new float[source.length][];
            for (int i = 0; i < source.length; i++) {
                result[i] = Objects.requireNonNull(source[i], name + "[" + i + "]").clone();
            }
            return result;
        }

        private static float[] copy(float[] source, String name) {
            return Objects.requireNonNull(source, name).clone();
        }
    }

    /**
     * Encodes log-Mel features.
     *
     * @param logMel [batch, melBin, frame]
     * @param keyMask optional [batch, encodedSequence] visibility mask
     * @param weights frontend and positional parameters
     * @param layers ordered encoder layer parameters (32 for large-v3)
     * @return encoded states [batch, encodedSequence, hidden]
     */
    public static float[][][] forward(
            float[][][] logMel,
            boolean[][] keyMask,
            Weights weights,
            List<WhisperEncoderLayerCpuReference.Weights> layers) {
        Objects.requireNonNull(logMel, "logMel");
        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(layers, "layers");
        if (layers.isEmpty()) {
            throw new IllegalArgumentException("at least one encoder layer is required");
        }
        for (WhisperEncoderLayerCpuReference.Weights layer : layers) {
            Objects.requireNonNull(layer, "encoder layer weights");
        }

        // Whisper frontend: conv1(stride 1) -> GELU -> conv2(stride 2) -> GELU.
        float[][][] first = WhisperEncoderCpuKernels.gelu(
                WhisperEncoderCpuKernels.conv1d(logMel, weights.conv1Weight, weights.conv1Bias, 1, 1));
        float[][][] second = WhisperEncoderCpuKernels.gelu(
                WhisperEncoderCpuKernels.conv1d(first, weights.conv2Weight, weights.conv2Bias, 2, 1));
        float[][][] hidden = toSequenceMajor(second);
        addPositions(hidden, weights.positionalEmbedding);
        validateMask(keyMask, hidden.length, hidden[0].length);

        for (WhisperEncoderLayerCpuReference.Weights layer : layers) {
            hidden = WhisperEncoderLayerCpuReference.forward(hidden, keyMask, layer);
        }
        return hidden;
    }

    private static float[][][] toSequenceMajor(float[][][] channelsFirst) {
        int batch = channelsFirst.length;
        int hidden = channelsFirst[0].length;
        int sequence = channelsFirst[0][0].length;
        float[][][] result = new float[batch][sequence][hidden];
        for (int b = 0; b < batch; b++) {
            if (channelsFirst[b].length != hidden) {
                throw new IllegalArgumentException("convolution output channels must be rectangular");
            }
            for (int h = 0; h < hidden; h++) {
                if (channelsFirst[b][h].length != sequence) {
                    throw new IllegalArgumentException("convolution output sequence must be rectangular");
                }
                for (int t = 0; t < sequence; t++) {
                    result[b][t][h] = channelsFirst[b][h][t];
                }
            }
        }
        return result;
    }

    private static void addPositions(float[][][] hidden, float[][] positions) {
        int sequence = hidden[0].length;
        int width = hidden[0][0].length;
        if (sequence > positions.length || width != positions[0].length) {
            throw new IllegalArgumentException("positional embedding dimensions do not cover encoder input");
        }
        for (int b = 0; b < hidden.length; b++) {
            for (int t = 0; t < sequence; t++) {
                for (int h = 0; h < width; h++) {
                    hidden[b][t][h] += positions[t][h];
                }
            }
        }
    }

    private static void validateMask(boolean[][] mask, int batch, int sequence) {
        if (mask == null) return;
        if (mask.length != batch) {
            throw new IllegalArgumentException("key mask batch dimension must match encoder input");
        }
        for (boolean[] row : mask) {
            if (row == null || row.length != sequence) {
                throw new IllegalArgumentException("key mask rows must match encoded sequence length");
            }
        }
    }
}
