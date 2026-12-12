package tech.kayys.aljabr.models.whisper;

import java.util.Objects;

/**
 * Complete 32-layer-capable Whisper encoder composition over the dense CPU
 * reference kernels. This is a correctness path, not an optimized runtime.
 *
 * <p>Input log-Mel features use {@code [batch, melBin, frame]}. The frontend
 * applies Whisper's two convolutional layers (GELU after each), adds learned
 * positional embeddings, executes encoder layers sequentially, and applies
 * the post-stack layer norm. A layer provider lets callers load/release one
 * layer's parameters at a time rather than retaining the entire checkpoint.</p>
 */
public final class WhisperEncoderCpuReference {
    private WhisperEncoderCpuReference() {
    }

    @FunctionalInterface
    public interface LayerWeightsProvider {
        WhisperEncoderLayerCpuReference.Weights load(int layerIndex);
    }

    /**
     * Runs the full encoder.
     *
     * @param logMel input features [batch, melBin, frame]
     * @param conv1Weight [hidden, melBin, 3]
     * @param conv1Bias [hidden]
     * @param conv2Weight [hidden, hidden, 3]
     * @param conv2Bias [hidden]
     * @param positionalEmbedding [maxSourcePositions, hidden]
     * @param layerCount number of sequential encoder layers
     * @param layerWeights provider invoked once per layer in ascending order
     * @param finalNormWeight encoder post-stack norm scale
     * @param finalNormBias encoder post-stack norm bias
     * @param epsilon layer-normalization epsilon
     * @param keyMask optional [batch, encodedSequence] visibility mask
     * @return encoded states [batch, encodedSequence, hidden]
     */
    public static float[][][] forward(
            float[][][] logMel,
            float[][][] conv1Weight, float[] conv1Bias,
            float[][][] conv2Weight, float[] conv2Bias,
            float[][] positionalEmbedding,
            int layerCount, LayerWeightsProvider layerWeights,
            float[] finalNormWeight, float[] finalNormBias,
            float epsilon, boolean[][] keyMask) {
        Objects.requireNonNull(logMel, "logMel");
        Objects.requireNonNull(layerWeights, "layerWeights");
        Objects.requireNonNull(positionalEmbedding, "positionalEmbedding");
        if (layerCount <= 0) {
            throw new IllegalArgumentException("layerCount must be positive");
        }

        float[][][] hidden = WhisperEncoderCpuKernels.conv1d(
                logMel, conv1Weight, conv1Bias, 1, 1);
        hidden = WhisperEncoderCpuKernels.gelu(hidden);
        hidden = WhisperEncoderCpuKernels.conv1d(
                hidden, conv2Weight, conv2Bias, 2, 1);
        hidden = WhisperEncoderCpuKernels.gelu(hidden);
        hidden = channelsFirstToSequenceFirst(hidden);

        int sequence = hidden[0].length;
        int width = hidden[0][0].length;
        if (sequence > positionalEmbedding.length) {
            throw new IllegalArgumentException("encoded sequence exceeds positional embedding capacity");
        }
        if (finalNormWeight == null || finalNormBias == null
                || finalNormWeight.length != width || finalNormBias.length != width) {
            throw new IllegalArgumentException("final layer norm width mismatch");
        }
        if (keyMask != null) {
            if (keyMask.length != hidden.length) {
                throw new IllegalArgumentException("key mask batch dimension mismatch");
            }
            for (boolean[] row : keyMask) {
                if (row == null || row.length != sequence) {
                    throw new IllegalArgumentException("key mask sequence dimension mismatch");
                }
            }
        }
        for (int position = 0; position < sequence; position++) {
            if (positionalEmbedding[position] == null || positionalEmbedding[position].length != width) {
                throw new IllegalArgumentException("positional embedding width mismatch");
            }
        }
        addPositions(hidden, positionalEmbedding);

        for (int layer = 0; layer < layerCount; layer++) {
            WhisperEncoderLayerCpuReference.Weights weights =
                    Objects.requireNonNull(layerWeights.load(layer),
                            "layerWeights.load(" + layer + ")");
            hidden = WhisperEncoderLayerCpuReference.forward(hidden, keyMask, weights);
        }
        return WhisperEncoderCpuKernels.layerNorm(
                hidden, finalNormWeight, finalNormBias, epsilon);
    }

    private static float[][][] channelsFirstToSequenceFirst(float[][][] input) {
        int batch = input.length;
        int channels = input[0].length;
        int sequence = input[0][0].length;
        float[][][] output = new float[batch][sequence][channels];
        for (int b = 0; b < batch; b++) {
            if (input[b].length != channels) {
                throw new IllegalArgumentException("convolution output channels must be rectangular");
            }
            for (int c = 0; c < channels; c++) {
                if (input[b][c].length != sequence) {
                    throw new IllegalArgumentException("convolution output sequence must be rectangular");
                }
                for (int t = 0; t < sequence; t++) {
                    output[b][t][c] = input[b][c][t];
                }
            }
        }
        return output;
    }

    private static void addPositions(float[][][] hidden, float[][] positions) {
        for (int b = 0; b < hidden.length; b++) {
            for (int t = 0; t < hidden[b].length; t++) {
                for (int h = 0; h < hidden[b][t].length; h++) {
                    hidden[b][t][h] += positions[t][h];
                }
            }
        }
    }
}
