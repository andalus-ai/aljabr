package tech.kayys.aljabr.safetensor.qwen3asr;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import tech.kayys.aljabr.models.qwen3asr.Qwen3AsrConfig;
import tech.kayys.aljabr.models.qwen3asr.encoder.Qwen3AsrAudioEncoder;
import tech.kayys.aljabr.models.qwen3asr.encoder.Qwen3AsrAudioEncoderLayer;
import tech.kayys.aljabr.models.qwen3asr.encoder.Qwen3AsrAudioEncoderOutputHead;
import tech.kayys.aljabr.models.qwen3asr.encoder.Qwen3AsrConv2dFrontend;
import tech.kayys.aljabr.models.qwen3asr.encoder.Qwen3AsrSinusoidalPositionEmbedding;
import tech.kayys.aljabr.safetensor.loader.SafetensorTensor;

/**
 * Explicit materializer for the scalar correctness-reference encoder.
 *
 * <p>This adapter intentionally converts checkpoint tensors into the heap
 * arrays consumed by the scalar reference classes. It is not the production
 * inference path. A caller must provide a heap budget; the estimate includes
 * both the retained float arrays and one transient flattened conversion
 * buffer per tensor. Production execution should consume the borrowed FFM
 * segments through Aljabr tensor/backend operations instead.</p>
 */
public final class Qwen3AsrSafetensorReferenceEncoderFactory {
    private static final long FLOAT_BYTES = Float.BYTES;

    private Qwen3AsrSafetensorReferenceEncoderFactory() {}

    public static Qwen3AsrAudioEncoder materialize(
            Qwen3AsrSafetensorCheckpoint checkpoint,
            Qwen3AsrConfig.AudioEncoderConfig config,
            long maxEstimatedHeapBytes) {
        Objects.requireNonNull(checkpoint, "checkpoint");
        Objects.requireNonNull(config, "config");
        if (maxEstimatedHeapBytes <= 0) {
            throw new IllegalArgumentException("maxEstimatedHeapBytes must be positive");
        }

        long elementCount = 0;
        long largestTensorElements = 0;
        for (String parameterName : checkpoint.parameterBindings().values()) {
            long elements = checkpoint.tensor(parameterName).numElements();
            elementCount = Math.addExact(elementCount, elements);
            largestTensorElements = Math.max(largestTensorElements, elements);
        }
        // Retained float payloads plus the largest temporary flattened array.
        long estimatedPeakBytes = Math.multiplyExact(
                Math.addExact(elementCount, largestTensorElements), FLOAT_BYTES);
        if (estimatedPeakBytes > maxEstimatedHeapBytes) {
            throw new IllegalArgumentException("Qwen3-ASR scalar reference materialization is estimated to need "
                    + estimatedPeakBytes + " heap bytes, exceeding caller budget " + maxEstimatedHeapBytes
                    + "; use the production tensor/backend path for large checkpoints");
        }

        Qwen3AsrConv2dFrontend.Weights convolutionWeights = convolutionWeights(checkpoint, config);
        Qwen3AsrConv2dFrontend convolution = Qwen3AsrConv2dFrontend.from(config, convolutionWeights);
        List<Qwen3AsrAudioEncoderLayer> layers = new ArrayList<>(config.layers());
        for (int index = 0; index < config.layers(); index++) {
            layers.add(Qwen3AsrAudioEncoderLayer.from(config, layerWeights(checkpoint, index, config)));
        }
        Qwen3AsrAudioEncoderOutputHead outputHead =
                Qwen3AsrAudioEncoderOutputHead.from(config, outputHeadWeights(checkpoint, config));
        return new Qwen3AsrAudioEncoder(config, convolution,
                Qwen3AsrSinusoidalPositionEmbedding.from(config), layers, outputHead);
    }

    private static Qwen3AsrConv2dFrontend.Weights convolutionWeights(
            Qwen3AsrSafetensorCheckpoint checkpoint, Qwen3AsrConfig.AudioEncoderConfig config) {
        int channels = config.downsampleHiddenSize();
        int frequency = downsample(downsample(downsample(config.numMelBins())));
        return new Qwen3AsrConv2dFrontend.Weights(
                conv(checkpoint, "conv2d1", channels, 1),
                conv(checkpoint, "conv2d2", channels, channels),
                conv(checkpoint, "conv2d3", channels, channels),
                matrix(checkpoint, "conv_out.weight", config.modelDimension(), channels * frequency));
    }

    private static Qwen3AsrConv2dFrontend.Conv2dWeights conv(
            Qwen3AsrSafetensorCheckpoint checkpoint, String name, int outputChannels, int inputChannels) {
        float[][][][] kernel = tensor4(checkpoint, name + ".weight",
                outputChannels, inputChannels, 3, 3);
        float[] bias = vector(checkpoint, name + ".bias", outputChannels);
        return new Qwen3AsrConv2dFrontend.Conv2dWeights(kernel, bias);
    }

    private static Qwen3AsrAudioEncoderLayer.Weights layerWeights(
            Qwen3AsrSafetensorCheckpoint checkpoint, int layer, Qwen3AsrConfig.AudioEncoderConfig config) {
        String prefix = "layers." + layer + ".";
        int hidden = config.modelDimension();
        int feedForward = config.feedForwardDimension();
        String attention = prefix + "self_attn.";
        return new Qwen3AsrAudioEncoderLayer.Weights(
                vector(checkpoint, prefix + "self_attn_layer_norm.weight", hidden),
                vector(checkpoint, prefix + "self_attn_layer_norm.bias", hidden),
                matrix(checkpoint, attention + "q_proj.weight", hidden, hidden),
                vector(checkpoint, attention + "q_proj.bias", hidden),
                matrix(checkpoint, attention + "k_proj.weight", hidden, hidden),
                vector(checkpoint, attention + "k_proj.bias", hidden),
                matrix(checkpoint, attention + "v_proj.weight", hidden, hidden),
                vector(checkpoint, attention + "v_proj.bias", hidden),
                matrix(checkpoint, attention + "out_proj.weight", hidden, hidden),
                vector(checkpoint, attention + "out_proj.bias", hidden),
                vector(checkpoint, prefix + "final_layer_norm.weight", hidden),
                vector(checkpoint, prefix + "final_layer_norm.bias", hidden),
                matrix(checkpoint, prefix + "fc1.weight", feedForward, hidden),
                vector(checkpoint, prefix + "fc1.bias", feedForward),
                matrix(checkpoint, prefix + "fc2.weight", hidden, feedForward),
                vector(checkpoint, prefix + "fc2.bias", hidden),
                1.0e-5);
    }

    private static Qwen3AsrAudioEncoderOutputHead.Weights outputHeadWeights(
            Qwen3AsrSafetensorCheckpoint checkpoint, Qwen3AsrConfig.AudioEncoderConfig config) {
        int hidden = config.modelDimension();
        return new Qwen3AsrAudioEncoderOutputHead.Weights(
                vector(checkpoint, "ln_post.weight", hidden),
                vector(checkpoint, "ln_post.bias", hidden),
                matrix(checkpoint, "proj1.weight", hidden, hidden),
                vector(checkpoint, "proj1.bias", hidden),
                matrix(checkpoint, "proj2.weight", config.outputDimension(), hidden),
                vector(checkpoint, "proj2.bias", config.outputDimension()));
    }

    private static float[] vector(Qwen3AsrSafetensorCheckpoint checkpoint, String suffix, int expected) {
        SafetensorTensor tensor = checkpoint.tensor(checkpointName(suffix));
        requireShape(tensor, expected);
        return tensor.toFloatArray();
    }

    private static float[][] matrix(
            Qwen3AsrSafetensorCheckpoint checkpoint, String suffix, int rows, int columns) {
        SafetensorTensor tensor = checkpoint.tensor(checkpointName(suffix));
        requireShape(tensor, rows, columns);
        return reshape2d(tensor.toFloatArray(), rows, columns);
    }

    private static float[][][][] tensor4(Qwen3AsrSafetensorCheckpoint checkpoint, String suffix,
            int dim0, int dim1, int dim2, int dim3) {
        SafetensorTensor tensor = checkpoint.tensor(checkpointName(suffix));
        requireShape(tensor, dim0, dim1, dim2, dim3);
        float[] flat = tensor.toFloatArray();
        float[][][][] result = new float[dim0][dim1][dim2][dim3];
        int offset = 0;
        for (int a = 0; a < dim0; a++)
            for (int b = 0; b < dim1; b++)
                for (int c = 0; c < dim2; c++) {
                    System.arraycopy(flat, offset, result[a][b][c], 0, dim3);
                    offset += dim3;
                }
        return result;
    }

    private static float[][] reshape2d(float[] flat, int rows, int columns) {
        float[][] result = new float[rows][columns];
        for (int row = 0; row < rows; row++)
            System.arraycopy(flat, row * columns, result[row], 0, columns);
        return result;
    }

    private static void requireShape(SafetensorTensor tensor, int... expected) {
        long[] actual = tensor.shape();
        if (actual.length != expected.length) {
            throw new IllegalArgumentException("tensor '" + tensor.name() + "' expected rank "
                    + expected.length + ", got " + actual.length);
        }
        for (int i = 0; i < expected.length; i++) {
            if (actual[i] != expected[i]) {
                throw new IllegalArgumentException("tensor '" + tensor.name() + "' expected shape "
                        + java.util.Arrays.toString(expected) + ", got " + java.util.Arrays.toString(actual));
            }
        }
    }

    private static String checkpointName(String suffix) {
        return tech.kayys.aljabr.models.qwen3asr.Qwen3AsrAudioCheckpointMapper.CHECKPOINT_PREFIX + suffix;
    }

    private static int downsample(int dimension) {
        return (dimension + 1) / 2;
    }
}
