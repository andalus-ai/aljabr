package tech.kayys.aljabr.models.qwen3asr.encoder;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.LinkedHashMap;
import java.util.Map;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;
import tech.kayys.aljabr.models.qwen3asr.Qwen3AsrConfig.AudioEncoderConfig;

class Qwen3AsrTensorAudioEncoderTest {
    @Test
    void assemblesSubsamplerPositionsSegmentedLayersAndOutputProjection() {
        CpuBackend backend = new CpuBackend();
        AudioEncoderConfig config = new AudioEncoderConfig(
                8, 8, 1, 2, 2, 16, 2, 4, 8, 16, 8);
        Map<String, Tensor> checkpoint = parameters(backend);
        Qwen3AsrTensorAudioEncoder encoder =
                Qwen3AsrTensorAudioEncoderFactory.from(config, checkpoint);
        checkpoint.values().forEach(Tensor::release);
        checkpoint.clear();

        float[][] logMel = new float[8][64];
        for (int mel = 0; mel < logMel.length; mel++) {
            for (int frame = 0; frame < logMel[mel].length; frame++) {
                logMel[mel][frame] = frame < 50
                        ? (float) Math.sin((mel * 64 + frame) * 0.07) : 0f;
            }
        }

        try (Qwen3AsrTensorAudioEncoder.EncoderOutput output = encoder.compute(logMel, 50)) {
            assertArrayEquals(new long[]{7, 4}, output.hiddenStates().shape().dims());
            assertArrayEquals(new int[]{0, 2, 4, 6, 7}, output.cumulativeSequenceLengths());
            assertArrayEquals(new int[]{2, 2, 2, 1}, output.validChunkTokenCounts());
            assertEquals(28, output.hiddenStates().toFloatArray().length);
            for (float value : output.hiddenStates().toFloatArray()) {
                assertTrue(Float.isFinite(value));
            }
        } finally {
            encoder.close();
            backend.close();
        }
    }

    private static Map<String, Tensor> parameters(CpuBackend backend) {
        Map<String, Tensor> values = new LinkedHashMap<>();
        put(values, backend, "subsampler.conv1.weight", filled(2 * 1 * 3 * 3, 0.0f), 2, 1, 3, 3);
        put(values, backend, "subsampler.conv1.bias", new float[2], 2);
        put(values, backend, "subsampler.conv2.weight", diagonalKernels(2), 2, 2, 3, 3);
        put(values, backend, "subsampler.conv2.bias", new float[2], 2);
        put(values, backend, "subsampler.conv3.weight", diagonalKernels(2), 2, 2, 3, 3);
        put(values, backend, "subsampler.conv3.bias", new float[2], 2);
        put(values, backend, "subsampler.projection.weight", projection(8, 2), 8, 2);

        String layer = "encoder.layers.0.";
        put(values, backend, layer + "attention_norm.scale", filled(8, 1f), 8);
        put(values, backend, layer + "attention_norm.bias", new float[8], 8);
        linear(values, backend, layer + "attention.query", identity(8), 8, 8);
        linear(values, backend, layer + "attention.key", identity(8), 8, 8);
        linear(values, backend, layer + "attention.value", identity(8), 8, 8);
        linear(values, backend, layer + "attention.output", identity(8), 8, 8);
        put(values, backend, layer + "feed_forward_norm.scale", filled(8, 1f), 8);
        put(values, backend, layer + "feed_forward_norm.bias", new float[8], 8);
        linear(values, backend, layer + "feed_forward.input", projection(16, 8), 16, 8);
        linear(values, backend, layer + "feed_forward.output", projection(8, 16), 8, 16);

        put(values, backend, "output_head.post_norm.scale", filled(8, 1f), 8);
        put(values, backend, "output_head.post_norm.bias", new float[8], 8);
        linear(values, backend, "output_head.projection1", identity(8), 8, 8);
        linear(values, backend, "output_head.projection2", projection(4, 8), 4, 8);
        return values;
    }

    private static void linear(Map<String, Tensor> values, CpuBackend backend,
            String name, float[] weight, int output, int input) {
        put(values, backend, name + ".weight", weight, output, input);
        put(values, backend, name + ".bias", new float[output], output);
    }

    private static void put(Map<String, Tensor> values, CpuBackend backend,
            String name, float[] data, long... shape) {
        values.put(name, TensorFactory.of(data, backend, shape));
    }

    private static float[] filled(int size, float value) {
        float[] result = new float[size];
        java.util.Arrays.fill(result, value);
        return result;
    }

    private static float[] diagonalKernels(int channels) {
        float[] result = new float[channels * channels * 9];
        for (int channel = 0; channel < channels; channel++) {
            result[(channel * channels + channel) * 9 + 4] = 0.5f;
        }
        return result;
    }

    private static float[] identity(int size) {
        float[] result = new float[size * size];
        for (int i = 0; i < size; i++) result[i * size + i] = 1f;
        return result;
    }

    private static float[] projection(int output, int input) {
        float[] result = new float[output * input];
        for (int row = 0; row < output; row++) {
            for (int column = 0; column < input; column++) {
                result[row * input + column] = ((row + column) % 3 == 0) ? 0.1f : 0.025f;
            }
        }
        return result;
    }
}
