package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.LinkedHashMap;
import java.util.Map;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

import static org.junit.jupiter.api.Assertions.*;

class Qwen3OmniMoeAudioTransformerLayerTest {
    private static Qwen3OmniMoeConfig.AudioEncoderConfig config() {
        return new Qwen3OmniMoeConfig.AudioEncoderConfig(
                8, 1, 2, 16, 8, 12, 2, 500,
                8, 32, 1500, 0.0);
    }

    @Test
    void zeroProjectionLayerPreservesResidualInputAndRespectsPackedBoundaries() {
        CpuBackend backend = new CpuBackend();
        Map<String, Tensor> parameters = layerParameters(backend);
        var layer = Qwen3OmniMoeAudioTransformerLayerFactory.from(config(), 0, parameters);
        parameters.values().forEach(Tensor::release);
        float[] values = new float[3 * 8];
        for (int i = 0; i < values.length; i++) values[i] = i * 0.125f - 0.5f;

        try (Tensor input = TensorFactory.of(values, backend, 3, 8);
             Tensor output = layer.compute(input, new int[]{0, 2, 3})) {
            assertArrayEquals(input.toFloatArray(), output.toFloatArray(), 1.0e-6f);
        } finally {
            layer.close();
            backend.close();
        }
    }

    @Test
    void rejectsInvalidAttentionWindowBoundaries() {
        CpuBackend backend = new CpuBackend();
        Map<String, Tensor> parameters = layerParameters(backend);
        var layer = Qwen3OmniMoeAudioTransformerLayerFactory.from(config(), 0, parameters);
        parameters.values().forEach(Tensor::release);
        try (Tensor input = TensorFactory.zeros(backend, 3, 8)) {
            assertThrows(IllegalArgumentException.class,
                    () -> layer.compute(input, new int[]{0, 2, 2, 3}));
        } finally {
            layer.close();
            backend.close();
        }
    }

    @Test
    void sinusoidalPositionsAreBroadcastAcrossChunksAndRestartAtZero() {
        CpuBackend backend = new CpuBackend();
        var positions = new Qwen3OmniMoeAudioSinusoidalPositions(16, 4);
        try (Tensor input = TensorFactory.zeros(backend, 2, 3, 4);
             Tensor output = positions.addToChunks(input)) {
            assertArrayEquals(new long[]{2, 3, 4}, output.shape().dims());
            float[] values = output.toFloatArray();
            assertEquals(0.0f, values[0], 1.0e-7f);
            assertEquals(0.0f, values[1], 1.0e-7f);
            assertEquals(1.0f, values[2], 1.0e-7f);
            assertEquals(1.0f, values[3], 1.0e-7f);
            assertArrayEquals(
                    java.util.Arrays.copyOfRange(values, 0, 12),
                    java.util.Arrays.copyOfRange(values, 12, 24),
                    1.0e-7f);
        } finally {
            backend.close();
        }
    }


    @Test
    void assembledStackAppliesOutputHeadAndPreservesCallerParameterOwnership() {
        CpuBackend backend = new CpuBackend();
        Map<String, Tensor> parameters = layerParameters(backend);
        parameters.put("audio.output_norm.weight", ones(backend, 8));
        parameters.put("audio.output_norm.bias", zeros(backend, 8));
        addLinear(parameters, backend, "audio.projection1", 8, 8);
        addLinear(parameters, backend, "audio.projection2", 12, 8);
        var stack = Qwen3OmniMoeAudioTransformerStackFactory.from(config(), parameters);
        parameters.values().forEach(Tensor::release);

        try (Tensor input = TensorFactory.zeros(backend, 3, 8);
             Tensor output = stack.compute(input, new int[]{0, 2, 3})) {
            assertArrayEquals(new long[]{3, 12}, output.shape().dims());
            for (float value : output.toFloatArray()) assertEquals(0.0f, value, 1.0e-7f);
        } finally {
            stack.close();
            backend.close();
        }
    }

    private static Map<String, Tensor> layerParameters(CpuBackend backend) {
        int hidden = 8;
        int intermediate = 16;
        Map<String, Tensor> result = new LinkedHashMap<>();
        result.put("audio.layers.0.attention_norm.weight", ones(backend, hidden));
        result.put("audio.layers.0.attention_norm.bias", zeros(backend, hidden));
        addLinear(result, backend, "audio.layers.0.attention.query", hidden, hidden);
        addLinear(result, backend, "audio.layers.0.attention.key", hidden, hidden);
        addLinear(result, backend, "audio.layers.0.attention.value", hidden, hidden);
        addLinear(result, backend, "audio.layers.0.attention.output", hidden, hidden);
        result.put("audio.layers.0.feed_forward_norm.weight", ones(backend, hidden));
        result.put("audio.layers.0.feed_forward_norm.bias", zeros(backend, hidden));
        addLinear(result, backend, "audio.layers.0.feed_forward.input", intermediate, hidden);
        addLinear(result, backend, "audio.layers.0.feed_forward.output", hidden, intermediate);
        return result;
    }

    private static void addLinear(Map<String, Tensor> target, CpuBackend backend,
            String prefix, int output, int input) {
        target.put(prefix + ".weight", zeros(backend, output, input));
        target.put(prefix + ".bias", zeros(backend, output));
    }

    private static Tensor zeros(CpuBackend backend, long... shape) {
        return TensorFactory.zeros(backend, shape);
    }

    private static Tensor ones(CpuBackend backend, int width) {
        float[] values = new float[width];
        java.util.Arrays.fill(values, 1.0f);
        return TensorFactory.of(values, backend, width);
    }
}
