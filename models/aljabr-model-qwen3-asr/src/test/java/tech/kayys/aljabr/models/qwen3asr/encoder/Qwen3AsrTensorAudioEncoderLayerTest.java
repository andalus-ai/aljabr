package tech.kayys.aljabr.models.qwen3asr.encoder;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;

import java.util.LinkedHashMap;
import java.util.Map;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;
import tech.kayys.aljabr.models.qwen3asr.Qwen3AsrConfig.AudioEncoderConfig;

class Qwen3AsrTensorAudioEncoderLayerTest {
    @Test
    void matchesScalarReferenceAndKeepsPackedSequencesIndependent() {
        CpuBackend backend = new CpuBackend();
        AudioEncoderConfig config = new AudioEncoderConfig(8, 2, 1, 1, 1, 2, 1, 2, 50, 800, 500);
        Qwen3AsrAudioEncoderLayer.Weights referenceWeights = weights();
        Map<String, Tensor> checkpoint = tensors(backend, referenceWeights);
        Qwen3AsrTensorAudioEncoderLayer layer =
                Qwen3AsrAudioEncoderLayerFactory.from(config, 0, checkpoint);
        Tensor input = TensorFactory.of(new float[]{0.2f, -0.4f, 1.1f, 0.3f}, backend, 2, 2);
        Tensor actual = null;
        try {
            float[][] values = {{0.2f, -0.4f}, {1.1f, 0.3f}};
            float[][] expected = Qwen3AsrAudioEncoderLayer.from(config, referenceWeights)
                    .compute(values, new int[]{0, 2});
            actual = layer.compute(input, new int[]{0, 2});
            assertArrayEquals(flatten(expected), actual.toFloatArray(), 3.0e-4f);

            try (Tensor separate = layer.compute(input, new int[]{0, 1, 2})) {
                assertNotEquals(actual.toFloatArray()[0], separate.toFloatArray()[0], 1.0e-4f);
            }
        } finally {
            if (actual != null) actual.release();
            input.release();
            layer.close();
            checkpoint.values().forEach(Tensor::release);
            backend.close();
        }
    }

    private static Qwen3AsrAudioEncoderLayer.Weights weights() {
        return new Qwen3AsrAudioEncoderLayer.Weights(
                new float[]{1f, 1f}, new float[]{0f, 0f},
                new float[][]{{0.2f, 0.1f}, {-0.1f, 0.3f}}, new float[]{0f, 0f},
                new float[][]{{0.1f, -0.2f}, {0.3f, 0.1f}}, new float[]{0f, 0f},
                new float[][]{{0.8f, 0.1f}, {-0.2f, 0.7f}}, new float[]{0f, 0f},
                new float[][]{{0.7f, 0.2f}, {0.1f, 0.9f}}, new float[]{0f, 0f},
                new float[]{1f, 1f}, new float[]{0f, 0f},
                new float[][]{{0.2f, -0.1f}, {0.3f, 0.4f}}, new float[]{0.01f, -0.02f},
                new float[][]{{0.1f, 0.2f}, {-0.3f, 0.15f}}, new float[]{0f, 0f},
                1.0e-5);
    }

    private static Map<String, Tensor> tensors(
            CpuBackend backend, Qwen3AsrAudioEncoderLayer.Weights w) {
        Map<String, Tensor> result = new LinkedHashMap<>();
        String prefix = "encoder.layers.0.";
        put(result, backend, prefix + "attention_norm.scale", w.attentionNormScale(), 2);
        put(result, backend, prefix + "attention_norm.bias", w.attentionNormBias(), 2);
        put(result, backend, prefix + "attention.query.weight", flatten(w.queryWeight()), 2, 2);
        put(result, backend, prefix + "attention.query.bias", w.queryBias(), 2);
        put(result, backend, prefix + "attention.key.weight", flatten(w.keyWeight()), 2, 2);
        put(result, backend, prefix + "attention.key.bias", w.keyBias(), 2);
        put(result, backend, prefix + "attention.value.weight", flatten(w.valueWeight()), 2, 2);
        put(result, backend, prefix + "attention.value.bias", w.valueBias(), 2);
        put(result, backend, prefix + "attention.output.weight", flatten(w.attentionOutputWeight()), 2, 2);
        put(result, backend, prefix + "attention.output.bias", w.attentionOutputBias(), 2);
        put(result, backend, prefix + "feed_forward_norm.scale", w.feedForwardNormScale(), 2);
        put(result, backend, prefix + "feed_forward_norm.bias", w.feedForwardNormBias(), 2);
        put(result, backend, prefix + "feed_forward.input.weight", flatten(w.feedForwardInputWeight()), 2, 2);
        put(result, backend, prefix + "feed_forward.input.bias", w.feedForwardInputBias(), 2);
        put(result, backend, prefix + "feed_forward.output.weight", flatten(w.feedForwardOutputWeight()), 2, 2);
        put(result, backend, prefix + "feed_forward.output.bias", w.feedForwardOutputBias(), 2);
        return result;
    }

    private static void put(Map<String, Tensor> target, CpuBackend backend,
            String name, float[] values, long... shape) {
        target.put(name, TensorFactory.of(values, backend, shape));
    }

    private static float[] flatten(float[][] matrix) {
        return new float[]{matrix[0][0], matrix[0][1], matrix[1][0], matrix[1][1]};
    }

    private static float[] flatten(float[][] matrix, int ignored) {
        return flatten(matrix);
    }

    private static float[] flatten(float[][] values, long... ignored) {
        return flatten(values);
    }

    private static float[] flatten(float[][] values) {
        float[] result = new float[values.length * values[0].length];
        int offset = 0;
        for (float[] row : values) {
            System.arraycopy(row, 0, result, offset, row.length);
            offset += row.length;
        }
        return result;
    }
}
