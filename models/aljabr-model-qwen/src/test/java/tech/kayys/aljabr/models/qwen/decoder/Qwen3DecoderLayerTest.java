package tech.kayys.aljabr.models.qwen.decoder;

import java.util.LinkedHashMap;
import java.util.Map;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class Qwen3DecoderLayerTest {

    private static final Qwen3DecoderLayer.Config CONFIG =
            new Qwen3DecoderLayer.Config(4, 8, 2, 1, 2, 16, 1.0e-6f, 1.0e6f);

    @Test
    void decoderLayerRetainsCheckpointStorageAndPreservesResidualWhenBranchesAreZero() {
        CpuBackend backend = new CpuBackend();
        Map<String, Tensor> source = parameters(backend);
        Qwen3DecoderLayer layer = new Qwen3DecoderLayer(CONFIG, source);
        source.values().forEach(Tensor::release);

        Tensor input = TensorFactory.of(new float[] {
                1f, 2f, 3f, 4f,
                4f, 3f, 2f, 1f
        }, backend, 1, 2, 4);
        Tensor output = null;
        try {
            output = layer.forward(input, new long[] {0, 1});
            assertEquals(1, output.shape().dim(0));
            assertEquals(2, output.shape().dim(1));
            assertEquals(4, output.shape().dim(2));
            assertArrayEquals(input.toFloatArray(), output.toFloatArray(), 1.0e-6f);
            assertEquals(backend, output.backend());
        } finally {
            if (output != null) output.release();
            input.release();
            layer.close();
            backend.close();
        }
    }

    @Test
    void selectsLayerWeightsFromFullTextCheckpointParameterMap() {
        CpuBackend backend = new CpuBackend();
        Map<String, Tensor> layerWeights = parameters(backend);
        Map<String, Tensor> modelWeights = new LinkedHashMap<>();
        layerWeights.forEach((name, tensor) -> modelWeights.put("text.layers.5." + name, tensor));
        try (Qwen3DecoderLayer layer = new Qwen3DecoderLayer(CONFIG, modelWeights, 5);
             Tensor input = TensorFactory.zeros(backend, 1, 1, 4);
             Tensor output = layer.forward(input, new long[] {0})) {
            assertEquals(4, output.shape().dim(2));
        } finally {
            layerWeights.values().forEach(Tensor::release);
            backend.close();
        }
    }

    @Test
    void rejectsMissingRequiredParameterBeforeConstructingLayer() {
        CpuBackend backend = new CpuBackend();
        Map<String, Tensor> source = parameters(backend);
        Tensor missing = source.remove("attention.key_norm.scale");
        try {
            assertThrows(NullPointerException.class,
                    () -> new Qwen3DecoderLayer(CONFIG, source));
        } finally {
            if (missing != null) missing.release();
            source.values().forEach(Tensor::release);
            backend.close();
        }
    }

    @Test
    void validatesGqaGeometryAndPositionCount() {
        assertThrows(IllegalArgumentException.class,
                () -> new Qwen3DecoderLayer.Config(4, 8, 2, 3, 2, 16, 1.0e-6f, 1.0e6f));

        CpuBackend backend = new CpuBackend();
        Map<String, Tensor> source = parameters(backend);
        try (Qwen3DecoderLayer layer = new Qwen3DecoderLayer(CONFIG, source);
             Tensor input = TensorFactory.zeros(backend, 1, 2, 4)) {
            assertThrows(IllegalArgumentException.class,
                    () -> layer.forward(input, new long[] {0}));
            assertThrows(IllegalArgumentException.class,
                    () -> layer.forward(input, new long[] {0, 16}));
        } finally {
            source.values().forEach(Tensor::release);
            backend.close();
        }
    }

    private static Map<String, Tensor> parameters(CpuBackend backend) {
        Map<String, Tensor> result = new LinkedHashMap<>();
        result.put("attention_norm.scale", TensorFactory.ones(backend, 4));
        result.put("attention.query.weight", TensorFactory.zeros(backend, 4, 4));
        result.put("attention.key.weight", TensorFactory.zeros(backend, 2, 4));
        result.put("attention.value.weight", TensorFactory.zeros(backend, 2, 4));
        result.put("attention.output.weight", TensorFactory.zeros(backend, 4, 4));
        result.put("attention.query_norm.scale", TensorFactory.ones(backend, 2));
        result.put("attention.key_norm.scale", TensorFactory.ones(backend, 2));
        result.put("feed_forward_norm.scale", TensorFactory.ones(backend, 4));
        result.put("feed_forward.gate.weight", TensorFactory.zeros(backend, 8, 4));
        result.put("feed_forward.up.weight", TensorFactory.zeros(backend, 8, 4));
        result.put("feed_forward.down.weight", TensorFactory.zeros(backend, 4, 8));
        return result;
    }
}
