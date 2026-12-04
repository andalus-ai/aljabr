package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;

import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorOwnership;

/** Builds an audio transformer layer from borrowed canonical parameter handles. */
public final class Qwen3OmniMoeAudioTransformerLayerFactory {
    private Qwen3OmniMoeAudioTransformerLayerFactory() {
    }

    public static Qwen3OmniMoeAudioTransformerLayer from(
            Qwen3OmniMoeConfig.AudioEncoderConfig config,
            int layerIndex,
            Map<String, Tensor> parameters) {
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(parameters, "parameters");
        if (layerIndex < 0 || layerIndex >= config.layers()) {
            throw new IllegalArgumentException("layerIndex is outside the configured audio layer range");
        }

        String prefix = "audio.layers." + layerIndex + ".";
        Map<String, long[]> expected = expectedShapes(config);
        Tensor first = null;
        for (Map.Entry<String, long[]> entry : expected.entrySet()) {
            String name = prefix + entry.getKey();
            Tensor tensor = parameters.get(name);
            if (tensor == null) throw new IllegalArgumentException("missing Qwen3-Omni audio parameter: " + name);
            if (first == null) first = tensor;
            else if (tensor.backend() != first.backend()) {
                throw new IllegalArgumentException("all audio layer parameters must use one backend");
            }
            if (!java.util.Arrays.equals(tensor.shape().dims(), entry.getValue())) {
                throw new IllegalArgumentException("Qwen3-Omni audio parameter '" + name
                        + "' must have shape " + java.util.Arrays.toString(entry.getValue())
                        + ", got " + tensor.shape());
            }
        }

        Map<String, Tensor> retained = new LinkedHashMap<>();
        try {
            for (String name : expected.keySet()) {
                retained.put(name, TensorOwnership.retain(parameters.get(prefix + name)));
            }
            return new Qwen3OmniMoeAudioTransformerLayer(config, retained);
        } catch (RuntimeException | Error failure) {
            retained.values().forEach(Tensor::release);
            throw failure;
        }
    }

    static Map<String, long[]> expectedShapes(Qwen3OmniMoeConfig.AudioEncoderConfig config) {
        int hidden = config.modelDimension();
        int intermediate = config.feedForwardDimension();
        Map<String, long[]> shapes = new LinkedHashMap<>();
        vector(shapes, "attention_norm.weight", hidden);
        vector(shapes, "attention_norm.bias", hidden);
        linear(shapes, "attention.query", hidden, hidden);
        linear(shapes, "attention.key", hidden, hidden);
        linear(shapes, "attention.value", hidden, hidden);
        linear(shapes, "attention.output", hidden, hidden);
        vector(shapes, "feed_forward_norm.weight", hidden);
        vector(shapes, "feed_forward_norm.bias", hidden);
        linear(shapes, "feed_forward.input", intermediate, hidden);
        linear(shapes, "feed_forward.output", hidden, intermediate);
        return shapes;
    }

    private static void linear(Map<String, long[]> shapes, String name, int output, int input) {
        shapes.put(name + ".weight", new long[]{output, input});
        vector(shapes, name + ".bias", output);
    }

    private static void vector(Map<String, long[]> shapes, String name, int width) {
        shapes.put(name, new long[]{width});
    }
}
