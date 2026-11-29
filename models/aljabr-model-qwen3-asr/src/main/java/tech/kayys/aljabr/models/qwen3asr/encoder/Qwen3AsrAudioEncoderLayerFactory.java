package tech.kayys.aljabr.models.qwen3asr.encoder;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;

import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorOwnership;
import tech.kayys.aljabr.models.qwen3asr.Qwen3AsrConfig.AudioEncoderConfig;

/** Creates tensor-backed acoustic encoder layers from storage-neutral parameters. */
public final class Qwen3AsrAudioEncoderLayerFactory {
    private Qwen3AsrAudioEncoderLayerFactory() {
    }

    /**
     * Builds one layer from parameter names emitted by
     * {@code Qwen3AsrAudioCheckpointMapper}.
     *
     * @param config acoustic architecture
     * @param layerIndex zero-based encoder layer index
     * @param parameters borrowed model parameter handles
     */
    public static Qwen3AsrTensorAudioEncoderLayer from(
            AudioEncoderConfig config, int layerIndex, Map<String, Tensor> parameters) {
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(parameters, "parameters");
        if (layerIndex < 0 || layerIndex >= config.layers()) {
            throw new IllegalArgumentException("layerIndex is outside the configured encoder layer range");
        }

        String prefix = "encoder.layers." + layerIndex + ".";
        Map<String, long[]> expected = expectedShapes(config);
        Tensor first = null;
        for (Map.Entry<String, long[]> entry : expected.entrySet()) {
            String parameterName = prefix + entry.getKey();
            Tensor source = parameters.get(parameterName);
            if (source == null) {
                throw new IllegalArgumentException("missing Qwen3-ASR encoder parameter: " + parameterName);
            }
            if (first == null) {
                first = source;
            } else if (source.backend() != first.backend()) {
                throw new IllegalArgumentException("all Qwen3-ASR layer parameters must use one backend");
            }
            if (!java.util.Arrays.equals(source.shape().dims(), entry.getValue())) {
                throw new IllegalArgumentException("Qwen3-ASR parameter '" + parameterName
                        + "' must have shape " + java.util.Arrays.toString(entry.getValue())
                        + ", got " + source.shape());
            }
        }

        Map<String, Tensor> retained = new LinkedHashMap<>();
        try {
            for (String name : expected.keySet()) {
                retained.put(name, TensorOwnership.retain(parameters.get(prefix + name)));
            }
            return new Qwen3AsrTensorAudioEncoderLayer(config, retained);
        } catch (RuntimeException | Error failure) {
            retained.values().forEach(Tensor::release);
            throw failure;
        }
    }

    private static Map<String, long[]> expectedShapes(AudioEncoderConfig config) {
        int hidden = config.modelDimension();
        int intermediate = config.feedForwardDimension();
        Map<String, long[]> shapes = new LinkedHashMap<>();
        vector(shapes, "attention_norm.scale", hidden);
        vector(shapes, "attention_norm.bias", hidden);
        linear(shapes, "attention.query", hidden, hidden);
        linear(shapes, "attention.key", hidden, hidden);
        linear(shapes, "attention.value", hidden, hidden);
        linear(shapes, "attention.output", hidden, hidden);
        vector(shapes, "feed_forward_norm.scale", hidden);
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
