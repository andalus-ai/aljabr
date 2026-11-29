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
        String[] names = {
            "attention_norm.scale", "attention_norm.bias",
            "attention.query.weight", "attention.query.bias",
            "attention.key.weight", "attention.key.bias",
            "attention.value.weight", "attention.value.bias",
            "attention.output.weight", "attention.output.bias",
            "feed_forward_norm.scale", "feed_forward_norm.bias",
            "feed_forward.input.weight", "feed_forward.input.bias",
            "feed_forward.output.weight", "feed_forward.output.bias"
        };
        Map<String, Tensor> retained = new LinkedHashMap<>();
        try {
            for (String name : names) {
                String parameterName = prefix + name;
                Tensor source = parameters.get(parameterName);
                if (source == null) {
                    throw new IllegalArgumentException("missing Qwen3-ASR encoder parameter: " + parameterName);
                }
                retained.put(name, TensorOwnership.retain(source));
            }
            return new Qwen3AsrTensorAudioEncoderLayer(config, retained);
        } catch (RuntimeException | Error failure) {
            retained.values().forEach(Tensor::release);
            throw failure;
        }
    }
}
