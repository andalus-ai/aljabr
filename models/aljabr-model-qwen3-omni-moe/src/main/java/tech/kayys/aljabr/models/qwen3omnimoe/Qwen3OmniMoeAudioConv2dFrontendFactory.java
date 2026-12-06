package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;

import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorOwnership;

/** Assembles the backend-native audio Conv2D frontend from named parameter handles. */
public final class Qwen3OmniMoeAudioConv2dFrontendFactory {
    private Qwen3OmniMoeAudioConv2dFrontendFactory() {
    }

    /**
     * Creates a frontend while retaining the source parameter storage without
     * copying tensor payloads. The caller remains owner of the supplied map.
     */
    public static Qwen3OmniMoeAudioConv2dFrontend from(
            Qwen3OmniMoeConfig.AudioEncoderConfig config,
            Map<String, Tensor> parameters) {
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(parameters, "parameters");
        Map<String, Tensor> retained = new LinkedHashMap<>();
        try {
            retained.put("audio.conv1.weight", retain(parameters, "audio.conv1.weight"));
            retained.put("audio.conv1.bias", retain(parameters, "audio.conv1.bias"));
            retained.put("audio.conv2.weight", retain(parameters, "audio.conv2.weight"));
            retained.put("audio.conv2.bias", retain(parameters, "audio.conv2.bias"));
            retained.put("audio.conv3.weight", retain(parameters, "audio.conv3.weight"));
            retained.put("audio.conv3.bias", retain(parameters, "audio.conv3.bias"));
            retained.put("audio.projection.weight", retain(parameters, "audio.projection.weight"));
            return new Qwen3OmniMoeAudioConv2dFrontend(config,
                    new Qwen3OmniMoeAudioConv2dFrontend.Weights(
                            retained.get("audio.conv1.weight"), retained.get("audio.conv1.bias"),
                            retained.get("audio.conv2.weight"), retained.get("audio.conv2.bias"),
                            retained.get("audio.conv3.weight"), retained.get("audio.conv3.bias"),
                            retained.get("audio.projection.weight")));
        } catch (RuntimeException | Error failure) {
            retained.values().forEach(Tensor::release);
            throw failure;
        }
    }

    private static Tensor retain(Map<String, Tensor> parameters, String name) {
        Tensor tensor = parameters.get(name);
        if (tensor == null) {
            throw new IllegalArgumentException("missing Qwen3-Omni audio parameter: " + name);
        }
        return TensorOwnership.retain(tensor);
    }
}
