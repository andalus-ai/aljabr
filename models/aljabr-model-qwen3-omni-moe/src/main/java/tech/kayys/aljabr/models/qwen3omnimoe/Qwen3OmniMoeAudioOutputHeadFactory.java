package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;

import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorOwnership;

/** Creates the audio output head while retaining borrowed checkpoint storage. */
public final class Qwen3OmniMoeAudioOutputHeadFactory {
    private Qwen3OmniMoeAudioOutputHeadFactory() {
    }

    public static Qwen3OmniMoeAudioOutputHead from(
            Qwen3OmniMoeConfig.AudioEncoderConfig config, Map<String, Tensor> parameters) {
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(parameters, "parameters");
        Map<String, long[]> expected = new LinkedHashMap<>();
        int hidden = config.modelDimension();
        expected.put("audio.output_norm.weight", new long[]{hidden});
        expected.put("audio.output_norm.bias", new long[]{hidden});
        expected.put("audio.projection1.weight", new long[]{hidden, hidden});
        expected.put("audio.projection1.bias", new long[]{hidden});
        expected.put("audio.projection2.weight", new long[]{config.outputDimension(), hidden});
        expected.put("audio.projection2.bias", new long[]{config.outputDimension()});

        Tensor first = null;
        for (Map.Entry<String, long[]> entry : expected.entrySet()) {
            Tensor tensor = parameters.get(entry.getKey());
            if (tensor == null) throw new IllegalArgumentException("missing Qwen3-Omni audio parameter: " + entry.getKey());
            if (first == null) first = tensor;
            else if (tensor.backend() != first.backend()) {
                throw new IllegalArgumentException("all audio output-head parameters must use one backend");
            }
            if (!java.util.Arrays.equals(tensor.shape().dims(), entry.getValue())) {
                throw new IllegalArgumentException("Qwen3-Omni audio parameter '" + entry.getKey()
                        + "' must have shape " + java.util.Arrays.toString(entry.getValue())
                        + ", got " + tensor.shape());
            }
        }

        Map<String, Tensor> retained = new LinkedHashMap<>();
        try {
            for (String name : expected.keySet()) retained.put(name, TensorOwnership.retain(parameters.get(name)));
            return new Qwen3OmniMoeAudioOutputHead(retained);
        } catch (RuntimeException | Error failure) {
            retained.values().forEach(Tensor::release);
            throw failure;
        }
    }
}
