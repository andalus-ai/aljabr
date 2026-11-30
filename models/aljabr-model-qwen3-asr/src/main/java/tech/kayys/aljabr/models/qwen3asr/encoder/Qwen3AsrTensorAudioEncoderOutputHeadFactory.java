package tech.kayys.aljabr.models.qwen3asr.encoder;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;

import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorOwnership;
import tech.kayys.aljabr.models.qwen3asr.Qwen3AsrConfig.AudioEncoderConfig;

/** Retains storage-neutral checkpoint tensors for the Qwen3-ASR output head. */
public final class Qwen3AsrTensorAudioEncoderOutputHeadFactory {
    private Qwen3AsrTensorAudioEncoderOutputHeadFactory() {
    }

    public static Qwen3AsrTensorAudioEncoderOutputHead from(
            AudioEncoderConfig config, Map<String, Tensor> parameters) {
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(parameters, "parameters");
        int hidden = config.modelDimension();
        int output = config.outputDimension();
        Map<String, long[]> expected = new LinkedHashMap<>();
        expected.put("output_head.post_norm.scale", new long[]{hidden});
        expected.put("output_head.post_norm.bias", new long[]{hidden});
        expected.put("output_head.projection1.weight", new long[]{hidden, hidden});
        expected.put("output_head.projection1.bias", new long[]{hidden});
        expected.put("output_head.projection2.weight", new long[]{output, hidden});
        expected.put("output_head.projection2.bias", new long[]{output});

        Tensor first = null;
        for (Map.Entry<String, long[]> entry : expected.entrySet()) {
            Tensor source = parameters.get(entry.getKey());
            if (source == null) {
                throw new IllegalArgumentException("missing Qwen3-ASR output-head parameter: " + entry.getKey());
            }
            if (first == null) first = source;
            else if (source.backend() != first.backend()) {
                throw new IllegalArgumentException("all Qwen3-ASR output-head parameters must use one backend");
            }
            if (!java.util.Arrays.equals(source.shape().dims(), entry.getValue())) {
                throw new IllegalArgumentException("Qwen3-ASR parameter '" + entry.getKey()
                        + "' must have shape " + java.util.Arrays.toString(entry.getValue())
                        + ", got " + source.shape());
            }
        }

        Map<String, Tensor> retained = new LinkedHashMap<>();
        try {
            for (String name : expected.keySet()) {
                retained.put(name, TensorOwnership.retain(parameters.get(name)));
            }
            return new Qwen3AsrTensorAudioEncoderOutputHead(retained);
        } catch (RuntimeException | Error failure) {
            retained.values().forEach(Tensor::release);
            throw failure;
        }
    }
}
