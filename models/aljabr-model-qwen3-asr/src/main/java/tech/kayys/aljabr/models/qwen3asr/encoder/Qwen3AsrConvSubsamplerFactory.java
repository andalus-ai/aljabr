package tech.kayys.aljabr.models.qwen3asr.encoder;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;

import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorOwnership;
import tech.kayys.aljabr.models.qwen3asr.Qwen3AsrConfig.AudioEncoderConfig;

/**
 * Builds the Qwen3-ASR tensor-backed convolutional subsampler from
 * storage-neutral parameter handles.
 *
 * <p>The factory retains each parameter's backing storage without copying its
 * payload. The resulting subsampler owns those retained handles and can outlive
 * the input parameter set. The caller continues to own every tensor in the
 * supplied map.</p>
 */
public final class Qwen3AsrConvSubsamplerFactory {
    private static final String CONV1_WEIGHT = "subsampler.conv1.weight";
    private static final String CONV1_BIAS = "subsampler.conv1.bias";
    private static final String CONV2_WEIGHT = "subsampler.conv2.weight";
    private static final String CONV2_BIAS = "subsampler.conv2.bias";
    private static final String CONV3_WEIGHT = "subsampler.conv3.weight";
    private static final String CONV3_BIAS = "subsampler.conv3.bias";
    private static final String PROJECTION_WEIGHT = "subsampler.projection.weight";

    private Qwen3AsrConvSubsamplerFactory() {
    }

    public static Qwen3AsrConvSubsampler from(
            AudioEncoderConfig config, Map<String, Tensor> parameters) {
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(parameters, "parameters");
        Map<String, Tensor> retained = new LinkedHashMap<>();
        try {
            retained.put(CONV1_WEIGHT, retain(parameters, CONV1_WEIGHT));
            retained.put(CONV1_BIAS, retain(parameters, CONV1_BIAS));
            retained.put(CONV2_WEIGHT, retain(parameters, CONV2_WEIGHT));
            retained.put(CONV2_BIAS, retain(parameters, CONV2_BIAS));
            retained.put(CONV3_WEIGHT, retain(parameters, CONV3_WEIGHT));
            retained.put(CONV3_BIAS, retain(parameters, CONV3_BIAS));
            retained.put(PROJECTION_WEIGHT, retain(parameters, PROJECTION_WEIGHT));

            return new Qwen3AsrConvSubsampler(config, new Qwen3AsrConvSubsampler.Weights(
                    retained.get(CONV1_WEIGHT), retained.get(CONV1_BIAS),
                    retained.get(CONV2_WEIGHT), retained.get(CONV2_BIAS),
                    retained.get(CONV3_WEIGHT), retained.get(CONV3_BIAS),
                    retained.get(PROJECTION_WEIGHT)));
        } catch (RuntimeException | Error failure) {
            retained.values().forEach(Tensor::release);
            throw failure;
        }
    }

    private static Tensor retain(Map<String, Tensor> parameters, String name) {
        Tensor tensor = parameters.get(name);
        if (tensor == null) {
            throw new IllegalArgumentException("missing Qwen3-ASR subsampler parameter: " + name);
        }
        return TensorOwnership.retain(tensor);
    }
}
