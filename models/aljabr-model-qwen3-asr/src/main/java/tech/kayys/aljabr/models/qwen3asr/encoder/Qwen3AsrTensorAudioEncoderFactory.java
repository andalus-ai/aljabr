package tech.kayys.aljabr.models.qwen3asr.encoder;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.models.qwen3asr.Qwen3AsrConfig.AudioEncoderConfig;

/** Assembles the complete tensor-backed Qwen3-ASR audio encoder from model parameters. */
public final class Qwen3AsrTensorAudioEncoderFactory {
    private Qwen3AsrTensorAudioEncoderFactory() {
    }

    /**
     * Creates an encoder from the parameter names defined by
     * {@code Qwen3AsrAudioCheckpointMapper}. All source tensor handles remain
     * caller-owned; component factories retain their storage independently.
     */
    public static Qwen3AsrTensorAudioEncoder from(
            AudioEncoderConfig config, Map<String, Tensor> parameters) {
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(parameters, "parameters");
        if (parameters.isEmpty()) throw new IllegalArgumentException("parameters must not be empty");

        ComputeBackend backend = null;
        for (Map.Entry<String, Tensor> entry : parameters.entrySet()) {
            Tensor tensor = Objects.requireNonNull(entry.getValue(), "parameter tensor");
            if (backend == null) backend = tensor.backend();
            else if (tensor.backend() != backend) {
                throw new IllegalArgumentException("all Qwen3-ASR audio parameters must use one backend");
            }
        }

        Qwen3AsrConvSubsampler subsampler = null;
        List<Qwen3AsrTensorAudioEncoderLayer> layers = new ArrayList<>(config.layers());
        Qwen3AsrTensorAudioEncoderOutputHead outputHead = null;
        try {
            subsampler = Qwen3AsrConvSubsamplerFactory.from(config, parameters);
            for (int index = 0; index < config.layers(); index++) {
                layers.add(Qwen3AsrAudioEncoderLayerFactory.from(config, index, parameters));
            }
            outputHead = Qwen3AsrTensorAudioEncoderOutputHeadFactory.from(config, parameters);
            return new Qwen3AsrTensorAudioEncoder(config, backend, subsampler, layers, outputHead);
        } catch (RuntimeException | Error failure) {
            layers.forEach(Qwen3AsrTensorAudioEncoderLayer::close);
            if (outputHead != null) outputHead.close();
            if (subsampler != null) subsampler.close();
            throw failure;
        }
    }
}
