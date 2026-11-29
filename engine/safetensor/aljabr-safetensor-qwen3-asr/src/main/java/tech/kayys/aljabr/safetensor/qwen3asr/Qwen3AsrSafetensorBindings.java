package tech.kayys.aljabr.safetensor.qwen3asr;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import tech.kayys.aljabr.models.qwen3asr.Qwen3AsrAudioCheckpointMapper;
import tech.kayys.aljabr.models.qwen3asr.Qwen3AsrConfig;
import tech.kayys.aljabr.safetensor.loader.SafetensorTensor;

/** Binds Qwen3-ASR model parameter names to shared, zero-copy Safetensors views. */
public final class Qwen3AsrSafetensorBindings {
    private final Qwen3AsrAudioCheckpointMapper mapper;

    public Qwen3AsrSafetensorBindings() {
        this(new Qwen3AsrAudioCheckpointMapper());
    }

    Qwen3AsrSafetensorBindings(Qwen3AsrAudioCheckpointMapper mapper) {
        this.mapper = Objects.requireNonNull(mapper, "mapper");
    }

    public Map<String, Qwen3AsrAudioCheckpointMapper.TensorSpec> expectedTensors(
            Qwen3AsrConfig.AudioEncoderConfig config) {
        return mapper.expectedTensors(Objects.requireNonNull(config, "config"));
    }

    public Binding bind(Qwen3AsrConfig.AudioEncoderConfig config,
            Map<String, SafetensorTensor> audioTensors) {
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(audioTensors, "audioTensors");
        Map<String, Qwen3AsrAudioCheckpointMapper.TensorMetadata> metadata = new LinkedHashMap<>();
        for (Map.Entry<String, SafetensorTensor> entry : audioTensors.entrySet()) {
            String name = Objects.requireNonNull(entry.getKey(), "checkpoint tensor name");
            SafetensorTensor tensor = Objects.requireNonNull(entry.getValue(), "Safetensors tensor");
            if (!name.equals(tensor.name())) {
                throw new IllegalArgumentException("tensor map key '" + name
                        + "' does not match Safetensors tensor name '" + tensor.name() + "'");
            }
            if (!name.startsWith(Qwen3AsrAudioCheckpointMapper.CHECKPOINT_PREFIX)) {
                throw new IllegalArgumentException("non-audio tensor supplied to Qwen3-ASR audio binder: " + name);
            }
            metadata.put(name, new Qwen3AsrAudioCheckpointMapper.TensorMetadata(
                    tensor.dtype().jsonName(), tensor.shape()));
        }
        Qwen3AsrAudioCheckpointMapper.CheckpointMapping mapping =
                mapper.mapMetadata(config, metadata);
        Map<String, SafetensorTensor> retained = new LinkedHashMap<>();
        for (String name : mapping.parameterBindings().keySet()) retained.put(name, audioTensors.get(name));
        return new Binding(mapping, retained);
    }

    public record Binding(Qwen3AsrAudioCheckpointMapper.CheckpointMapping mapping,
            Map<String, SafetensorTensor> tensorsByCheckpointName) {
        public Binding {
            Objects.requireNonNull(mapping, "mapping");
            tensorsByCheckpointName = Map.copyOf(
                    Objects.requireNonNull(tensorsByCheckpointName, "tensorsByCheckpointName"));
            if (tensorsByCheckpointName.size() != mapping.expectedTensorCount()) {
                throw new IllegalArgumentException("every expected Qwen3-ASR audio tensor must be bound");
            }
        }

        public String checkpointNameForParameter(String parameterName) {
            Objects.requireNonNull(parameterName, "parameterName");
            return mapping.parameterBindings().entrySet().stream()
                    .filter(entry -> entry.getValue().equals(parameterName))
                    .map(Map.Entry::getKey).findFirst()
                    .orElseThrow(() -> new IllegalArgumentException(
                            "unknown Qwen3-ASR audio parameter: " + parameterName));
        }

        public SafetensorTensor tensorForParameter(String parameterName) {
            return tensorsByCheckpointName.get(checkpointNameForParameter(parameterName));
        }
    }
}
