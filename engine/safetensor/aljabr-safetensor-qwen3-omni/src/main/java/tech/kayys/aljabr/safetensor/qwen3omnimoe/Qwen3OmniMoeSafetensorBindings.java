package tech.kayys.aljabr.safetensor.qwen3omnimoe;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;

import tech.kayys.aljabr.models.qwen3omnimoe.Qwen3OmniMoeAudioConv2dCheckpointMapper;
import tech.kayys.aljabr.models.qwen3omnimoe.Qwen3OmniMoeCodePredictorCheckpointMapper;
import tech.kayys.aljabr.models.qwen3omnimoe.Qwen3OmniMoeConfig;
import tech.kayys.aljabr.safetensor.loader.SafetensorTensor;

/**
 * Validates Qwen3-Omni code-predictor metadata and retains zero-copy
 * Safetensors tensor views for the model-specific checkpoint mapper.
 */
public final class Qwen3OmniMoeSafetensorBindings {
    private final Qwen3OmniMoeCodePredictorCheckpointMapper mapper;

    public Qwen3OmniMoeSafetensorBindings() {
        this(new Qwen3OmniMoeCodePredictorCheckpointMapper());
    }

    Qwen3OmniMoeSafetensorBindings(Qwen3OmniMoeCodePredictorCheckpointMapper mapper) {
        this.mapper = Objects.requireNonNull(mapper, "mapper");
    }

    public Binding bind(
            Qwen3OmniMoeConfig.TalkerConfig config,
            Map<String, SafetensorTensor> tensors,
            int checkpointTensorCount) {
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(tensors, "tensors");
        if (checkpointTensorCount < tensors.size()) {
            throw new IllegalArgumentException(
                    "checkpoint tensor count cannot be smaller than supplied tensor views");
        }

        Map<String, Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata> metadata =
                new LinkedHashMap<>();
        for (Map.Entry<String, SafetensorTensor> entry : tensors.entrySet()) {
            SafetensorTensor tensor = Objects.requireNonNull(entry.getValue(), "tensor view");
            if (!entry.getKey().equals(tensor.name())) {
                throw new IllegalArgumentException("tensor map key '" + entry.getKey()
                        + "' does not match tensor name '" + tensor.name() + "'");
            }
            metadata.put(entry.getKey(),
                    new Qwen3OmniMoeAudioConv2dCheckpointMapper.TensorMetadata(
                            tensor.dtype().jsonName(), tensor.shape()));
        }

        Qwen3OmniMoeCodePredictorCheckpointMapper.Mapping mapping =
                mapper.mapMetadata(config, metadata);
        if (checkpointTensorCount < mapping.expectedTensorCount()) {
            throw new IllegalArgumentException(
                    "checkpoint contains fewer tensors than Qwen3-Omni code predictor requires");
        }

        Map<String, SafetensorTensor> retained = new LinkedHashMap<>();
        for (String name : mapping.parameterBindings().keySet()) {
            retained.put(name, Objects.requireNonNull(tensors.get(name),
                    "missing Safetensors view for " + name));
        }
        return new Binding(mapping, retained);
    }

    public record Binding(
            Qwen3OmniMoeCodePredictorCheckpointMapper.Mapping mapping,
            Map<String, SafetensorTensor> tensorsByCheckpointName) {
        public Binding {
            Objects.requireNonNull(mapping, "mapping");
            tensorsByCheckpointName = Map.copyOf(
                    Objects.requireNonNull(tensorsByCheckpointName, "tensorsByCheckpointName"));
            if (tensorsByCheckpointName.size() != mapping.expectedTensorCount()) {
                throw new IllegalArgumentException(
                        "every expected code-predictor tensor must be bound");
            }
        }

        public String checkpointNameForParameter(String parameterName) {
            Objects.requireNonNull(parameterName, "parameterName");
            return mapping.parameterBindings().entrySet().stream()
                    .filter(entry -> entry.getValue().equals(parameterName))
                    .map(Map.Entry::getKey)
                    .findFirst()
                    .orElseThrow(() -> new IllegalArgumentException(
                            "unknown Qwen3-Omni code-predictor parameter: " + parameterName));
        }

        public SafetensorTensor tensorForParameter(String parameterName) {
            return tensorsByCheckpointName.get(checkpointNameForParameter(parameterName));
        }
    }
}
