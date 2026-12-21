package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.TreeSet;

import tech.kayys.aljabr.core.tensor.Tensor;

/** Validates and binds the Thinker-to-Talker text and multimodal resize MLPs. */
public final class Qwen3OmniMoeTalkerProjectionCheckpointMapper {
    private static final String[] PROJECTIONS = {"text_projection", "hidden_projection"};

    public Map<String, TensorSpec> expectedTensors(Qwen3OmniMoeConfig.TalkerConfig talker) {
        Objects.requireNonNull(talker, "talker");
        int input = talker.thinkerHiddenSize();
        int intermediate = talker.text().intermediateSize();
        int output = talker.text().hiddenSize();
        Map<String, TensorSpec> expected = new LinkedHashMap<>();
        for (String projection : PROJECTIONS) {
            addLinear(expected, projection + ".linear_fc1", intermediate, input);
            addLinear(expected, projection + ".linear_fc2", output, intermediate);
        }
        return Map.copyOf(expected);
    }

    /** Returned tensors are borrowed; projection modules take ownership when constructed. */
    public Map<String, Tensor> mapParameters(
            Qwen3OmniMoeConfig.TalkerConfig talker,
            Map<String, Tensor> checkpointTensors) {
        Objects.requireNonNull(checkpointTensors, "checkpointTensors");
        Map<String, TensorSpec> expected = expectedTensors(talker);
        Map<String, Tensor> result = new LinkedHashMap<>();
        Set<String> missing = new TreeSet<>(expected.keySet());
        for (Map.Entry<String, Tensor> entry : checkpointTensors.entrySet()) {
            String name = Objects.requireNonNull(entry.getKey(), "checkpoint tensor name");
            TensorSpec spec = expected.get(name);
            if (spec == null) continue;
            Tensor tensor = Objects.requireNonNull(entry.getValue(), "checkpoint tensor " + name);
            if (!spec.matches(tensor.shape().dims())) {
                throw new IllegalArgumentException("Qwen3-Omni Talker projection tensor '" + name
                        + "' must have shape " + spec.shapeDescription() + ", got " + tensor.shape());
            }
            missing.remove(name);
            result.put(name, tensor);
        }
        if (!missing.isEmpty()) {
            throw new IllegalArgumentException("Qwen3-Omni Talker projection checkpoint is incomplete; missing="
                    + missing);
        }
        return Map.copyOf(result);
    }

    private static void addLinear(Map<String, TensorSpec> expected, String name, int output, int input) {
        expected.put(name + ".weight", new TensorSpec(output, input));
        expected.put(name + ".bias", new TensorSpec(output));
    }

    public record TensorSpec(int... shape) {
        public TensorSpec {
            shape = Objects.requireNonNull(shape, "shape").clone();
            if (shape.length == 0) throw new IllegalArgumentException("tensor shape must not be empty");
            for (int dimension : shape) {
                if (dimension <= 0) throw new IllegalArgumentException("tensor dimensions must be positive");
            }
        }
        @Override public int[] shape() { return shape.clone(); }
        public boolean matches(long[] actual) {
            if (actual == null || actual.length != shape.length) return false;
            for (int axis = 0; axis < shape.length; axis++) if (actual[axis] != shape[axis]) return false;
            return true;
        }
        public String shapeDescription() { return java.util.Arrays.toString(shape); }
    }
}
