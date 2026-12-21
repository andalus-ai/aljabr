package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.Map;
import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.nn.Linear;
import tech.kayys.aljabr.core.nn.NNModule;
import tech.kayys.aljabr.core.nn.SiLU;
import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Executes the independent Thinker text and multimodal resize MLPs.
 *
 * <p>The constructor takes ownership of all eight projection tensors from
 * the checkpoint parameter map. Inputs are borrowed; returned outputs are
 * caller-owned. The two paths share the same architecture and dimensions,
 * but never share weights.</p>
 */
public final class Qwen3OmniMoeTalkerInputProjections extends NNModule {
    private final ResizeMlp textProjection;
    private final ResizeMlp hiddenProjection;
    private final int thinkerHiddenSize;
    private final int talkerHiddenSize;

    public Qwen3OmniMoeTalkerInputProjections(
            Qwen3OmniMoeConfig.TalkerConfig config,
            Map<String, Tensor> checkpointParameters) {
        super(backendOf(config, checkpointParameters));
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(checkpointParameters, "checkpointParameters");
        Qwen3OmniMoeConfig.TextConfig textConfig = config.text();
        thinkerHiddenSize = config.thinkerHiddenSize();
        talkerHiddenSize = textConfig.hiddenSize();
        if (!"silu".equals(textConfig.hiddenAct())) {
            throw new IllegalArgumentException(
                    "Unsupported Talker projection activation: " + textConfig.hiddenAct());
        }

        ResizeMlp textMlp = null;
        ResizeMlp hidden = null;
        try {
            textMlp = registerModule("textProjection", new ResizeMlp(
                    checkpointParameters, "text_projection", thinkerHiddenSize,
                    textConfig.intermediateSize(), talkerHiddenSize, computeBackend()));
            hidden = registerModule("hiddenProjection", new ResizeMlp(
                    checkpointParameters, "hidden_projection", thinkerHiddenSize,
                    textConfig.intermediateSize(), talkerHiddenSize, computeBackend()));
        } catch (RuntimeException | Error failure) {
            close();
            throw failure;
        }
        textProjection = textMlp;
        hiddenProjection = hidden;
    }

    /** Projects Thinker token embeddings through the text-specific MLP. */
    public Tensor projectText(Tensor thinkerEmbeddings) {
        return project(textProjection, thinkerEmbeddings, "Thinker text embeddings");
    }

    /** Projects selected Thinker multimodal hidden states through their own MLP. */
    public Tensor projectHidden(Tensor thinkerHiddenStates) {
        return project(hiddenProjection, thinkerHiddenStates, "Thinker multimodal hidden states");
    }

    /** The default forward path is the text projection. */
    @Override
    public Tensor forward(Tensor input) {
        return projectText(input);
    }

    public int thinkerHiddenSize() {
        return thinkerHiddenSize;
    }

    public int talkerHiddenSize() {
        return talkerHiddenSize;
    }

    private Tensor project(ResizeMlp projection, Tensor input, String label) {
        Objects.requireNonNull(input, "input");
        validateInputBackend(input);
        if (input.shape().rank() != 2 || input.shape().dim(1) != thinkerHiddenSize) {
            throw new IllegalArgumentException(label + " must have shape [tokens, "
                    + thinkerHiddenSize + "]");
        }
        return projection.forward(input);
    }

    private static ComputeBackend backendOf(
            Qwen3OmniMoeConfig.TalkerConfig config, Map<String, Tensor> parameters) {
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(parameters, "parameters");
        Tensor first = required(parameters, "text_projection.linear_fc1.weight");
        ComputeBackend backend = first.backend();
        for (String prefix : new String[]{"text_projection", "hidden_projection"}) {
            for (String suffix : new String[]{
                    ".linear_fc1.weight", ".linear_fc1.bias",
                    ".linear_fc2.weight", ".linear_fc2.bias"}) {
                Tensor tensor = required(parameters, prefix + suffix);
                if (tensor.backend() != backend) {
                    throw new IllegalArgumentException("Talker projection tensors must use one backend");
                }
            }
        }
        return backend;
    }

    private static Tensor required(Map<String, Tensor> parameters, String name) {
        Tensor tensor = parameters.get(name);
        if (tensor == null) {
            throw new IllegalArgumentException("Missing Talker projection parameter: " + name);
        }
        return tensor;
    }

    private static final class ResizeMlp extends NNModule {
        private final Linear first;
        private final SiLU activation;
        private final Linear second;

        ResizeMlp(Map<String, Tensor> parameters, String prefix,
                  int inputSize, int intermediateSize, int outputSize,
                  ComputeBackend backend) {
            super(backend);
            Tensor firstWeight = required(parameters, prefix + ".linear_fc1.weight");
            Tensor firstBias = required(parameters, prefix + ".linear_fc1.bias");
            Tensor secondWeight = required(parameters, prefix + ".linear_fc2.weight");
            Tensor secondBias = required(parameters, prefix + ".linear_fc2.bias");
            validateShape(firstWeight, intermediateSize, inputSize, prefix + ".linear_fc1.weight");
            validateShape(firstBias, intermediateSize, prefix + ".linear_fc1.bias");
            validateShape(secondWeight, outputSize, intermediateSize, prefix + ".linear_fc2.weight");
            validateShape(secondBias, outputSize, prefix + ".linear_fc2.bias");

            Linear fc1 = null;
            SiLU silu = null;
            Linear fc2 = null;
            try {
                fc1 = registerModule("linearFc1", new Linear(firstWeight, firstBias));
                silu = registerModule("activation", new SiLU(backend));
                fc2 = registerModule("linearFc2", new Linear(secondWeight, secondBias));
            } catch (RuntimeException | Error failure) {
                close();
                throw failure;
            }
            first = fc1;
            activation = silu;
            second = fc2;
        }

        @Override
        public Tensor forward(Tensor input) {
            Tensor projected = first.forward(input);
            Tensor activated;
            try {
                activated = activation.forward(projected);
            } finally {
                projected.release();
            }
            try {
                return second.forward(activated);
            } finally {
                activated.release();
            }
        }

        private static void validateShape(Tensor tensor, int first, int second, String name) {
            if (tensor.shape().rank() != (second == 0 ? 1 : 2)
                    || tensor.shape().dim(0) != first
                    || (second != 0 && tensor.shape().dim(1) != second)) {
                throw new IllegalArgumentException("Invalid shape for Talker projection parameter " + name);
            }
        }

        private static void validateShape(Tensor tensor, int dimension, String name) {
            if (tensor.shape().rank() != 1 || tensor.shape().dim(0) != dimension) {
                throw new IllegalArgumentException("Invalid shape for Talker projection parameter " + name);
            }
        }
    }
}
