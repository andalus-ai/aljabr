package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.nn.Embedding;
import tech.kayys.aljabr.core.nn.Linear;
import tech.kayys.aljabr.core.nn.NNModule;
import tech.kayys.aljabr.core.nn.RMSNorm;
import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Reusable Qwen3-Omni residual-codebook transformer stack.
 *
 * <p>This module owns the codebook embeddings, Talker-to-predictor projection,
 * decoder layers, final normalization, and per-codebook vocabulary heads.
 * It deliberately does not own the residual-code autoregressive loop,
 * sampling policy, Talker state, or waveform decoder.</p>
 *
 * <p>Checkpoint tensors passed to this constructor are transferred to the
 * modules that consume them. The caller retains ownership of unconsumed map
 * entries.</p>
 */
public final class Qwen3OmniMoeCodePredictor extends NNModule {
    private final int hiddenSize;
    private final int talkerHiddenSize;
    private final int codeGroups;
    private final int vocabularySize;
    private final List<Embedding> codecEmbeddings;
    private final List<Qwen3OmniMoeCodePredictorLayer> layers;
    private final List<Linear> outputHeads;
    private final Linear talkerProjection;
    private final RMSNorm finalNorm;

    public Qwen3OmniMoeCodePredictor(
            Qwen3OmniMoeConfig.TalkerConfig talker,
            Map<String, Tensor> checkpointParameters) {
        super(backendOf(talker, checkpointParameters));
        Objects.requireNonNull(talker, "talker");
        Objects.requireNonNull(checkpointParameters, "checkpointParameters");
        Qwen3OmniMoeConfig.CodePredictorConfig config = talker.codePredictor();
        hiddenSize = config.hiddenSize();
        talkerHiddenSize = talker.text().hiddenSize();
        codeGroups = config.codeGroups();
        vocabularySize = config.vocabularySize();

        validateParameters(talker, checkpointParameters, computeBackend());

        List<Embedding> embeddings = new ArrayList<>(codeGroups - 1);
        for (int group = 0; group < codeGroups - 1; group++) {
            String name = "code_predictor.model.codec_embedding." + group + ".weight";
            embeddings.add(registerModule("codecEmbedding" + group,
                    new Embedding(required(checkpointParameters, name))));
        }
        codecEmbeddings = List.copyOf(embeddings);

        talkerProjection = registerModule("talkerProjection",
                new Linear(required(checkpointParameters,
                        "code_predictor.small_to_mtp_projection.weight"),
                        required(checkpointParameters,
                                "code_predictor.small_to_mtp_projection.bias")));

        List<Qwen3OmniMoeCodePredictorLayer> decoderLayers =
                new ArrayList<>(config.layers());
        for (int index = 0; index < config.layers(); index++) {
            decoderLayers.add(registerModule("layer" + index,
                    new Qwen3OmniMoeCodePredictorLayer(talker, index, checkpointParameters)));
        }
        layers = List.copyOf(decoderLayers);

        finalNorm = registerModule("finalNorm",
                new RMSNorm(required(checkpointParameters,
                        "code_predictor.model.norm.weight"),
                        (float) talker.text().rmsNormEpsilon()));

        List<Linear> heads = new ArrayList<>(codeGroups - 1);
        for (int group = 0; group < codeGroups - 1; group++) {
            String name = "code_predictor.lm_head." + group + ".weight";
            heads.add(registerModule("outputHead" + group,
                    new Linear(required(checkpointParameters, name), null)));
        }
        outputHeads = List.copyOf(heads);
    }

    /**
     * Embeds IDs for one residual codebook (groups 1..G-1) in Talker width.
     * The returned [tokens, talkerHiddenSize] tensor is owned by the caller.
     */
    public Tensor embedResidualCode(int residualGroup, Tensor codeIds) {
        return embedding(residualGroup).forward(Objects.requireNonNull(codeIds, "codeIds"));
    }

    /**
     * Projects the final Talker hidden state into the predictor hidden space.
     * Accepts [tokens, talkerHiddenSize] and returns [tokens, hiddenSize].
     */
    public void validateTalkerHidden(Tensor talkerHiddenStates) {
        Objects.requireNonNull(talkerHiddenStates, "talkerHiddenStates");
        validateInputBackend(talkerHiddenStates);
        requireMatrix(talkerHiddenStates, talkerHiddenSize, "talkerHiddenStates");
    }

    public Tensor projectTalkerHidden(Tensor talkerHiddenStates) {
        validateTalkerHidden(talkerHiddenStates);
        return talkerProjection.forward(talkerHiddenStates);
    }

    /**
     * Runs already-composed predictor embeddings through the decoder stack.
     * Accepts [tokens, hiddenSize]; callers compose code and projected Talker
     * embeddings according to the Qwen generation step.
     */
    @Override
    public Tensor forward(Tensor inputEmbeddings) {
        Objects.requireNonNull(inputEmbeddings, "inputEmbeddings");
        validateInputBackend(inputEmbeddings);
        requireMatrix(inputEmbeddings, hiddenSize, "inputEmbeddings");

        Tensor current = inputEmbeddings;
        boolean ownsCurrent = false;
        try {
            for (Qwen3OmniMoeCodePredictorLayer layer : layers) {
                Tensor next = layer.forward(current);
                if (ownsCurrent) {
                    current.release();
                }
                current = next;
                ownsCurrent = true;
            }
            Tensor normalized = finalNorm.forward(current);
            return normalized;
        } finally {
            if (ownsCurrent) {
                current.release();
            }
        }
    }

    /**
     * Applies the vocabulary head for one residual codebook to predictor
     * hidden states. Returns logits with shape [tokens, vocabularySize].
     */
    public Tensor logits(int residualGroup, Tensor hiddenStates) {
        Objects.requireNonNull(hiddenStates, "hiddenStates");
        validateInputBackend(hiddenStates);
        requireMatrix(hiddenStates, hiddenSize, "hiddenStates");
        return outputHead(residualGroup).forward(hiddenStates);
    }

    public int hiddenSize() { return hiddenSize; }
    public int talkerHiddenSize() { return talkerHiddenSize; }
    public int codeGroups() { return codeGroups; }
    public int residualCodebookCount() { return codeGroups - 1; }
    public int vocabularySize() { return vocabularySize; }
    public int layerCount() { return layers.size(); }

    private Embedding embedding(int residualGroup) {
        checkResidualGroup(residualGroup);
        return codecEmbeddings.get(residualGroup);
    }

    private Linear outputHead(int residualGroup) {
        checkResidualGroup(residualGroup);
        return outputHeads.get(residualGroup);
    }

    private void checkResidualGroup(int residualGroup) {
        if (residualGroup < 0 || residualGroup >= codeGroups - 1) {
            throw new IllegalArgumentException(
                    "residualGroup must be in [0, " + (codeGroups - 2) + "]");
        }
    }

    private static void requireMatrix(Tensor tensor, int width, String name) {
        if (tensor.shape().rank() != 2 || tensor.shape().dim(0) <= 0
                || tensor.shape().dim(1) != width) {
            throw new IllegalArgumentException(
                    name + " must have shape [tokens, " + width + "]");
        }
    }

    private static ComputeBackend backendOf(
            Qwen3OmniMoeConfig.TalkerConfig talker,
            Map<String, Tensor> parameters) {
        Objects.requireNonNull(talker, "talker");
        Objects.requireNonNull(parameters, "checkpointParameters");
        String key = "code_predictor.model.norm.weight";
        return Objects.requireNonNull(parameters.get(key),
                "Missing checkpoint parameter: " + key).backend();
    }

    private static Tensor required(Map<String, Tensor> parameters, String name) {
        return Objects.requireNonNull(parameters.get(name),
                "Missing checkpoint parameter: " + name);
    }

    private static void validateParameters(
            Qwen3OmniMoeConfig.TalkerConfig talker,
            Map<String, Tensor> parameters,
            ComputeBackend backend) {
        Qwen3OmniMoeConfig.CodePredictorConfig config = talker.codePredictor();
        int hidden = config.hiddenSize();
        int talkerHidden = talker.text().hiddenSize();
        int vocabulary = config.vocabularySize();
        int groups = config.codeGroups();

        for (int group = 0; group < groups - 1; group++) {
            requireShape(parameters, "code_predictor.model.codec_embedding." + group + ".weight",
                    backend, vocabulary, talkerHidden);
            requireShape(parameters, "code_predictor.lm_head." + group + ".weight",
                    backend, vocabulary, hidden);
        }
        requireShape(parameters, "code_predictor.model.norm.weight", backend, hidden);
        requireShape(parameters, "code_predictor.small_to_mtp_projection.weight",
                backend, hidden, talkerHidden);
        requireShape(parameters, "code_predictor.small_to_mtp_projection.bias", backend, hidden);
    }

    private static void requireShape(
            Map<String, Tensor> parameters, String name,
            ComputeBackend backend, long... dimensions) {
        Tensor tensor = required(parameters, name);
        if (tensor.backend() != backend) {
            throw new IllegalArgumentException(
                    "Checkpoint parameter '" + name + "' uses a different backend");
        }
        if (!java.util.Arrays.equals(tensor.shape().dims(), dimensions)) {
            throw new IllegalArgumentException("Checkpoint parameter '" + name
                    + "' must have shape " + java.util.Arrays.toString(dimensions)
                    + ", got " + tensor.shape());
        }
    }
}
