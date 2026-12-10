package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.nn.Linear;
import tech.kayys.aljabr.core.nn.NNModule;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

/**
 * Qwen3-Omni Talker sparse feed-forward block.
 *
 * <p>Executes packed per-expert gated-SiLU MLPs, weights and accumulates their
 * selected token outputs, then adds the sigmoid-gated shared expert. Inputs
 * and outputs use the flattened {@code [tokens, hidden]} convention used by
 * the Talker decoder implementation.</p>
 *
 * <p>The packed expert matrices are expanded into per-expert linear modules
 * during construction. This favors correctness and backend portability over
 * allocation efficiency; a fused packed-expert kernel can replace the
 * dispatch implementation without changing the block contract.</p>
 */
public final class Qwen3OmniMoeTalkerSparseMoeBlock extends NNModule {
    private final int hiddenSize;
    private final int expertCount;
    private final int expertsPerToken;
    private final Qwen3OmniMoeTalkerTopKRouter router;
    private final List<Expert> experts;
    private final Linear sharedGateProjection;
    private final Linear sharedUpProjection;
    private final Linear sharedDownProjection;
    private final Linear sharedExpertGate;

    public Qwen3OmniMoeTalkerSparseMoeBlock(
            Qwen3OmniMoeConfig.TalkerConfig talker,
            int layerIndex,
            Map<String, Tensor> checkpointParameters) {
        this(talker, layerIndex, checkpointParameters, true);
    }

    public Qwen3OmniMoeTalkerSparseMoeBlock(
            Qwen3OmniMoeConfig.TalkerConfig talker,
            int layerIndex,
            Map<String, Tensor> checkpointParameters,
            boolean normalizeTopKProbabilities) {
        super(backendOf(talker, layerIndex, checkpointParameters));
        Objects.requireNonNull(talker, "talker");
        Objects.requireNonNull(checkpointParameters, "checkpointParameters");
        Qwen3OmniMoeConfig.TextConfig config = talker.text();
        if (layerIndex < 0 || layerIndex >= config.layers()) {
            throw new IllegalArgumentException("layerIndex is outside configured Talker layers");
        }
        hiddenSize = config.hiddenSize();
        expertCount = config.experts();
        expertsPerToken = config.expertsPerToken();
        int expertIntermediate = config.moeIntermediateSize();
        int sharedIntermediate = config.sharedExpertIntermediateSize();
        if (expertCount <= 0 || expertsPerToken <= 0 || expertsPerToken > expertCount
                || expertIntermediate <= 0 || sharedIntermediate <= 0) {
            throw new IllegalArgumentException("Talker sparse MoE dimensions must be positive and consistent");
        }

        String prefix = "model.layers." + layerIndex + ".mlp.";
        Tensor routerWeight = required(checkpointParameters, prefix + "gate.weight");
        Tensor packedGateUp = required(checkpointParameters, prefix + "experts.gate_up_proj");
        Tensor packedDown = required(checkpointParameters, prefix + "experts.down_proj");
        validateShape(routerWeight, expertCount, hiddenSize);
        validateShape(packedGateUp, expertCount, 2L * expertIntermediate, hiddenSize);
        validateShape(packedDown, expertCount, hiddenSize, expertIntermediate);

        router = new Qwen3OmniMoeTalkerTopKRouter(
                routerWeight, expertsPerToken, normalizeTopKProbabilities);
        List<Expert> created = new ArrayList<>(expertCount);
        try {
            for (int expertIndex = 0; expertIndex < expertCount; expertIndex++) {
                created.add(new Expert(computeBackend(), packedGateUp, packedDown,
                        expertIndex, expertIntermediate, hiddenSize));
            }
        } catch (RuntimeException | Error failure) {
            created.forEach(Expert::close);
            router.close();
            throw failure;
        } finally {
            packedGateUp.release();
            packedDown.release();
        }
        experts = List.copyOf(created);
        for (int index = 0; index < experts.size(); index++) {
            registerModule("expert" + index, experts.get(index));
        }

        sharedGateProjection = registerModule("sharedGateProjection",
                new Linear(required(checkpointParameters, prefix + "shared_expert.gate_proj.weight"), null));
        sharedUpProjection = registerModule("sharedUpProjection",
                new Linear(required(checkpointParameters, prefix + "shared_expert.up_proj.weight"), null));
        sharedDownProjection = registerModule("sharedDownProjection",
                new Linear(required(checkpointParameters, prefix + "shared_expert.down_proj.weight"), null));
        sharedExpertGate = registerModule("sharedExpertGate",
                new Linear(required(checkpointParameters, prefix + "shared_expert_gate.weight"), null));
        validateShape(sharedGateProjection.parameters().get("weight"), sharedIntermediate, hiddenSize);
        validateShape(sharedUpProjection.parameters().get("weight"), sharedIntermediate, hiddenSize);
        validateShape(sharedDownProjection.parameters().get("weight"), hiddenSize, sharedIntermediate);
        validateShape(sharedExpertGate.parameters().get("weight"), 1, hiddenSize);
    }

    @Override
    public Tensor forward(Tensor hiddenStates) {
        Objects.requireNonNull(hiddenStates, "hiddenStates");
        validateInputBackend(hiddenStates);
        if (hiddenStates.shape().rank() != 2
                || hiddenStates.shape().dim(0) <= 0
                || hiddenStates.shape().dim(1) != hiddenSize) {
            throw new IllegalArgumentException(
                    "hiddenStates must have shape [tokens, " + hiddenSize + "]");
        }

        Qwen3OmniMoeTalkerTopKRouter.Routing routing = router.route(hiddenStates);
        Tensor routed = hiddenStates.zerosLike();
        try {
            for (int expertIndex = 0; expertIndex < expertCount; expertIndex++) {
                int count = 0;
                for (int token = 0; token < routing.tokenCount(); token++) {
                    for (int rank = 0; rank < expertsPerToken; rank++) {
                        if (routing.expertIndex(token, rank) == expertIndex) count++;
                    }
                }
                if (count == 0) continue;

                int[] tokenIndices = new int[count];
                float[] routeWeights = new float[count];
                int cursor = 0;
                for (int token = 0; token < routing.tokenCount(); token++) {
                    for (int rank = 0; rank < expertsPerToken; rank++) {
                        if (routing.expertIndex(token, rank) == expertIndex) {
                            tokenIndices[cursor] = token;
                            routeWeights[cursor] = routing.expertWeight(token, rank);
                            cursor++;
                        }
                    }
                }

                Tensor nextRouted;
                try (Tensor indices = TensorFactory.of(tokenIndices, computeBackend(), count);
                     Tensor selectedStates = hiddenStates.indexSelect(0, indices);
                     Tensor expertOutput = experts.get(expertIndex).forward(selectedStates);
                     Tensor weights = TensorFactory.of(routeWeights, computeBackend(), count, 1);
                     Tensor weightedOutput = expertOutput.mul(weights)) {
                    nextRouted = routed.indexAdd(0, indices, weightedOutput);
                }
                routed.release();
                routed = nextRouted;
            }

            try (Tensor sharedGate = sharedGateProjection.forward(hiddenStates);
                 Tensor sharedUp = sharedUpProjection.forward(hiddenStates);
                 Tensor activatedGate = sharedGate.silu();
                 Tensor gated = activatedGate.mul(sharedUp);
                 Tensor sharedOutput = sharedDownProjection.forward(gated);
                 Tensor sharedWeights = sharedExpertGate.forward(hiddenStates);
                 Tensor sharedScale = sharedWeights.sigmoid();
                 Tensor scaledShared = sharedOutput.mul(sharedScale)) {
                return routed.add(scaledShared);
            }
        } catch (RuntimeException | Error failure) {
            routed.release();
            throw failure;
        } finally {
            // routed is released after producing the returned sum.
            routed.release();
        }
    }

    @Override
    public void close() {
        router.close();
        super.close();
    }

    private static ComputeBackend backendOf(
            Qwen3OmniMoeConfig.TalkerConfig talker,
            int layerIndex,
            Map<String, Tensor> parameters) {
        Objects.requireNonNull(talker, "talker");
        Objects.requireNonNull(parameters, "checkpointParameters");
        if (layerIndex < 0 || layerIndex >= talker.text().layers()) {
            throw new IllegalArgumentException("layerIndex is outside configured Talker layers");
        }
        String name = "model.layers." + layerIndex + ".mlp.gate.weight";
        return required(parameters, name).backend();
    }

    private static Tensor required(Map<String, Tensor> parameters, String name) {
        return Objects.requireNonNull(parameters.get(name), "Missing checkpoint parameter: " + name);
    }

    private static void validateShape(Tensor tensor, long... dimensions) {
        if (!java.util.Arrays.equals(tensor.shape().dims(), dimensions)) {
            throw new IllegalArgumentException("Expected tensor shape "
                    + java.util.Arrays.toString(dimensions) + ", got " + tensor.shape());
        }
    }

    private static final class Expert extends NNModule {
        private final Linear gateProjection;
        private final Linear upProjection;
        private final Linear downProjection;

        private Expert(ComputeBackend backend, Tensor packedGateUp, Tensor packedDown,
                int expertIndex, int intermediate, int hidden) {
            super(backend);
            Tensor index = TensorFactory.of(new int[]{expertIndex}, backend, 1);
            Tensor selectedGateUp = null;
            Tensor selectedDown = null;
            Tensor flatGateUp = null;
            try {
                selectedGateUp = packedGateUp.indexSelect(0, index);
                selectedDown = packedDown.indexSelect(0, index);
                flatGateUp = selectedGateUp.reshape(2L * intermediate, hidden);
                Tensor gateWeight = flatGateUp.slice(
                        new long[]{0, 0}, new long[]{intermediate, hidden});
                Tensor upWeight = flatGateUp.slice(
                        new long[]{intermediate, 0}, new long[]{intermediate, hidden});
                Tensor downWeight = selectedDown.reshape(hidden, intermediate);
                gateProjection = registerModule("gateProjection", new Linear(gateWeight, null));
                upProjection = registerModule("upProjection", new Linear(upWeight, null));
                downProjection = registerModule("downProjection", new Linear(downWeight, null));
            } finally {
                index.release();
                if (selectedGateUp != null) selectedGateUp.release();
                if (selectedDown != null) selectedDown.release();
                if (flatGateUp != null) flatGateUp.release();
            }
        }

        @Override
        public Tensor forward(Tensor input) {
            try (Tensor gate = gateProjection.forward(input);
                 Tensor activatedGate = gate.silu();
                 Tensor up = upProjection.forward(input);
                 Tensor gated = activatedGate.mul(up)) {
                return downProjection.forward(gated);
            }
        }
    }
}
