package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.nn.NNModule;
import tech.kayys.aljabr.core.nn.RMSNorm;
import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Main Qwen3-Omni Talker decoder stack.
 *
 * <p>Owns the configured sequence of Talker decoder layers and the final
 * RMSNorm. The tied codec embedding/output head remains a separate component,
 * because its weight is shared with token embedding and has a distinct
 * lifecycle.</p>
 *
 * <p>Parameter tensors are transferred to the layer modules and final norm
 * during construction. The Talker codec embedding tensor is not consumed by
 * this class; its caller retains ownership and can pass it to
 * {@link Qwen3OmniMoeTalkerCodecHead}.</p>
 */
public final class Qwen3OmniMoeTalkerDecoder extends NNModule {
    private final int hiddenSize;
    private final List<Qwen3OmniMoeTalkerDecoderLayer> layers;
    private final RMSNorm finalNorm;

    public Qwen3OmniMoeTalkerDecoder(
            Qwen3OmniMoeConfig.TalkerConfig talker,
            Map<String, Tensor> checkpointParameters) {
        super(backendOf(talker, checkpointParameters));
        Objects.requireNonNull(talker, "talker");
        Objects.requireNonNull(checkpointParameters, "checkpointParameters");
        Qwen3OmniMoeConfig.TextConfig config = talker.text();
        hiddenSize = config.hiddenSize();

        Tensor normWeight = required(checkpointParameters, "model.norm.weight");
        if (normWeight.backend() != computeBackend()
                || !java.util.Arrays.equals(normWeight.shape().dims(), new long[]{hiddenSize})) {
            throw new IllegalArgumentException(
                    "Talker final norm weight must use the decoder backend and have shape [" + hiddenSize + "]");
        }

        List<Qwen3OmniMoeTalkerDecoderLayer> decoderLayers =
                new ArrayList<>(config.layers());
        try {
            for (int index = 0; index < config.layers(); index++) {
                Qwen3OmniMoeTalkerDecoderLayer layer =
                        new Qwen3OmniMoeTalkerDecoderLayer(talker, index, checkpointParameters);
                decoderLayers.add(registerModule("layer" + index, layer));
            }
            finalNorm = registerModule("finalNorm",
                    new RMSNorm(normWeight, (float) config.rmsNormEpsilon()));
        } catch (RuntimeException | Error failure) {
            // NNModule owns every successfully registered child. Closing this
            // partially built module releases those children deterministically.
            close();
            throw failure;
        }
        layers = List.copyOf(decoderLayers);
    }

    /** Runs the full Talker decoder with sequential positions starting at zero. */
    @Override
    public Tensor forward(Tensor hiddenStates) {
        Objects.requireNonNull(hiddenStates, "hiddenStates");
        validateInputBackend(hiddenStates);
        requireHiddenMatrix(hiddenStates);
        Tensor current = hiddenStates;
        boolean ownsCurrent = false;
        try {
            for (Qwen3OmniMoeTalkerDecoderLayer layer : layers) {
                Tensor next = layer.forward(current);
                if (ownsCurrent) current.release();
                current = next;
                ownsCurrent = true;
            }
            return finalNorm.forward(current);
        } finally {
            if (ownsCurrent) current.release();
        }
    }

    /**
     * Runs the full decoder with caller-supplied one-dimensional position IDs.
     * Position IDs are shared by all layers and must match the token count.
     */
    public Tensor forward(Tensor hiddenStates, long[] positionIds) {
        Objects.requireNonNull(hiddenStates, "hiddenStates");
        Objects.requireNonNull(positionIds, "positionIds");
        validateInputBackend(hiddenStates);
        requireHiddenMatrix(hiddenStates);
        if (positionIds.length != hiddenStates.shape().dim(0)) {
            throw new IllegalArgumentException("positionIds length must equal token count");
        }
        Tensor current = hiddenStates;
        boolean ownsCurrent = false;
        try {
            for (Qwen3OmniMoeTalkerDecoderLayer layer : layers) {
                Tensor next = layer.forward(current, positionIds);
                if (ownsCurrent) current.release();
                current = next;
                ownsCurrent = true;
            }
            return finalNorm.forward(current);
        } finally {
            if (ownsCurrent) current.release();
        }
    }

    /**
     * Runs exactly one Talker decode position against a request-scoped KV cache.
     * The cache position is the current committed length; it is published only
     * after all layer writes and final normalization have completed.
     *
     * <p>The caller owns the cache session and its storage. The returned tensor
     * is caller-owned.</p>
     */
    public Tensor forwardIncremental(Tensor hiddenState,
            tech.kayys.aljabr.cache.KVCacheSession cacheSession) {
        Objects.requireNonNull(hiddenState, "hiddenState");
        Objects.requireNonNull(cacheSession, "cacheSession");
        validateInputBackend(hiddenState);
        requireHiddenMatrix(hiddenState);
        if (hiddenState.shape().dim(0) != 1) {
            throw new IllegalArgumentException("incremental hiddenState must contain exactly one token");
        }
        tech.kayys.aljabr.cache.KVCacheLayout layout = cacheSession.layout();
        if (layout.layerCount() != layers.size()) {
            throw new IllegalArgumentException("KV cache layer count does not match Talker decoder");
        }
        for (int index = 0; index < layers.size(); index++) {
            Qwen3OmniMoeTalkerDecoderLayer layer = layers.get(index);
            if (layout.kvHeads(index) != layer.keyValueHeads()
                    || layout.headDimension(index) != layer.headDimension()) {
                throw new IllegalArgumentException(
                        "KV cache geometry does not match Talker decoder layer " + index);
            }
        }
        int position = cacheSession.committedLength();
        if (position >= layout.maxSequenceLength()) {
            throw new IllegalStateException("Talker KV cache is full");
        }
        Tensor current = hiddenState;
        boolean ownsCurrent = false;
        try {
            for (int index = 0; index < layers.size(); index++) {
                Tensor next = layers.get(index).forwardIncremental(current, cacheSession, position, index);
                if (ownsCurrent) current.release();
                current = next;
                ownsCurrent = true;
            }
            Tensor output = finalNorm.forward(current);
            cacheSession.commit(position + 1);
            return output;
        } finally {
            if (ownsCurrent) current.release();
        }
    }

    public int hiddenSize() {
        return hiddenSize;
    }

    public int layerCount() {
        return layers.size();
    }

    private void requireHiddenMatrix(Tensor hiddenStates) {
        if (hiddenStates.shape().rank() != 2
                || hiddenStates.shape().dim(0) <= 0
                || hiddenStates.shape().dim(1) != hiddenSize) {
            throw new IllegalArgumentException(
                    "hiddenStates must have shape [tokens, " + hiddenSize + "]");
        }
    }

    private static ComputeBackend backendOf(
            Qwen3OmniMoeConfig.TalkerConfig talker,
            Map<String, Tensor> parameters) {
        Objects.requireNonNull(talker, "talker");
        Objects.requireNonNull(parameters, "checkpointParameters");
        return required(parameters, "model.norm.weight").backend();
    }

    private static Tensor required(Map<String, Tensor> parameters, String name) {
        return Objects.requireNonNull(parameters.get(name),
                "Missing checkpoint parameter: " + name);
    }
}
