package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.List;
import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

/**
 * Selects the configured Thinker hidden layer and routes token rows through
 * the Talker's text or multimodal input projection.
 *
 * <p>Inputs use a flattened token-major layout: embeddings and every supplied
 * Thinker layer state have shape {@code [tokens, thinkerHiddenSize]}, while
 * the binary multimodal mask has one entry per token (1 = multimodal, 0 =
 * text). The returned tensor preserves the original token order.</p>
 *
 * <p>The configured accepted Thinker layer is used as the zero-based index
 * into the supplied hidden-state list, matching the upstream checkpoint
 * configuration contract. All inputs are borrowed; the returned tensor is
 * caller-owned.</p>
 */
public final class Qwen3OmniMoeTalkerConditioner implements AutoCloseable {
    private final int acceptedThinkerLayer;
    private final int thinkerHiddenSize;
    private final int talkerHiddenSize;
    private final Qwen3OmniMoeTalkerInputProjections projections;
    private final ComputeBackend backend;

    public Qwen3OmniMoeTalkerConditioner(
            Qwen3OmniMoeConfig.TalkerConfig config,
            Qwen3OmniMoeTalkerInputProjections projections) {
        Objects.requireNonNull(config, "config");
        this.projections = Objects.requireNonNull(projections, "projections");
        backend = backendOf(config, projections);
        acceptedThinkerLayer = config.acceptedThinkerLayer();
        thinkerHiddenSize = config.thinkerHiddenSize();
        talkerHiddenSize = config.text().hiddenSize();
        if (projections.thinkerHiddenSize() != thinkerHiddenSize
                || projections.talkerHiddenSize() != talkerHiddenSize) {
            throw new IllegalArgumentException("Talker projection dimensions do not match configuration");
        }
    }

    /**
     * Builds Talker conditioning rows from Thinker embeddings and layer states.
     *
     * @param thinkerLayerStates ordered hidden states, including the embedding
     *                           state at index zero
     * @param thinkerEmbeddings token embeddings, shape [tokens, thinker width]
     * @param multimodalMask strict binary mask, 1 for audio/image/video tokens
     * @return projected Talker inputs in original token order
     */
    public Tensor condition(
            List<Tensor> thinkerLayerStates,
            Tensor thinkerEmbeddings,
            byte[] multimodalMask) {
        Objects.requireNonNull(thinkerLayerStates, "thinkerLayerStates");
        Objects.requireNonNull(thinkerEmbeddings, "thinkerEmbeddings");
        Objects.requireNonNull(multimodalMask, "multimodalMask");
        validateBackend(thinkerEmbeddings, "thinkerEmbeddings");
        validateMatrix(thinkerEmbeddings, "thinkerEmbeddings");
        if (acceptedThinkerLayer >= thinkerLayerStates.size()) {
            throw new IllegalArgumentException("acceptedThinkerLayer " + acceptedThinkerLayer
                    + " is unavailable; supplied " + thinkerLayerStates.size() + " Thinker states");
        }
        if (multimodalMask.length != thinkerEmbeddings.shape().dim(0)) {
            throw new IllegalArgumentException("multimodalMask length must equal Thinker token count");
        }

        Tensor selectedHidden = Objects.requireNonNull(
                thinkerLayerStates.get(acceptedThinkerLayer), "accepted Thinker hidden state");
        validateBackend(selectedHidden, "accepted Thinker hidden state");
        validateMatrix(selectedHidden, "accepted Thinker hidden state");
        if (selectedHidden.shape().dim(0) != thinkerEmbeddings.shape().dim(0)) {
            throw new IllegalArgumentException("Thinker embeddings and selected hidden state token counts differ");
        }

        int textCount = 0;
        int multimodalCount = 0;
        for (byte value : multimodalMask) {
            if (value == 0) textCount++;
            else if (value == 1) multimodalCount++;
            else throw new IllegalArgumentException("multimodalMask values must be 0 or 1");
        }
        int[] textRows = new int[textCount];
        int[] multimodalRows = new int[multimodalCount];
        int textCursor = 0;
        int multimodalCursor = 0;
        for (int row = 0; row < multimodalMask.length; row++) {
            if (multimodalMask[row] == 0) textRows[textCursor++] = row;
            else multimodalRows[multimodalCursor++] = row;
        }

        Tensor result = TensorFactory.zeros(backend,
                thinkerEmbeddings.shape().dim(0), talkerHiddenSize);
        try {
            if (textRows.length > 0) {
                result = projectAndScatter(result, thinkerEmbeddings, textRows, true);
            }
            if (multimodalRows.length > 0) {
                result = projectAndScatter(result, selectedHidden, multimodalRows, false);
            }
            return result;
        } catch (RuntimeException | Error failure) {
            result.release();
            throw failure;
        }
    }

    public int acceptedThinkerLayer() {
        return acceptedThinkerLayer;
    }

    private Tensor projectAndScatter(
            Tensor destination, Tensor source, int[] rows, boolean textPath) {
        Tensor indices = TensorFactory.of(rows, backend, rows.length);
        Tensor selected = null;
        Tensor projected = null;
        try {
            selected = source.indexSelect(0, indices);
            projected = textPath
                    ? projections.projectText(selected)
                    : projections.projectHidden(selected);
            Tensor updated = destination.indexAdd(0, indices, projected);
            destination.release();
            return updated;
        } finally {
            indices.release();
            if (selected != null) selected.release();
            if (projected != null) projected.release();
        }
    }

    private void validateBackend(Tensor tensor, String name) {
        if (tensor.backend() != backend) {
            throw new IllegalArgumentException(name + " must use the Talker projection backend");
        }
    }

    private void validateMatrix(Tensor tensor, String name) {
        if (tensor.shape().rank() != 2
                || tensor.shape().dim(0) <= 0
                || tensor.shape().dim(1) != thinkerHiddenSize) {
            throw new IllegalArgumentException(name + " must have shape [tokens, "
                    + thinkerHiddenSize + "]");
        }
    }

    @Override
    public void close() {
        projections.close();
    }

    private static ComputeBackend backendOf(
            Qwen3OmniMoeConfig.TalkerConfig config,
            Qwen3OmniMoeTalkerInputProjections projections) {
        Objects.requireNonNull(config, "config");
        return Objects.requireNonNull(projections, "projections").computeBackend();
    }
}
