package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.Objects;

import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Borrowed, single-frame handoff from the Talker to the residual code predictor.
 *
 * <p>The Talker owns the layer-0 codec code, its codec-table embedding, and the
 * final hidden state for the same frame. This value groups those outputs so
 * downstream code prediction cannot accidentally mix frame-local values.</p>
 *
 * <p>The tensors remain owned by the caller. This record neither retains nor
 * releases them; they must remain open for the duration of generation.</p>
 */
public record Qwen3OmniMoeTalkerFrameOutput(
        int layer0Code,
        Tensor layer0Embedding,
        Tensor finalHiddenState) {

    public Qwen3OmniMoeTalkerFrameOutput {
        if (layer0Code < 0) {
            throw new IllegalArgumentException("layer0Code must be non-negative");
        }
        Objects.requireNonNull(layer0Embedding, "layer0Embedding");
        Objects.requireNonNull(finalHiddenState, "finalHiddenState");
        if (layer0Embedding.backend() != finalHiddenState.backend()) {
            throw new IllegalArgumentException("Talker frame tensors must use the same backend");
        }
        validateFrameTensor(layer0Embedding, "layer0Embedding");
        validateFrameTensor(finalHiddenState, "finalHiddenState");
        if (layer0Embedding.shape().dim(1) != finalHiddenState.shape().dim(1)) {
            throw new IllegalArgumentException("Talker frame tensors must have the same hidden width");
        }
    }

    private static void validateFrameTensor(Tensor tensor, String name) {
        if (tensor.shape().rank() != 2 || tensor.shape().dim(0) != 1
                || tensor.shape().dim(1) <= 0) {
            throw new IllegalArgumentException(name + " must have shape [1, hiddenSize]");
        }
    }
}
