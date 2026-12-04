package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.List;
import java.util.Objects;

import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Executes the Qwen3-Omni audio transformer layers and final output head.
 *
 * <p>The input is the packed, position-enriched sequence produced after
 * Conv2D, conv_out, per-chunk sinusoidal positions, and valid-token packing.
 * Cumulative sequence boundaries describe independent inference windows.</p>
 *
 * <p>This class intentionally does not own feature extraction, chunk planning,
 * or model-specific audio preprocessing.</p>
 */
public final class Qwen3OmniMoeAudioTransformerStack implements AutoCloseable {
    private final List<Qwen3OmniMoeAudioTransformerLayer> layers;
    private final Qwen3OmniMoeAudioOutputHead outputHead;

    Qwen3OmniMoeAudioTransformerStack(
            List<Qwen3OmniMoeAudioTransformerLayer> layers,
            Qwen3OmniMoeAudioOutputHead outputHead) {
        this.layers = List.copyOf(Objects.requireNonNull(layers, "layers"));
        if (this.layers.isEmpty()) throw new IllegalArgumentException("audio transformer stack must not be empty");
        this.outputHead = Objects.requireNonNull(outputHead, "outputHead");
    }

    /**
     * @param packedPositionedHiddenStates [validTokens, modelDimension]
     * @param cumulativeSequenceLengths boundaries from zero to validTokens
     * @return [validTokens, outputDimension]
     */
    public Tensor compute(Tensor packedPositionedHiddenStates, int[] cumulativeSequenceLengths) {
        Objects.requireNonNull(packedPositionedHiddenStates, "packedPositionedHiddenStates");
        Tensor current = packedPositionedHiddenStates;
        boolean ownsCurrent = false;
        try {
            for (Qwen3OmniMoeAudioTransformerLayer layer : layers) {
                Tensor next = layer.compute(current, cumulativeSequenceLengths);
                if (ownsCurrent) current.release();
                current = next;
                ownsCurrent = true;
            }
            return outputHead.compute(current);
        } finally {
            if (ownsCurrent) current.release();
        }
    }

    @Override
    public void close() {
        RuntimeException failure = null;
        for (Qwen3OmniMoeAudioTransformerLayer layer : layers) {
            try {
                layer.close();
            } catch (RuntimeException closeFailure) {
                if (failure == null) failure = closeFailure;
                else failure.addSuppressed(closeFailure);
            }
        }
        try {
            outputHead.close();
        } catch (RuntimeException closeFailure) {
            if (failure == null) failure = closeFailure;
            else failure.addSuppressed(closeFailure);
        }
        if (failure != null) throw failure;
    }
}
