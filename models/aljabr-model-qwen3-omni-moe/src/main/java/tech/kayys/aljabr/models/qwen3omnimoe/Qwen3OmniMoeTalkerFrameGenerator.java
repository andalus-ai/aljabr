package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.Objects;

import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Produces all codec codes for one Talker frame from its final decoder state.
 *
 * <p>This is a frame-level generation boundary: it samples the tied Talker
 * codec head for code group zero, creates the typed frame handoff, and invokes
 * the existing residual Code Predictor generator for groups one through G-1.
 * It does not run the Talker decoder, manage a KV cache, or schedule multiple
 * frames.</p>
 *
 * <p>The codec head and residual generator are borrowed dependencies. The
 * final hidden state and sampler are borrowed inputs. The temporary layer-0
 * embedding created for the predictor handoff is released before return.</p>
 */
public final class Qwen3OmniMoeTalkerFrameGenerator {
    private final Qwen3OmniMoeTalkerCodecHead codecHead;
    private final Qwen3OmniMoeCodePredictorGenerator codePredictor;

    public Qwen3OmniMoeTalkerFrameGenerator(
            Qwen3OmniMoeTalkerCodecHead codecHead,
            Qwen3OmniMoeCodePredictorGenerator codePredictor) {
        this.codecHead = Objects.requireNonNull(codecHead, "codecHead");
        this.codePredictor = Objects.requireNonNull(codePredictor, "codePredictor");
    }

    /**
     * Samples code group zero from one final Talker hidden state, then predicts
     * the remaining residual codebooks. The input must have shape [1, hidden].
     *
     * @return all codec codes in codebook order, with group zero first
     */
    public int[] generate(Tensor finalTalkerHiddenState, CodePredictorSampler sampler) {
        Objects.requireNonNull(finalTalkerHiddenState, "finalTalkerHiddenState");
        Objects.requireNonNull(sampler, "sampler");

        int layer0Code;
        try (Tensor logits = codecHead.logits(finalTalkerHiddenState)) {
            layer0Code = sampler.sample(logits, 0);
        }
        if (layer0Code < 0 || layer0Code >= codecHead.vocabularySize()) {
            throw new IllegalArgumentException(
                    "Sampler returned layer-0 code " + layer0Code
                            + " outside [0, " + codecHead.vocabularySize() + ")");
        }

        try (Tensor codeIds = Tensor.of(
                new int[]{layer0Code}, finalTalkerHiddenState.backend(), 1)) {
            Qwen3OmniMoeTalkerFrameOutput frame =
                    codecHead.createFrame(layer0Code, codeIds, finalTalkerHiddenState);
            try {
                return codePredictor.generate(frame, sampler);
            } finally {
                frame.layer0Embedding().release();
            }
        }
    }
}
