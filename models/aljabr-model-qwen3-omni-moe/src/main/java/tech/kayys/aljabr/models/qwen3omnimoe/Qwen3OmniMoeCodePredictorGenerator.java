package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Frame-local autoregressive controller for Qwen3-Omni residual codec codes.
 *
 * <p>The caller supplies the first Talker code, its Talker codec embedding,
 * and the final Talker hidden state. This controller re-prefills the short
 * growing predictor sequence for each residual codebook, matching the
 * reference generation strategy without introducing KV-cache state.</p>
 *
 * <p>All tensors passed to this method are borrowed. Intermediate tensors
 * created by the controller are released before it returns.</p>
 */
public final class Qwen3OmniMoeCodePredictorGenerator {
    private final Qwen3OmniMoeCodePredictor predictor;

    public Qwen3OmniMoeCodePredictorGenerator(Qwen3OmniMoeCodePredictor predictor) {
        this.predictor = Objects.requireNonNull(predictor, "predictor");
        if (predictor.residualCodebookCount() < 1) {
            throw new IllegalArgumentException("Code predictor requires at least two code groups");
        }
    }

    /**
     * Generates all codec groups from one validated Talker frame output.
     * The frame and its tensors remain borrowed; this method does not close them.
     */
    public int[] generate(Qwen3OmniMoeTalkerFrameOutput frame, CodePredictorSampler sampler) {
        Objects.requireNonNull(frame, "frame");
        return generate(frame.layer0Code(), frame.layer0Embedding(), frame.finalHiddenState(), sampler);
    }

    /**
     * Generates code groups 1..G-1 for one audio frame.
     *
     * @param layer0Code code already produced by the Talker codec head
     * @param layer0Embedding its embedding from the Talker's codec embedding table,
     *                        shaped [1, talkerHiddenSize]
     * @param lastTalkerHidden final Talker hidden state, shaped [1, talkerHiddenSize]
     * @param sampler policy that selects one code from each residual-codebook logits row
     * @return all G codes, including the supplied layer-0 code, in codebook order
     */
    public int[] generate(
            int layer0Code,
            Tensor layer0Embedding,
            Tensor lastTalkerHidden,
            CodePredictorSampler sampler) {
        Objects.requireNonNull(layer0Embedding, "layer0Embedding");
        Objects.requireNonNull(lastTalkerHidden, "lastTalkerHidden");
        Objects.requireNonNull(sampler, "sampler");
        validateSingleFrameInput(layer0Embedding, "layer0Embedding");
        validateSingleFrameInput(lastTalkerHidden, "lastTalkerHidden");
        if (layer0Embedding.backend() != lastTalkerHidden.backend()) {
            throw new IllegalArgumentException("Talker inputs must use the same backend");
        }
        if (layer0Code < 0 || layer0Code >= predictor.vocabularySize()) {
            throw new IllegalArgumentException("layer0Code is outside the codec vocabulary");
        }

        int[] codes = new int[predictor.codeGroups()];
        codes[0] = layer0Code;
        List<Tensor> projectedInputs = new ArrayList<>(predictor.codeGroups());
        try {
            projectedInputs.add(predictor.projectTalkerHidden(lastTalkerHidden));
            projectedInputs.add(predictor.projectTalkerHidden(layer0Embedding));

            for (int codeGroup = 1; codeGroup < predictor.codeGroups(); codeGroup++) {
                int code;
                try (Tensor sequence = Tensor.cat(projectedInputs, 0);
                     Tensor hiddenStates = predictor.forward(sequence);
                     Tensor finalHidden = hiddenStates.slice(
                             new long[]{hiddenStates.shape().dim(0) - 1, 0},
                             new long[]{1, predictor.hiddenSize()});
                     Tensor logits = predictor.logits(codeGroup - 1, finalHidden)) {
                    code = sampler.sample(logits, codeGroup);
                }

                if (code < 0 || code >= predictor.vocabularySize()) {
                    throw new IllegalArgumentException(
                            "Sampler returned code " + code + " outside [0, "
                                    + predictor.vocabularySize() + ") for code group " + codeGroup);
                }
                codes[codeGroup] = code;

                if (codeGroup < predictor.codeGroups() - 1) {
                    try (Tensor codeId = Tensor.of(
                                 new int[]{code}, layer0Embedding.backend(), 1);
                         Tensor codeEmbedding = predictor.embedResidualCode(codeGroup - 1, codeId)) {
                        projectedInputs.add(predictor.projectTalkerHidden(codeEmbedding));
                    }
                }
            }
            return codes;
        } finally {
            projectedInputs.forEach(Tensor::release);
        }
    }

    private void validateSingleFrameInput(Tensor tensor, String name) {
        predictor.validateTalkerHidden(tensor);
        if (tensor.shape().rank() != 2
                || tensor.shape().dim(0) != 1
                || tensor.shape().dim(1) != predictor.talkerHiddenSize()) {
            throw new IllegalArgumentException(
                    name + " must have shape [1, " + predictor.talkerHiddenSize() + "]");
        }
    }
}
