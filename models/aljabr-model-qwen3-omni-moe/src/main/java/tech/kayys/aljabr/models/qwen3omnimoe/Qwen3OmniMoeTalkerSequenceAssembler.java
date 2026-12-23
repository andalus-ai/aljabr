package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.DType;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

/**
 * Builds the single-sequence Talker prefill layout. Chat-role parsing and
 * Thinker embedding/projection execution are caller responsibilities.
 *
 * <p>Inputs are borrowed; the returned sequence owns its tensors.</p>
 */
public final class Qwen3OmniMoeTalkerSequenceAssembler {
    private static final int ASSISTANT_PREFIX_LENGTH = 9;
    private final Qwen3OmniMoeConfig.TokenIds tokenIds;
    private final int hiddenSize;
    private final ComputeBackend backend;
    private final Qwen3OmniMoeTalkerCodecHead codecHead;

    public Qwen3OmniMoeTalkerSequenceAssembler(
            Qwen3OmniMoeConfig config, Qwen3OmniMoeTalkerCodecHead codecHead) {
        Objects.requireNonNull(config, "config");
        this.codecHead = Objects.requireNonNull(codecHead, "codecHead");
        tokenIds = config.tokenIds();
        hiddenSize = config.talker().text().hiddenSize();
        backend = codecHead.computeBackend();
        if (codecHead.hiddenSize() != hiddenSize) {
            throw new IllegalArgumentException("Talker codec and text hidden sizes differ");
        }
    }

    /**
     * Assistant text rows must include at least the three header rows and the
     * first text row. TTS control embeddings must already be looked up from the
     * Thinker embedding table and passed through Talker text_projection.
     */
    public Qwen3OmniMoeTalkerSequence assemble(
            Tensor conditionedThinkerEmbeddings,
            Tensor thinkerTokenIds,
            boolean[] userTokenMask,
            Tensor assistantTextEmbeddings,
            Tensor ttsPadEmbedding,
            Tensor ttsBosEmbedding,
            Tensor ttsEosEmbedding,
            int speakerCodecId) {
        validateMatrix(conditionedThinkerEmbeddings, "conditionedThinkerEmbeddings");
        validateTokenIds(thinkerTokenIds);
        Objects.requireNonNull(userTokenMask, "userTokenMask");
        validateMatrix(assistantTextEmbeddings, "assistantTextEmbeddings");
        validateControl(ttsPadEmbedding, "ttsPadEmbedding");
        validateControl(ttsBosEmbedding, "ttsBosEmbedding");
        validateControl(ttsEosEmbedding, "ttsEosEmbedding");

        int promptLength = Math.toIntExact(conditionedThinkerEmbeddings.shape().dim(0));
        if (thinkerTokenIds.shape().dim(0) != promptLength || userTokenMask.length != promptLength) {
            throw new IllegalArgumentException("Thinker IDs and user mask must match prompt token count");
        }
        int assistantLength = Math.toIntExact(assistantTextEmbeddings.shape().dim(0));
        if (assistantLength < 4) {
            throw new IllegalArgumentException("Assistant text must contain at least four prefix rows");
        }
        if (speakerCodecId < 0 || speakerCodecId >= codecHead.vocabularySize()) {
            throw new IllegalArgumentException("speakerCodecId is outside the Talker codec vocabulary");
        }

        int userCount = 0;
        for (boolean selected : userTokenMask) if (selected) userCount++;
        if (userCount == 0) throw new IllegalArgumentException("At least one user token is required");
        int[] userRows = new int[userCount];
        for (int i = 0, cursor = 0; i < userTokenMask.length; i++) {
            if (userTokenMask[i]) userRows[cursor++] = i;
        }

        List<Tensor> owned = new ArrayList<>();
        try {
            Tensor indices = own(owned, TensorFactory.of(userRows, backend, userRows.length));
            Tensor userEmbeds = own(owned, conditionedThinkerEmbeddings.indexSelect(0, indices));
            Tensor userIds = own(owned, thinkerTokenIds.indexSelect(0, indices));

            Tensor assistantHeader = own(owned, assistantTextEmbeddings.slice(
                    new long[]{0, 0}, new long[]{3, hiddenSize}));
            Tensor firstText = own(owned, assistantTextEmbeddings.slice(
                    new long[]{3, 0}, new long[]{1, hiddenSize}));
            Tensor assistantTail = own(owned, assistantTextEmbeddings.slice(
                    new long[]{4, 0}, new long[]{assistantLength - 4L, hiddenSize}));
            Tensor padRows = own(owned, Tensor.cat(
                    List.of(ttsPadEmbedding, ttsPadEmbedding, ttsPadEmbedding, ttsPadEmbedding), 0));
            Tensor textPrefix = own(owned, Tensor.cat(
                    List.of(assistantHeader, padRows, ttsBosEmbedding, firstText), 0));

            Tensor codecIds = own(owned, TensorFactory.of(new int[]{
                    tokenIds.codecNoThink(), tokenIds.codecThinkBos(), tokenIds.codecThinkEos(),
                    speakerCodecId, tokenIds.codecPad(), tokenIds.codecBos()
            }, backend, 6));
            Tensor codecEmbeds = own(owned, codecHead.embedTokens(codecIds));
            Tensor codecZeros = own(owned, TensorFactory.zeros(backend, 3, hiddenSize));
            Tensor codecPrefix = own(owned, Tensor.cat(List.of(codecZeros, codecEmbeds), 0));
            Tensor assistantPrefix = own(owned, textPrefix.add(codecPrefix));
            Tensor trailing = own(owned, Tensor.cat(List.of(assistantTail, ttsEosEmbedding), 0));

            int[] assistantIds = new int[ASSISTANT_PREFIX_LENGTH];
            Arrays.fill(assistantIds, tokenIds.ttsPad());
            Tensor inputEmbeds = own(owned, Tensor.cat(List.of(userEmbeds, assistantPrefix), 0));
            int[] userTokenIds = userIds.toIntArray();
            int[] inputTokenIds = Arrays.copyOf(userTokenIds, userTokenIds.length + ASSISTANT_PREFIX_LENGTH);
            System.arraycopy(assistantIds, 0, inputTokenIds, userTokenIds.length, ASSISTANT_PREFIX_LENGTH);
            Tensor inputIds = own(owned, TensorFactory.of(
                    inputTokenIds, backend, inputTokenIds.length));
            int[] mask = new int[userCount + ASSISTANT_PREFIX_LENGTH];
            Arrays.fill(mask, 1);
            Tensor attentionMask = own(owned, TensorFactory.of(mask, backend, mask.length));

            Qwen3OmniMoeTalkerSequence result = new Qwen3OmniMoeTalkerSequence(
                    inputEmbeds, inputIds, attentionMask, trailing, userCount);
            owned.remove(inputEmbeds);
            owned.remove(inputIds);
            owned.remove(attentionMask);
            owned.remove(trailing);
            return result;
        } finally {
            for (Tensor tensor : owned) tensor.release();
        }
    }

    private void validateMatrix(Tensor tensor, String name) {
        Objects.requireNonNull(tensor, name);
        if (tensor.backend() != backend || tensor.shape().rank() != 2
                || tensor.shape().dim(0) <= 0 || tensor.shape().dim(1) != hiddenSize) {
            throw new IllegalArgumentException(name + " must have shape [tokens, "
                    + hiddenSize + "] on the Talker backend");
        }
    }

    private void validateTokenIds(Tensor tensor) {
        Objects.requireNonNull(tensor, "thinkerTokenIds");
        if (tensor.backend() != backend || tensor.dtype() != DType.I32 || tensor.shape().rank() != 1) {
            throw new IllegalArgumentException("thinkerTokenIds must be rank-one I32 on the Talker backend");
        }
    }

    private void validateControl(Tensor tensor, String name) {
        Objects.requireNonNull(tensor, name);
        if (tensor.backend() != backend || tensor.shape().rank() != 2
                || tensor.shape().dim(0) != 1 || tensor.shape().dim(1) != hiddenSize) {
            throw new IllegalArgumentException(name + " must have shape [1, " + hiddenSize + "]");
        }
    }

    private static Tensor own(List<Tensor> owned, Tensor tensor) {
        owned.add(tensor);
        return tensor;
    }
}
