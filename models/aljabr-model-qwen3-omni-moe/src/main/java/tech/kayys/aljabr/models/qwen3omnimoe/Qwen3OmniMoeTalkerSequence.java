package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.Objects;
import tech.kayys.aljabr.core.tensor.Tensor;

/** Caller-owned Talker prefill tensors. Accessors return borrowed references. */
public final class Qwen3OmniMoeTalkerSequence implements AutoCloseable {
    private final Tensor inputEmbeddings, inputTokenIds, attentionMask, trailingTextHidden;
    private final int userTokenCount;
    private boolean closed;

    Qwen3OmniMoeTalkerSequence(Tensor inputEmbeddings, Tensor inputTokenIds,
            Tensor attentionMask, Tensor trailingTextHidden, int userTokenCount) {
        this.inputEmbeddings = Objects.requireNonNull(inputEmbeddings);
        this.inputTokenIds = Objects.requireNonNull(inputTokenIds);
        this.attentionMask = Objects.requireNonNull(attentionMask);
        this.trailingTextHidden = Objects.requireNonNull(trailingTextHidden);
        this.userTokenCount = userTokenCount;
    }

    public Tensor inputEmbeddings() { ensureOpen(); return inputEmbeddings; }
    public Tensor inputTokenIds() { ensureOpen(); return inputTokenIds; }
    public Tensor attentionMask() { ensureOpen(); return attentionMask; }
    public Tensor trailingTextHidden() { ensureOpen(); return trailingTextHidden; }
    public int userTokenCount() { return userTokenCount; }

    private void ensureOpen() {
        if (closed) throw new IllegalStateException("Talker sequence is closed");
    }

    @Override public void close() {
        if (!closed) {
            closed = true;
            inputEmbeddings.release();
            inputTokenIds.release();
            attentionMask.release();
            trailingTextHidden.release();
        }
    }
}
