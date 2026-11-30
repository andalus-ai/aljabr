package tech.kayys.aljabr.models.qwen3asr.encoder;

import java.util.Map;
import java.util.Objects;

import tech.kayys.aljabr.core.nn.LayerNorm;
import tech.kayys.aljabr.core.nn.Linear;
import tech.kayys.aljabr.core.tensor.Tensor;

/** Tensor-backed post-normalization and projection head for Qwen3-ASR audio states. */
public final class Qwen3AsrTensorAudioEncoderOutputHead implements AutoCloseable {
    private final LayerNorm postNorm;
    private final Linear projection1;
    private final Linear projection2;

    Qwen3AsrTensorAudioEncoderOutputHead(Map<String, Tensor> owned) {
        Objects.requireNonNull(owned, "owned");
        postNorm = new LayerNorm(owned.get("output_head.post_norm.scale"),
                owned.get("output_head.post_norm.bias"), 1.0e-5f);
        projection1 = new Linear(owned.get("output_head.projection1.weight"),
                owned.get("output_head.projection1.bias"));
        projection2 = new Linear(owned.get("output_head.projection2.weight"),
                owned.get("output_head.projection2.bias"));
    }

    /** Returns a newly owned tensor with the same token count and output width. */
    public Tensor compute(Tensor encodedHiddenStates) {
        Objects.requireNonNull(encodedHiddenStates, "encodedHiddenStates");
        try (Tensor normalized = postNorm.forward(encodedHiddenStates);
             Tensor projected = projection1.forward(normalized);
             Tensor activated = projected.gelu()) {
            return projection2.forward(activated);
        }
    }

    @Override
    public void close() {
        postNorm.close();
        projection1.close();
        projection2.close();
    }
}
