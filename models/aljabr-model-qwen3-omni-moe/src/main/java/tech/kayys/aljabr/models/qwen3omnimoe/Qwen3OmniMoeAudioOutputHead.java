package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.Map;
import java.util.Objects;

import tech.kayys.aljabr.core.nn.LayerNorm;
import tech.kayys.aljabr.core.nn.Linear;
import tech.kayys.aljabr.core.tensor.Tensor;

/** Qwen3-Omni audio tower post-layer normalization and output projection. */
public final class Qwen3OmniMoeAudioOutputHead implements AutoCloseable {
    private final LayerNorm postNorm;
    private final Linear projection1;
    private final Linear projection2;

    Qwen3OmniMoeAudioOutputHead(Map<String, Tensor> owned) {
        Objects.requireNonNull(owned, "owned");
        postNorm = new LayerNorm(owned.get("audio.output_norm.weight"),
                owned.get("audio.output_norm.bias"), 1.0e-5f);
        projection1 = new Linear(owned.get("audio.projection1.weight"),
                owned.get("audio.projection1.bias"));
        projection2 = new Linear(owned.get("audio.projection2.weight"),
                owned.get("audio.projection2.bias"));
    }

    /** Applies ln_post, proj1, GELU and proj2 to [tokens, modelDimension]. */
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
