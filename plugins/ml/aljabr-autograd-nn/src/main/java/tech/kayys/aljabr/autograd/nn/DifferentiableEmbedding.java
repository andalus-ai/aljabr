package tech.kayys.aljabr.autograd.nn;

import java.util.Objects;

import tech.kayys.aljabr.autograd.Variable;
import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Differentiable token/index embedding lookup backed by {@code indexSelect}.
 *
 * <p>Expects a rank-2 embedding table {@code [vocabSize, embeddingDim]} and a
 * rank-1 integer index tensor {@code [tokenCount]}. Gradients scatter-add back
 * into the selected rows via {@code INDEX_SELECT}'s VJP.</p>
 */
public final class DifferentiableEmbedding {
    private final Variable weight;

    public DifferentiableEmbedding(Variable weight) {
        this.weight = Objects.requireNonNull(weight, "weight must not be null");
        if (weight.value().shape().rank() != 2) {
            throw new IllegalArgumentException(
                    "Embedding weight must be rank-2 [vocabSize, embeddingDim], got "
                            + weight.value().shape());
        }
    }

    public Variable forward(Tensor tokenIndices) {
        Objects.requireNonNull(tokenIndices, "tokenIndices must not be null");
        return weight.indexSelect(0, tokenIndices);
    }

    public Variable weight() {
        return weight;
    }
}
