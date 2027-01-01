package tech.kayys.aljabr.autograd.nn;

import java.util.Objects;

import tech.kayys.aljabr.autograd.Variable;

/**
 * Differentiable single-head scaled dot-product attention composed directly
 * from {@link Variable} operations:
 * {@code softmax((Q * K^T) / sqrt(d_k) + mask, -1) * V}.
 *
 * <p>Expects rank-2 inputs {@code Q, K, V} with shapes
 * {@code [seqQ, headDim]}, {@code [seqK, headDim]}, {@code [seqK, valueDim]}
 * (or compatible batched rank-3/rank-4 shapes with {@code headDim} in the last
 * dimension). Optional {@code additiveMask} is added before softmax.</p>
 */
public final class DifferentiableAttention {
    private DifferentiableAttention() {}

    public static Variable scaledDotProduct(Variable query, Variable key, Variable value) {
        return scaledDotProduct(query, key, value, null);
    }

    public static Variable scaledDotProduct(
            Variable query, Variable key, Variable value, Variable additiveMask) {
        Objects.requireNonNull(query, "query must not be null");
        Objects.requireNonNull(key, "key must not be null");
        Objects.requireNonNull(value, "value must not be null");
        int qRank = query.value().shape().rank();
        int kRank = key.value().shape().rank();
        if (qRank < 2 || kRank < 2) {
            throw new IllegalArgumentException("query and key must have rank >= 2");
        }
        long headDim = query.value().shape().dim(qRank - 1);
        if (headDim <= 0) {
            throw new IllegalArgumentException("head dimension must be positive");
        }
        float scale = (float) Math.sqrt(headDim);
        Variable scores = query.matmul(key.transpose(kRank - 2, kRank - 1)).div(scale);
        if (additiveMask != null) {
            scores = scores.add(additiveMask);
        }
        Variable weights = scores.softmax(-1);
        return weights.matmul(value);
    }
}
