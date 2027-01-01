package tech.kayys.aljabr.autograd.nn;

import java.util.Objects;

import tech.kayys.aljabr.autograd.AutogradContext;
import tech.kayys.aljabr.autograd.Variable;
import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.Shape;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

/**
 * Differentiable scaled dot-product and multi-head attention composed directly
 * from {@link Variable} operations:
 * {@code softmax((Q * K^T) / sqrt(d_k) + mask, -1) * V}.
 *
 * <p>Supports single-head and multi-head attention, causal masking, padding
 * masks, and arbitrary broadcastable additive masks. Masked positions use a
 * large finite negative bias ({@value #MASK_FILL_VALUE}) rather than
 * {@code -Infinity} so reverse-mode gradients through {@code exp} remain
 * strictly finite without {@code 0 * (-Inf)} NaNs.</p>
 */
public final class DifferentiableAttention {
    /** Finite large negative mask value preventing {@code exp} gradient NaNs. */
    public static final float MASK_FILL_VALUE = -1.0e9f;

    private DifferentiableAttention() {}

    public static Variable scaledDotProduct(Variable query, Variable key, Variable value) {
        return scaledDotProduct(query, key, value, null, false);
    }

    public static Variable scaledDotProduct(
            Variable query, Variable key, Variable value, Variable additiveMask) {
        return scaledDotProduct(query, key, value, additiveMask, false);
    }

    public static Variable causalScaledDotProduct(Variable query, Variable key, Variable value) {
        return scaledDotProduct(query, key, value, null, true);
    }

    /**
     * Computes scaled dot-product attention with optional additive mask and
     * optional causal masking (bottom-right aligned when {@code seqQ != seqK}).
     */
    public static Variable scaledDotProduct(
            Variable query,
            Variable key,
            Variable value,
            Variable additiveMask,
            boolean causal) {
        Objects.requireNonNull(query, "query must not be null");
        Objects.requireNonNull(key, "key must not be null");
        Objects.requireNonNull(value, "value must not be null");
        Shape qShape = query.value().shape();
        Shape kShape = key.value().shape();
        Shape vShape = value.value().shape();
        int qRank = qShape.rank();
        int kRank = kShape.rank();
        int vRank = vShape.rank();
        if (qRank < 2 || kRank < 2 || vRank < 2) {
            throw new IllegalArgumentException("query, key, and value must have rank >= 2");
        }
        if (qRank != kRank || kRank != vRank) {
            throw new IllegalArgumentException(
                    "query, key, and value must have identical rank; got Q=" + qShape
                            + ", K=" + kShape + ", V=" + vShape);
        }
        long seqQ = qShape.dim(qRank - 2);
        long seqK = kShape.dim(kRank - 2);
        long seqV = vShape.dim(vRank - 2);
        long headDim = qShape.dim(qRank - 1);
        long keyDim = kShape.dim(kRank - 1);
        if (seqQ <= 0 || seqK <= 0 || headDim <= 0) {
            throw new IllegalArgumentException("sequence and head dimensions must be positive");
        }
        if (headDim != keyDim) {
            throw new IllegalArgumentException(
                    "query and key head dimensions must match; got Q=" + headDim + ", K=" + keyDim);
        }
        if (seqK != seqV) {
            throw new IllegalArgumentException(
                    "key and value sequence lengths must match; got K=" + seqK + ", V=" + seqV);
        }
        if (additiveMask != null) {
            Shape maskShape = additiveMask.value().shape();
            if (maskShape.rank() < 1 || maskShape.rank() > qRank) {
                throw new IllegalArgumentException(
                        "additiveMask rank must be in [1, " + qRank + "]; got " + maskShape);
            }
            long maskLast = maskShape.dim(maskShape.rank() - 1);
            if (maskLast != seqK && maskLast != 1) {
                throw new IllegalArgumentException(
                        "additiveMask trailing dimension must be " + seqK + " or 1; got " + maskShape);
            }
        }
        float scale = (float) Math.sqrt(headDim);
        Variable scores = query.matmul(key.transpose(kRank - 2, kRank - 1)).div(scale);
        if (additiveMask != null) {
            scores = scores.add(additiveMask);
        }
        if (causal) {
            AutogradContext context = query.autogradContext();
            ComputeBackend backend = query.value().backend();
            Variable causalMask = createCausalMask(
                    Math.toIntExact(seqQ), Math.toIntExact(seqK), backend, context);
            scores = scores.add(causalMask);
        }
        Variable weights = scores.softmax(-1);
        return weights.matmul(value);
    }

    /**
     * Computes multi-head attention on rank-3 inputs {@code [batch, seq, embedDim]}
     * with weight matrices {@code wq, wk, wv, wo} of shape
     * {@code [embedDim, embedDim]}.
     */
    public static Variable multiHeadAttention(
            Variable query,
            Variable key,
            Variable value,
            Variable wq,
            Variable wk,
            Variable wv,
            Variable wo,
            int numHeads,
            Variable additiveMask,
            boolean causal) {
        Objects.requireNonNull(query, "query must not be null");
        Objects.requireNonNull(key, "key must not be null");
        Objects.requireNonNull(value, "value must not be null");
        Objects.requireNonNull(wq, "wq must not be null");
        Objects.requireNonNull(wk, "wk must not be null");
        Objects.requireNonNull(wv, "wv must not be null");
        Objects.requireNonNull(wo, "wo must not be null");
        if (numHeads <= 0) {
            throw new IllegalArgumentException("numHeads must be positive, got " + numHeads);
        }
        Shape qShape = query.value().shape();
        Shape kShape = key.value().shape();
        Shape vShape = value.value().shape();
        if (qShape.rank() != 3 || kShape.rank() != 3 || vShape.rank() != 3) {
            throw new IllegalArgumentException(
                    "multiHeadAttention expects rank-3 [batch, seq, embedDim] tensors");
        }
        long batch = qShape.dim(0);
        long seqQ = qShape.dim(1);
        long embedDim = qShape.dim(2);
        long seqK = kShape.dim(1);
        if (kShape.dim(0) != batch || vShape.dim(0) != batch) {
            throw new IllegalArgumentException(
                    "query, key, and value batch dimensions must match; got Q=" + qShape
                            + ", K=" + kShape + ", V=" + vShape);
        }
        if (kShape.dim(1) != vShape.dim(1)) {
            throw new IllegalArgumentException(
                    "key and value sequence lengths must match; got K=" + kShape + ", V=" + vShape);
        }
        if (kShape.dim(2) != embedDim || vShape.dim(2) != embedDim) {
            throw new IllegalArgumentException(
                    "query, key, and value embedDim must match (" + embedDim + ")");
        }
        requireSquareProjection("wq", wq, embedDim);
        requireSquareProjection("wk", wk, embedDim);
        requireSquareProjection("wv", wv, embedDim);
        requireSquareProjection("wo", wo, embedDim);
        if (embedDim % numHeads != 0) {
            throw new IllegalArgumentException(
                    "embedDim (" + embedDim + ") must be divisible by numHeads (" + numHeads + ")");
        }
        long headDim = embedDim / numHeads;

        // Project Q, K, V: [B, S, E] * [E, E]^T -> [B, S, E]
        Variable qProj = query.matmul(wq.transpose(0, 1))
                .reshape(batch, seqQ, numHeads, headDim)
                .transpose(1, 2); // [B, H, Sq, D]
        Variable kProj = key.matmul(wk.transpose(0, 1))
                .reshape(batch, seqK, numHeads, headDim)
                .transpose(1, 2); // [B, H, Sk, D]
        Variable vProj = value.matmul(wv.transpose(0, 1))
                .reshape(batch, seqK, numHeads, headDim)
                .transpose(1, 2); // [B, H, Sk, D]

        Variable attn = scaledDotProduct(qProj, kProj, vProj, additiveMask, causal);
        Variable merged = attn.transpose(1, 2).reshape(batch, seqQ, embedDim);
        return merged.matmul(wo.transpose(0, 1));
    }

    /**
     * Builds a rank-2 causal additive mask {@code [seqQ, seqK]} owned by
     * {@code context} (bottom-right aligned when {@code seqQ != seqK}).
     */
    public static Variable createCausalMask(
            int seqQ, int seqK, ComputeBackend backend, AutogradContext context) {
        Objects.requireNonNull(backend, "backend must not be null");
        Objects.requireNonNull(context, "context must not be null");
        if (seqQ <= 0 || seqK <= 0) {
            throw new IllegalArgumentException("sequence lengths must be positive");
        }
        float[] mask = new float[Math.multiplyExact(seqQ, seqK)];
        int offset = seqK - seqQ;
        for (int q = 0; q < seqQ; q++) {
            int maxAllowedKey = q + offset;
            for (int k = 0; k < seqK; k++) {
                mask[q * seqK + k] = k > maxAllowedKey ? MASK_FILL_VALUE : 0.0f;
            }
        }
        Tensor tensor = TensorFactory.of(mask, backend, seqQ, seqK);
        return context.constant(tensor);
    }

    /**
     * Builds a broadcastable additive key-padding mask {@code [1, seqK]} where
     * {@code validTokens[k] == false} is masked with {@value #MASK_FILL_VALUE}.
     */
    public static Variable createKeyPaddingMask(
            boolean[] validTokens, ComputeBackend backend, AutogradContext context) {
        Objects.requireNonNull(validTokens, "validTokens must not be null");
        Objects.requireNonNull(backend, "backend must not be null");
        Objects.requireNonNull(context, "context must not be null");
        if (validTokens.length == 0) {
            throw new IllegalArgumentException("validTokens must not be empty");
        }
        float[] mask = new float[validTokens.length];
        for (int k = 0; k < validTokens.length; k++) {
            mask[k] = validTokens[k] ? 0.0f : MASK_FILL_VALUE;
        }
        Tensor tensor = TensorFactory.of(mask, backend, 1, validTokens.length);
        return context.constant(tensor);
    }

    /**
     * Builds a broadcastable batched additive key-padding mask
     * {@code [batch, 1, 1, seqK]} suitable for multi-head attention.
     */
    public static Variable createBatchedKeyPaddingMask(
            boolean[][] validTokens, ComputeBackend backend, AutogradContext context) {
        Objects.requireNonNull(validTokens, "validTokens must not be null");
        Objects.requireNonNull(backend, "backend must not be null");
        Objects.requireNonNull(context, "context must not be null");
        if (validTokens.length == 0 || validTokens[0].length == 0) {
            throw new IllegalArgumentException("validTokens must be non-empty");
        }
        int batch = validTokens.length;
        int seqK = validTokens[0].length;
        float[] mask = new float[Math.multiplyExact(batch, seqK)];
        for (int b = 0; b < batch; b++) {
            if (validTokens[b].length != seqK) {
                throw new IllegalArgumentException("all batch rows in validTokens must have equal length");
            }
            for (int k = 0; k < seqK; k++) {
                mask[b * seqK + k] = validTokens[b][k] ? 0.0f : MASK_FILL_VALUE;
            }
        }
        Tensor tensor = TensorFactory.of(mask, backend, batch, 1, 1, seqK);
        return context.constant(tensor);
    }

    private static void requireSquareProjection(String name, Variable weight, long embedDim) {
        Shape shape = weight.value().shape();
        if (shape.rank() != 2 || shape.dim(0) != embedDim || shape.dim(1) != embedDim) {
            throw new IllegalArgumentException(
                    name + " must have shape [" + embedDim + ", " + embedDim + "], got " + shape);
        }
    }
}
