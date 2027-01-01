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
        int qRank = qShape.rank();
        int kRank = kShape.rank();
        if (qRank < 2 || kRank < 2) {
            throw new IllegalArgumentException("query and key must have rank >= 2");
        }
        long seqQ = qShape.dim(qRank - 2);
        long seqK = kShape.dim(kRank - 2);
        long headDim = qShape.dim(qRank - 1);
        if (headDim <= 0) {
            throw new IllegalArgumentException("head dimension must be positive");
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
        if (qShape.rank() != 3 || kShape.rank() != 3 || value.value().shape().rank() != 3) {
            throw new IllegalArgumentException(
                    "multiHeadAttention expects rank-3 [batch, seq, embedDim] tensors");
        }
        long batch = qShape.dim(0);
        long seqQ = qShape.dim(1);
        long embedDim = qShape.dim(2);
        long seqK = kShape.dim(1);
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
}
