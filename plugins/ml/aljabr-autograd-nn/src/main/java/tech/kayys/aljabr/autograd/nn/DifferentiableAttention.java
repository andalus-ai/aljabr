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
 * masks, and arbitrary broadcastable additive masks. Additive mask values must
 * be strictly finite ({@code NaN}, {@code +Infinity}, and {@code -Infinity}
 * are rejected before backend execution); use {@value #MASK_FILL_VALUE} for
 * masked positions so reverse-mode gradients through {@code exp} remain
 * strictly finite without {@code 0 * (-Inf)} NaNs.</p>
 *
 * <p><strong>Fully masked row semantics:</strong> if every key position in a
 * query row is masked (e.g., all-padding sequences, causal attention with
 * {@code seqQ > seqK}, or causal-plus-padding combinations), both the output
 * row and its reverse-mode gradients ({@code dQ}, {@code dK}, {@code dV}) are
 * strictly zero rather than degenerating to a uniform softmax distribution.</p>
 */
public final class DifferentiableAttention {
    /** Finite large negative mask value preventing {@code exp} gradient NaNs. */
    public static final float MASK_FILL_VALUE = -1.0e9f;
    private static final float MASK_THRESHOLD = MASK_FILL_VALUE * 0.5f;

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
        Shape scoreShape = broadcastScoreShape(qShape, kShape);
        float[] additiveMaskData = null;
        if (additiveMask != null) {
            validateMaskBroadcast(scoreShape, additiveMask.value().shape());
            additiveMaskData = validateFiniteMaskValues(additiveMask);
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
        Variable output = weights.matmul(value);
        if (additiveMask != null || causal) {
            Variable rowValidMask = createValidRowMaskIfNeeded(
                    scoreShape,
                    additiveMask,
                    additiveMaskData,
                    causal,
                    query.value().backend(),
                    query.autogradContext());
            if (rowValidMask != null) {
                output = output.mul(rowValidMask);
            }
        }
        return output;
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

    private static Shape broadcastScoreShape(Shape qShape, Shape kShape) {
        int rank = qShape.rank();
        long[] scoreDims = new long[rank];
        for (int d = 0; d < rank - 2; d++) {
            long qDim = qShape.dim(d);
            long kDim = kShape.dim(d);
            if (qDim == kDim) {
                scoreDims[d] = qDim;
            } else if (qDim == 1) {
                scoreDims[d] = kDim;
            } else if (kDim == 1) {
                scoreDims[d] = qDim;
            } else {
                throw new IllegalArgumentException(
                        "query and key batch dimensions are not broadcast-compatible at axis "
                                + d + "; got Q=" + qShape + ", K=" + kShape);
            }
        }
        scoreDims[rank - 2] = qShape.dim(rank - 2);
        scoreDims[rank - 1] = kShape.dim(rank - 2);
        return new Shape(scoreDims);
    }

    private static float[] validateFiniteMaskValues(Variable additiveMask) {
        float[] maskData = additiveMask.value().toFloatArray();
        for (int i = 0; i < maskData.length; i++) {
            float value = maskData[i];
            if (!Float.isFinite(value)) {
                throw new IllegalArgumentException(
                        "additiveMask must contain only finite values (use MASK_FILL_VALUE for masked positions); found "
                                + value + " at index " + i);
            }
        }
        return maskData;
    }

    private static void validateMaskBroadcast(Shape scoreShape, Shape maskShape) {
        int scoreRank = scoreShape.rank();
        int maskRank = maskShape.rank();
        if (maskRank < 1 || maskRank > scoreRank) {
            throw new IllegalArgumentException(
                    "additiveMask rank must be in [1, " + scoreRank + "]; got " + maskShape);
        }
        for (int i = 0; i < maskRank; i++) {
            long maskDim = maskShape.dim(maskRank - 1 - i);
            long scoreDim = scoreShape.dim(scoreRank - 1 - i);
            if (maskDim != scoreDim && maskDim != 1) {
                throw new IllegalArgumentException(
                        "additiveMask shape " + maskShape + " is not broadcastable to attention score shape "
                                + scoreShape + " at trailing axis -" + (i + 1));
            }
        }
    }

    /**
     * Returns a detached {@code [..., seqQ, 1]} mask with {@code 1.0f} for rows
     * containing at least one unmasked key and {@code 0.0f} for fully masked
     * rows, or {@code null} if every row has at least one valid key.
     */
    private static Variable createValidRowMaskIfNeeded(
            Shape scoreShape,
            Variable additiveMask,
            float[] maskData,
            boolean causal,
            ComputeBackend backend,
            AutogradContext context) {
        int rank = scoreShape.rank();
        long[] scoreDims = scoreShape.dims();
        int seqQ = Math.toIntExact(scoreDims[rank - 2]);
        int seqK = Math.toIntExact(scoreDims[rank - 1]);
        long batchCountLong = 1;
        for (int d = 0; d < rank - 2; d++) {
            batchCountLong = Math.multiplyExact(batchCountLong, scoreDims[d]);
        }
        int batchCount = Math.toIntExact(batchCountLong);
        int totalRows = Math.multiplyExact(batchCount, seqQ);

        long[] maskDims = additiveMask == null ? null : additiveMask.value().shape().dims();
        long[] maskStrides = maskDims == null ? null : broadcastStrides(scoreDims, maskDims);
        long[] batchStrides = new long[rank - 2];
        long stride = 1;
        for (int d = rank - 3; d >= 0; d--) {
            batchStrides[d] = stride;
            stride = Math.multiplyExact(stride, scoreDims[d]);
        }

        int causalOffset = seqK - seqQ;
        boolean anyFullyMasked = false;
        float[] rowValid = new float[totalRows];
        for (int b = 0; b < batchCount; b++) {
            long batchMaskBase = 0;
            if (maskStrides != null) {
                long rem = b;
                for (int d = rank - 3; d >= 0; d--) {
                    long coord = (rem / batchStrides[d]) % scoreDims[d];
                    batchMaskBase += coord * maskStrides[d];
                }
            }
            for (int q = 0; q < seqQ; q++) {
                boolean hasValidKey = false;
                int maxAllowedKey = q + causalOffset;
                for (int k = 0; k < seqK; k++) {
                    if (causal && k > maxAllowedKey) {
                        continue;
                    }
                    if (maskData != null) {
                        long mIdx = batchMaskBase + q * maskStrides[rank - 2] + k * maskStrides[rank - 1];
                        float mVal = maskData[(int) mIdx];
                        if (mVal <= MASK_THRESHOLD) {
                            continue;
                        }
                    }
                    hasValidKey = true;
                    break;
                }
                rowValid[b * seqQ + q] = hasValidKey ? 1.0f : 0.0f;
                if (!hasValidKey) {
                    anyFullyMasked = true;
                }
            }
        }
        if (!anyFullyMasked) {
            return null;
        }
        long[] rowMaskDims = scoreDims.clone();
        rowMaskDims[rank - 1] = 1;
        Tensor tensor = TensorFactory.of(rowValid, backend, rowMaskDims);
        return context.constant(tensor);
    }

    private static long[] broadcastStrides(long[] targetDims, long[] sourceDims) {
        int tRank = targetDims.length;
        int sRank = sourceDims.length;
        long[] rawStrides = new long[sRank];
        long stride = 1;
        for (int i = sRank - 1; i >= 0; i--) {
            rawStrides[i] = stride;
            stride = Math.multiplyExact(stride, sourceDims[i]);
        }
        long[] result = new long[tRank];
        int offset = tRank - sRank;
        for (int i = 0; i < sRank; i++) {
            result[offset + i] = sourceDims[i] == 1 ? 0L : rawStrides[i];
        }
        return result;
    }

    private static void requireSquareProjection(String name, Variable weight, long embedDim) {
        Shape shape = weight.value().shape();
        if (shape.rank() != 2 || shape.dim(0) != embedDim || shape.dim(1) != embedDim) {
            throw new IllegalArgumentException(
                    name + " must have shape [" + embedDim + ", " + embedDim + "], got " + shape);
        }
    }
}
