package tech.kayys.aljabr.gguf.javabackend;

import tech.kayys.aljabr.gguf.loader.GGUFTensorInfo;

/**
 * Resolves the per-layer tensors and vector parameters used by the GGUF Java
 * transformer execution path.
 *
 * <p>This component owns GGUF tensor-name mapping and optional-weight
 * interpretation. It deliberately does not execute operations, choose a
 * compute backend, or register native buffers.</p>
 */
final class GgufLayerWeightResolver {
    private GgufLayerWeightResolver() {
    }

    static GgufLayerWeights resolve(
            GgufTensorResolver tensors,
            GgufModelConfig config,
            int embeddingDimension,
            int embeddingDimensionPerLayer,
            GGUFTensorInfo perLayerTokenEmbedding) {
        int layers = config.nLayers();
        GgufLayerWeights weights = new GgufLayerWeights(layers);

        for (int layer = 0; layer < layers; layer++) {
            String prefix = "blk." + layer + ".";
            int headDimension = config.headDimForLayer(layer);

            GGUFTensorInfo attnNorm = tensors.requireTensor(prefix + "attn_norm.weight");
            GGUFTensorInfo postAttnNorm = tensors.findTensor(prefix + "post_attention_norm.weight").orElse(null);
            GgufResidualNormLayout.validateRequiredTensor(
                    attnNorm, prefix + "attn_norm.weight", layer, embeddingDimension);
            GgufResidualNormLayout.validateOptionalTensor(
                    postAttnNorm, prefix + "post_attention_norm.weight", layer, embeddingDimension);
            weights.attnNorm[layer] = tensors.dequantizeVector(attnNorm, embeddingDimension);
            GGUFTensorInfo qNorm = tensors.findTensor(prefix + "attn_q_norm.weight").orElse(null);
            GGUFTensorInfo kNorm = tensors.findTensor(prefix + "attn_k_norm.weight").orElse(null);
            GGUFTensorInfo vNorm = tensors.findTensor(prefix + "attn_v_norm.weight").orElse(null);
            GgufAttentionNormLayout.validateTensor(
                    qNorm, prefix + "attn_q_norm.weight", layer, headDimension);
            GgufAttentionNormLayout.validateTensor(
                    kNorm, prefix + "attn_k_norm.weight", layer, headDimension);
            GgufAttentionNormLayout.validateTensor(
                    vNorm, prefix + "attn_v_norm.weight", layer, headDimension);
            weights.attnQNorm[layer] = qNorm == null ? null : tensors.dequantizeVector(qNorm, headDimension);
            weights.attnKNorm[layer] = kNorm == null ? null : tensors.dequantizeVector(kNorm, headDimension);
            weights.attnVNorm[layer] = vNorm == null ? null : tensors.dequantizeVector(vNorm, headDimension);
            weights.postAttnNorm[layer] = postAttnNorm == null
                    ? null : tensors.dequantizeVector(postAttnNorm, embeddingDimension);

            // Prefer a layer-local proportional RoPE tensor; otherwise use a
            // global tensor only when its width matches this layer's rotary half.
            GGUFTensorInfo layerRope = tensors.findTensor(prefix + "rope_freqs.weight").orElse(null);
            if (layerRope != null) {
                weights.ropeFreqs[layer] = tensors.dequantizeVector(layerRope, headDimension / 2);
            } else {
                weights.ropeFreqs[layer] = tensors.findTensor("rope_freqs.weight")
                        .filter(tensor -> tensor.shape().length > 0
                                && tensor.shape()[0] == headDimension / 2)
                        .map(tensor -> tensors.dequantizeVector(tensor, headDimension / 2))
                        .orElse(null);
            }

            weights.outScale[layer] = tensors.findTensor(prefix + "layer_output_scale.weight")
                    .map(tensor -> {
                        float[] scale = tensors.dequantizeVector(tensor, 1);
                        return scale.length > 0 ? scale[0] : 1.0f;
                    })
                    .orElse(1.0f);

            weights.wQ[layer] = tensors.requireTensor(prefix + "attn_q.weight");
            if (layer < config.firstSharedKvLayer()) {
                weights.wK[layer] = tensors.findTensor(prefix + "attn_k.weight").orElse(null);
                weights.wV[layer] = tensors.findTensor(prefix + "attn_v.weight").orElse(null);
            }
            weights.wO[layer] = tensors.requireTensor(prefix + "attn_output.weight");

            GGUFTensorInfo ffnNorm = tensors.requireTensor(prefix + "ffn_norm.weight");
            GGUFTensorInfo postFfnNorm = tensors.findTensor(prefix + "post_ffw_norm.weight").orElse(null);
            GgufFfnNormLayout.validateRequiredTensor(
                    ffnNorm, prefix + "ffn_norm.weight", layer, embeddingDimension);
            GgufFfnNormLayout.validateOptionalTensor(
                    postFfnNorm, prefix + "post_ffw_norm.weight", layer, embeddingDimension);
            weights.ffnNorm[layer] = tensors.dequantizeVector(ffnNorm, embeddingDimension);
            weights.postFfnNorm[layer] = postFfnNorm == null
                    ? null : tensors.dequantizeVector(postFfnNorm, embeddingDimension);
            weights.ffnGate[layer] = tensors.findTensor(prefix + "ffn_gate.weight").orElse(null);
            weights.ffnUp[layer] = tensors.requireTensor(prefix + "ffn_up.weight");
            weights.ffnDown[layer] = tensors.requireTensor(prefix + "ffn_down.weight");

            if (perLayerTokenEmbedding != null) {
                weights.perLayerInpGate[layer] = tensors.findTensor(prefix + "inp_gate.weight").orElse(null);
                weights.perLayerProj[layer] = tensors.findTensor(prefix + "proj.weight").orElse(null);
                GGUFTensorInfo perLayerPostNorm = tensors.findTensor(prefix + "post_norm.weight").orElse(null);
                GgufResidualNormLayout.validateOptionalTensor(
                        perLayerPostNorm, prefix + "post_norm.weight", layer, embeddingDimension);
                weights.perLayerPostNorm[layer] = perLayerPostNorm == null
                        ? null : tensors.dequantizeVector(perLayerPostNorm, embeddingDimension);
            }
        }

        int[] kvHeads = new int[layers];
        int[] headDimensions = new int[layers];
        boolean[] slidingWindowLayers = new boolean[layers];
        int[] ffnDimensions = new int[layers];
        for (int layer = 0; layer < layers; layer++) {
            kvHeads[layer] = config.nKVHeadsForLayer(layer);
            headDimensions[layer] = config.headDimForLayer(layer);
            slidingWindowLayers[layer] = config.isSwaLayer(layer);
            ffnDimensions[layer] = config.ffnDimForLayer(layer);
        }
        GgufQueryProjectionLayout.validate(
                weights.wQ, config.nHeads(), headDimensions, embeddingDimension);
        GgufKvProjectionLayout.validate(
                weights.wK, weights.wV, kvHeads, headDimensions, slidingWindowLayers, embeddingDimension);
        GgufAttentionOutputProjectionLayout.validate(
                weights.wO, config.nHeads(), headDimensions, embeddingDimension);
        GgufFfnProjectionLayout.validate(
                weights.ffnGate, weights.ffnUp, weights.ffnDown,
                embeddingDimension, ffnDimensions);

        return weights;
    }
}
