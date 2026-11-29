package tech.kayys.aljabr.models.embeddinggemma2;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.models.embeddinggemma2.attention.EmbeddingGemma2AttentionBlock;
import tech.kayys.aljabr.models.embeddinggemma2.attention.EmbeddingGemma2EncoderLayer;
import tech.kayys.aljabr.models.embeddinggemma2.attention.EmbeddingGemma2Mlp;
import tech.kayys.aljabr.models.embeddinggemma2.config.EmbeddingGemma2Config;
import tech.kayys.aljabr.models.embeddinggemma2.vision.EmbeddingGemma2VisionCheckpointMapper;
import tech.kayys.aljabr.models.embeddinggemma2.vision.EmbeddingGemma2VisionImagePipeline;
import tech.kayys.aljabr.models.embeddinggemma2.vision.EmbeddingGemma2VisionImageProcessor;
import tech.kayys.aljabr.models.embeddinggemma2.vision.EmbeddingGemma2VisionImageProcessor.RgbImage;
import tech.kayys.aljabr.models.embeddinggemma2.EmbeddingGemma2CheckpointMapper.CheckpointTensor;
import com.fasterxml.jackson.databind.ObjectMapper;

/** Exercises image projection, prompt assembly, the text tower, and masked pooling together. */
class EmbeddingGemma2MultimodalPooledForwardTest {
    @Test
    void pooledForwardUsesAssembledImageTokensAndExcludesMaskedPositions() throws Exception {
        var textBackbone = new EmbeddingGemma2TextBackbone(textConfig(), textWeights());
        var visionPipeline = EmbeddingGemma2VisionImagePipeline.fromCheckpoint(
                new EmbeddingGemma2VisionCheckpointMapper.VisionSpec(
                        4, 4, 1, 1, 1, 4, 1, 32, false),
                visionCheckpoint(), 2, 1e-6f, 1e-6f, 100d, 70, 2);
        var encoder = new EmbeddingGemma2MultimodalEncoder(textBackbone, visionPipeline, 99, 0);

        RgbImage image = RgbImage.fromRgb8(4, 4, solidRgb(4, 4, (byte) 255));
        int[] inputIds = new int[65];
        java.util.Arrays.fill(inputIds, 0, 64, 99);
        inputIds[64] = 1;
        boolean[] validTokens = new boolean[65];
        java.util.Arrays.fill(validTokens, true);
        validTokens[0] = false;
        int[] positions = new int[65];
        for (int i = 0; i < positions.length; i++) positions[i] = i;

        float[][] tokenStates = encoder.encode(inputIds, List.of(image), validTokens, positions);
        float[] pooled = encoder.encodePooled(inputIds, List.of(image), validTokens, positions);

        assertEquals(65, tokenStates.length);
        assertEquals(3, tokenStates[0].length);
        assertEquals(3, pooled.length);
        for (int dimension = 0; dimension < pooled.length; dimension++) {
            double sum = 0d;
            for (int token = 0; token < tokenStates.length; token++) {
                if (validTokens[token]) sum += tokenStates[token][dimension];
            }
            assertEquals((float) (sum / 64), pooled[dimension], 1e-6f);
        }
        boolean hasNonZeroFeature = false;
        for (float value : pooled) hasNonZeroFeature |= Math.abs(value) > 1e-6f;
        assertTrue(hasNonZeroFeature,
                "the composed multimodal path should preserve non-zero learned features");
    }

    @Test
    void pooledForwardPreservesMixedAspectRatioImageBoundariesInPromptOrder() throws Exception {
        var textBackbone = new EmbeddingGemma2TextBackbone(textConfig(), textWeights());
        var visionPipeline = EmbeddingGemma2VisionImagePipeline.fromCheckpoint(
                new EmbeddingGemma2VisionCheckpointMapper.VisionSpec(
                        4, 4, 1, 1, 1, 4, 1, 32, false),
                visionCheckpoint(), 2, 1e-6f, 1e-6f, 100d, 70, 2);
        var encoder = new EmbeddingGemma2MultimodalEncoder(textBackbone, visionPipeline, 99, 0);
        RgbImage square = RgbImage.fromRgb8(4, 4, solidRgb(4, 4, (byte) 255));
        RgbImage landscape = RgbImage.fromRgb8(8, 4, solidRgb(8, 4, (byte) 128));

        // The prompt expands the first image to 64 soft tokens, then a text
        // token, then the second image to 55 soft tokens, followed by text.
        int[] inputIds = new int[121];
        java.util.Arrays.fill(inputIds, 0, 64, 99);
        inputIds[64] = 1;
        java.util.Arrays.fill(inputIds, 65, 120, 99);
        inputIds[120] = 2;
        int[] positions = new int[inputIds.length];
        for (int index = 0; index < positions.length; index++) positions[index] = index;

        float[][] tokenStates = encoder.encode(inputIds, List.of(square, landscape), null, positions);
        float[] pooled = encoder.encodePooled(inputIds, List.of(square, landscape), null, positions);

        assertEquals(121, tokenStates.length);
        assertEquals(3, tokenStates[0].length);
        assertEquals(3, pooled.length);
        for (float value : pooled) assertTrue(Float.isFinite(value));
    }

    private static EmbeddingGemma2Config textConfig() throws Exception {
        return new EmbeddingGemma2Config(
                EmbeddingGemma2Config.MODEL_TYPE, EmbeddingGemma2Config.TEXT_MODEL_TYPE,
                2, 2, 1, 1, 1, 2, 2,
                EmbeddingGemma2Config.DEFAULT_HIDDEN_ACTIVATION,
                3, 16, 8192, 8192, "float32", 1.0e-6,
                null, List.of("full_attention"), Map.of(),
                new ObjectMapper().readTree("""
                    {
                      "full_attention": {"rope_theta": 10000.0, "rope_type": "default"},
                      "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}
                    }
                    """));
    }

    private static EmbeddingGemma2TextBackbone.Weights textWeights() {
        float[][] zero = {{0f, 0f}, {0f, 0f}};
        float[] scale = {1f, 1f};
        var attention = new EmbeddingGemma2AttentionBlock.Weights(
                zero, null, zero, null, zero, null, zero, null, scale, scale);
        var mlp = new EmbeddingGemma2Mlp.Weights(zero, zero, zero);
        var encoder = new EmbeddingGemma2EncoderLayer.Weights(
                scale, scale, scale, scale, zero, zero, scale);
        var layer = new EmbeddingGemma2TextBackbone.LayerWeights(attention, mlp, encoder);
        float[][] vocabulary = new float[16][2];
        for (int token = 0; token < vocabulary.length; token++) {
            vocabulary[token][0] = token + 1f;
            vocabulary[token][1] = (token + 1f) * 0.5f;
        }
        return new EmbeddingGemma2TextBackbone.Weights(
                vocabulary, zero, scale, List.of(layer), scale,
                new float[][] {{1f, 0f}, {0f, 1f}, {1f, 1f}});
    }

    private static Map<String, CheckpointTensor> visionCheckpoint() {
        Map<String, CheckpointTensor> tensors = new HashMap<>();
        put(tensors, "vision_tower.patch_embedder.input_proj.weight",
                new int[] {4, 3}, new float[] {
                    1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f, 1f, 0f, 0f, 0f
                });
        put(tensors, "vision_tower.patch_embedder.position_embedding_table", new int[] {2, 32, 4}, null);
        String layer = "vision_tower.encoder.layers.0.";
        put(tensors, layer + "self_attn.q_proj.linear.weight", new int[] {4, 4}, null);
        put(tensors, layer + "self_attn.k_proj.linear.weight", new int[] {4, 4}, null);
        put(tensors, layer + "self_attn.v_proj.linear.weight", new int[] {4, 4}, null);
        put(tensors, layer + "self_attn.o_proj.linear.weight", new int[] {4, 4}, null);
        put(tensors, layer + "self_attn.q_norm.weight", new int[] {4}, null);
        put(tensors, layer + "self_attn.k_norm.weight", new int[] {4}, null);
        put(tensors, layer + "mlp.gate_proj.linear.weight", new int[] {4, 4}, null);
        put(tensors, layer + "mlp.up_proj.linear.weight", new int[] {4, 4}, null);
        put(tensors, layer + "mlp.down_proj.linear.weight", new int[] {4, 4}, null);
        put(tensors, layer + "input_layernorm.weight", new int[] {4}, null);
        put(tensors, layer + "post_attention_layernorm.weight", new int[] {4}, null);
        put(tensors, layer + "pre_feedforward_layernorm.weight", new int[] {4}, null);
        put(tensors, layer + "post_feedforward_layernorm.weight", new int[] {4}, null);
        put(tensors, "embed_vision.embedding_projection.weight", new int[] {2, 4},
                new float[] {1f, 0f, 0f, 0f, 0f, 1f, 0f, 0f});
        return tensors;
    }

    private static void put(
            Map<String, CheckpointTensor> tensors, String name, int[] shape, float[] values) {
        int size = 1;
        for (int dimension : shape) size = Math.multiplyExact(size, dimension);
        tensors.put(name, new CheckpointTensor(shape, values == null ? new float[size] : values));
    }

    private static byte[] solidRgb(int width, int height, byte value) {
        byte[] pixels = new byte[width * height * 3];
        java.util.Arrays.fill(pixels, value);
        return pixels;
    }
}
