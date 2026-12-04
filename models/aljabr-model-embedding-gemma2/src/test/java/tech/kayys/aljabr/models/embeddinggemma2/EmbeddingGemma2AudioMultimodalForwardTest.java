package tech.kayys.aljabr.models.embeddinggemma2;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.fasterxml.jackson.databind.ObjectMapper;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.models.embedding.common.L2Normalizer;
import tech.kayys.aljabr.models.embeddinggemma2.attention.EmbeddingGemma2AttentionBlock;
import tech.kayys.aljabr.models.embeddinggemma2.attention.EmbeddingGemma2EncoderLayer;
import tech.kayys.aljabr.models.embeddinggemma2.attention.EmbeddingGemma2Mlp;
import tech.kayys.aljabr.models.embeddinggemma2.audio.EmbeddingGemma2AudioAttention;
import tech.kayys.aljabr.models.embeddinggemma2.audio.EmbeddingGemma2AudioConformerLayer;
import tech.kayys.aljabr.models.embeddinggemma2.audio.EmbeddingGemma2AudioEncoder;
import tech.kayys.aljabr.models.embeddinggemma2.audio.EmbeddingGemma2AudioFeedForward;
import tech.kayys.aljabr.models.embeddinggemma2.audio.EmbeddingGemma2AudioLightConv1d;
import tech.kayys.aljabr.models.embeddinggemma2.audio.EmbeddingGemma2AudioProcessor;
import tech.kayys.aljabr.models.embeddinggemma2.audio.EmbeddingGemma2AudioSubsampling;
import tech.kayys.aljabr.models.embeddinggemma2.config.EmbeddingGemma2AudioConfig;
import tech.kayys.aljabr.models.embeddinggemma2.config.EmbeddingGemma2Config;
import tech.kayys.aljabr.models.embeddinggemma2.vision.EmbeddingGemma2MultimodalEmbedder;

/** Exercises decoded PCM, the audio tower, modality bridge, text tower, and pooled output together. */
class EmbeddingGemma2AudioMultimodalForwardTest {
    private static final ObjectMapper JSON = new ObjectMapper();
    private static final int AUDIO_MARKER_ID = 1;
    private static final int PAD_TOKEN_ID = 0;

    @Test
    void expandsAudioMarkerRunsAudioAndTextTowersAndPoolsSelectedTokens() throws Exception {
        EmbeddingGemma2AudioConfig audioConfig = audioConfig();
        EmbeddingGemma2AudioProcessor processor = new EmbeddingGemma2AudioProcessor(audioConfig);
        EmbeddingGemma2TextBackbone textBackbone =
                new EmbeddingGemma2TextBackbone(textConfig(), textWeights());
        EmbeddingGemma2AudioMultimodalEncoder encoder = new EmbeddingGemma2AudioMultimodalEncoder(
                textBackbone,
                processor,
                audioEncoder(audioConfig),
                new EmbeddingGemma2MultimodalEmbedder(
                        audioConfig.outputProjectionSize(), textBackbone.hiddenSize(), 1e-6f,
                        new EmbeddingGemma2MultimodalEmbedder.Weights(
                                new float[][]{{1f, 0f, 0f}, {0f, 1f, 0f}})),
                AUDIO_MARKER_ID,
                PAD_TOKEN_ID);

        float[] pcm = new float[128];
        for (int sample = 0; sample < pcm.length; sample++) {
            pcm[sample] = (float) (0.2 * Math.sin(2.0 * Math.PI * 440.0 * sample / 16_000.0));
        }
        int[] prompt = {4, AUDIO_MARKER_ID, 5};
        var processed = processor.process(pcm, 1, 16_000);
        int audioTokens = processor.audioPlaceholderCount(processed);
        int[] expanded = processor.expandAudioPlaceholders(prompt, processed);

        assertEquals(prompt.length + audioTokens + 1, expanded.length);
        assertEquals(4, expanded[0]);
        assertEquals(audioConfig.beginAudioTokenId(), expanded[1]);
        for (int token = 0; token < audioTokens; token++) {
            assertEquals(AUDIO_MARKER_ID, expanded[token + 2]);
        }
        assertEquals(audioConfig.endAudioTokenId(), expanded[expanded.length - 2]);
        assertEquals(5, expanded[expanded.length - 1]);

        int[] positions = new int[expanded.length];
        boolean[] poolingMask = new boolean[expanded.length];
        java.util.Arrays.fill(poolingMask, true);
        for (int index = 0; index < positions.length; index++) positions[index] = index;
        // Exclude caller-selected context and audio boundary tokens from pooling.
        poolingMask[0] = false;
        poolingMask[1] = false;
        poolingMask[expanded.length - 2] = false;
        poolingMask[expanded.length - 1] = false;

        float[][] tokenStates = encoder.encode(
                expanded, pcm, 1, 16_000, poolingMask, positions);
        float[] pooled = encoder.encodePooled(
                expanded, pcm, 1, 16_000, poolingMask, positions);
        float[] audioPooled = encoder.encodeAudioPooled(
                expanded, pcm, 1, 16_000, poolingMask, positions);

        assertEquals(expanded.length, tokenStates.length);
        assertEquals(textBackbone.embeddingDimension(), tokenStates[0].length);
        assertEquals(textBackbone.embeddingDimension(), pooled.length);
        for (int token = 0; token < tokenStates.length; token++) {
            for (float value : tokenStates[token]) assertTrue(Float.isFinite(value));
        }
        int included = 0;
        for (boolean valid : poolingMask) if (valid) included++;
        assertTrue(included > 0);
        for (int dimension = 0; dimension < pooled.length; dimension++) {
            double sum = 0.0;
            for (int token = 0; token < tokenStates.length; token++) {
                if (poolingMask[token]) sum += tokenStates[token][dimension];
            }
            assertEquals((float) (sum / included), pooled[dimension], 1e-6f);
        }

        int audioIncluded = 0;
        for (int token = 0; token < expanded.length; token++) {
            if (expanded[token] == AUDIO_MARKER_ID && poolingMask[token]) audioIncluded++;
        }
        assertEquals(audioTokens, audioIncluded);
        for (int dimension = 0; dimension < audioPooled.length; dimension++) {
            double sum = 0.0;
            for (int token = 0; token < tokenStates.length; token++) {
                if (expanded[token] == AUDIO_MARKER_ID && poolingMask[token]) {
                    sum += tokenStates[token][dimension];
                }
            }
            assertEquals((float) (sum / audioIncluded), audioPooled[dimension], 1e-6f);
        }

        // Text-only and audio-only retrieval vectors use the same text-space
        // width and the same reusable post-pooling L2 normalization contract.
        float[] textPooled = textBackbone.encodePooled(new int[]{4, 5});
        float[] normalizedText = L2Normalizer.normalize(textPooled);
        float[] normalizedAudio = L2Normalizer.normalize(audioPooled);
        assertEquals(textBackbone.embeddingDimension(), textPooled.length);
        assertEquals(textPooled.length, audioPooled.length);
        assertUnitNorm(normalizedText);
        assertUnitNorm(normalizedAudio);
    }

    @Test
    void rejectsAudioBridgeOutputDimensionThatDoesNotMatchTextBackbone() throws Exception {
        EmbeddingGemma2AudioConfig audioConfig = audioConfig();
        EmbeddingGemma2TextBackbone textBackbone =
                new EmbeddingGemma2TextBackbone(textConfig(), textWeights());
        EmbeddingGemma2MultimodalEmbedder incompatibleBridge =
                new EmbeddingGemma2MultimodalEmbedder(
                        audioConfig.outputProjectionSize(), textBackbone.hiddenSize() + 1, 1e-6f,
                        new EmbeddingGemma2MultimodalEmbedder.Weights(
                                new float[ textBackbone.hiddenSize() + 1 ][audioConfig.outputProjectionSize()]));

        assertThrows(IllegalArgumentException.class, () ->
                new EmbeddingGemma2AudioMultimodalEncoder(
                        textBackbone,
                        new EmbeddingGemma2AudioProcessor(audioConfig),
                        audioEncoder(audioConfig),
                        incompatibleBridge,
                        AUDIO_MARKER_ID,
                        PAD_TOKEN_ID));
    }

    private static void assertUnitNorm(float[] vector) {
        double squaredNorm = 0.0d;
        for (float value : vector) {
            assertTrue(Float.isFinite(value));
            squaredNorm += (double) value * value;
        }
        assertEquals(1.0d, Math.sqrt(squaredNorm), 1e-6d);
    }

    private static EmbeddingGemma2AudioConfig audioConfig() {
        return new EmbeddingGemma2AudioConfig(
                "gemma4_audio", 2, 2, 1, 3, 1, List.of(2, 2),
                2, 3, 0, 1e-6, 0.5, "silu", "float32", false,
                16_000, 4, 8, 4, 2, 0.0, 8_000.0, 0.001,
                0.0, 1.0, 0.0, 280, 40, AUDIO_MARKER_ID, 2, 3, 1.0e10, 50.0, -1.0e9);
    }

    private static EmbeddingGemma2AudioEncoder audioEncoder(EmbeddingGemma2AudioConfig config) {
        var subsampling = new EmbeddingGemma2AudioSubsampling.Weights(
                new EmbeddingGemma2AudioSubsampling.ConvLayerWeights(
                        new float[2][1][3][3], new float[]{1f, 1f}),
                new EmbeddingGemma2AudioSubsampling.ConvLayerWeights(
                        new float[2][2][3][3], new float[]{1f, 1f}),
                new float[2][2]);
        var feedForward = new EmbeddingGemma2AudioFeedForward.Weights(
                new EmbeddingGemma2AudioFeedForward.LinearWeights(
                        new float[8][2], EmbeddingGemma2AudioFeedForward.ClipRange.unbounded()),
                new EmbeddingGemma2AudioFeedForward.LinearWeights(
                        new float[2][8], EmbeddingGemma2AudioFeedForward.ClipRange.unbounded()),
                new float[]{1f, 1f}, new float[]{1f, 1f});
        float[][] zero = new float[2][2];
        float[][] identity = {{1f, 0f}, {0f, 1f}};
        var attention = new EmbeddingGemma2AudioAttention.Weights(
                linear(zero), linear(zero), linear(identity), linear(identity),
                zero, new float[]{0f, 0f});
        var lightConv = new EmbeddingGemma2AudioLightConv1d.Weights(
                new EmbeddingGemma2AudioLightConv1d.LinearWeights(
                        new float[4][2], EmbeddingGemma2AudioLightConv1d.ClipRange.unbounded()),
                new EmbeddingGemma2AudioLightConv1d.LinearWeights(
                        new float[2][2], EmbeddingGemma2AudioLightConv1d.ClipRange.unbounded()),
                new float[2][1], new float[]{1f, 1f}, new float[]{1f, 1f});
        var conformer = new EmbeddingGemma2AudioConformerLayer.Weights(
                feedForward, new float[]{1f, 1f}, attention, new float[]{1f, 1f},
                lightConv, feedForward, new float[]{1f, 1f});
        return new EmbeddingGemma2AudioEncoder(
                config,
                new EmbeddingGemma2AudioEncoder.Weights(
                        subsampling, List.of(conformer, conformer),
                        new float[3][2], new float[]{0.25f, -0.5f, 1.0f}));
    }

    private static EmbeddingGemma2AudioAttention.LinearWeights linear(float[][] kernel) {
        return new EmbeddingGemma2AudioAttention.LinearWeights(
                kernel, EmbeddingGemma2AudioAttention.ClipRange.unbounded());
    }

    private static EmbeddingGemma2Config textConfig() throws Exception {
        return new EmbeddingGemma2Config(
                EmbeddingGemma2Config.MODEL_TYPE, EmbeddingGemma2Config.TEXT_MODEL_TYPE,
                2, 2, 1, 1, 1, 2, 2,
                EmbeddingGemma2Config.DEFAULT_HIDDEN_ACTIVATION,
                3, 16, 8192, 8192, "float32", 1.0e-6,
                null, List.of("full_attention"), Map.of(),
                JSON.readTree("""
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
                new float[][]{{1f, 0f}, {0f, 1f}, {1f, 1f}});
    }
}
