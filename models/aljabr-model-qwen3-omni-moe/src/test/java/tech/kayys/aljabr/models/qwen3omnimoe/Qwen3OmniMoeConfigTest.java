package tech.kayys.aljabr.models.qwen3omnimoe;

import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class Qwen3OmniMoeConfigTest {

    @Test
    void mapsPublishedThinkerTalkerAudioAndCodecDimensions() {
        Qwen3OmniMoeConfig config = Qwen3OmniMoeConfig.from(checkpointConfig());

        assertEquals("qwen3_omni_moe", config.modelType());
        assertTrue(config.audioOutputEnabled());
        assertEquals(2048, config.thinker().text().hiddenSize());
        assertEquals(48, config.thinker().text().layers());
        assertEquals(128, config.thinker().audioEncoder().melBins());
        assertEquals(32, config.thinker().audioEncoder().layers());
        assertEquals(50, config.thinker().audioEncoder().windowSize());
        assertEquals(800, config.thinker().audioEncoder().inferenceWindowSize());
        assertEquals(1500, config.thinker().audioEncoder().maximumSourcePositions());
        assertEquals(1024, config.talker().text().hiddenSize());
        assertEquals(128, config.talker().text().headDimension());
        assertEquals(16, config.talker().codePredictor().codeGroups());
        assertEquals(16, config.code2Wav().quantizers());
        assertEquals(List.of(8, 5, 4, 3), config.code2Wav().upsampleRates());
        assertEquals(151675, config.tokenIds().thinkerAudio());
        assertEquals(2150, config.tokenIds().codecEos());
        assertEquals(4203, config.tokenIds().codecNoThink());
        assertEquals(4204, config.tokenIds().codecThinkBos());
        assertEquals(4205, config.tokenIds().codecThinkEos());
        assertEquals(151671, config.tokenIds().ttsPad());
        assertEquals(151672, config.tokenIds().ttsBos());
        assertEquals(151673, config.tokenIds().ttsEos());
        assertEquals(3, config.talker().speakerIds().get("speaker_id_0"));
    }

    @Test
    void rejectsUnknownModelFamily() {
        Map<String, Object> source = checkpointConfig();
        source.put("model_type", "qwen_audio_live");
        assertThrows(IllegalArgumentException.class, () -> Qwen3OmniMoeConfig.from(source));
    }

    @Test
    void rejectsMalformedNumericCheckpointValues() {
        Map<String, Object> source = checkpointConfig();
        source.put("user_token_id", 872.5);
        assertThrows(IllegalArgumentException.class, () -> Qwen3OmniMoeConfig.from(source));
    }

    @Test
    void rejectsInvalidAudioEncoderHeadGeometry() {
        assertThrows(IllegalArgumentException.class, () ->
                new Qwen3OmniMoeConfig.AudioEncoderConfig(
                        1281, 32, 20, 5120, 128, 2048, 480, 500,
                        50, 800, 1500, 0.0));
    }

    @Test
    void rejectsTalkerCodeGroupMismatch() {
        var text = new Qwen3OmniMoeConfig.TextConfig(
                1024, 2048, 384, 768, 20, 16, 2, 128,
                128, 6, 3072, 65536, 1.0e-6, 1_000_000.0);
        var predictor = new Qwen3OmniMoeConfig.CodePredictorConfig(
                1024, 3072, 5, 16, 8, 128, 15, 2048);
        assertThrows(IllegalArgumentException.class, () ->
                new Qwen3OmniMoeConfig.TalkerConfig(text, predictor, 16, 2048, 24, 2, 13));
    }

    private static Map<String, Object> map(Object... entries) {
        if (entries.length % 2 != 0) {
            throw new IllegalArgumentException("Expected key/value pairs");
        }
        Map<String, Object> result = new java.util.LinkedHashMap<>();
        for (int index = 0; index < entries.length; index += 2) {
            result.put((String) entries[index], entries[index + 1]);
        }
        return result;
    }

    private static Map<String, Object> checkpointConfig() {
        Map<String, Object> thinkerText = map(
                "hidden_size", 2048, "intermediate_size", 768,
                "moe_intermediate_size", 768, "shared_expert_intermediate_size", 0,
                "num_hidden_layers", 48, "num_attention_heads", 32,
                "num_key_value_heads", 4, "head_dim", 128,
                "num_experts", 128, "num_experts_per_tok", 8,
                "vocab_size", 152064, "max_position_embeddings", 65536,
                "rms_norm_eps", 1.0e-6, "rope_theta", 1_000_000);
        Map<String, Object> audio = map(
                "d_model", 1280, "encoder_layers", 32,
                "encoder_attention_heads", 20, "encoder_ffn_dim", 5120,
                "num_mel_bins", 128, "output_dim", 2048,
                "downsample_hidden_size", 480, "conv_chunksize", 500,
                "n_window", 50, "n_window_infer", 800,
                "max_source_positions", 1500, "dropout", 0.0);
        Map<String, Object> thinker = map(
                "text_config", thinkerText, "audio_config", audio,
                "audio_token_id", 151675, "audio_start_token_id", 151669,
                "audio_end_token_id", 151670, "image_token_id", 151655,
                "video_token_id", 151656);

        Map<String, Object> talkerText = map(
                "hidden_size", 1024, "intermediate_size", 2048,
                "moe_intermediate_size", 384, "shared_expert_intermediate_size", 768,
                "num_hidden_layers", 20, "num_attention_heads", 16,
                "num_key_value_heads", 2, "head_dim", 128,
                "num_experts", 128, "num_experts_per_tok", 6,
                "vocab_size", 3072, "max_position_embeddings", 65536,
                "rms_norm_eps", 1.0e-6, "rope_theta", 1_000_000);
        Map<String, Object> predictor = map(
                "hidden_size", 1024, "intermediate_size", 3072,
                "num_hidden_layers", 5, "num_attention_heads", 16,
                "num_key_value_heads", 8, "head_dim", 128,
                "num_code_groups", 16, "vocab_size", 2048);
        Map<String, Object> talker = map(
                "text_config", talkerText, "code_predictor_config", predictor,
                "num_code_groups", 16, "thinker_hidden_size", 2048,
                "accept_hidden_layer", 24, "seconds_per_chunk", 2,
                "position_id_per_seconds", 13,
                "codec_bos_id", 2149, "codec_eos_token_id", 2150,
                "codec_pad_id", 2148, "codec_nothink_id", 4203,
                "codec_think_bos_id", 4204, "codec_think_eos_id", 4205,
                "speaker_id", map("speaker_id_0", 3), "audio_token_id", 151675,
                "audio_start_token_id", 151669, "audio_end_token_id", 151670,
                "image_token_id", 151655, "video_token_id", 151656);
        Map<String, Object> code2wav = map(
                "codebook_dim", 512, "codebook_size", 2048,
                "decoder_dim", 1536, "hidden_size", 1024,
                "intermediate_size", 3072, "num_hidden_layers", 8,
                "num_attention_heads", 16, "num_key_value_heads", 16,
                "num_quantizers", 16, "semantic_codebook_size", 4096,
                "vector_quantization_hidden_dimension", 512,
                "upsample_rates", List.of(8, 5, 4, 3),
                "upsampling_ratios", List.of(2, 2));

        return new java.util.HashMap<>(map(
                "model_type", "qwen3_omni_moe",
                "enable_audio_output", true,
                "user_token_id", 872, "assistant_token_id", 77091,
                "im_start_token_id", 151644, "im_end_token_id", 151645,
                "tts_pad_token_id", 151671, "tts_bos_token_id", 151672, "tts_eos_token_id", 151673,
                "thinker_config", thinker, "talker_config", talker,
                "code2wav_config", code2wav));
    }
}
