package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Typed view of the public Qwen3-Omni-MoE checkpoint configuration.
 *
 * <p>This class deliberately models architecture-bearing fields rather than
 * mirroring every Transformers generation/default field. The caller supplies
 * a map decoded from the checkpoint's config.json by the repository's chosen
 * JSON layer; this model module does not introduce a JSON dependency.</p>
 */
public record Qwen3OmniMoeConfig(
        String modelType,
        boolean audioOutputEnabled,
        TokenIds tokenIds,
        ThinkerConfig thinker,
        TalkerConfig talker,
        Code2WavConfig code2Wav) {

    public Qwen3OmniMoeConfig {
        requireText(modelType, "modelType");
        if (!"qwen3_omni_moe".equals(modelType)) {
            throw new IllegalArgumentException("Unsupported model_type: " + modelType);
        }
        Objects.requireNonNull(tokenIds, "tokenIds");
        Objects.requireNonNull(thinker, "thinker");
        Objects.requireNonNull(talker, "talker");
        Objects.requireNonNull(code2Wav, "code2Wav");
    }

    public static Qwen3OmniMoeConfig from(Map<String, ?> root) {
        Objects.requireNonNull(root, "root");
        Map<String, ?> thinker = object(root, "thinker_config");
        Map<String, ?> talker = object(root, "talker_config");
        return new Qwen3OmniMoeConfig(
                string(root, "model_type"),
                bool(root, "enable_audio_output", true),
                new TokenIds(
                        integer(root, "user_token_id"),
                        integer(root, "assistant_token_id"),
                        integer(root, "im_start_token_id"),
                        integer(root, "im_end_token_id"),
                        integer(thinker, "audio_token_id"),
                        integer(thinker, "audio_start_token_id"),
                        integer(thinker, "audio_end_token_id"),
                        integer(thinker, "image_token_id"),
                        integer(thinker, "video_token_id"),
                        integer(talker, "codec_bos_id"),
                        integer(talker, "codec_eos_token_id"),
                        integer(talker, "codec_pad_id"),
                        integer(talker, "audio_token_id"),
                        integer(talker, "audio_start_token_id"),
                        integer(talker, "audio_end_token_id"),
                        integer(talker, "codec_nothink_id", 4203),
                        integer(talker, "codec_think_bos_id", 4204),
                        integer(talker, "codec_think_eos_id", 4205),
                        integer(root, "tts_pad_token_id", 151671),
                        integer(root, "tts_bos_token_id", 151672),
                        integer(root, "tts_eos_token_id", 151673)),
                new ThinkerConfig(
                        textConfig(object(thinker, "text_config")),
                        audioEncoderConfig(object(thinker, "audio_config"))),
                new TalkerConfig(
                        textConfig(object(talker, "text_config")),
                        codePredictorConfig(object(talker, "code_predictor_config")),
                        integer(talker, "num_code_groups"),
                        integer(talker, "thinker_hidden_size"),
                        integer(talker, "accept_hidden_layer"),
                        integer(talker, "seconds_per_chunk"),
                        integer(talker, "position_id_per_seconds"),
                        integerMap(talker, "speaker_id")),
                code2WavConfig(object(root, "code2wav_config")));
    }

    public record TokenIds(
            int user, int assistant, int messageStart, int messageEnd,
            int thinkerAudio, int thinkerAudioStart, int thinkerAudioEnd,
            int image, int video, int codecBos, int codecEos, int codecPad,
            int talkerAudio, int talkerAudioStart, int talkerAudioEnd,
            int codecNoThink, int codecThinkBos, int codecThinkEos,
            int ttsPad, int ttsBos, int ttsEos) {
        public TokenIds {
            requireNonNegative(user, assistant, messageStart, messageEnd,
                    thinkerAudio, thinkerAudioStart, thinkerAudioEnd, image, video,
                    codecBos, codecEos, codecPad, talkerAudio, talkerAudioStart,
                    talkerAudioEnd, codecNoThink, codecThinkBos, codecThinkEos,
                    ttsPad, ttsBos, ttsEos);
        }

        public TokenIds(int user, int assistant, int messageStart, int messageEnd,
                int thinkerAudio, int thinkerAudioStart, int thinkerAudioEnd,
                int image, int video, int codecBos, int codecEos, int codecPad,
                int talkerAudio, int talkerAudioStart, int talkerAudioEnd) {
            this(user, assistant, messageStart, messageEnd, thinkerAudio, thinkerAudioStart,
                    thinkerAudioEnd, image, video, codecBos, codecEos, codecPad,
                    talkerAudio, talkerAudioStart, talkerAudioEnd, 4203, 4204, 4205,
                    151671, 151672, 151673);
        }
    }

    public record ThinkerConfig(TextConfig text, AudioEncoderConfig audioEncoder) {
        public ThinkerConfig {
            Objects.requireNonNull(text, "text");
            Objects.requireNonNull(audioEncoder, "audioEncoder");
        }
    }

    public record TalkerConfig(
            TextConfig text,
            CodePredictorConfig codePredictor,
            int codeGroups,
            int thinkerHiddenSize,
            int acceptedThinkerLayer,
            int secondsPerChunk,
            int positionIdsPerSecond,
            Map<String, Integer> speakerIds) {
        public TalkerConfig {
            Objects.requireNonNull(text, "text");
            Objects.requireNonNull(codePredictor, "codePredictor");
            speakerIds = Map.copyOf(Objects.requireNonNull(speakerIds, "speakerIds"));
            if (speakerIds.entrySet().stream().anyMatch(entry -> entry.getKey().isBlank() || entry.getValue() < 0)) {
                throw new IllegalArgumentException("Speaker names must be non-blank and IDs non-negative");
            }
            requirePositive(codeGroups, thinkerHiddenSize, acceptedThinkerLayer,
                    secondsPerChunk, positionIdsPerSecond);
            if (codeGroups != codePredictor.codeGroups()) {
                throw new IllegalArgumentException("Talker/code predictor code group mismatch");
            }
        }

        public TalkerConfig(TextConfig text, CodePredictorConfig codePredictor, int codeGroups,
                int thinkerHiddenSize, int acceptedThinkerLayer, int secondsPerChunk,
                int positionIdsPerSecond) {
            this(text, codePredictor, codeGroups, thinkerHiddenSize, acceptedThinkerLayer,
                    secondsPerChunk, positionIdsPerSecond, Map.of());
        }
    }

    public record TextConfig(
            int hiddenSize,
            int intermediateSize,
            int moeIntermediateSize,
            int sharedExpertIntermediateSize,
            int layers,
            int attentionHeads,
            int keyValueHeads,
            int headDimension,
            int experts,
            int expertsPerToken,
            int vocabularySize,
            int maximumPositions,
            double rmsNormEpsilon,
            double ropeTheta,
            String hiddenAct) {
        public TextConfig {
            requireText(hiddenAct, "hiddenAct");
            requirePositive(hiddenSize, intermediateSize, layers, attentionHeads,
                    keyValueHeads, headDimension, vocabularySize, maximumPositions);
            // Qwen3-Omni Talker uses a per-head projection dimension that
            // is not necessarily hiddenSize / attentionHeads. Keep the
            // checkpoint's explicit headDimension instead of assuming equality.
            if (experts < 0 || expertsPerToken < 0 || expertsPerToken > experts) {
                throw new IllegalArgumentException("Invalid MoE expert configuration");
            }
            if (!(rmsNormEpsilon > 0.0) || !(ropeTheta > 0.0)) {
                throw new IllegalArgumentException("Normalization and RoPE parameters must be positive");
            }
        }

        /** Backward-compatible constructor for configurations using the Qwen3-Omni default activation. */
        public TextConfig(
                int hiddenSize, int intermediateSize, int moeIntermediateSize,
                int sharedExpertIntermediateSize, int layers, int attentionHeads,
                int keyValueHeads, int headDimension, int experts, int expertsPerToken,
                int vocabularySize, int maximumPositions, double rmsNormEpsilon, double ropeTheta) {
            this(hiddenSize, intermediateSize, moeIntermediateSize, sharedExpertIntermediateSize,
                    layers, attentionHeads, keyValueHeads, headDimension, experts, expertsPerToken,
                    vocabularySize, maximumPositions, rmsNormEpsilon, ropeTheta, "silu");
        }
    }

    public record AudioEncoderConfig(
            int modelDimension,
            int layers,
            int attentionHeads,
            int feedForwardDimension,
            int melBins,
            int outputDimension,
            int downsampleHiddenSize,
            int convolutionChunkSize,
            int windowSize,
            int inferenceWindowSize,
            int maximumSourcePositions,
            double dropout) {
        public AudioEncoderConfig {
            requirePositive(modelDimension, layers, attentionHeads, feedForwardDimension,
                    melBins, outputDimension, downsampleHiddenSize, convolutionChunkSize,
                    windowSize, inferenceWindowSize, maximumSourcePositions);
            if (modelDimension % attentionHeads != 0) {
                throw new IllegalArgumentException("Audio model dimension must be divisible by attention heads");
            }
            if (!(dropout >= 0.0 && dropout < 1.0)) {
                throw new IllegalArgumentException("Audio encoder dropout must be in [0, 1)");
            }
            if (inferenceWindowSize < windowSize) {
                throw new IllegalArgumentException("Audio inference window must be >= its base window");
            }
        }
    }

    public record CodePredictorConfig(
            int hiddenSize,
            int intermediateSize,
            int layers,
            int attentionHeads,
            int keyValueHeads,
            int headDimension,
            int codeGroups,
            int vocabularySize) {
        public CodePredictorConfig {
            requirePositive(hiddenSize, intermediateSize, layers, attentionHeads,
                    keyValueHeads, headDimension, codeGroups, vocabularySize);
            // The checkpoint may project attention into a wider space than
            // its residual hidden dimension; validate each dimension without
            // imposing a false hiddenSize == heads * headDimension invariant.
        }
    }

    public record Code2WavConfig(
            int codebookDimension,
            int codebookSize,
            int decoderDimension,
            int hiddenSize,
            int intermediateSize,
            int layers,
            int attentionHeads,
            int keyValueHeads,
            int quantizers,
            int semanticCodebookSize,
            int vectorQuantizationHiddenDimension,
            List<Integer> upsampleRates,
            List<Integer> upsamplingRatios) {
        public Code2WavConfig {
            requirePositive(codebookDimension, codebookSize, decoderDimension, hiddenSize,
                    intermediateSize, layers, attentionHeads, keyValueHeads, quantizers,
                    semanticCodebookSize, vectorQuantizationHiddenDimension);
            if (hiddenSize % attentionHeads != 0 || hiddenSize % keyValueHeads != 0) {
                throw new IllegalArgumentException("Code2Wav hidden size must be divisible by attention and KV heads");
            }
            upsampleRates = List.copyOf(Objects.requireNonNull(upsampleRates, "upsampleRates"));
            upsamplingRatios = List.copyOf(Objects.requireNonNull(upsamplingRatios, "upsamplingRatios"));
            if (upsampleRates.isEmpty() || upsamplingRatios.isEmpty()
                    || upsampleRates.stream().anyMatch(rate -> rate == null || rate <= 0)
                    || upsamplingRatios.stream().anyMatch(ratio -> ratio == null || ratio <= 0)) {
                throw new IllegalArgumentException("Code2Wav upsampling parameters must be positive");
            }
        }
    }

    private static TextConfig textConfig(Map<String, ?> map) {
        return new TextConfig(
                integer(map, "hidden_size"),
                integer(map, "intermediate_size"),
                integer(map, "moe_intermediate_size", 0),
                integer(map, "shared_expert_intermediate_size", 0),
                integer(map, "num_hidden_layers"),
                integer(map, "num_attention_heads"),
                integer(map, "num_key_value_heads"),
                integer(map, "head_dim"),
                integer(map, "num_experts", 0),
                integer(map, "num_experts_per_tok", 0),
                integer(map, "vocab_size"),
                integer(map, "max_position_embeddings"),
                decimal(map, "rms_norm_eps", 1.0e-6),
                decimal(map, "rope_theta", 1_000_000.0),
                string(map, "hidden_act", "silu"));
    }

    private static AudioEncoderConfig audioEncoderConfig(Map<String, ?> map) {
        return new AudioEncoderConfig(
                integer(map, "d_model"),
                integer(map, "encoder_layers"),
                integer(map, "encoder_attention_heads"),
                integer(map, "encoder_ffn_dim"),
                integer(map, "num_mel_bins"),
                integer(map, "output_dim"),
                integer(map, "downsample_hidden_size"),
                integer(map, "conv_chunksize"),
                integer(map, "n_window"),
                integer(map, "n_window_infer"),
                integer(map, "max_source_positions"),
                decimal(map, "dropout", 0.0));
    }

    private static CodePredictorConfig codePredictorConfig(Map<String, ?> map) {
        return new CodePredictorConfig(
                integer(map, "hidden_size"),
                integer(map, "intermediate_size"),
                integer(map, "num_hidden_layers"),
                integer(map, "num_attention_heads"),
                integer(map, "num_key_value_heads"),
                integer(map, "head_dim"),
                integer(map, "num_code_groups"),
                integer(map, "vocab_size"));
    }

    private static Code2WavConfig code2WavConfig(Map<String, ?> map) {
        return new Code2WavConfig(
                integer(map, "codebook_dim"),
                integer(map, "codebook_size"),
                integer(map, "decoder_dim"),
                integer(map, "hidden_size"),
                integer(map, "intermediate_size"),
                integer(map, "num_hidden_layers"),
                integer(map, "num_attention_heads"),
                integer(map, "num_key_value_heads"),
                integer(map, "num_quantizers"),
                integer(map, "semantic_codebook_size"),
                integer(map, "vector_quantization_hidden_dimension"),
                integerList(map, "upsample_rates"),
                integerList(map, "upsampling_ratios"));
    }

    private static Map<String, Integer> integerMap(Map<String, ?> map, String key) {
        Object value = map.get(key);
        if (value == null) return Map.of();
        if (!(value instanceof Map<?, ?> values)) {
            throw new IllegalArgumentException("Invalid object config field: " + key);
        }
        Map<String, Integer> result = new java.util.LinkedHashMap<>();
        values.forEach((name, id) -> {
            if (!(name instanceof String speaker) || speaker.isBlank() || !(id instanceof Number number)
                    || !Double.isFinite(number.doubleValue()) || number.doubleValue() != Math.rint(number.doubleValue())
                    || number.doubleValue() < 0 || number.doubleValue() > Integer.MAX_VALUE) {
                throw new IllegalArgumentException("Invalid speaker mapping in config field: " + key);
            }
            result.put(speaker, number.intValue());
        });
        return Map.copyOf(result);
    }

    private static Map<String, ?> object(Map<String, ?> map, String key) {
        Object value = map.get(key);
        if (!(value instanceof Map<?, ?> nested)) {
            throw new IllegalArgumentException("Missing or invalid object config field: " + key);
        }
        @SuppressWarnings("unchecked")
        Map<String, ?> typed = (Map<String, ?>) nested;
        return typed;
    }

    private static String string(Map<String, ?> map, String key) {
        Object value = map.get(key);
        if (!(value instanceof String text) || text.isBlank()) {
            throw new IllegalArgumentException("Missing or invalid string config field: " + key);
        }
        return text;
    }

    private static String string(Map<String, ?> map, String key, String fallback) {
        Object value = map.get(key);
        return value == null ? fallback : string(map, key);
    }

    private static int integer(Map<String, ?> map, String key) {
        Object value = map.get(key);
        if (!(value instanceof Number number)) {
            throw new IllegalArgumentException("Missing or invalid numeric config field: " + key);
        }
        double numericValue = number.doubleValue();
        if (!Double.isFinite(numericValue) || numericValue != Math.rint(numericValue)
                || numericValue < Integer.MIN_VALUE || numericValue > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("Config field must be a 32-bit integer: " + key);
        }
        return (int) numericValue;
    }

    private static int integer(Map<String, ?> map, String key, int fallback) {
        Object value = map.get(key);
        return value == null ? fallback : integer(map, key);
    }

    private static double decimal(Map<String, ?> map, String key, double fallback) {
        Object value = map.get(key);
        if (value == null) {
            return fallback;
        }
        if (!(value instanceof Number number) || !Double.isFinite(number.doubleValue())) {
            throw new IllegalArgumentException("Invalid decimal config field: " + key);
        }
        return number.doubleValue();
    }

    private static boolean bool(Map<String, ?> map, String key, boolean fallback) {
        Object value = map.get(key);
        if (value == null) {
            return fallback;
        }
        if (!(value instanceof Boolean flag)) {
            throw new IllegalArgumentException("Invalid boolean config field: " + key);
        }
        return flag;
    }

    private static List<Integer> integerList(Map<String, ?> map, String key) {
        Object value = map.get(key);
        if (!(value instanceof List<?> values)) {
            throw new IllegalArgumentException("Missing or invalid array config field: " + key);
        }
        return values.stream().map(item -> {
            if (!(item instanceof Number number)) {
                throw new IllegalArgumentException("Invalid numeric item in config field: " + key);
            }
            double numericValue = number.doubleValue();
            if (!Double.isFinite(numericValue) || numericValue != Math.rint(numericValue)
                    || numericValue <= 0 || numericValue > Integer.MAX_VALUE) {
                throw new IllegalArgumentException("Array values must be positive integers: " + key);
            }
            return (int) numericValue;
        }).toList();
    }

    private static void requireText(String value, String name) {
        if (value == null || value.isBlank()) {
            throw new IllegalArgumentException(name + " must not be blank");
        }
    }

    private static void requirePositive(int... values) {
        for (int value : values) {
            if (value <= 0) {
                throw new IllegalArgumentException("Architecture dimensions must be positive");
            }
        }
    }

    private static void requireNonNegative(int... values) {
        for (int value : values) {
            if (value < 0) {
                throw new IllegalArgumentException("Token IDs must be non-negative");
            }
        }
    }
}
