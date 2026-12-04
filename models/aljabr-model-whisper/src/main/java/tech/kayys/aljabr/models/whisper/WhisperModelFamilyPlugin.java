package tech.kayys.aljabr.models.whisper;

import jakarta.enterprise.context.ApplicationScoped;
import tech.kayys.aljabr.spi.model.ModelFamilyCapability;
import tech.kayys.aljabr.spi.model.ModelFamilyDescriptor;
import tech.kayys.aljabr.spi.model.ModelFamilyPlugin;
import tech.kayys.aljabr.spi.model.ModelTokenizerDescriptor;
<<<<<<< HEAD

import java.util.List;
import java.util.Map;

@ApplicationScoped
public class WhisperModelFamilyPlugin implements ModelFamilyPlugin {
=======
import tech.kayys.aljabr.spi.model.ModelTokenizerKind;

import java.nio.file.Path;
import java.util.List;
import java.util.Map;

/**
 * Model-family metadata and checkpoint recognition for OpenAI Whisper.
 *
 * <p>This plugin deliberately declares audio/model-family support without
 * claiming direct Safetensors inference readiness. The encoder-decoder
 * execution path must pass its own conformance suite before that claim is
 * added to the descriptor.</p>
 */
@ApplicationScoped
public final class WhisperModelFamilyPlugin implements ModelFamilyPlugin {

    public static final String FAMILY_ID = "whisper";
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563

    @Override
    public ModelFamilyDescriptor descriptor() {
        return new ModelFamilyDescriptor(
<<<<<<< HEAD
                "whisper",
                "OpenAI Whisper",
                List.of("whisper"),
                List.of("WhisperForConditionalGeneration", "WhisperModel",
                        "WhisperEncoder", "WhisperForAudioClassification"),
                List.of(ModelFamilyCapability.TOKENIZER),
                Map.of(
                        "bundle_profile", "metadata_only",
                        "tokenizer", "byte_level_bpe",
                        "direct_safetensor", "pending_audio_encoder_decoder_runtime",
                        "version", "0.1.0-SNAPSHOT"));
=======
                FAMILY_ID,
                "OpenAI Whisper",
                List.of("whisper"),
                List.of("WhisperForConditionalGeneration", "WhisperModel",
                        "WhisperEncoder", "WhisperDecoder"),
                List.of(ModelFamilyCapability.AUDIO, ModelFamilyCapability.TOKENIZER),
                Map.ofEntries(
                        Map.entry("bundle_profile", "optional"),
                        Map.entry("task_family", "automatic_speech_recognition"),
                        Map.entry("supported_tasks", "transcription,translation"),
                        Map.entry("audio_input", "interleaved_float_pcm"),
                        Map.entry("audio_sample_rate", "16000"),
                        Map.entry("audio_chunk_seconds", "30"),
                        Map.entry("audio_frontend", "pure_java_reference"),
                        Map.entry("audio_feature_extractor", "WhisperFeatureExtractor"),
                        Map.entry("audio_feature_bins", "model_config_dependent"),
                        Map.entry("direct_safetensor", "pending_encoder_decoder_audio_runtime"),
                        Map.entry("large_v3_model_id", "openai/whisper-large-v3"),
                        Map.entry("large_v3_mel_bins", "128"),
                        Map.entry("version", "0.1.0-SNAPSHOT")));
    }

    @Override
    public boolean matchesCheckpoint(Path modelDirectory) {
        return WhisperCheckpointInspector.isWhisperCheckpoint(modelDirectory);
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    }

    @Override
    public List<ModelTokenizerDescriptor> tokenizerDescriptors() {
<<<<<<< HEAD
        return List.of(ModelTokenizerDescriptor.huggingFaceBpe("whisper-byte-level-bpe"));
=======
        return List.of(new ModelTokenizerDescriptor(
                "whisper-byte-level-bpe",
                ModelTokenizerKind.HUGGING_FACE_BPE,
                List.of(List.of("tokenizer.json"), List.of("tokenizer/tokenizer.json")),
                Map.of(
                        "pre_tokenizer", "gpt2-byte-level",
                        "task_prompt", "whisper",
                        "supported_tasks", "transcribe,translate")));
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    }
}
