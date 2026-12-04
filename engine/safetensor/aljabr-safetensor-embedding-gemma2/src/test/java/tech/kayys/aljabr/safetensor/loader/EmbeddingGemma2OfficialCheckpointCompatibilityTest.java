package tech.kayys.aljabr.safetensor.loader;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import io.micrometer.core.instrument.simple.SimpleMeterRegistry;
import java.lang.reflect.Proxy;
import java.util.Map;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
<<<<<<< HEAD
import tech.kayys.aljabr.models.embeddinggemma2.config.EmbeddingGemma2VisionConfig;
import tech.kayys.aljabr.models.embeddinggemma2.vision.EmbeddingGemma2VisionImagePipeline;
import tech.kayys.aljabr.models.embeddinggemma2.vision.EmbeddingGemma2VisionImageProcessor;
=======
import tech.kayys.aljabr.models.embeddinggemma2.config.EmbeddingGemma2AudioConfig;
import tech.kayys.aljabr.models.embeddinggemma2.config.EmbeddingGemma2Config;
import tech.kayys.aljabr.models.embeddinggemma2.config.EmbeddingGemma2VisionConfig;
import tech.kayys.aljabr.models.embeddinggemma2.vision.EmbeddingGemma2VisionImagePipeline;
import tech.kayys.aljabr.models.embeddinggemma2.vision.EmbeddingGemma2VisionImageProcessor;
import tech.kayys.aljabr.safetensor.embeddinggemma2.EmbeddingGemma2AudioSafetensorLoader;
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
import tech.kayys.aljabr.safetensor.embeddinggemma2.EmbeddingGemma2VisionSafetensorLoader;

/**
 * Opt-in compatibility tests for the published google/embeddinggemma-2 checkpoint.
 *
 * <p>Set {@code ALJABR_EMBEDDING_GEMMA2_CHECKPOINT} to the local
 * {@code model.safetensors} path. The matching {@code config.json} and
 * {@code processor_config.json} must be in the same directory. The normal
 * compatibility test maps tensors and constructs the complete Java image
 * pipeline. The full forward test additionally requires
 * {@code ALJABR_EMBEDDING_GEMMA2_RUN_FORWARD=true}; it is intentionally
 * separate because the official image processor expands inputs to its
 * configured soft-token budget and the 16-layer vision encoder is expensive.</p>
 */
class EmbeddingGemma2OfficialCheckpointCompatibilityTest {
    private static final String CHECKPOINT_ENV = "ALJABR_EMBEDDING_GEMMA2_CHECKPOINT";
    private static final String FORWARD_ENV = "ALJABR_EMBEDDING_GEMMA2_RUN_FORWARD";
<<<<<<< HEAD
=======
    private static final String AUDIO_FORWARD_ENV = "ALJABR_EMBEDDING_GEMMA2_RUN_AUDIO_FORWARD";
    private static final String OFFICIAL_MODEL_REVISION = "914f7f89142e33e77833254d9c9b90c3cef7303b";
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563

    @Test
    void mapsPublishedCheckpointAndBuildsImagePipeline() throws Exception {
        Path checkpoint = configuredCheckpoint();
        assertNotNull(loadPipeline(checkpoint));
    }

    @Test
<<<<<<< HEAD
=======
    void mapsPublishedAudioCheckpointAndBuildsAudioEncoder() throws Exception {
        Path checkpoint = configuredCheckpoint();
        Path directory = checkpoint.getParent();
        ObjectMapper json = new ObjectMapper();
        JsonNode modelConfig = json.readTree(directory.resolve("config.json").toFile());
        JsonNode processorConfig = json.readTree(directory.resolve("processor_config.json").toFile());
        EmbeddingGemma2AudioConfig audioConfig =
                EmbeddingGemma2AudioConfig.fromJson(modelConfig, processorConfig);

        EmbeddingGemma2Config textConfig = EmbeddingGemma2Config.fromJson(modelConfig);
        var components = new EmbeddingGemma2AudioSafetensorLoader(testShardLoader(json))
                .loadComponents(checkpoint, audioConfig, textConfig.hiddenSize(), (float) textConfig.rmsNormEps());

        assertNotNull(components.encoder(),
                "published audio_tower tensors must map into a complete Java audio encoder");
        assertNotNull(components.embedder(),
                "published embed_audio projection must map into the text-space modality bridge");
        assertEquals(audioConfig.outputProjectionSize(), components.embedder().multimodalHiddenSize());
        assertEquals(textConfig.hiddenSize(), components.embedder().textHiddenSize());
    }

    @Test
    void executesPublishedAudioCheckpointThroughWaveformToTowerForward() throws Exception {
        Assumptions.assumeTrue("true".equalsIgnoreCase(System.getenv(AUDIO_FORWARD_ENV)),
                () -> "Set " + AUDIO_FORWARD_ENV + "=true to run the official audio-tower forward pass");

        Path checkpoint = configuredCheckpoint();
        Path directory = checkpoint.getParent();
        ObjectMapper json = new ObjectMapper();
        JsonNode modelConfig = json.readTree(directory.resolve("config.json").toFile());
        JsonNode processorConfig = json.readTree(directory.resolve("processor_config.json").toFile());
        EmbeddingGemma2AudioConfig audioConfig =
                EmbeddingGemma2AudioConfig.fromJson(modelConfig, processorConfig);

        var audioEncoder = new EmbeddingGemma2AudioSafetensorLoader(testShardLoader(json))
                .load(checkpoint, audioConfig);
        var processor = new tech.kayys.aljabr.models.embeddinggemma2.audio.EmbeddingGemma2AudioProcessor(
                audioConfig);

        int sampleCount = audioConfig.samplingRate();
        float[] waveform = new float[sampleCount];
        for (int sample = 0; sample < sampleCount; sample++) {
            waveform[sample] = (float) (0.2 * Math.sin(2.0 * Math.PI * 440.0 * sample
                    / audioConfig.samplingRate()));
        }

        var processed = processor.process(waveform, 1, audioConfig.samplingRate());
        var features = processed.features();
        var output = audioEncoder.compute(
                new float[][][] {features.inputFeatures()},
                new boolean[][] {features.inputFeaturesMask()});

        float[][][] hidden = output.lastHiddenState();
        boolean[][] outputMask = output.attentionMask();
        assertEquals(1, hidden.length, "one waveform must produce one audio batch");
        assertEquals(1, outputMask.length, "one waveform must produce one audio mask");
        assertEquals(hidden[0].length, outputMask[0].length,
                "audio hidden states and downsampled mask must have equal time dimensions");
        assertEquals(audioConfig.outputProjectionSize(), hidden[0][0].length,
                "audio tower output width must match configured projection dimensions");
        int validTokens = 0;
        for (int token = 0; token < hidden[0].length; token++) {
            if (outputMask[0][token]) validTokens++;
            for (float value : hidden[0][token]) {
                assertTrue(Float.isFinite(value),
                        "official audio tower must produce finite values at token " + token);
            }
        }
        assertEquals(processor.audioPlaceholderCount(processed), validTokens,
                "audio tower mask count must agree with processor placeholder expansion");
        assertTrue(validTokens > 0, "one second of audio must produce valid audio soft tokens");
    }

    @Test
    void comparesOfficialCheckpointAgainstHuggingFaceAudioReference() throws Exception {
        String referencePath = System.getenv("ALJABR_EMBEDDING_GEMMA2_AUDIO_REFERENCE");
        Assumptions.assumeTrue(referencePath != null && !referencePath.isBlank(),
                "Set ALJABR_EMBEDDING_GEMMA2_AUDIO_REFERENCE to a Hugging Face audio reference JSON fixture");

        Path checkpoint = configuredCheckpoint();
        Path directory = checkpoint.getParent();
        ObjectMapper json = new ObjectMapper();
        JsonNode modelConfig = json.readTree(directory.resolve("config.json").toFile());
        JsonNode processorConfig = json.readTree(directory.resolve("processor_config.json").toFile());
        EmbeddingGemma2AudioConfig audioConfig =
                EmbeddingGemma2AudioConfig.fromJson(modelConfig, processorConfig);

        int sampleRate = audioConfig.samplingRate();
        int sampleCount = sampleRate;
        float frequencyHz = 440.0f;
        float amplitude = 0.2f;
        float[] waveform = new float[sampleCount];
        for (int sample = 0; sample < sampleCount; sample++) {
            waveform[sample] = (float) (amplitude * Math.sin(
                    2.0 * Math.PI * frequencyHz * sample / sampleRate));
        }

        EmbeddingGemma2Config textConfig = EmbeddingGemma2Config.fromJson(modelConfig);
        var components = new EmbeddingGemma2AudioSafetensorLoader(testShardLoader(json))
                .loadComponents(checkpoint, audioConfig, textConfig.hiddenSize(), (float) textConfig.rmsNormEps());
        var processor = new tech.kayys.aljabr.models.embeddinggemma2.audio.EmbeddingGemma2AudioProcessor(
                audioConfig);
        var processed = processor.process(waveform, 1, sampleRate);
        var features = processed.features();
        var output = components.encoder().compute(
                new float[][][] {features.inputFeatures()},
                new boolean[][] {features.inputFeaturesMask()});
        // HF get_audio_features returns pooler_output after embed_audio's
        // scale-free RMSNorm + bias-free projection into text hidden space.
        float[][] actual = components.embedder().project(output.lastHiddenState()[0]);
        boolean[] actualMask = output.attentionMask()[0];

        JsonNode reference = json.readTree(Path.of(referencePath).toFile());
        assertEquals("google/embeddinggemma-2", reference.path("model").asText());
        assertEquals(OFFICIAL_MODEL_REVISION, reference.path("revision").asText(),
                "reference must use the same immutable checkpoint revision as the Java loader");
        assertEquals("Hugging Face Transformers AutoModel.get_audio_features",
                reference.path("reference").asText(),
                "reference must come from the documented HF audio feature API");
        assertEquals("float32", reference.path("dtype").asText(),
                "reference must be exported in float32 for stable cross-runtime comparison");
        JsonNode software = reference.path("software");
        assertTrue(software.isObject(), "reference must record its exporter software versions");
        for (String component : List.of("python", "torch", "numpy", "transformers")) {
            assertTrue(software.path(component).isTextual() && !software.path(component).asText().isBlank(),
                    "reference must record the " + component + " version");
        }

        JsonNode audio = reference.path("input");
        assertEquals(sampleRate, audio.path("sample_rate").asInt(), "reference sample rate");
        assertEquals(sampleCount, audio.path("sample_count").asInt(), "reference waveform sample count");
        assertEquals((double) frequencyHz, audio.path("frequency_hz").asDouble(), 1e-6,
                "reference waveform frequency");
        assertEquals((double) amplitude, audio.path("amplitude").asDouble(), 1e-6,
                "reference waveform amplitude");

        JsonNode expectedFeatures = reference.path("features");
        assertTrue(expectedFeatures.isArray() && !expectedFeatures.isEmpty(),
                "reference features must be a non-empty token matrix");
        assertEquals(expectedFeatures.size(), actual.length, "audio soft-token count");
        assertEquals(actual.length, actualMask.length, "audio mask length");
        assertEquals(textConfig.hiddenSize(), actual[0].length,
                "audio bridge output width must match the shared text embedding space");
        JsonNode expectedMask = reference.path("attention_mask");
        assertTrue(expectedMask.isArray(), "reference must include the encoder's post-subsampling attention mask");
        assertEquals(actualMask.length, expectedMask.size(), "audio attention-mask length");
        for (int token = 0; token < actualMask.length; token++) {
            assertEquals(expectedMask.get(token).asBoolean(), actualMask[token],
                    "audio attention mask at token " + token);
        }
        for (int token = 0; token < actual.length; token++) {
            JsonNode expectedToken = expectedFeatures.get(token);
            assertEquals(expectedToken.size(), actual[token].length, "audio hidden width at token " + token);
            for (int dimension = 0; dimension < actual[token].length; dimension++) {
                float expectedValue = (float) expectedToken.get(dimension).asDouble();
                float actualValue = actual[token][dimension];
                float tolerance = 2e-3f + 2e-3f * Math.abs(expectedValue);
                assertTrue(Math.abs(actualValue - expectedValue) <= tolerance,
                        "HF audio parity mismatch at token=" + token + ", dimension=" + dimension
                                + ": expected=" + expectedValue + ", actual=" + actualValue
                                + ", tolerance=" + tolerance);
            }
        }
        int validTokens = 0;
        for (boolean valid : actualMask) if (valid) validTokens++;
        assertEquals(processor.audioPlaceholderCount(processed), validTokens,
                "audio tower mask must agree with processor placeholder expansion");
    }

    @Test
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    void executesOfficialCheckpointThroughRealImagePipeline() throws Exception {
        Assumptions.assumeTrue("true".equalsIgnoreCase(System.getenv(FORWARD_ENV)),
                () -> "Set " + FORWARD_ENV + "=true to run the full official-checkpoint vision forward pass");

<<<<<<< HEAD
        EmbeddingGemma2VisionImagePipeline pipeline = loadPipeline(configuredCheckpoint());
        EmbeddingGemma2VisionImageProcessor.RgbImage image = gradientImage(16, 16);

        int expectedSoftTokens = pipeline.preprocess(List.of(image)).numSoftTokensPerImage()[0];
        float[][] features = pipeline.encode(image);

        assertEquals(expectedSoftTokens, features.length,
                "vision output must preserve the processor's actual per-image soft-token count");
        assertTrue(features.length > 0, "vision output must contain image tokens");
        assertTrue(features[0].length > 0, "vision output must use the configured text hidden size");

        boolean hasNonZeroFeature = false;
        for (float[] token : features) {
            assertEquals(features[0].length, token.length, "all image tokens must have the same text width");
            for (float value : token) {
                assertTrue(Float.isFinite(value), "official checkpoint output must be finite");
                hasNonZeroFeature |= Math.abs(value) > 1e-7f;
            }
        }
        assertTrue(hasNonZeroFeature, "official checkpoint must produce non-zero image features");
    }

=======
        LoadedPipeline loaded = loadPipeline(configuredCheckpoint());
        EmbeddingGemma2VisionImagePipeline pipeline = loaded.pipeline();
        List<EmbeddingGemma2VisionImageProcessor.RgbImage> images = List.of(
                gradientImage(16, 16),
                gradientImage(31, 19));

        var processorOutput = pipeline.preprocess(images);
        int[] expectedSoftTokens = processorOutput.numSoftTokensPerImage();
        // Reuse the exact processor output whose token budget is asserted below.
        // This keeps the official-checkpoint test representative of the production
        // multimodal path and avoids running expensive resize/patch extraction twice.
        List<float[][]> batchFeatures = pipeline.encodeBatch(processorOutput);

        assertEquals(images.size(), batchFeatures.size(),
                "vision output must preserve the number and boundaries of input images");
        assertEquals(images.size(), expectedSoftTokens.length,
                "processor must report one soft-token count per image");
        for (int imageIndex = 0; imageIndex < images.size(); imageIndex++) {
            assertOfficialImageFeatures(batchFeatures.get(imageIndex),
                    expectedSoftTokens[imageIndex], loaded.textHiddenSize(), imageIndex);
        }
    }

    @Test
    void comparesOfficialCheckpointAgainstHuggingFaceVisionReference() throws Exception {
        String referencePath = System.getenv("ALJABR_EMBEDDING_GEMMA2_REFERENCE");
        Assumptions.assumeTrue(referencePath != null && !referencePath.isBlank(),
                "Set ALJABR_EMBEDDING_GEMMA2_REFERENCE to a Hugging Face reference JSON fixture");

        LoadedPipeline loaded = loadPipeline(configuredCheckpoint());
        List<EmbeddingGemma2VisionImageProcessor.RgbImage> images = List.of(
                gradientImage(16, 16),
                gradientImage(31, 19));
        List<float[][]> actual = loaded.pipeline().encodeBatch(images);

        ObjectMapper json = new ObjectMapper();
        JsonNode reference = json.readTree(Path.of(referencePath).toFile());
        assertEquals("google/embeddinggemma-2", reference.path("model").asText());
        assertEquals(OFFICIAL_MODEL_REVISION, reference.path("revision").asText(),
                "reference must use the same immutable checkpoint revision as the Java loader");
        assertEquals("Hugging Face Transformers AutoModel.get_image_features",
                reference.path("reference").asText(), "reference must come from the documented HF feature API");
        assertEquals("float32", reference.path("dtype").asText(),
                "reference must be exported in float32 for stable cross-runtime comparison");
        JsonNode software = reference.path("software");
        assertTrue(software.isObject(), "reference must record its exporter software versions");
        for (String component : List.of("torch", "transformers", "numpy", "pillow")) {
            assertTrue(!software.path(component).asText().isBlank(),
                    "reference must record the " + component + " version");
        }
        JsonNode expectedImages = reference.path("images");
        assertEquals(images.size(), expectedImages.size(), "reference image count");

        for (int image = 0; image < images.size(); image++) {
            JsonNode expected = expectedImages.get(image);
            assertEquals(images.get(image).width(), expected.path("width").asInt(), "reference image width");
            assertEquals(images.get(image).height(), expected.path("height").asInt(), "reference image height");
            JsonNode expectedFeatures = expected.path("features");
            assertTrue(expectedFeatures.isArray() && !expectedFeatures.isEmpty(),
                    "reference features must be a non-empty token matrix for image " + image);
            assertEquals(expectedFeatures.size(), actual.get(image).length,
                    "soft-token count for image " + image);
            for (int token = 0; token < actual.get(image).length; token++) {
                JsonNode expectedToken = expectedFeatures.get(token);
                assertEquals(expectedToken.size(), actual.get(image)[token].length,
                        "hidden width for image " + image + ", token " + token);
                for (int dimension = 0; dimension < actual.get(image)[token].length; dimension++) {
                    float expectedValue = (float) expectedToken.get(dimension).asDouble();
                    float actualValue = actual.get(image)[token][dimension];
                    float tolerance = 2e-3f + 2e-3f * Math.abs(expectedValue);
                    assertTrue(Math.abs(actualValue - expectedValue) <= tolerance,
                            "HF parity mismatch at image=" + image + ", token=" + token
                                    + ", dimension=" + dimension + ": expected=" + expectedValue
                                    + ", actual=" + actualValue + ", tolerance=" + tolerance);
                }
            }
        }
    }

    private static void assertOfficialImageFeatures(
            float[][] features, int expectedSoftTokens, int textHiddenSize, int imageIndex) {
        assertEquals(expectedSoftTokens, features.length,
                "image " + imageIndex + " must preserve its actual per-image soft-token count");
        assertTrue(features.length > 0, "image " + imageIndex + " must contain image tokens");
        assertEquals(textHiddenSize, features[0].length,
                "image " + imageIndex + " output width must equal text_config.hidden_size");

        boolean hasNonZeroFeature = false;
        for (float[] token : features) {
            assertEquals(textHiddenSize, token.length,
                    "all image " + imageIndex + " tokens must have the same text width");
            for (float value : token) {
                assertTrue(Float.isFinite(value),
                        "official checkpoint image " + imageIndex + " output must be finite");
                hasNonZeroFeature |= Math.abs(value) > 1e-7f;
            }
        }
        assertTrue(hasNonZeroFeature,
                "official checkpoint image " + imageIndex + " must produce non-zero image features");
    }
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    private static Path configuredCheckpoint() {
        String configuredPath = System.getenv(CHECKPOINT_ENV);
        Assumptions.assumeTrue(configuredPath != null && !configuredPath.isBlank(),
                () -> "Set " + CHECKPOINT_ENV + " to run the official-checkpoint compatibility test");

        Path checkpoint = Path.of(configuredPath).toAbsolutePath().normalize();
        Assumptions.assumeTrue(Files.isRegularFile(checkpoint),
                () -> "Checkpoint does not exist: " + checkpoint);
        return checkpoint;
    }

<<<<<<< HEAD
    private static EmbeddingGemma2VisionImagePipeline loadPipeline(Path checkpoint) throws Exception {
=======
    private static LoadedPipeline loadPipeline(Path checkpoint) throws Exception {
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
        Path directory = checkpoint.getParent();
        Path modelConfigPath = directory.resolve("config.json");
        Path processorConfigPath = directory.resolve("processor_config.json");
        assertTrue(Files.isRegularFile(modelConfigPath), "config.json must sit beside the checkpoint");
        assertTrue(Files.isRegularFile(processorConfigPath),
                "processor_config.json must sit beside the checkpoint");

        ObjectMapper json = new ObjectMapper();
        JsonNode modelConfig = json.readTree(modelConfigPath.toFile());
        JsonNode processorConfig = json.readTree(processorConfigPath.toFile());
        EmbeddingGemma2VisionConfig visionConfig =
                EmbeddingGemma2VisionConfig.fromJson(modelConfig, processorConfig);

        JsonNode textConfig = modelConfig.path("text_config");
        assertTrue(textConfig.isObject(), "config.json must contain text_config");
        int textHiddenSize = textConfig.path("hidden_size").asInt(0);
        assertTrue(textHiddenSize > 0, "text_config.hidden_size must be positive");

<<<<<<< HEAD
        return new EmbeddingGemma2VisionSafetensorLoader(testShardLoader(json))
                .load(checkpoint, visionConfig, textHiddenSize, 1e-6f);
    }

=======
        EmbeddingGemma2VisionImagePipeline pipeline =
                new EmbeddingGemma2VisionSafetensorLoader(testShardLoader(json))
                        .load(checkpoint, visionConfig, textHiddenSize, 1e-6f);
        return new LoadedPipeline(pipeline, textHiddenSize);
    }

    private record LoadedPipeline(EmbeddingGemma2VisionImagePipeline pipeline, int textHiddenSize) {}

>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    /**
     * Builds the same loader graph as CDI for this plain JUnit test. The
     * production loader beans use field injection, so constructing only the
     * outer SafetensorShardLoader with {@code new} leaves its dependencies
     * unset and makes an opt-in real-checkpoint test fail before reading a file.
     */
    private static SafetensorShardLoader testShardLoader(ObjectMapper json) {
        SafetensorLoaderConfig.Validation validation = proxy(
                SafetensorLoaderConfig.Validation.class,
                Map.of("strict", true, "warnOnEmptyTensors", true, "maxHeaderBytes", 104857600L));
        SafetensorLoaderConfig.Cache cache = proxy(
                SafetensorLoaderConfig.Cache.class,
                Map.of("enabled", false, "maxSize", 1, "ttlSeconds", 300L));
        SafetensorLoaderConfig config = proxy(
                SafetensorLoaderConfig.class,
                Map.of("preferMmap", true, "readChunkBytes", 8388608,
                        "validation", validation, "cache", cache, "logLoadSummary", false));

        SafetensorMetrics metrics = new SafetensorMetrics();
        metrics.registry = new SimpleMeterRegistry();
        metrics.registerGauge();

        SafetensorFFMLoader fileLoader = new SafetensorFFMLoader();
        fileLoader.config = config;
        fileLoader.objectMapper = json;
        fileLoader.metrics = metrics;

        SafetensorShardLoader shardLoader = new SafetensorShardLoader();
        shardLoader.ffmLoader = fileLoader;
        shardLoader.objectMapper = json;
        return shardLoader;
    }

    private static <T> T proxy(Class<T> type, Map<String, Object> values) {
        return type.cast(Proxy.newProxyInstance(type.getClassLoader(), new Class<?>[] {type},
                (instance, method, arguments) -> {
                    if (method.getDeclaringClass() == Object.class) {
                        return switch (method.getName()) {
                            case "toString" -> type.getSimpleName() + "TestProxy";
                            case "hashCode" -> System.identityHashCode(instance);
                            case "equals" -> instance == arguments[0];
                            default -> throw new UnsupportedOperationException(method.getName());
                        };
                    }
                    if (values.containsKey(method.getName())) {
                        return values.get(method.getName());
                    }
                    throw new UnsupportedOperationException("Unexpected config access: " + method.getName());
                }));
    }

    private static EmbeddingGemma2VisionImageProcessor.RgbImage gradientImage(int width, int height) {
        byte[] rgb = new byte[Math.multiplyExact(Math.multiplyExact(width, height), 3)];
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int offset = (y * width + x) * 3;
                rgb[offset] = (byte) ((x * 17 + y * 3) & 0xff);
                rgb[offset + 1] = (byte) ((x * 5 + y * 19) & 0xff);
                rgb[offset + 2] = (byte) ((x * 11 + y * 7) & 0xff);
            }
        }
        return EmbeddingGemma2VisionImageProcessor.RgbImage.fromRgb8(width, height, rgb);
    }
}
