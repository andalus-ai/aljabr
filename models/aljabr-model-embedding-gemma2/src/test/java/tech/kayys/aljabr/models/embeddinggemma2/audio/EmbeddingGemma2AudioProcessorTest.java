package tech.kayys.aljabr.models.embeddinggemma2.audio;

import java.util.List;
import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.models.embeddinggemma2.config.EmbeddingGemma2AudioConfig;

import static org.junit.jupiter.api.Assertions.*;

class EmbeddingGemma2AudioProcessorTest {
    private static EmbeddingGemma2AudioConfig config() {
        return new EmbeddingGemma2AudioConfig(
                "gemma4_audio",
                1024, 12, 8, 1536, 5, List.of(128, 32),
                12, 13, 0, 1e-6, 0.5, "silu", "bfloat16", false,
                16_000, 128, 512, 320, 160, 0.0, 8_000.0,
                0.001, 0.0, 1.0, 0.0,
                280, 40, 1, 2, 3, 1.0e10, 50.0, -1.0e9);
    }

    @Test
    void composesStereoDownmixResamplingAndLogMelExtraction() {
        float[] stereoAtEightKhz = new float[800 * 2];
        for (int i = 0; i < 800; i++) {
            float sample = (float) (0.2 * Math.sin(2.0 * Math.PI * 440.0 * i / 8_000));
            stereoAtEightKhz[i * 2] = sample;
            stereoAtEightKhz[i * 2 + 1] = sample;
        }

        var result = new EmbeddingGemma2AudioProcessor(config())
                .process(stereoAtEightKhz, 2, 8_000);

        assertEquals(16_000, result.sampleRate());
        assertEquals(2, result.sourceChannels());
        assertEquals(8_000, result.sourceSampleRate());
        assertEquals(1_600, result.processedSampleCount());
        assertEquals(0.1, result.durationSeconds(), 1e-9);
        assertFalse(result.truncated());
        assertEquals(128, result.features().inputFeatures()[0].length);
        assertEquals(result.features().inputFeatures().length,
                result.features().inputFeaturesMask().length);
    }

    @Test
    void truncatesAtConfiguredInputLimitBeforeFeatureExtraction() {
        float[] longWaveform = new float[2_000];
        var result = new EmbeddingGemma2AudioProcessor(config(), 1_024)
                .process(longWaveform, 1, 16_000);

        assertTrue(result.truncated());
        assertEquals(1_024, result.processedSampleCount());
        assertEquals(1_024.0 / 16_000, result.durationSeconds(), 1e-9);
    }

    @Test
    void rejectsUnsupportedNonZeroDitherRatherThanSilentlyIgnoringIt() {
        var base = config();
        var withDither = new EmbeddingGemma2AudioConfig(
                base.modelType(), base.hiddenSize(), base.numHiddenLayers(),
                base.numAttentionHeads(), base.outputProjectionSize(),
                base.convolutionKernelSize(), base.subsamplingConvolutionChannels(),
                base.attentionChunkSize(), base.attentionContextLeft(),
                base.attentionContextRight(), base.rmsNormEps(), base.residualWeight(),
                base.hiddenActivation(), base.dtype(), base.useClippedLinears(),
                base.samplingRate(), base.featureSize(), base.fftLength(),
                base.frameLength(), base.hopLength(), base.minFrequency(),
                base.maxFrequency(), base.melFloor(), base.paddingValue(),
                base.inputScaleFactor(), 0.01, base.audioSequenceLength(),
                base.audioMillisecondsPerToken(), base.audioTokenId(),
                base.beginAudioTokenId(), base.endAudioTokenId(), base.gradientClipping(), base.attentionLogitCap(),
                base.attentionInvalidLogitsValue());

        assertThrows(IllegalArgumentException.class,
                () -> new EmbeddingGemma2AudioProcessor(withDither));
    }
<<<<<<< HEAD
=======
    @Test
    void capsWaveformAtConfiguredAudioSoftTokenBudgetBeforeFeatureExtraction() {
        var processor = new EmbeddingGemma2AudioProcessor(config());
        var result = processor.process(new float[EmbeddingGemma2AudioProcessor.PUBLISHED_MAX_INPUT_SAMPLES], 1, 16_000);

        assertTrue(result.truncated());
        assertEquals(280 * 40 * 16, result.processedSampleCount());
        assertEquals(280, processor.audioPlaceholderCount(result));
    }

    @Test
    void derivesAudioPlaceholderCountFromTowerMaskAndExpandsOneMarker() {
        var processor = new EmbeddingGemma2AudioProcessor(config());
        var processed = processor.process(new float[1_600], 1, 16_000);

        assertEquals(3, processor.audioPlaceholderCount(processed));
        assertArrayEquals(new int[]{11, 2, 1, 1, 1, 3, 12},
                processor.expandAudioPlaceholders(new int[]{11, 1, 12}, processed));
    }

    @Test
    void keepsSoftTokenCountAlignedWithReferenceFeatureMaskAtDurationBoundaries() {
        var processor = new EmbeddingGemma2AudioProcessor(config());

        // Counts are derived from valid frames after the two stride-2
        // subsampling stages, not a rounded duration-only estimate.
        assertThrows(IllegalArgumentException.class,
                () -> processor.audioPlaceholderCount(processor.process(new float[160], 1, 16_000)));
        assertEquals(1, processor.audioPlaceholderCount(processor.process(new float[161], 1, 16_000)));
        assertEquals(1, processor.audioPlaceholderCount(processor.process(new float[640], 1, 16_000)));
        assertEquals(1, processor.audioPlaceholderCount(processor.process(new float[641], 1, 16_000)));
        assertEquals(2, processor.audioPlaceholderCount(processor.process(new float[1_280], 1, 16_000)));
        assertEquals(3, processor.audioPlaceholderCount(processor.process(new float[1_600], 1, 16_000)));
    }

    @Test
    void derivesPlaceholderCountFromDownsampledFeatureMaskRatherThanDurationEstimate() {
        var processor = new EmbeddingGemma2AudioProcessor(config());
        boolean[] frameMask = {
                true, false, true, false, false, false, true, false, true
        };
        var features = new EmbeddingGemma2AudioFeatureExtractor.Features(
                new float[frameMask.length][128], frameMask, 1_600, 1_600);
        var processed = new EmbeddingGemma2AudioProcessor.ProcessedAudio(
                features, 16_000, 1, 16_000, 1_600, false);

        // The two stride-2 reductions select [0,2,4,6,8], then [0,2,4].
        // Only the first and last selected positions are valid.
        assertEquals(2, processor.audioPlaceholderCount(processed));
    }

    @Test
    void rejectsFeatureMasksWithNoValidSoftTokenSlots() {
        var processor = new EmbeddingGemma2AudioProcessor(config());
        boolean[] frameMask = new boolean[9];
        var features = new EmbeddingGemma2AudioFeatureExtractor.Features(
                new float[frameMask.length][128], frameMask, 1_600, 1_600);
        var processed = new EmbeddingGemma2AudioProcessor.ProcessedAudio(
                features, 16_000, 1, 16_000, 1_600, false);

        assertThrows(IllegalArgumentException.class, () -> processor.audioPlaceholderCount(processed));
    }

    @Test
    void capsAudioPlaceholderCountAtConfiguredSequenceLength() {
        var processor = new EmbeddingGemma2AudioProcessor(config());
        // More than 280 valid tower positions after the two stride-2
        // mask reductions; the configured sequence length must cap the result.
        boolean[] frameMask = new boolean[1_124];
        java.util.Arrays.fill(frameMask, true);
        var features = new EmbeddingGemma2AudioFeatureExtractor.Features(
                new float[frameMask.length][128], frameMask, 480_000, 480_000);
        var thirtySeconds = new EmbeddingGemma2AudioProcessor.ProcessedAudio(
                features, 16_000, 1, 16_000, 480_000, false);

        assertEquals(280, processor.audioPlaceholderCount(thirtySeconds));
    }

    @Test
    void requiresExactlyOneAudioMarkerForOneWaveform() {
        var processor = new EmbeddingGemma2AudioProcessor(config());
        var processed = processor.process(new float[1_600], 1, 16_000);

        assertThrows(IllegalArgumentException.class,
                () -> processor.expandAudioPlaceholders(new int[]{11, 12}, processed));
        assertThrows(IllegalArgumentException.class,
                () -> processor.expandAudioPlaceholders(new int[]{1, 1, 12}, processed));
    }

    @Test
    void matchesTransformersMelFramingAndConvolutionLengthArithmeticAcrossBoundaries() {
        var processor = new EmbeddingGemma2AudioProcessor(config());
        int[] sampleCounts = {
                321, 322, 479, 480, 481, 639, 640, 641, 799, 800, 801,
                959, 960, 961, 1_119, 1_120, 1_121, 1_279, 1_280, 1_281,
                1_599, 1_600, 1_601, 3_199, 3_200, 3_201, 6_399, 6_400,
                6_401, 11_199, 11_200, 11_201
        };

        for (int samples : sampleCounts) {
            int melFrames = (samples + 160 - (320 + 1)) / 160 + 1;
            int expectedTokens = Math.max(0, melFrames);
            for (int layer = 0; layer < 2 && expectedTokens > 0; layer++) {
                // Conv2d: kernel=3, stride=2, padding=1, dilation=1.
                expectedTokens = (expectedTokens + 2 - 3) / 2 + 1;
            }
            expectedTokens = Math.min(config().audioSequenceLength(), expectedTokens);

            var processed = processor.process(new float[samples], 1, 16_000);
            assertEquals(expectedTokens, processor.audioPlaceholderCount(processed),
                    "soft-token count for " + samples + " input samples");
        }
    }

    @Test
    void matchesPinnedTransformersAudioTokenCountsForNonRoundDurations() {
        var processor = new EmbeddingGemma2AudioProcessor(config());
        int[][] referenceCases = {
                {38_560, 60},   // 2.41 seconds
                {48_000, 75},   // 3.00 seconds
                {48_800, 76},   // 3.05 seconds
                {99_360, 155}   // 6.21 seconds
        };

        for (int[] referenceCase : referenceCases) {
            var processed = processor.process(new float[referenceCase[0]], 1, 16_000);
            assertEquals(referenceCase[1], processor.audioPlaceholderCount(processed),
                    "reference soft-token count for " + referenceCase[0] + " samples");
        }
    }

>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
}
