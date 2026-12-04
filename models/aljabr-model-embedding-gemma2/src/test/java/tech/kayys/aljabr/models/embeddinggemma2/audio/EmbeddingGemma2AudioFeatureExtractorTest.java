package tech.kayys.aljabr.models.embeddinggemma2.audio;

import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class EmbeddingGemma2AudioFeatureExtractorTest {
    private final EmbeddingGemma2AudioFeatureExtractor extractor =
            EmbeddingGemma2AudioFeatureExtractor.publishedDefaults();

    @Test
    void extractsPublishedFeatureShapeAndFiniteLogMelValues() {
        float[] waveform = new float[16_000];
        for (int i = 0; i < waveform.length; i++) {
            waveform[i] = (float) (0.2 * Math.sin(2.0 * Math.PI * 440.0 * i / 16_000));
        }
        var result = extractor.extract(waveform, 16_000);
        assertEquals(128, result.inputFeatures()[0].length);
        assertEquals(result.inputFeatures().length, result.inputFeaturesMask().length);
        for (float[] frame : result.inputFeatures()) {
            for (float value : frame) assertTrue(Float.isFinite(value));
        }
        assertTrue(result.inputFeaturesMask()[result.inputFeaturesMask().length - 1]);
    }

    @Test
<<<<<<< HEAD
=======
    void matchesIndependentImpulseSpectrumFixture() {
        // Double-precision reference values from an independent RFFT + HTK
        // triangular-filter calculation (512 FFT, 320 periodic-Hann window,
        // 128 unnormalized HTK filters, natural log with 1e-3 floor).
        // The impulse is centered in frame 2, so its window coefficient is 1.
        float[] waveform = new float[640];
        waveform[320] = 1.0f;

        float[][] features = extractor.extract(waveform, 16_000).inputFeatures();
        assertEquals(-6.9077553f, features[2][0], 1e-5f);
        assertEquals(-0.2652585f, features[2][1], 1e-5f);
        assertEquals(-1.4482024f, features[2][2], 1e-5f);
        assertEquals(-1.1619695f, features[2][10], 1e-5f);
        assertEquals(-0.2147912f, features[2][32], 1e-5f);
        assertEquals(0.3984295f, features[2][64], 1e-5f);
        assertEquals(1.0670677f, features[2][96], 1e-5f);
        assertEquals(1.6698229f, features[2][127], 1e-5f);
    }

    @Test
    void followsReferenceSemicausalFrameMaskAtDurationBoundaries() {
        // Hugging Face Gemma4AudioFeatureExtractor pads to a 128-sample
        // multiple, prepends frameLength/2 zeros, unfolds frameLength+1
        // samples, and marks a frame valid from its final unfold sample.
        // At 641 samples, frame 3 ends on the 641st real sample and is valid.
        assertFrameMask(160, new boolean[]{false});
        assertFrameMask(161, new boolean[]{true});
        assertFrameMask(640, new boolean[]{true, true, true});
        assertFrameMask(641, new boolean[]{true, true, true, true});
        assertFrameMask(1_280, new boolean[]{true, true, true, true, true, true, true});
        assertFrameMask(1_600, new boolean[]{
                true, true, true, true, true, true, true, true, true, false
        });
    }

    private void assertFrameMask(int sampleCount, boolean[] expectedMask) {
        var result = extractor.extract(new float[sampleCount], 16_000);
        assertArrayEquals(expectedMask, result.inputFeaturesMask(), "sampleCount=" + sampleCount);
        float[][] features = result.inputFeatures();
        for (int frame = 0; frame < expectedMask.length; frame++) {
            if (!expectedMask[frame]) {
                for (float value : features[frame]) {
                    assertEquals(0.0f, value, "invalid frame must be zeroed");
                }
            }
        }
    }

    @Test
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    void silenceProducesLogMelFloorAndNoNonFiniteValues() {
        var result = extractor.extract(new float[16_000], 16_000);
        float expected = (float) Math.log(0.001);
        for (float[] frame : result.inputFeatures()) {
            for (float value : frame) assertEquals(expected, value, 1e-6f);
        }
    }

    @Test
    void rejectsWrongSampleRateInsteadOfSilentlyMislabelingAudio() {
        assertThrows(IllegalArgumentException.class,
                () -> extractor.extract(new float[1_600], 8_000));
    }

    @Test
    void rejectsNonFiniteWaveformSamples() {
        float[] waveform = new float[1_000];
        waveform[12] = Float.NaN;
        assertThrows(IllegalArgumentException.class,
                () -> extractor.extract(waveform, 16_000));
    }

    @Test
    void returnsDefensiveCopies() {
        var result = extractor.extract(new float[1_000], 16_000);
        float[][] first = result.inputFeatures();
        first[0][0] = 12345f;
        assertNotEquals(12345f, result.inputFeatures()[0][0]);
        boolean[] mask = result.inputFeaturesMask();
        mask[0] = !mask[0];
        assertNotEquals(mask[0], result.inputFeaturesMask()[0]);
    }
}
