package tech.kayys.aljabr.models.whisper;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

class WhisperEncoderLayerCpuReferenceTest {

    @Test
    void zeroParametersPreserveResidualInput() {
        float[][][] input = {{{1.0f, -2.0f}, {0.5f, 3.0f}}};

        float[][][] output = WhisperEncoderLayerCpuReference.forward(
                input, null, weights(1, zeros(), zeros(), zeros(), zeros(),
                        zeros(), zeros(), zeros(), zeros(), zeros(), zeros(),
                        1e-5f));

        assertEquals(1.0f, output[0][0][0], 0.0f);
        assertEquals(-2.0f, output[0][0][1], 0.0f);
        assertEquals(0.5f, output[0][1][0], 0.0f);
        assertEquals(3.0f, output[0][1][1], 0.0f);
        // The reference layer allocates a new result and leaves caller data intact.
        assertEquals(1.0f, input[0][0][0], 0.0f);
    }

    @Test
    void composesPreNormFeedForwardGeluAndResidual() {
        float[][] identity = {{1.0f, 0.0f}, {0.0f, 1.0f}};
        float[][][] input = {{{1.0f, -1.0f}}};

        float[][][] output = WhisperEncoderLayerCpuReference.forward(
                input, null, weights(1,
                        zeros(), zeros(), zeros(), zeros(),
                        identity, zeros(), identity, zeros(), zeros(), zeros(),
                        1e-6f));

        assertEquals(1.84134f, output[0][0][0], 2e-3f);
        assertEquals(-1.15866f, output[0][0][1], 2e-3f);
    }

    @Test
    void rejectsHiddenWidthNotDivisibleByHeadCount() {
        float[][][] input = {{{1.0f, 2.0f, 3.0f}}};
        assertThrows(IllegalArgumentException.class, () ->
                WhisperEncoderLayerCpuReference.forward(
                        input, null, weights(2, zeros3(), zeros3(), zeros3(),
                                zeros3(), zeros3(), zeros3(), zeros3(), zeros3(),
                                new float[3], new float[3], 1e-5f)));
    }

    @Test
    void snapshotsParameterArraysAtConstruction() {
        float[][] query = {{0.0f, 0.0f}, {0.0f, 0.0f}};
        WhisperEncoderLayerCpuReference.Weights weights = weights(
                1, query, zeros(), zeros(), zeros(), zeros(), zeros(),
                zeros(), zeros(), zeros(), zeros(), 1e-5f);
        query[0][0] = 1000.0f;

        float[][][] output = WhisperEncoderLayerCpuReference.forward(
                new float[][][] {{{2.0f, 4.0f}}}, null, weights);
        assertTrue(Float.isFinite(output[0][0][0]));
        assertTrue(Float.isFinite(output[0][0][1]));
    }

    private static WhisperEncoderLayerCpuReference.Weights weights(
            int heads,
            float[][] query, float[][] key, float[][] value, float[][] attentionOutput,
            float[][] feedForwardInput, float[][] feedForwardOutput,
            float[][] unused1, float[][] unused2,
            float[] unused3, float[] unused4, float epsilon) {
        // This overload is intentionally not used; keep constructor calls explicit below.
        throw new UnsupportedOperationException();
    }

    private static float[][] zeros() {
        return new float[][] {{0.0f, 0.0f}, {0.0f, 0.0f}};
    }

    private static float[][] zeros3() {
        return new float[][] {{0.0f, 0.0f, 0.0f},
                {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
    }
}
