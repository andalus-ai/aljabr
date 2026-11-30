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
                input, null, zeroWeights(1, 2, 2));

        assertEquals(1.0f, output[0][0][0], 0.0f);
        assertEquals(-2.0f, output[0][0][1], 0.0f);
        assertEquals(0.5f, output[0][1][0], 0.0f);
        assertEquals(3.0f, output[0][1][1], 0.0f);
        assertEquals(1.0f, input[0][0][0], 0.0f);
    }

    @Test
    void composesPreNormFeedForwardGeluAndResidual() {
        float[][] identity = {{1.0f, 0.0f}, {0.0f, 1.0f}};
        float[] normWeight = {1.0f, 1.0f};
        float[] normBias = {0.0f, 0.0f};
        float[][][] input = {{{1.0f, -1.0f}}};

        WhisperEncoderLayerCpuReference.Weights weights =
                new WhisperEncoderLayerCpuReference.Weights(
                        1,
                        zeros(2), new float[2],
                        zeros(2), new float[2],
                        zeros(2), new float[2],
                        zeros(2), new float[2],
                        normWeight, normBias,
                        identity, new float[2],
                        identity, new float[2],
                        normWeight, normBias,
                        1e-6f);

        float[][][] output = WhisperEncoderLayerCpuReference.forward(input, null, weights);

        assertEquals(1.84134f, output[0][0][0], 2e-3f);
        assertEquals(-1.15866f, output[0][0][1], 2e-3f);
    }

    @Test
    void rejectsHiddenWidthNotDivisibleByHeadCount() {
        float[][][] input = {{{1.0f, 2.0f, 3.0f}}};
        assertThrows(IllegalArgumentException.class, () ->
                WhisperEncoderLayerCpuReference.forward(
                        input, null, zeroWeights(2, 3, 3)));
    }

    @Test
    void snapshotsParameterArraysAtConstruction() {
        float[][] query = {{1.0f, 0.0f}, {0.0f, 1.0f}};
        float[][] identity = {{1.0f, 0.0f}, {0.0f, 1.0f}};
        float[] normWeight = {1.0f, 1.0f};
        WhisperEncoderLayerCpuReference.Weights weights =
                new WhisperEncoderLayerCpuReference.Weights(
                        1,
                        query, new float[2],
                        identity, new float[2],
                        identity, new float[2],
                        identity, new float[2],
                        normWeight, new float[2],
                        zeros(2), new float[2],
                        zeros(2), new float[2],
                        normWeight, new float[2],
                        1e-5f);
        query[0][0] = -1.0f;
        query[1][1] = -1.0f;

        float[][][] output = WhisperEncoderLayerCpuReference.forward(
                new float[][][] {{{1.0f, -1.0f}, {-1.0f, 1.0f}}}, null, weights);
        assertTrue(Float.isFinite(output[0][0][0]));
        assertTrue(output[0][0][0] > 0.5f);
    }

    private static WhisperEncoderLayerCpuReference.Weights zeroWeights(
            int heads, int hidden, int intermediate) {
        float[][] projection = zeros(hidden);
        float[][] feedForwardIn = new float[intermediate][hidden];
        float[][] feedForwardOut = new float[hidden][intermediate];
        return new WhisperEncoderLayerCpuReference.Weights(
                heads,
                projection, new float[hidden],
                projection, new float[hidden],
                projection, new float[hidden],
                projection, new float[hidden],
                new float[hidden], new float[hidden],
                feedForwardIn, new float[intermediate],
                feedForwardOut, new float[hidden],
                new float[hidden], new float[hidden],
                1e-5f);
    }

    private static float[][] zeros(int width) {
        return new float[width][width];
    }
}
