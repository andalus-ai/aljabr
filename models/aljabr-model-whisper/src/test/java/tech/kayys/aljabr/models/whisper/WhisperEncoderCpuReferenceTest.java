package tech.kayys.aljabr.models.whisper;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.List;
import org.junit.jupiter.api.Test;

class WhisperEncoderCpuReferenceTest {
    @Test
    void composesConvolutionalFrontendPositionsAndEncoderLayers() {
        float[][][] conv1 = new float[2][1][3];
        conv1[0][0][1] = 1.0f;
        conv1[1][0][1] = 0.5f;
        float[][][] conv2 = new float[2][2][3];
        conv2[0][0][1] = 1.0f;
        conv2[1][1][1] = 1.0f;
        float[][] positions = {{0.25f, 0.5f}, {0.75f, 1.0f}};
        WhisperEncoderCpuReference.Weights frontend = new WhisperEncoderCpuReference.Weights(
                conv1, new float[2], conv2, new float[2], positions);

        WhisperEncoderLayerCpuReference.Weights layer = zeroLayer();
        float[][][] mel = {{{1.0f, 2.0f, 3.0f, 4.0f}}};
        float[][][] encoded = WhisperEncoderCpuReference.forward(
                mel, null, frontend, List.of(layer));

        assertEquals(1, encoded.length);
        assertEquals(2, encoded[0].length); // stride-2 convolution halves four frames
        assertEquals(2, encoded[0][0].length);
        assertEquals((float) gelu(1.0) + 0.25f, encoded[0][0][0], 1.0e-5f);
        assertEquals((float) gelu(0.5) + 0.5f, encoded[0][0][1], 1.0e-5f);
        assertEquals((float) gelu(3.0) + 0.75f, encoded[0][1][0], 1.0e-5f);
        assertEquals((float) gelu(1.5) + 1.0f, encoded[0][1][1], 1.0e-5f);
        assertEquals(1.0f, mel[0][0][0]); // frontend does not mutate input
    }

    @Test
    void rejectsPositionalEmbeddingThatDoesNotCoverConvolvedSequence() {
        float[][][] conv1 = {{{0.0f, 1.0f, 0.0f}}};
        float[][][] conv2 = {{{0.0f, 1.0f, 0.0f}}};
        WhisperEncoderCpuReference.Weights frontend = new WhisperEncoderCpuReference.Weights(
                conv1, new float[1], conv2, new float[1], new float[][]{{0.0f}});
        assertThrows(IllegalArgumentException.class, () ->
                WhisperEncoderCpuReference.forward(
                        new float[][][]{{{1.0f, 2.0f, 3.0f, 4.0f}}}, null,
                        frontend, List.of(zeroLayer())));
    }

    private static WhisperEncoderLayerCpuReference.Weights zeroLayer() {
        float[][] zero2 = new float[2][2];
        float[][] oneByTwo = new float[1][2];
        float[][] twoByOne = new float[2][1];
        return new WhisperEncoderLayerCpuReference.Weights(
                1,
                zero2, new float[2],
                zero2, new float[2],
                zero2, new float[2],
                zero2, new float[2],
                new float[]{1.0f, 1.0f}, new float[2],
                oneByTwo, new float[1],
                twoByOne, new float[2],
                new float[]{1.0f, 1.0f}, new float[2],
                1.0e-5f);
    }

    private static double gelu(double x) {
        return 0.5 * x * (1.0 + erf(x / Math.sqrt(2.0)));
    }

    // Matches the reference kernel's Abramowitz-Stegun approximation.
    private static double erf(double value) {
        double sign = Math.copySign(1.0, value);
        double x = Math.abs(value);
        double t = 1.0 / (1.0 + 0.3275911 * x);
        double polynomial = (((((1.061405429 * t - 1.453152027) * t)
                + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
        return sign * (1.0 - polynomial * Math.exp(-x * x));
    }
}
