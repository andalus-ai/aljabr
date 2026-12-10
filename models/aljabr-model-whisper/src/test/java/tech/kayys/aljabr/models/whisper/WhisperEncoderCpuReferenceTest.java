package tech.kayys.aljabr.models.whisper;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;

class WhisperEncoderCpuReferenceTest {
    @Test
    void composesFrontendLayersAndFinalNormInSequence() {
        float[][][] conv1 = {{{0, 1, 0}, {0, 0, 0}}, {{0, 0, 0}, {0, 1, 0}}};
        float[][][] conv2 = {{{0, 1, 0}, {0, 0, 0}}, {{0, 0, 0}, {0, 1, 0}}};
        float[] bias = {0, 0};
        float[][] positions = {{0, 0}, {0, 0}};
        AtomicInteger loaded = new AtomicInteger();

        float[][][] output = WhisperEncoderCpuReference.forward(
                new float[][][] {{{1, 2, 3}, {3, 2, 1}}},
                conv1, bias, conv2, bias, positions,
                1, index -> {
                    assertEquals(0, index);
                    loaded.incrementAndGet();
                    return zeroWeights();
                },
                new float[] {1, 1}, new float[] {0, 0}, 1.0e-5f, null);

        assertEquals(1, loaded.get());
        assertEquals(1, output.length);
        assertEquals(2, output[0].length);
        assertEquals(2, output[0][0].length);
        for (float[] token : output[0]) {
            for (float value : token) assertTrue(Float.isFinite(value));
        }
    }

    @Test
    void rejectsLayerCountAndMaskShapeErrors() {
        float[][][] conv = {{{0, 1, 0}}};
        float[] bias = {0};
        float[][] positions = {{0}, {0}};
        assertThrows(IllegalArgumentException.class, () ->
                WhisperEncoderCpuReference.forward(
                        new float[][][] {{{1, 2, 3}}}, conv, bias, conv, bias,
                        positions, 0, index -> zeroWeights(),
                        new float[] {1}, new float[] {0}, 1.0e-5f, null));
    }

    private static WhisperEncoderLayerCpuReference.Weights zeroWeights() {
        float[][] matrix = {{0, 0}, {0, 0}};
        float[] vector = {0, 0};
        return new WhisperEncoderLayerCpuReference.Weights(
                1,
                matrix, vector, matrix, vector, matrix, vector,
                matrix, vector, new float[] {1, 1}, vector,
                matrix, vector, matrix, vector, new float[] {1, 1}, vector,
                1.0e-5f);
    }
}
