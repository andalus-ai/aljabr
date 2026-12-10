package tech.kayys.aljabr.safetensor.whisper;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

class WhisperSafetensorEncoderMaterializerTest {
    @Test
    void reshapesSafetensorRowMajorMatrixWithoutReordering() {
        float[][] matrix = WhisperSafetensorEncoderMaterializer.reshapeMatrix(
                new float[]{1, 2, 3, 4, 5, 6}, 2, 3);
        assertArrayEquals(new float[]{1, 2, 3}, matrix[0]);
        assertArrayEquals(new float[]{4, 5, 6}, matrix[1]);
    }

    @Test
    void rejectsMatrixShapeThatDoesNotMatchFlatPayload() {
        assertThrows(IllegalArgumentException.class, () ->
                WhisperSafetensorEncoderMaterializer.reshapeMatrix(
                        new float[]{1, 2, 3}, 2, 2));
    }

    @Test
    void enforcesPositiveMaterializationBudget() {
        assertThrows(IllegalArgumentException.class,
                () -> new WhisperSafetensorEncoderMaterializer(0));
        assertEquals(WhisperSafetensorEncoderMaterializer.DEFAULT_MAX_MATERIALIZED_BYTES,
                new WhisperSafetensorEncoderMaterializer().maxMaterializedBytesForTesting());
    }
}
