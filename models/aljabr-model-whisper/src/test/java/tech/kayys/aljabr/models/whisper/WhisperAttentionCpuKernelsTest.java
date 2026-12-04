package tech.kayys.aljabr.models.whisper;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

class WhisperAttentionCpuKernelsTest {

    @Test
    void attendsToVisibleKeysAndNormalizesProbabilities() {
        float[][][][] query = {{{{1.0f, 0.0f}}}};
        float[][][][] key = {{{{1.0f, 0.0f}, {0.0f, 1.0f}}}};
        float[][][][] value = {{{{2.0f, 4.0f}, {6.0f, 8.0f}}}};

        float[][][][] output = WhisperAttentionCpuKernels.scaledDotProductAttention(
                query, key, value, null);

        double p0 = Math.exp(1.0 / Math.sqrt(2.0));
        double p1 = 1.0;
        double expectedFirst = (p0 * 2.0 + p1 * 6.0) / (p0 + p1);
        double expectedSecond = (p0 * 4.0 + p1 * 8.0) / (p0 + p1);
        assertEquals(expectedFirst, output[0][0][0][0], 1e-5);
        assertEquals(expectedSecond, output[0][0][0][1], 1e-5);
    }

    @Test
    void keyMaskExcludesInvisiblePositions() {
        float[][][][] query = {{{{1.0f}}}};
        float[][][][] key = {{{{1.0f}, {1.0f}}}};
        float[][][][] value = {{{{3.0f}, {99.0f}}}};

        float[][][][] output = WhisperAttentionCpuKernels.scaledDotProductAttention(
                query, key, value, new boolean[][] {{true, false}});

        assertEquals(3.0f, output[0][0][0][0], 1e-6);
    }

    @Test
    void fullyMaskedRowsReturnZeros() {
        float[][][][] query = {{{{1.0f, 2.0f}}}};
        float[][][][] key = {{{{3.0f, 4.0f}}}};
        float[][][][] value = {{{{5.0f, 6.0f}}}};

        float[][][][] output = WhisperAttentionCpuKernels.scaledDotProductAttention(
                query, key, value, new boolean[][] {{false}});

        assertEquals(0.0f, output[0][0][0][0], 0.0);
        assertEquals(0.0f, output[0][0][0][1], 0.0);
    }

    @Test
    void supportsIndependentHeads() {
        float[][][][] query = {{{{1.0f}}, {{1.0f}}}};
        float[][][][] key = {{{{1.0f}}, {{1.0f}}}};
        float[][][][] value = {{{{2.0f}}, {{7.0f}}}};

        float[][][][] output = WhisperAttentionCpuKernels.scaledDotProductAttention(
                query, key, value, null);

        assertEquals(2.0f, output[0][0][0][0], 1e-6);
        assertEquals(7.0f, output[0][1][0][0], 1e-6);
    }

    @Test
    void rejectsMismatchedKeyAndValueSequenceLengths() {
        assertThrows(IllegalArgumentException.class, () ->
                WhisperAttentionCpuKernels.scaledDotProductAttention(
                        new float[][][][] {{{{1.0f}}}},
                        new float[][][][] {{{{1.0f}}}},
                        new float[][][][] {{{{1.0f}, {2.0f}}}},
                        null));
    }
}
