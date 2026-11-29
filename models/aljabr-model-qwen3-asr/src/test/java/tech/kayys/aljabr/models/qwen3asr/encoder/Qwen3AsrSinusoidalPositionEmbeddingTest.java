package tech.kayys.aljabr.models.qwen3asr.encoder;

import java.util.List;
import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.models.qwen3asr.Qwen3AsrConfig;
import static org.junit.jupiter.api.Assertions.*;

class Qwen3AsrSinusoidalPositionEmbeddingTest {
    @Test
    void matchesUpstreamSineThenCosineFormula() {
        var embedding = new Qwen3AsrSinusoidalPositionEmbedding(13, 4);
        float[][] p = embedding.positions(3);
        assertEquals(0.0f, p[0][0], 0.0f);
        assertEquals(1.0f, p[0][2], 0.0f);
        assertEquals((float) Math.sin(1.0), p[1][0], 1.0e-7f);
        assertEquals((float) Math.sin(0.0001), p[1][1], 1.0e-7f);
        assertEquals((float) Math.cos(1.0), p[1][2], 1.0e-7f);
        assertEquals((float) Math.cos(0.0001), p[1][3], 1.0e-7f);
    }

    @Test
    void derivesThirteenPositionsForThe17BConfiguration() {
        var embedding = Qwen3AsrSinusoidalPositionEmbedding.from(Qwen3AsrConfig.qwen3Asr17B().audio());
        assertEquals(13, embedding.length());
        assertEquals(1024, embedding.channels());
    }

    @Test
    void restartsPositionsForEveryIndependentChunk() {
        var embedding = new Qwen3AsrSinusoidalPositionEmbedding(13, 4);
        float[][] zeros = {{0, 0, 0, 0}, {0, 0, 0, 0}};
        List<float[][]> result = embedding.addToChunks(List.of(zeros, zeros));
        assertArrayEquals(result.get(0)[0], result.get(1)[0]);
        assertArrayEquals(result.get(0)[1], result.get(1)[1]);
        assertEquals((float) Math.sin(1.0), result.get(1)[1][0], 1.0e-7f);
    }

    @Test
    void preservesInputsAndDoesNotExposeTheInternalTable() {
        var embedding = new Qwen3AsrSinusoidalPositionEmbedding(13, 4);
        float[][] input = {{1, 2, 3, 4}};
        float[][] output = embedding.addToChunk(input);
        assertArrayEquals(new float[]{1, 2, 3, 4}, input[0]);
        output[0][0] = 99;
        assertEquals(0.0f, embedding.positions(1)[0][0], 0.0f);
    }

    @Test
    void rejectsInvalidShapesAndLengths() {
        assertThrows(IllegalArgumentException.class, () -> new Qwen3AsrSinusoidalPositionEmbedding(13, 3));
        assertThrows(IllegalArgumentException.class, () -> new Qwen3AsrSinusoidalPositionEmbedding(0, 4));
        var embedding = new Qwen3AsrSinusoidalPositionEmbedding(13, 4);
        assertThrows(IllegalArgumentException.class, () -> embedding.positions(14));
        assertThrows(IllegalArgumentException.class, () -> embedding.addToChunk(new float[][]{{1, 2}}));
        assertThrows(IllegalArgumentException.class, () -> embedding.addToChunks(List.of()));
    }
}
