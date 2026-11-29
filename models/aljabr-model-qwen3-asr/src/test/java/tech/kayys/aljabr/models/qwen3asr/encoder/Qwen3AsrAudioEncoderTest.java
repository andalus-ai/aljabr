package tech.kayys.aljabr.models.qwen3asr.encoder;

import java.util.List;
import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.models.qwen3asr.Qwen3AsrConfig;

import static org.junit.jupiter.api.Assertions.*;

class Qwen3AsrAudioEncoderTest {
    @Test
    void padsPartialChunkTrimsInvalidTokensAndPreservesWindowBoundaries() {
        var config = new Qwen3AsrConfig.AudioEncoderConfig(
                8, 4, 1, 1, 1, 4, 1, 2, 1, 2, 500);
        var positions = new Qwen3AsrSinusoidalPositionEmbedding(1, 4);
        var encoder = new Qwen3AsrAudioEncoder(config,
                convolution(config), positions, List.of(layer()), states -> {
                    float[][] result = new float[states.length][2];
                    for (int i = 0; i < states.length; i++) {
                        result[i][0] = states[i][0];
                        result[i][1] = states[i][1];
                    }
                    return result;
                });

        float[][] mel = new float[8][4];
        var output = encoder.compute(mel, 3);

        assertEquals(2, output.hiddenStates().length);
        assertEquals(2, output.hiddenStates()[0].length);
        assertArrayEquals(new int[]{0, 1, 2}, output.cumulativeSequenceLengths());
        assertArrayEquals(new int[]{1, 1}, output.validChunkTokenCounts());
    }

    @Test
    void rejectsUnpaddedFrameGeometryAndInvalidValidLength() {
        var config = new Qwen3AsrConfig.AudioEncoderConfig(
                8, 4, 1, 1, 1, 4, 1, 2, 1, 2, 500);
        var encoder = new Qwen3AsrAudioEncoder(config, convolution(config),
                new Qwen3AsrSinusoidalPositionEmbedding(1, 4), List.of(layer()),
                states -> new float[states.length][2]);

        assertThrows(IllegalArgumentException.class,
                () -> encoder.compute(new float[8][3], 3));
        assertThrows(IllegalArgumentException.class,
                () -> encoder.compute(new float[8][4], 5));
    }

    private static Qwen3AsrConv2dFrontend convolution(
            Qwen3AsrConfig.AudioEncoderConfig config) {
        var first = new Qwen3AsrConv2dFrontend.Conv2dWeights(kernel(), new float[]{0});
        var second = new Qwen3AsrConv2dFrontend.Conv2dWeights(kernel(), new float[]{0});
        var third = new Qwen3AsrConv2dFrontend.Conv2dWeights(kernel(), new float[]{0});
        return Qwen3AsrConv2dFrontend.from(config,
                new Qwen3AsrConv2dFrontend.Weights(first, second, third,
                        new float[][]{{0}, {0}, {0}, {0}}));
    }

    private static float[][][][] kernel() {
        return new float[][][][]{{{{0, 0, 0}, {0, 0, 0}, {0, 0, 0}}}};
    }

    private static Qwen3AsrAudioEncoderLayer layer() {
        float[][] identity = {
                {1, 0, 0, 0}, {0, 1, 0, 0},
                {0, 0, 1, 0}, {0, 0, 0, 1}};
        float[] scale = {1, 1, 1, 1};
        float[] bias = {0, 0, 0, 0};
        var weights = new Qwen3AsrAudioEncoderLayer.Weights(
                scale, bias,
                identity, bias, identity, bias, identity, bias,
                identity, bias,
                scale, bias,
                identity, bias, identity, bias,
                1.0e-5);
        return new Qwen3AsrAudioEncoderLayer(4, 1, 4, weights);
    }
}
