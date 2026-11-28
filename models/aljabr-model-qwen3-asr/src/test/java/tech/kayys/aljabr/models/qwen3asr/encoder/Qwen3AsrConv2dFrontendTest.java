package tech.kayys.aljabr.models.qwen3asr.encoder;

import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class Qwen3AsrConv2dFrontendTest {
    @Test
    void appliesThreeStrideTwoConvolutionsAndProjection() {
        var frontend = new Qwen3AsrConv2dFrontend(8, 2, weights());
        float[][] mel = new float[8][16];
        for (int f = 0; f < mel.length; f++) {
            for (int t = 0; t < mel[f].length; t++) mel[f][t] = (f + t) / 24.0f;
        }

        float[][] output = frontend.compute(mel);

        assertEquals(2, output.length); // 16 -> 8 -> 4 -> 2
        assertEquals(2, output[0].length);
        for (float[] token : output) for (float value : token) assertTrue(Float.isFinite(value));
    }

    @Test
    void rejectsRaggedAndNonFiniteMelInput() {
        var frontend = new Qwen3AsrConv2dFrontend(2, 1, tinyWeights());
        assertThrows(IllegalArgumentException.class,
                () -> frontend.compute(new float[][]{{1, 2}, {1}}));
        assertThrows(IllegalArgumentException.class,
                () -> frontend.compute(new float[][]{{Float.NaN}, {0}}));
    }

    @Test
    void rejectsMismatchedProjectionShape() {
        assertThrows(IllegalArgumentException.class,
                () -> new Qwen3AsrConv2dFrontend(2, 1,
                        new Qwen3AsrConv2dFrontend.Weights(
                                conv(1, 1), conv(1, 1), conv(1, 1),
                                new float[][]{{0}})));
    }

    private static Qwen3AsrConv2dFrontend.Weights weights() {
        return new Qwen3AsrConv2dFrontend.Weights(
                conv(1, 1), conv(1, 1), conv(1, 1),
                new float[][]{{1, 0}, {0, 1}});
    }

    private static Qwen3AsrConv2dFrontend.Weights tinyWeights() {
        return new Qwen3AsrConv2dFrontend.Weights(
                conv(1, 1), conv(1, 1), conv(1, 1),
                new float[][]{{1}});
    }

    private static Qwen3AsrConv2dFrontend.Conv2dWeights conv(int out, int in) {
        float[][][][] kernel = new float[out][in][3][3];
        for (int o = 0; o < out; o++) for (int i = 0; i < in; i++) {
            kernel[o][i][1][1] = 0.25f;
        }
        return new Qwen3AsrConv2dFrontend.Conv2dWeights(kernel, new float[out]);
    }
}
