package tech.kayys.aljabr.models.qwen3asr.encoder;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.models.qwen3asr.Qwen3AsrConfig;

import static org.junit.jupiter.api.Assertions.*;

class Qwen3AsrAudioEncoderOutputHeadTest {
    @Test
    void appliesPostNormThenLinearGeluAndOutputProjection() {
        float[][] identity = {{1, 0}, {0, 1}};
        float[] zeros = {0, 0};
        var weights = new Qwen3AsrAudioEncoderOutputHead.Weights(
                new float[]{1, 1}, zeros,
                identity, zeros,
                identity, zeros);
        var head = new Qwen3AsrAudioEncoderOutputHead(2, 2, weights);

        float[][] input = {{1, -1}};
        float[][] output = head.apply(input);

        double normalized = 1.0 / Math.sqrt(1.0 + 1.0e-5);
        assertEquals(gelu(normalized), output[0][0], 2.0e-6);
        assertEquals(gelu(-normalized), output[0][1], 2.0e-6);
        assertArrayEquals(new float[]{1, -1}, input[0]);
    }

    @Test
    void factoryUsesConfiguredModelAndOutputDimensions() {
        var config = Qwen3AsrConfig.qwen3Asr17B().audio();
        float[][] first = new float[config.modelDimension()][config.modelDimension()];
        float[][] second = new float[config.outputDimension()][config.modelDimension()];
        var weights = new Qwen3AsrAudioEncoderOutputHead.Weights(
                new float[config.modelDimension()], new float[config.modelDimension()],
                first, new float[config.modelDimension()],
                second, new float[config.outputDimension()]);

        var head = Qwen3AsrAudioEncoderOutputHead.from(config, weights);
        float[][] output = head.apply(new float[][]{new float[config.modelDimension()]});
        assertEquals(1, output.length);
        assertEquals(2048, output[0].length);
    }

    @Test
    void rejectsInvalidCheckpointShapesAndNonFiniteInputs() {
        var invalidWeights = new Qwen3AsrAudioEncoderOutputHead.Weights(
                new float[2], new float[2],
                new float[][]{{1, 0}}, new float[2],
                new float[][]{{1, 0}, {0, 1}}, new float[2]);
        assertThrows(IllegalArgumentException.class,
                () -> new Qwen3AsrAudioEncoderOutputHead(2, 2, invalidWeights));

        var identity = new float[][]{{1, 0}, {0, 1}};
        var zeros = new float[]{0, 0};
        var head = new Qwen3AsrAudioEncoderOutputHead(2, 2,
                new Qwen3AsrAudioEncoderOutputHead.Weights(
                        new float[]{1, 1}, zeros, identity, zeros, identity, zeros));
        assertThrows(IllegalArgumentException.class,
                () -> head.apply(new float[][]{{Float.NaN, 0}}));
        assertThrows(IllegalArgumentException.class,
                () -> head.apply(new float[][]{{1}}));
    }

    private static double gelu(double value) {
        return value * 0.5 * (1.0 + erf(value / Math.sqrt(2.0)));
    }

    private static double erf(double x) {
        double sign = Math.copySign(1.0, x);
        double z = Math.abs(x);
        double t = 1.0 / (1.0 + 0.3275911 * z);
        double polynomial = (((((1.061405429 * t - 1.453152027) * t)
                + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
        return sign * (1.0 - polynomial * Math.exp(-z * z));
    }
}
