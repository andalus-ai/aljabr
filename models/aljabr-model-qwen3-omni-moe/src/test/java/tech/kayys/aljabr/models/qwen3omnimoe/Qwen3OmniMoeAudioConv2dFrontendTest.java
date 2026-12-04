package tech.kayys.aljabr.models.qwen3omnimoe;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

import static org.junit.jupiter.api.Assertions.*;

class Qwen3OmniMoeAudioConv2dFrontendTest {
    private static Qwen3OmniMoeConfig.AudioEncoderConfig config() {
        return new Qwen3OmniMoeConfig.AudioEncoderConfig(
                8, 1, 2, 16, 8, 12, 2, 500,
                8, 32, 1500, 0.0);
    }

    @Test
    void appliesThreeBackendConvolutionsAndProjectsChannelFrequencyAxis() {
        CpuBackend backend = new CpuBackend();
        var frontend = new Qwen3OmniMoeAudioConv2dFrontend(config(), weights(backend));
        float[] mel = new float[2 * 1 * 8 * 16];
        for (int i = 0; i < mel.length; i++) mel[i] = (float) Math.sin(i * 0.07);

        try (Tensor input = TensorFactory.of(mel, backend, 2, 1, 8, 16);
             Tensor output = frontend.compute(input)) {
            assertArrayEquals(new long[]{2, 2, 8}, output.shape().dims());
            for (float value : output.toFloatArray()) assertTrue(Float.isFinite(value));
        } finally {
            frontend.close();
            backend.close();
        }
    }

    @Test
    void factoryRetainsCheckpointStorageWithoutCopyingPayloads() {
        CpuBackend backend = new CpuBackend();
        var parameters = parameterMap(backend);
        var frontend = Qwen3OmniMoeAudioConv2dFrontendFactory.from(config(), parameters);
        parameters.values().forEach(Tensor::release);

        try (Tensor input = TensorFactory.zeros(backend, 1, 1, 8, 16);
             Tensor output = frontend.compute(input)) {
            assertArrayEquals(new long[]{1, 2, 8}, output.shape().dims());
        } finally {
            frontend.close();
            backend.close();
        }
    }

    @Test
    void supportsShortPaddedChunkGeometry() {
        CpuBackend backend = new CpuBackend();
        var frontend = new Qwen3OmniMoeAudioConv2dFrontend(config(), weights(backend));
        try (Tensor input = TensorFactory.of(new float[8 * 7], backend, 1, 1, 8, 7);
             Tensor output = frontend.compute(input)) {
            assertArrayEquals(new long[]{1, 1, 8}, output.shape().dims());
        } finally {
            frontend.close();
            backend.close();
        }
    }

    @Test
    void rejectsIncorrectInputMelGeometry() {
        CpuBackend backend = new CpuBackend();
        var frontend = new Qwen3OmniMoeAudioConv2dFrontend(config(), weights(backend));
        try (Tensor wrong = TensorFactory.zeros(backend, 1, 1, 7, 16)) {
            assertThrows(IllegalArgumentException.class, () -> frontend.compute(wrong));
        } finally {
            frontend.close();
            backend.close();
        }
    }

    @Test
    void rejectsIncorrectCheckpointProjectionShape() {
        CpuBackend backend = new CpuBackend();
        var good = weights(backend);
        good.projectionWeight().release();
        Tensor wrongProjection = TensorFactory.zeros(backend, 8, 3);
        var bad = new Qwen3OmniMoeAudioConv2dFrontend.Weights(
                good.conv1Weight(), good.conv1Bias(),
                good.conv2Weight(), good.conv2Bias(),
                good.conv3Weight(), good.conv3Bias(), wrongProjection);
        assertThrows(IllegalArgumentException.class,
                () -> new Qwen3OmniMoeAudioConv2dFrontend(config(), bad));
        good.conv1Weight().release();
        good.conv1Bias().release();
        good.conv2Weight().release();
        good.conv2Bias().release();
        good.conv3Weight().release();
        good.conv3Bias().release();
        wrongProjection.release();
        backend.close();
    }

    private static java.util.Map<String, Tensor> parameterMap(CpuBackend backend) {
        var weights = weights(backend);
        var result = new java.util.LinkedHashMap<String, Tensor>();
        result.put("audio.conv1.weight", weights.conv1Weight());
        result.put("audio.conv1.bias", weights.conv1Bias());
        result.put("audio.conv2.weight", weights.conv2Weight());
        result.put("audio.conv2.bias", weights.conv2Bias());
        result.put("audio.conv3.weight", weights.conv3Weight());
        result.put("audio.conv3.bias", weights.conv3Bias());
        result.put("audio.projection.weight", weights.projectionWeight());
        return result;
    }

    private static Qwen3OmniMoeAudioConv2dFrontend.Weights weights(CpuBackend backend) {
        return new Qwen3OmniMoeAudioConv2dFrontend.Weights(
                TensorFactory.zeros(backend, 2, 1, 3, 3),
                TensorFactory.zeros(backend, 2),
                TensorFactory.zeros(backend, 2, 2, 3, 3),
                TensorFactory.zeros(backend, 2),
                TensorFactory.zeros(backend, 2, 2, 3, 3),
                TensorFactory.zeros(backend, 2),
                TensorFactory.zeros(backend, 8, 2));
    }
}
