package tech.kayys.aljabr.models.qwen3asr.encoder;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;
import tech.kayys.aljabr.models.qwen3asr.Qwen3AsrConfig.AudioEncoderConfig;

class Qwen3AsrConvSubsamplerTest {
    @Test
    void downsamplesAndProjectsIndependentMelChunks() {
        CpuBackend backend = new CpuBackend();
        AudioEncoderConfig config = config();
        Qwen3AsrConvSubsampler subsampler = new Qwen3AsrConvSubsampler(config, zeroWeights(backend));
        Tensor input = TensorFactory.of(new float[2 * 8 * 16], backend, 2, 1, 8, 16);
        Tensor output = null;
        try {
            output = subsampler.compute(input);
            assertArrayEquals(new long[]{2, 2, 3}, output.shape().dims());
            assertArrayEquals(new float[12], output.toFloatArray(), 0f);
        } finally {
            if (output != null) output.release();
            input.release();
            subsampler.close();
            backend.close();
        }
    }

    @Test
    void rejectsMelChunksWithUnexpectedGeometry() {
        CpuBackend backend = new CpuBackend();
        Qwen3AsrConvSubsampler subsampler = new Qwen3AsrConvSubsampler(config(), zeroWeights(backend));
        Tensor invalid = TensorFactory.of(new float[8 * 15], backend, 1, 1, 8, 15);
        try {
            assertThrows(IllegalArgumentException.class, () -> subsampler.compute(invalid));
        } finally {
            invalid.release();
            subsampler.close();
            backend.close();
        }
    }

    @Test
    void computesTheThreeStageConvolutionExtentByCeilHalving() {
        assertEquals(13, Qwen3AsrConvSubsampler.downsampleDimension(100));
        assertEquals(16, Qwen3AsrConvSubsampler.downsampleDimension(128));
        assertEquals(1, Qwen3AsrConvSubsampler.downsampleDimension(1));
    }

    private static AudioEncoderConfig config() {
        return new AudioEncoderConfig(8, 3, 1, 1, 1, 4, 2, 6, 8, 16, 2);
    }

    private static Qwen3AsrConvSubsampler.Weights zeroWeights(CpuBackend backend) {
        return new Qwen3AsrConvSubsampler.Weights(
                TensorFactory.zeros(backend, 2, 1, 3, 3),
                TensorFactory.zeros(backend, 2),
                TensorFactory.zeros(backend, 2, 2, 3, 3),
                TensorFactory.zeros(backend, 2),
                TensorFactory.zeros(backend, 2, 2, 3, 3),
                TensorFactory.zeros(backend, 2),
                TensorFactory.zeros(backend, 3, 2));
    }
}
