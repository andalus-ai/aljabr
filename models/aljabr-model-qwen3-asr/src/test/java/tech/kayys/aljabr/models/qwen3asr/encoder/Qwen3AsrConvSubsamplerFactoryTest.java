package tech.kayys.aljabr.models.qwen3asr.encoder;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.LinkedHashMap;
import java.util.Map;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;
import tech.kayys.aljabr.models.qwen3asr.Qwen3AsrConfig.AudioEncoderConfig;

class Qwen3AsrConvSubsamplerFactoryTest {
    @Test
    void createsZeroCopySubsamplerWhoseWeightsOutliveSourceHandles() {
        CpuBackend backend = new CpuBackend();
        Map<String, Tensor> source = zeroWeights(backend);
        Qwen3AsrConvSubsampler subsampler = Qwen3AsrConvSubsamplerFactory.from(config(), source);
        Tensor input = TensorFactory.zeros(backend, 2, 1, 8, 16);
        Tensor output = null;
        try {
            source.values().forEach(Tensor::release);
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
    void rejectsMissingSubsamplerParameterWithoutLeakingEarlierRetains() {
        CpuBackend backend = new CpuBackend();
        Map<String, Tensor> source = zeroWeights(backend);
        source.remove("subsampler.conv3.bias").release();
        try {
            assertThrows(IllegalArgumentException.class,
                    () -> Qwen3AsrConvSubsamplerFactory.from(config(), source));
        } finally {
            source.values().forEach(Tensor::release);
            backend.close();
        }
    }

    private static AudioEncoderConfig config() {
        return new AudioEncoderConfig(8, 3, 1, 1, 1, 4, 2, 6, 8, 16, 2);
    }

    private static Map<String, Tensor> zeroWeights(CpuBackend backend) {
        Map<String, Tensor> tensors = new LinkedHashMap<>();
        tensors.put("subsampler.conv1.weight", TensorFactory.zeros(backend, 2, 1, 3, 3));
        tensors.put("subsampler.conv1.bias", TensorFactory.zeros(backend, 2));
        tensors.put("subsampler.conv2.weight", TensorFactory.zeros(backend, 2, 2, 3, 3));
        tensors.put("subsampler.conv2.bias", TensorFactory.zeros(backend, 2));
        tensors.put("subsampler.conv3.weight", TensorFactory.zeros(backend, 2, 2, 3, 3));
        tensors.put("subsampler.conv3.bias", TensorFactory.zeros(backend, 2));
        tensors.put("subsampler.projection.weight", TensorFactory.zeros(backend, 3, 2));
        return tensors;
    }
}
