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

    @Test
    void tensorSubsamplerMatchesScalarReferenceForSmallCheckpoint() {
        CpuBackend backend = new CpuBackend();
        AudioEncoderConfig config = config();
        float[][][][] conv1 = kernel(2, 1);
        conv1[0][0][1][1] = 0.7f;
        conv1[1][0][1][1] = -0.4f;
        float[][][][] conv2 = kernel(2, 2);
        conv2[0][0][1][1] = 0.8f;
        conv2[0][1][1][1] = 0.1f;
        conv2[1][0][1][1] = -0.2f;
        conv2[1][1][1][1] = 0.9f;
        float[][][][] conv3 = kernel(2, 2);
        conv3[0][0][1][1] = 0.6f;
        conv3[0][1][1][1] = -0.1f;
        conv3[1][0][1][1] = 0.15f;
        conv3[1][1][1][1] = 0.75f;
        float[] bias1 = {0.1f, -0.1f};
        float[] bias2 = {0.02f, -0.03f};
        float[] bias3 = {0.04f, 0.01f};
        float[][] projection = {{0.1f, 0.2f}, {-0.3f, 0.4f}, {0.5f, -0.6f}};

        Map<String, Tensor> source = new LinkedHashMap<>();
        source.put("subsampler.conv1.weight", tensor(backend, flatten(conv1), 2, 1, 3, 3));
        source.put("subsampler.conv1.bias", TensorFactory.of(bias1, backend, 2));
        source.put("subsampler.conv2.weight", tensor(backend, flatten(conv2), 2, 2, 3, 3));
        source.put("subsampler.conv2.bias", TensorFactory.of(bias2, backend, 2));
        source.put("subsampler.conv3.weight", tensor(backend, flatten(conv3), 2, 2, 3, 3));
        source.put("subsampler.conv3.bias", TensorFactory.of(bias3, backend, 2));
        source.put("subsampler.projection.weight", tensor(backend, flatten(projection), 3, 2));

        float[][] mel = new float[8][16];
        float[] inputData = new float[8 * 16];
        for (int f = 0; f < 8; f++) {
            for (int t = 0; t < 16; t++) {
                float value = (float) Math.sin((f * 16 + t) * 0.13);
                mel[f][t] = value;
                inputData[f * 16 + t] = value;
            }
        }
        Tensor input = TensorFactory.of(inputData, backend, 1, 1, 8, 16);
        Qwen3AsrConvSubsampler subsampler = Qwen3AsrConvSubsamplerFactory.from(config, source);
        Tensor actual = null;
        try {
            Qwen3AsrConv2dFrontend reference = Qwen3AsrConv2dFrontend.from(config,
                    new Qwen3AsrConv2dFrontend.Weights(
                            new Qwen3AsrConv2dFrontend.Conv2dWeights(conv1, bias1),
                            new Qwen3AsrConv2dFrontend.Conv2dWeights(conv2, bias2),
                            new Qwen3AsrConv2dFrontend.Conv2dWeights(conv3, bias3),
                            projection));
            float[][] expected = reference.compute(mel);
            actual = subsampler.compute(input);
            float[] actualValues = actual.toFloatArray();
            for (int t = 0; t < expected.length; t++) {
                for (int d = 0; d < expected[t].length; d++) {
                    org.junit.jupiter.api.Assertions.assertEquals(
                            expected[t][d], actualValues[t * expected[t].length + d], 2.0e-4f);
                }
            }
        } finally {
            if (actual != null) actual.release();
            input.release();
            subsampler.close();
            source.values().forEach(Tensor::release);
            backend.close();
        }
    }

    private static float[][][][] kernel(int outputChannels, int inputChannels) {
        return new float[outputChannels][inputChannels][3][3];
    }

    private static Tensor tensor(CpuBackend backend, float[] data, long... shape) {
        return TensorFactory.of(data, backend, shape);
    }

    private static float[] flatten(float[][][][] values) {
        int count = 0;
        for (float[][][] output : values)
            for (float[][] input : output)
                for (float[] row : input) count += row.length;
        float[] result = new float[count];
        int offset = 0;
        for (float[][][] output : values)
            for (float[][] input : output)
                for (float[] row : input) {
                    System.arraycopy(row, 0, result, offset, row.length);
                    offset += row.length;
                }
        return result;
    }

    private static float[] flatten(float[][] values) {
        float[] result = new float[values.length * values[0].length];
        int offset = 0;
        for (float[] row : values) {
            System.arraycopy(row, 0, result, offset, row.length);
            offset += row.length;
        }
        return result;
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
