package tech.kayys.aljabr.backend.cpu;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

class FlashAttentionCpuTest {

    @Test
    void rankTwoAttentionComputesOutputAcrossQueryBlocks() {
        CpuBackend backend = new CpuBackend();
        Tensor query = TensorFactory.of(new float[130], backend, 65, 2);
        Tensor key = TensorFactory.of(new float[130], backend, 65, 2);
        float[] values = new float[130];
        for (int i = 0; i < values.length; i++) {
            values[i] = i;
        }
        Tensor value = TensorFactory.of(values, backend, 65, 2);
        Tensor output = null;
        try {
            output = backend.attention(query, key, value);
            float[] expected = new float[130];
            double sum0 = 0d;
            double sum1 = 0d;
            for (int i = 0; i < 65; i++) {
                sum0 += values[i * 2];
                sum1 += values[i * 2 + 1];
            }
            for (int i = 0; i < 65; i++) {
                expected[i * 2] = (float) (sum0 / 65d);
                expected[i * 2 + 1] = (float) (sum1 / 65d);
            }
            assertArrayEquals(expected, output.toFloatArray(), 1e-4f);
        } finally {
            if (output != null) output.release();
            value.release();
            key.release();
            query.release();
            backend.close();
        }
    }
    @Test
    void positiveInfinityScoresShareProbabilityUniformly() {
        CpuBackend backend = new CpuBackend();
        Tensor query = TensorFactory.of(new float[] {1f}, backend, 1, 1);
        Tensor key = TensorFactory.of(new float[] {Float.POSITIVE_INFINITY, Float.POSITIVE_INFINITY, 0f}, backend, 3, 1);
        Tensor value = TensorFactory.of(new float[] {2f, 8f, 100f}, backend, 3, 1);
        Tensor output = null;
        try {
            output = FlashAttentionCpu.forward(query, key, value, 2);
            assertArrayEquals(new float[] {5f}, output.toFloatArray(), 1e-6f);
        } finally {
            if (output != null) output.release();
            value.release(); key.release(); query.release(); backend.close();
        }
    }

    @Test
    void rejectsNanScoresAndPropagatesWorkerFailure() {
        CpuBackend backend = new CpuBackend();
        Tensor query = TensorFactory.of(new float[] {1f}, backend, 1, 1);
        Tensor key = TensorFactory.of(new float[] {Float.NaN}, backend, 1, 1);
        Tensor value = TensorFactory.of(new float[] {7f}, backend, 1, 1);
        try {
            org.junit.jupiter.api.Assertions.assertThrows(IllegalStateException.class,
                    () -> FlashAttentionCpu.forward(query, key, value, 1));
        } finally {
            value.release(); key.release(); query.release(); backend.close();
        }
    }

    @Test
    void rejectsInvalidThreadCountBeforeStartingWorkers() {
        CpuBackend backend = new CpuBackend();
        Tensor query = TensorFactory.of(new float[] {1f}, backend, 1, 1);
        Tensor key = TensorFactory.of(new float[] {1f}, backend, 1, 1);
        Tensor value = TensorFactory.of(new float[] {7f}, backend, 1, 1);
        try {
            org.junit.jupiter.api.Assertions.assertThrows(IllegalArgumentException.class,
                    () -> FlashAttentionCpu.forward(query, key, value, 0));
        } finally {
            value.release(); key.release(); query.release(); backend.close();
        }
    }

}
