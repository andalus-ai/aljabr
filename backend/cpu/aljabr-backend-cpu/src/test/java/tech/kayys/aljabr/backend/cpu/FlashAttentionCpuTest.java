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
        Tensor query = TensorFactory.of(new float[] {1f, 1f, 1f}, backend, 3, 1);
        Tensor key = TensorFactory.of(new float[] {Float.POSITIVE_INFINITY, Float.POSITIVE_INFINITY, 0f}, backend, 3, 1);
        Tensor value = TensorFactory.of(new float[] {2f, 8f, 100f}, backend, 3, 1);
        Tensor output = null;
        try {
            output = FlashAttentionCpu.forward(query, key, value, 2);
            assertArrayEquals(new float[] {5f, 5f, 5f}, output.toFloatArray(), 1e-6f);
        } finally {
            if (output != null) output.release();
            value.release(); key.release(); query.release(); backend.close();
        }
    }

    @Test
    void positiveInfinityScoresAfterFiniteScoresAreAveragedUniformly() {
        CpuBackend backend = new CpuBackend();
        Tensor query = TensorFactory.of(new float[] {1f, 1f, 1f}, backend, 3, 1);
        Tensor key = TensorFactory.of(new float[] {
                0f, Float.POSITIVE_INFINITY, Float.POSITIVE_INFINITY
        }, backend, 3, 1);
        Tensor value = TensorFactory.of(new float[] {100f, 2f, 8f}, backend, 3, 1);
        Tensor output = null;
        try {
            output = FlashAttentionCpu.forward(query, key, value, 1);
            assertArrayEquals(new float[] {5f, 5f, 5f}, output.toFloatArray(), 1e-6f);
        } finally {
            if (output != null) output.release();
            value.release(); key.release(); query.release(); backend.close();
        }
    }

    @Test
    void legacyEntryPointUsesCanonicalPositiveInfinitySemantics() {
        try (java.lang.foreign.Arena arena = java.lang.foreign.Arena.ofConfined()) {
            java.lang.foreign.MemorySegment query = arena.allocate(12);
            java.lang.foreign.MemorySegment key = arena.allocate(12);
            java.lang.foreign.MemorySegment value = arena.allocate(12);
            java.lang.foreign.MemorySegment output = arena.allocate(12);
            for (int i = 0; i < 3; i++) {
                query.set(java.lang.foreign.ValueLayout.JAVA_FLOAT, i * 4L, 1f);
            }
            key.set(java.lang.foreign.ValueLayout.JAVA_FLOAT, 0, 0f);
            key.set(java.lang.foreign.ValueLayout.JAVA_FLOAT, 4, Float.POSITIVE_INFINITY);
            key.set(java.lang.foreign.ValueLayout.JAVA_FLOAT, 8, Float.POSITIVE_INFINITY);
            value.set(java.lang.foreign.ValueLayout.JAVA_FLOAT, 0, 100f);
            value.set(java.lang.foreign.ValueLayout.JAVA_FLOAT, 4, 2f);
            value.set(java.lang.foreign.ValueLayout.JAVA_FLOAT, 8, 8f);

            FlashAttentionKernel.forward(query, key, value, output, 3, 1);

            assertArrayEquals(new float[] {5f, 5f, 5f}, new float[] {
                    output.get(java.lang.foreign.ValueLayout.JAVA_FLOAT, 0),
                    output.get(java.lang.foreign.ValueLayout.JAVA_FLOAT, 4),
                    output.get(java.lang.foreign.ValueLayout.JAVA_FLOAT, 8)
            }, 1e-6f);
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

    @Test
    void rankTwoAttentionMatchesIndependentStableReferenceForEveryQuery() {
        CpuBackend backend = new CpuBackend();
        int sequence = 3;
        int dimension = 2;
        float[] queries = {0.7f, -0.3f, -0.2f, 0.9f, 0.4f, 0.5f};
        float[] keys = {0.2f, 0.8f, -0.4f, 0.1f, 0.9f, -0.2f};
        float[] values = {1f, 2f, 3f, -1f, -2f, 4f};
        Tensor query = TensorFactory.of(queries, backend, sequence, dimension);
        Tensor key = TensorFactory.of(keys, backend, sequence, dimension);
        Tensor value = TensorFactory.of(values, backend, sequence, dimension);
        Tensor output = null;
        try {
            output = FlashAttentionCpu.forward(query, key, value, 2);
            float[] expected = new float[sequence * dimension];
            for (int q = 0; q < sequence; q++) {
                double max = Double.NEGATIVE_INFINITY;
                double[] scores = new double[sequence];
                for (int k = 0; k < sequence; k++) {
                    double dot = 0d;
                    for (int d = 0; d < dimension; d++) {
                        dot += (double) queries[q * dimension + d] * keys[k * dimension + d];
                    }
                    scores[k] = dot / Math.sqrt(dimension);
                    max = Math.max(max, scores[k]);
                }
                double denominator = 0d;
                double[] weighted = new double[dimension];
                for (int k = 0; k < sequence; k++) {
                    double weight = Math.exp(scores[k] - max);
                    denominator += weight;
                    for (int d = 0; d < dimension; d++) {
                        weighted[d] += weight * values[k * dimension + d];
                    }
                }
                for (int d = 0; d < dimension; d++) {
                    expected[q * dimension + d] = (float) (weighted[d] / denominator);
                }
            }
            assertArrayEquals(expected, output.toFloatArray(), 1.0e-5f);
        } finally {
            if (output != null) output.release();
            value.release();
            key.release();
            query.release();
            backend.close();
        }
    }

}
