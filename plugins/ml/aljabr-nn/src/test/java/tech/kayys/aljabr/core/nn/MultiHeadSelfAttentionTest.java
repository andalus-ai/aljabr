package tech.kayys.aljabr.core.nn;

import java.util.LinkedHashMap;
import java.util.Map;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

import static org.junit.jupiter.api.Assertions.*;

class MultiHeadSelfAttentionTest {
    @Test
    void supportsIndependentPackedSequencesAndReturnsExpectedShape() {
        CpuBackend backend = new CpuBackend();
        Map<String, Tensor> weights = parameters(backend, 4);
        MultiHeadSelfAttention attention = new MultiHeadSelfAttention(
                weights.get("qw"), weights.get("qb"),
                weights.get("kw"), weights.get("kb"),
                weights.get("vw"), weights.get("vb"),
                weights.get("ow"), weights.get("ob"), 2, 2);
        try (Tensor input = TensorFactory.of(new float[12], backend, 3, 4);
             Tensor output = attention.forward(input, new int[]{0, 2, 3})) {
            assertArrayEquals(new long[]{3, 4}, output.shape().dims());
            assertArrayEquals(new float[12], output.toFloatArray(), 1.0e-7f);
        } finally {
            attention.close();
            backend.close();
        }
    }

    @Test
    void forwardWithoutBoundariesTreatsInputAsOneSequence() {
        CpuBackend backend = new CpuBackend();
        Map<String, Tensor> weights = parameters(backend, 4);
        MultiHeadSelfAttention attention = new MultiHeadSelfAttention(
                weights.get("qw"), weights.get("qb"),
                weights.get("kw"), weights.get("kb"),
                weights.get("vw"), weights.get("vb"),
                weights.get("ow"), weights.get("ob"), 2, 2);
        try (Tensor input = TensorFactory.zeros(backend, 2, 4);
             Tensor output = attention.forward(input)) {
            assertArrayEquals(new long[]{2, 4}, output.shape().dims());
        } finally {
            attention.close();
            backend.close();
        }
    }

    @Test
    void retainsSegmentOutputsUntilPackedConcatenationCompletes() {
        CpuBackend backend = new CpuBackend();
        Map<String, Tensor> weights = new LinkedHashMap<>();
        for (String projection : new String[]{"q", "k", "v", "o"}) {
            weights.put(projection + "w", TensorFactory.of(
                    new float[]{1, 0, 0, 1}, backend, 2, 2));
            weights.put(projection + "b", TensorFactory.of(new float[]{0, 0}, backend, 2));
        }
        MultiHeadSelfAttention attention = new MultiHeadSelfAttention(
                weights.get("qw"), weights.get("qb"),
                weights.get("kw"), weights.get("kb"),
                weights.get("vw"), weights.get("vb"),
                weights.get("ow"), weights.get("ob"), 1, 2);
        try (Tensor input = TensorFactory.of(
                     new float[]{1, 2, 3, 4}, backend, 2, 2);
             Tensor output = attention.forward(input, new int[]{0, 1, 2})) {
            assertArrayEquals(new long[]{2, 2}, output.shape().dims());
            assertArrayEquals(new float[]{1, 2, 3, 4}, output.toFloatArray(), 1.0e-5f);
        } finally {
            attention.close();
            backend.close();
        }
    }

    @Test
    void rejectsInvalidSequenceBoundaries() {
        CpuBackend backend = new CpuBackend();
        Map<String, Tensor> weights = parameters(backend, 4);
        MultiHeadSelfAttention attention = new MultiHeadSelfAttention(
                weights.get("qw"), weights.get("qb"),
                weights.get("kw"), weights.get("kb"),
                weights.get("vw"), weights.get("vb"),
                weights.get("ow"), weights.get("ob"), 2, 2);
        try (Tensor input = TensorFactory.zeros(backend, 3, 4)) {
            assertThrows(IllegalArgumentException.class,
                    () -> attention.forward(input, new int[]{0, 2, 2, 3}));
            assertThrows(IllegalArgumentException.class,
                    () -> attention.forward(input, new int[]{1, 3}));
        } finally {
            attention.close();
            backend.close();
        }
    }

    @Test
    void rejectsIncompatibleHeadGeometry() {
        CpuBackend backend = new CpuBackend();
        Map<String, Tensor> weights = parameters(backend, 4);
        assertThrows(IllegalArgumentException.class, () -> new MultiHeadSelfAttention(
                weights.get("qw"), weights.get("qb"),
                weights.get("kw"), weights.get("kb"),
                weights.get("vw"), weights.get("vb"),
                weights.get("ow"), weights.get("ob"), 3, 2));
        weights.values().forEach(Tensor::release);
        backend.close();
    }

    private static Map<String, Tensor> parameters(CpuBackend backend, int hidden) {
        Map<String, Tensor> result = new LinkedHashMap<>();
        for (String projection : new String[]{"q", "k", "v", "o"}) {
            result.put(projection + "w", TensorFactory.zeros(backend, hidden, hidden));
            result.put(projection + "b", TensorFactory.zeros(backend, hidden));
        }
        return result;
    }
}
