package tech.kayys.aljabr.core.nn;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class CrossAttentionTest {

    @Test
    void supportsDifferentQueryContextAndOutputDimensions() {
        CpuBackend backend = new CpuBackend();
        CrossAttention attention = new CrossAttention(backend, 8, 12, 16, 8, 2);
        Tensor query = TensorFactory.of(new float[32], backend, 2, 2, 8);
        Tensor context = TensorFactory.of(new float[72], backend, 2, 3, 12);
        Tensor output = null;
        try {
            output = attention.forward(query, context);
            assertEquals(2, output.shape().dim(0));
            assertEquals(2, output.shape().dim(1));
            assertEquals(8, output.shape().dim(2));
            assertEquals(backend, output.backend());
            assertEquals(12, attention.contextDim());
            assertEquals(16, attention.innerDim());
        } finally {
            if (output != null) output.release();
            context.release();
            query.release();
            attention.close();
        }
    }

    @Test
    void unaryModuleEntryPointExplainsThatContextIsRequired() {
        CpuBackend backend = new CpuBackend();
        CrossAttention attention = new CrossAttention(backend, 8, 12, 16, 8, 2);
        NNModule module = attention;
        Tensor query = TensorFactory.of(new float[16], backend, 1, 2, 8);
        try {
            UnsupportedOperationException failure = assertThrows(
                    UnsupportedOperationException.class, () -> module.forward(query));
            assertEquals(
                    "CrossAttention requires query and context; use forward(query, context)",
                    failure.getMessage());
        } finally {
            query.release();
            attention.close();
        }
    }

    @Test
    void rejectsMismatchedBatchAndContextWidth() {
        CpuBackend backend = new CpuBackend();
        CrossAttention attention = new CrossAttention(backend, 8, 12, 16, 8, 2);
        Tensor query = TensorFactory.of(new float[16], backend, 1, 2, 8);
        Tensor wrongBatch = TensorFactory.of(new float[72], backend, 2, 3, 12);
        Tensor wrongWidth = TensorFactory.of(new float[24], backend, 1, 3, 8);
        try {
            assertThrows(IllegalArgumentException.class, () -> attention.forward(query, wrongBatch));
            assertThrows(IllegalArgumentException.class, () -> attention.forward(query, wrongWidth));
        } finally {
            wrongWidth.release();
            wrongBatch.release();
            query.release();
            attention.close();
        }
    }

    @Test
    void rejectsInvalidHeadPartition() {
        CpuBackend backend = new CpuBackend();
        assertThrows(IllegalArgumentException.class,
                () -> new CrossAttention(backend, 8, 12, 15, 8, 2));
    }
}
