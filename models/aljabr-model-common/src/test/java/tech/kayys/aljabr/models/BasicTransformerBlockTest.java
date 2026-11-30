package tech.kayys.aljabr.models;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

class BasicTransformerBlockTest {

    @Test
    void appliesSelfAndCrossAttentionAndPreservesSequenceShape() {
        CpuBackend backend = new CpuBackend();
        try (BasicTransformerBlock block = new BasicTransformerBlock(backend, 16, 2, 12)) {
            Tensor input = TensorFactory.of(new float[32], backend, 1, 2, 16);
            Tensor context = TensorFactory.of(new float[36], backend, 1, 3, 12);
            Tensor output = null;
            try {
                output = block.forward(input, context);
                assertThat(output.shape().dims()).containsExactly(1L, 2L, 16L);
                assertThat(output.backend()).isSameAs(backend);
                assertThat(block.children().keySet())
                        .contains("norm1", "attn1", "norm2", "attn2", "norm3",
                                "ff_net_primary", "ff_net_secondary");
            } finally {
                if (output != null) output.release();
                context.release();
                input.release();
            }
        }
    }

    @Test
    void supportsUnconditionedSelfAttention() {
        CpuBackend backend = new CpuBackend();
        try (BasicTransformerBlock block = new BasicTransformerBlock(backend, 16, 2, 12)) {
            Tensor input = TensorFactory.of(new float[32], backend, 1, 2, 16);
            Tensor output = null;
            try {
                output = block.forward(input);
                assertThat(output.shape().dims()).containsExactly(1L, 2L, 16L);
            } finally {
                if (output != null) output.release();
                input.release();
            }
        }
    }

    @Test
    void validatesSequenceDimensionsAndContextBatch() {
        CpuBackend backend = new CpuBackend();
        try (BasicTransformerBlock block = new BasicTransformerBlock(backend, 16, 2, 12)) {
            Tensor wrongInput = TensorFactory.of(new float[30], backend, 1, 2, 15);
            Tensor input = TensorFactory.of(new float[32], backend, 1, 2, 16);
            Tensor wrongBatch = TensorFactory.of(new float[72], backend, 2, 3, 12);
            try {
                assertThatThrownBy(() -> block.forward(wrongInput))
                        .isInstanceOf(IllegalArgumentException.class)
                        .hasMessageContaining("input");
                assertThatThrownBy(() -> block.forward(input, wrongBatch))
                        .isInstanceOf(IllegalArgumentException.class)
                        .hasMessageContaining("batch");
            } finally {
                wrongBatch.release();
                input.release();
                wrongInput.release();
            }
        }
    }

    @Test
    void rejectsInvalidHeadPartition() {
        CpuBackend backend = new CpuBackend();
        assertThatThrownBy(() -> new BasicTransformerBlock(backend, 15, 2, 12))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("divisible");
    }
}
