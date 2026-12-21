package tech.kayys.aljabr.backend.cpu;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class CpuReductionExecutionTest {

    @Test
    void scalarReductionsPreserveExistingSemantics() {
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(new float[] {1f, 2f, 3f, 4f}, backend, 2, 2);
                Tensor sum = backend.sum(input);
                Tensor mean = backend.mean(input);
                Tensor max = backend.max(input)) {
            assertArrayEquals(new long[] {1}, sum.shape().dims());
            assertArrayEquals(new float[] {10f}, sum.toFloatArray(), 1.0e-6f);
            assertArrayEquals(new float[] {2.5f}, mean.toFloatArray(), 1.0e-6f);
            assertArrayEquals(new float[] {4f}, max.toFloatArray(), 1.0e-6f);
        }
    }

    @Test
    void indexedMaximumUsesFirstLogicalIndexForTies() {
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(new float[] {1f, 7f, 3f, 7f}, backend, 2, 2)) {
            var result = backend.maxWithIndex(input);
            try (Tensor maximum = result.values()) {
                assertArrayEquals(new long[] {1}, maximum.shape().dims());
                assertArrayEquals(new float[] {7f}, maximum.toFloatArray(), 0f);
                assertEquals(1L, result.index());
            }
        }
    }

    @Test
    void indexedMaximumUsesLogicalOrderForTransposedViews() {
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(new float[] {1f, 4f, 3f, 2f}, backend, 2, 2);
                Tensor transposed = input.transpose(0, 1)) {
            var result = backend.maxWithIndex(transposed);
            try (Tensor maximum = result.values()) {
                assertArrayEquals(new float[] {4f}, maximum.toFloatArray(), 0f);
                assertEquals(2L, result.index());
            }
        }
    }

    @Test
    void indexedMaximumRejectsNaNValues() {
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(new float[] {1f, Float.NaN, 3f}, backend, 3)) {
            org.junit.jupiter.api.Assertions.assertThrows(
                    IllegalArgumentException.class, () -> backend.maxWithIndex(input));
        }
    }

    @Test
    void axisReductionsPreserveKeepDimensionAndNegativeAxisBehavior() {
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(new float[] {1f, 2f, 3f, 4f}, backend, 2, 2);
                Tensor rowSums = backend.sum(input, 1, true);
                Tensor columnMeans = backend.mean(input, -2, false)) {
            assertArrayEquals(new long[] {2, 1}, rowSums.shape().dims());
            assertArrayEquals(new float[] {3f, 7f}, rowSums.toFloatArray(), 1.0e-6f);
            assertArrayEquals(new long[] {2}, columnMeans.shape().dims());
            assertArrayEquals(new float[] {2f, 3f}, columnMeans.toFloatArray(), 1.0e-6f);
        }
    }

    @Test
    void emptySumUsesAdditiveIdentityAndMaxRejectsEmptyInput() {
        try (CpuBackend backend = new CpuBackend();
                Tensor empty = TensorFactory.of(new float[0], backend, 0);
                Tensor sum = backend.sum(empty)) {
            assertArrayEquals(new long[] {1}, sum.shape().dims());
            assertArrayEquals(new float[] {0f}, sum.toFloatArray(), 0f);
            org.junit.jupiter.api.Assertions.assertThrows(
                    IllegalArgumentException.class, () -> backend.max(empty));
        }
    }

    @Test
    void axisSumOfEmptyReductionDimensionProducesZeros() {
        try (CpuBackend backend = new CpuBackend();
                Tensor empty = TensorFactory.of(new float[0], backend, 2, 0, 3);
                Tensor sum = backend.sum(empty, 1, false)) {
            assertArrayEquals(new long[] {2, 3}, sum.shape().dims());
            assertArrayEquals(new float[] {0f, 0f, 0f, 0f, 0f, 0f}, sum.toFloatArray(), 0f);
        }
    }

    @Test
    void axisMaximumSupportsKeepDimensionsAndNegativeAxes() {
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(new float[] {1f, 7f, 3f, 4f, 2f, 6f}, backend, 2, 3);
                Tensor rowMaxima = backend.max(input, 1, true);
                Tensor columnMaxima = backend.max(input, -2, false)) {
            assertArrayEquals(new long[] {2, 1}, rowMaxima.shape().dims());
            assertArrayEquals(new float[] {7f, 6f}, rowMaxima.toFloatArray(), 0f);
            assertArrayEquals(new long[] {3}, columnMaxima.shape().dims());
            assertArrayEquals(new float[] {4f, 7f, 6f}, columnMaxima.toFloatArray(), 0f);
        }
    }

    @Test
    void indexedAxisMaximumReturnsFirstLogicalWinnerForEachOutput() {
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(
                        new float[] {1f, 7f, 7f, 4f, 2f, 6f}, backend, 2, 3)) {
            ComputeBackend.AxisMaxReductionResult result = backend.maxWithIndex(input, 1, true);
            try (Tensor maxima = result.values()) {
                assertArrayEquals(new long[] {2, 1}, maxima.shape().dims());
                assertArrayEquals(new float[] {7f, 6f}, maxima.toFloatArray(), 0f);
                assertEquals(1, result.axis());
                assertTrue(result.keepDim());
                assertArrayEquals(new long[] {1L, 5L}, result.winningIndices());
            }
        }
    }

    @Test
    void indexedAxisMaximumUsesLogicalIndicesForTransposedViews() {
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(
                        new float[] {1f, 8f, 3f, 4f, 2f, 6f}, backend, 2, 3);
                Tensor transposed = input.transpose(0, 1)) {
            ComputeBackend.AxisMaxReductionResult result = backend.maxWithIndex(transposed, -1, false);
            try (Tensor maxima = result.values()) {
                assertArrayEquals(new float[] {4f, 8f, 6f}, maxima.toFloatArray(), 0f);
                assertEquals(1, result.axis());
                assertFalse(result.keepDim());
                assertArrayEquals(new long[] {1L, 2L, 5L}, result.winningIndices());
            }
        }
    }

    @Test
    void indexedAxisMaximumRejectsNaNValues() {
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(
                        new float[] {1f, Float.NaN, 3f, 4f}, backend, 2, 2)) {
            org.junit.jupiter.api.Assertions.assertThrows(
                    IllegalArgumentException.class, () -> backend.maxWithIndex(input, 1, false));
        }
    }

    @Test
    void axisMaximumReadsTransposedViewsInLogicalOrder() {
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(new float[] {1f, 8f, 3f, 4f, 2f, 6f}, backend, 2, 3);
                Tensor transposed = input.transpose(0, 1);
                Tensor maxima = transposed.max(1, false)) {
            assertArrayEquals(new long[] {3}, maxima.shape().dims());
            assertArrayEquals(new float[] {4f, 8f, 6f}, maxima.toFloatArray(), 0f);
        }
    }

    @Test
    void axisMaximumRejectsAnEmptyReductionDimension() {
        try (CpuBackend backend = new CpuBackend();
                Tensor empty = TensorFactory.of(new float[0], backend, 2, 0, 3)) {
            org.junit.jupiter.api.Assertions.assertThrows(
                    IllegalArgumentException.class, () -> backend.max(empty, 1, false));
        }
    }

    @Test
    void softmaxAndLogSoftmaxRemainStableAcrossRows() {
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(new float[] {1000f, 1001f, -1000f, -999f}, backend, 2, 2);
                Tensor probabilities = backend.softmax(input, 1);
                Tensor logProbabilities = backend.logSoftmax(input, 1)) {
            assertArrayEquals(new float[] {
                    0.26894143f, 0.7310586f,
                    0.26894143f, 0.7310586f
            }, probabilities.toFloatArray(), 1.0e-6f);
            assertArrayEquals(new float[] {
                    -1.3132617f, -0.3132617f,
                    -1.3132617f, -0.3132617f
            }, logProbabilities.toFloatArray(), 1.0e-6f);
            assertEquals(1f, probabilities.toFloatArray()[0] + probabilities.toFloatArray()[1], 1.0e-6f);
        }
    }

    @Test
    void reductionsAndNormalizationReadTransposedInputsLogically() {
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(new float[] {1f, 2f, 3f, 4f}, backend, 2, 2);
                Tensor transposed = input.transpose(0, 1);
                Tensor rowSums = backend.sum(transposed, 1, false);
                Tensor probabilities = backend.softmax(transposed, 1)) {
            assertArrayEquals(new float[] {4f, 6f}, rowSums.toFloatArray(), 1.0e-6f);
            assertArrayEquals(new float[] {
                    0.11920292f, 0.8807971f,
                    0.11920292f, 0.8807971f
            }, probabilities.toFloatArray(), 1.0e-6f);
        }
    }
    @Test
    void scalarSumAndMeanUseWideAccumulationForCancellation() {
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(new float[] {1.0e20f, 1f, -1.0e20f}, backend, 3);
                Tensor sum = backend.sum(input);
                Tensor mean = backend.mean(input)) {
            assertArrayEquals(new float[] {1f}, sum.toFloatArray(), 0f);
            assertEquals(1f / 3f, mean.toFloatArray()[0], 1.0e-7f);
        }
    }

    @Test
    void axisSumUsesWideAccumulationWhenFloatIntermediateWouldOverflow() {
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(
                        new float[] {Float.MAX_VALUE, Float.MAX_VALUE, -Float.MAX_VALUE}, backend, 1, 3);
                Tensor sum = backend.sum(input, 1, false)) {
            assertEquals(Float.MAX_VALUE, sum.toFloatArray()[0], 0f);
        }
    }


    @Test
    void nonContiguousScalarSumAndMeanPreserveCancellationResidual() {
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(
                        new float[] {1.0e20f, -1.0e20f, 1f, 0f}, backend, 2, 2);
                Tensor transposed = input.transpose(0, 1);
                Tensor sum = backend.sum(transposed);
                Tensor mean = backend.mean(transposed)) {
            assertArrayEquals(new float[] {1f}, sum.toFloatArray(), 0f);
            assertEquals(0.25f, mean.toFloatArray()[0], 1.0e-7f);
        }
    }


    @Test
    void axisSumAndMeanPreserveCancellationResidual() {
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(
                        new float[] {1.0e20f, 1f, -1.0e20f}, backend, 1, 3);
                Tensor sum = backend.sum(input, 1, false);
                Tensor mean = backend.mean(input, 1, false)) {
            assertArrayEquals(new float[] {1f}, sum.toFloatArray(), 0f);
            assertEquals(1f / 3f, mean.toFloatArray()[0], 1.0e-7f);
        }
    }

}
