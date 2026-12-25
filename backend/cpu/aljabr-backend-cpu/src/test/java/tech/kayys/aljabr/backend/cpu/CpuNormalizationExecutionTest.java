package tech.kayys.aljabr.backend.cpu;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;
import java.util.concurrent.atomic.AtomicInteger;

import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

class CpuNormalizationExecutionTest {

    @Test
    void layerNormNormalizesTrailingDimensions() {
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(new float[] {1, 3, 2, 4}, backend, 2, 2);
                Tensor output = backend.layerNorm(input, new long[] {2}, null, null, 0f)) {
            assertArrayEquals(new float[] {-1, 1, -1, 1}, output.toFloatArray(), 1.0e-6f);
        }
    }

    @Test
    void layerNormCentersLargeOffsetsBeforeNarrowingToFloat() {
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(new float[] {
                        1_000_000_000f, 1_000_000_064f, 1_000_000_128f, 1_000_000_192f
                }, backend, 1, 4);
                Tensor output = backend.layerNorm(input, new long[] {4}, null, null, 0f)) {
            assertArrayEquals(new float[] {
                    -1.3416408f, -0.4472136f, 0.4472136f, 1.3416408f
            }, output.toFloatArray(), 1.0e-5f);
        }
    }

    @Test
    void layerNormKeepsTinyInputNormalizationInDoublePrecision() {
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(new float[] {-1.0e-39f, 1.0e-39f}, backend, 1, 2);
                Tensor output = backend.layerNorm(input, new long[] {2}, null, null, 0f)) {
            assertArrayEquals(new float[] {-1f, 1f}, output.toFloatArray(), 1.0e-5f);
        }
    }

    @Test
    void layerNormRejectsParameterShapeMismatchWithSameElementCount() {
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(new float[] {1, 2, 3, 4}, backend, 1, 2, 2);
                Tensor weight = TensorFactory.ones(backend, 4)) {
            assertThrows(IllegalArgumentException.class,
                    () -> backend.layerNorm(input, new long[] {2, 2}, weight, null, 1.0e-5f));
            assertThrows(IllegalArgumentException.class,
                    () -> backend.layerNorm(input, new long[] {2, 2}, null, weight, 1.0e-5f));
        }
    }

    @Test
    void rmsNormKeepsTinyInputNormalizationInDoublePrecision() {
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(new float[] {-1.0e-39f, 1.0e-39f}, backend, 1, 2);
                Tensor weight = TensorFactory.of(new float[] {1f, 1f}, backend, 2);
                Tensor output = backend.rmsNorm(input, weight, 0f)) {
            assertArrayEquals(new float[] {-1f, 1f}, output.toFloatArray(), 1.0e-5f);
        }
    }

    @Test
    void rmsNormScalesRowsByRootMeanSquare() {
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(new float[] {1, 2, 3, 4}, backend, 2, 2);
                Tensor weight = TensorFactory.of(new float[] {1, 1}, backend, 2);
                Tensor output = backend.rmsNorm(input, weight, 0f)) {
            assertArrayEquals(new float[] {
                    0.6324555f, 1.264911f,
                    0.8485281f, 1.1313709f
            }, output.toFloatArray(), 1.0e-5f);
        }
    }

    @Test
    void batchNormKeepsTinyInputNormalizationInDoublePrecision() {
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(new float[] {-1.0e-39f, 1.0e-39f}, backend, 2, 1);
                Tensor output = backend.batchNorm(input, null, null, null, null, false, 0.1f, 0f)) {
            assertArrayEquals(new float[] {-1f, 1f}, output.toFloatArray(), 1.0e-5f);
        }
    }

    @Test
    void batchNormUsesBatchAndSpatialStatisticsPerChannel() {
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(new float[] {1, 2, 3, 4}, backend, 2, 2);
                Tensor output = backend.batchNorm(input, null, null, null, null, false, 0.1f, 0f)) {
            assertArrayEquals(new float[] {-1, -1, 1, 1}, output.toFloatArray(), 1.0e-6f);
        }
    }

    @Test
    void batchNormValidatesAllRunningStatisticsBeforeUpdatingAnyChannel() {
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(new float[] {1, 2, 3, 4}, backend, 2, 2);
                Tensor runningMean = TensorFactory.of(new float[] {0, 0}, backend, 2);
                Tensor runningVar = TensorFactory.of(new float[] {1, -1}, backend, 2)) {
            assertThrows(IllegalArgumentException.class,
                    () -> backend.batchNorm(input, null, null, runningMean, runningVar,
                            true, 0.5f, 1.0e-5f));

            assertArrayEquals(new float[] {0, 0}, runningMean.toFloatArray(), 0f);
            assertArrayEquals(new float[] {1, -1}, runningVar.toFloatArray(), 0f);
        }
    }

    @Test
    void batchNormRejectsUnrepresentableRunningVarianceBeforeUpdatingAnyChannel() {
        float max = Float.MAX_VALUE;
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(new float[] {0f, max, 0f, -max}, backend, 2, 2);
                Tensor runningMean = TensorFactory.of(new float[] {3f, 4f}, backend, 2);
                Tensor runningVar = TensorFactory.of(new float[] {5f, 6f}, backend, 2)) {
            assertThrows(IllegalArgumentException.class,
                    () -> backend.batchNorm(input, null, null, runningMean, runningVar,
                            true, 1f, 1.0e-5f));

            assertArrayEquals(new float[] {3f, 4f}, runningMean.toFloatArray(), 0f);
            assertArrayEquals(new float[] {5f, 6f}, runningVar.toFloatArray(), 0f);
        }
    }

    @Test
    void batchNormRejectsRunningStatisticsAliasedWithParameters() {
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(new float[] {1, 2, 3, 4}, backend, 2, 2);
                Tensor shared = TensorFactory.of(new float[] {0, 0}, backend, 2);
                Tensor runningVar = TensorFactory.of(new float[] {1, 1}, backend, 2)) {
            assertThrows(IllegalArgumentException.class,
                    () -> backend.batchNorm(input, shared, null, shared, runningVar,
                            true, 0.5f, 1.0e-5f));
        }
    }

    @Test
    void batchNormRejectsRunningMeanAndVarianceSharingStorage() {
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(new float[] {1, 2, 3, 4}, backend, 2, 2);
                Tensor shared = TensorFactory.of(new float[] {0, 1}, backend, 2)) {
            assertThrows(IllegalArgumentException.class,
                    () -> backend.batchNorm(input, null, null, shared, shared,
                            true, 0.5f, 1.0e-5f));
        }
    }

    @Test
    void batchNormUsesCenteredVarianceForLargeOffsets() {
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(new float[] {
                        1_000_000_000f, 1_000_000_064f, 1_000_000_128f, 1_000_000_192f
                }, backend, 4, 1);
                Tensor runningMean = TensorFactory.of(new float[] {0f}, backend, 1);
                Tensor runningVar = TensorFactory.of(new float[] {1f}, backend, 1);
                Tensor output = backend.batchNorm(input, null, null, runningMean, runningVar,
                        true, 1f, 0f)) {
            assertArrayEquals(new float[] {
                    -1.3416408f, -0.4472136f, 0.4472136f, 1.3416408f
            }, output.toFloatArray(), 1.0e-5f);
            assertArrayEquals(new float[] {1_000_000_096f}, runningMean.toFloatArray(), 0f);
            assertArrayEquals(new float[] {6_826.6665f}, runningVar.toFloatArray(), 1.0e-3f);
        }
    }

    @Test
    void batchNormUpdatesRunningStatisticsDuringTraining() {
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(new float[] {1, 2, 3, 4}, backend, 2, 2);
                Tensor runningMean = TensorFactory.of(new float[] {0, 0}, backend, 2);
                Tensor runningVar = TensorFactory.of(new float[] {1, 1}, backend, 2);
                Tensor output = backend.batchNorm(input, null, null, runningMean, runningVar, true, 0.5f, 0f)) {
            assertArrayEquals(new float[] {-1, -1, 1, 1}, output.toFloatArray(), 1.0e-6f);
            assertArrayEquals(new float[] {1, 1.5f}, runningMean.toFloatArray(), 1.0e-6f);
            assertArrayEquals(new float[] {1.5f, 1.5f}, runningVar.toFloatArray(), 1.0e-6f);
        }
    }

    @Test
    void batchNormRejectsInvalidEvaluationStatisticsBeforeAllocatingOutput() {
        AtomicInteger allocations = new AtomicInteger();
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(new float[] {1, 2, 3, 4}, backend, 2, 2);
                Tensor runningMean = TensorFactory.of(new float[] {0, 0}, backend, 2);
                Tensor runningVar = TensorFactory.of(new float[] {1, -1}, backend, 2)) {
            CpuNormalizationExecution execution = new CpuNormalizationExecution(
                    bytes -> {
                        allocations.incrementAndGet();
                        throw new AssertionError("output must not be allocated for invalid statistics");
                    },
                    (shape, storage) -> null);

            assertThrows(IllegalArgumentException.class,
                    () -> execution.batchNorm(input, null, null, runningMean, runningVar,
                            false, 0.1f, 1.0e-5f));
            assertEquals(0, allocations.get());
        }
    }

    @Test
    void batchNormRejectsZeroVarianceWithZeroEpsilonBeforeAllocatingOutput() {
        AtomicInteger allocations = new AtomicInteger();
        try (CpuBackend backend = new CpuBackend();
                Tensor input = TensorFactory.of(new float[] {7, 3, 7, 3}, backend, 2, 2)) {
            CpuNormalizationExecution execution = new CpuNormalizationExecution(
                    bytes -> {
                        allocations.incrementAndGet();
                        throw new AssertionError("output must not be allocated for zero denominator");
                    },
                    (shape, storage) -> null);

            assertThrows(IllegalArgumentException.class,
                    () -> execution.batchNorm(input, null, null, null, null,
                            false, 0.1f, 0f));
            assertEquals(0, allocations.get());
        }
    }
}
