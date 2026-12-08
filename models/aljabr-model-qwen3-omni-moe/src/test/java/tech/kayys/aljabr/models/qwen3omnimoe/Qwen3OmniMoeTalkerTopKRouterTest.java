package tech.kayys.aljabr.models.qwen3omnimoe;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

class Qwen3OmniMoeTalkerTopKRouterTest {

    @Test
    void selectsHighestProbabilityExpertsAndNormalizesSelectedWeights() {
        try (CpuBackend backend = new CpuBackend()) {
            Tensor weight = TensorFactory.of(new float[]{
                    1, 0,
                    0, 1,
                    -1, -1
            }, backend, 3, 2);
            try (Qwen3OmniMoeTalkerTopKRouter router =
                         new Qwen3OmniMoeTalkerTopKRouter(weight, 2, true);
                 Tensor input = TensorFactory.of(new float[]{1, 0, 0, 1}, backend, 2, 2)) {
                var routing = router.route(input);
                assertEquals(2, routing.tokenCount());
                assertEquals(2, routing.expertsPerToken());
                assertEquals(0, routing.expertIndex(0, 0));
                assertEquals(1, routing.expertIndex(0, 1));
                assertEquals(1, routing.expertIndex(1, 0));
                assertEquals(0, routing.expertIndex(1, 1));
                assertEquals(1.0f,
                        routing.expertWeight(0, 0) + routing.expertWeight(0, 1), 1.0e-6f);
                assertEquals(1.0f,
                        routing.expertWeight(1, 0) + routing.expertWeight(1, 1), 1.0e-6f);
                assertTrue(routing.expertWeight(0, 0) > routing.expertWeight(0, 1));
            }
        }
    }

    @Test
    void preservesOriginalSoftmaxProbabilitiesWhenNormalizationIsDisabled() {
        try (CpuBackend backend = new CpuBackend()) {
            Tensor weight = TensorFactory.zeros(backend, 3, 2);
            try (Qwen3OmniMoeTalkerTopKRouter router =
                         new Qwen3OmniMoeTalkerTopKRouter(weight, 2, false);
                 Tensor input = TensorFactory.of(new float[]{0, 0}, backend, 1, 2)) {
                var routing = router.route(input);
                assertEquals(0, routing.expertIndex(0, 0));
                assertEquals(1, routing.expertIndex(0, 1));
                assertEquals(1.0f / 3.0f, routing.expertWeight(0, 0), 1.0e-6f);
                assertEquals(1.0f / 3.0f, routing.expertWeight(0, 1), 1.0e-6f);
            }
        }
    }

    @Test
    void returnsDefensiveCopiesAndRejectsInvalidShapes() {
        try (CpuBackend backend = new CpuBackend()) {
            Tensor weight = TensorFactory.zeros(backend, 3, 2);
            try (Qwen3OmniMoeTalkerTopKRouter router =
                         new Qwen3OmniMoeTalkerTopKRouter(weight, 2, true);
                 Tensor input = TensorFactory.of(new float[]{1, 2}, backend, 1, 2);
                 Tensor invalid = TensorFactory.zeros(backend, 1, 3)) {
                var routing = router.route(input);
                int[] indices = routing.expertIndices();
                indices[0] = 2;
                assertArrayEquals(new int[]{0, 1}, routing.expertIndices());
                assertThrows(IllegalArgumentException.class, () -> router.route(invalid));
            }
        }
    }

    @Test
    void rejectsInvalidTopKAndUseAfterClose() {
        try (CpuBackend backend = new CpuBackend()) {
            Tensor invalidWeight = TensorFactory.zeros(backend, 2, 3);
            assertThrows(IllegalArgumentException.class,
                    () -> new Qwen3OmniMoeTalkerTopKRouter(invalidWeight, 3, true));
            invalidWeight.release();

            Tensor weight = TensorFactory.zeros(backend, 2, 3);
            Qwen3OmniMoeTalkerTopKRouter router =
                    new Qwen3OmniMoeTalkerTopKRouter(weight, 1, true);
            router.close();
            try (Tensor input = TensorFactory.zeros(backend, 1, 3)) {
                assertThrows(IllegalStateException.class, () -> router.route(input));
            }
        }
    }
}
