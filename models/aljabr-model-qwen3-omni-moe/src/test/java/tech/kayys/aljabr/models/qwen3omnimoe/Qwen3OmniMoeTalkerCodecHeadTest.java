package tech.kayys.aljabr.models.qwen3omnimoe;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

class Qwen3OmniMoeTalkerCodecHeadTest {

    @Test
    void projectsHiddenStatesAndBuildsBorrowedFrameHandoffFromTiedWeight() {
        try (CpuBackend backend = new CpuBackend();
             Qwen3OmniMoeTalkerCodecHead head = new Qwen3OmniMoeTalkerCodecHead(
                     TensorFactory.zeros(backend, 5, 6));
             Tensor hidden = TensorFactory.ones(backend, 1, 6);
             Tensor codeIds = TensorFactory.of(new int[]{2}, backend, 1);
             Tensor logits = head.logits(hidden)) {
            assertEquals(5, head.vocabularySize());
            assertEquals(6, head.hiddenSize());
            assertEquals(5, logits.shape().dim(1));

            Qwen3OmniMoeTalkerFrameOutput frame = head.createFrame(2, codeIds, hidden);
            try (Tensor embedding = frame.layer0Embedding()) {
                assertEquals(2, frame.layer0Code());
                assertEquals(1, embedding.shape().dim(0));
                assertEquals(6, embedding.shape().dim(1));
                assertEquals(6, frame.finalHiddenState().shape().dim(1));
            }
        }
    }

    @Test
    void rejectsOutOfVocabularyCodeAndInvalidHiddenGeometry() {
        try (CpuBackend backend = new CpuBackend();
             Qwen3OmniMoeTalkerCodecHead head = new Qwen3OmniMoeTalkerCodecHead(
                     TensorFactory.zeros(backend, 5, 6));
             Tensor hidden = TensorFactory.zeros(backend, 1, 5);
             Tensor codeIds = TensorFactory.of(new int[]{5}, backend, 1)) {
            assertThrows(IllegalArgumentException.class,
                    () -> head.logits(hidden));
            assertThrows(IllegalArgumentException.class,
                    () -> head.createFrame(5, codeIds, hidden));
        }
    }

    @Test
    void rejectsInvalidCodecWeightShape() {
        try (CpuBackend backend = new CpuBackend();
             Tensor invalid = TensorFactory.zeros(backend, 6)) {
            assertThrows(IllegalArgumentException.class,
                    () -> new Qwen3OmniMoeTalkerCodecHead(invalid));
        }
    }
}
