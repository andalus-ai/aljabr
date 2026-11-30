package tech.kayys.aljabr.models.qwen3asr.bridge;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

class Qwen3AsrAudioTextBridgeTest {
    @Test
    void replacesPlaceholderWithProjectedAudioSequenceAndPreservesTextOrder() {
        CpuBackend backend = new CpuBackend();
        try (Tensor text = TensorFactory.of(new float[]{
                    1, 10, 2, 20, 3, 30, 4, 40
                }, backend, 4, 2);
             Tensor audio = TensorFactory.of(new float[]{
                    7, 70, 8, 80, 9, 90
                }, backend, 3, 2);
             Qwen3AsrAudioTextBridge.BridgeOutput output =
                     Qwen3AsrAudioTextBridge.splice(text,
                             new int[]{11, 151676, 12, 13}, audio, 151676)) {
            assertArrayEquals(new long[]{6, 2}, output.embeddings().shape().dims());
            assertArrayEquals(new int[]{11, 151676, 151676, 151676, 12, 13}, output.tokenIds());
            assertEquals(1, output.audioStart());
            assertEquals(3, output.audioTokenCount());
            assertArrayEquals(new float[]{
                    1, 10, 7, 70, 8, 80, 9, 90, 3, 30, 4, 40
            }, output.embeddings().toFloatArray(), 1.0e-6f);
        } finally {
            backend.close();
        }
    }

    @Test
    void supportsPlaceholderAtSequenceBoundary() {
        CpuBackend backend = new CpuBackend();
        try (Tensor text = TensorFactory.of(new float[]{1, 2, 3, 4}, backend, 2, 2);
             Tensor audio = TensorFactory.of(new float[]{5, 6}, backend, 1, 2);
             Qwen3AsrAudioTextBridge.BridgeOutput output =
                     Qwen3AsrAudioTextBridge.splice(text, new int[]{151676, 9}, audio, 151676)) {
            assertArrayEquals(new float[]{5, 6, 3, 4}, output.embeddings().toFloatArray(), 1.0e-6f);
            assertArrayEquals(new int[]{151676, 9}, output.tokenIds());
        } finally {
            backend.close();
        }
    }

    @Test
    void rejectsMissingOrRepeatedAudioPlaceholder() {
        CpuBackend backend = new CpuBackend();
        try (Tensor text = TensorFactory.zeros(backend, 2, 2);
             Tensor audio = TensorFactory.zeros(backend, 1, 2)) {
            assertThrows(IllegalArgumentException.class, () ->
                    Qwen3AsrAudioTextBridge.splice(text, new int[]{1, 2}, audio, 151676));
            assertThrows(IllegalArgumentException.class, () ->
                    Qwen3AsrAudioTextBridge.splice(text, new int[]{151676, 151676}, audio, 151676));
        } finally {
            backend.close();
        }
    }
}
