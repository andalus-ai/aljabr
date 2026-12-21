package tech.kayys.aljabr.models.qwen3omnimoe;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

class Qwen3OmniMoeTalkerSequenceAssemblerTest {
    @Test
    void assemblesUserRowsAndAssistantTtsCodecPrefixInCheckpointOrder() {
        try (CpuBackend backend = new CpuBackend();
             Qwen3OmniMoeTalkerCodecHead head = new Qwen3OmniMoeTalkerCodecHead(
                     TensorFactory.of(new float[]{
                         1,1,1,1,1,1, 2,2,2,2,2,2, 3,3,3,3,3,3,
                         4,4,4,4,4,4, 5,5,5,5,5,5
                     }, backend, 5, 6))) {
            Qwen3OmniMoeTalkerSequenceAssembler assembler =
                    new Qwen3OmniMoeTalkerSequenceAssembler(config(), head);
            Tensor conditioned = TensorFactory.of(new float[]{
                    10,10,10,10,10,10, 20,20,20,20,20,20, 30,30,30,30,30,30
            }, backend, 3, 6);
            Tensor ids = TensorFactory.of(new int[]{101,102,103}, backend, 3);
            Tensor assistant = TensorFactory.of(new float[]{
                    40,40,40,40,40,40, 50,50,50,50,50,50, 60,60,60,60,60,60,
                    70,70,70,70,70,70, 80,80,80,80,80,80
            }, backend, 5, 6);
            Tensor pad = TensorFactory.full(7, backend, 1, 6);
            Tensor bos = TensorFactory.full(8, backend, 1, 6);
            Tensor eos = TensorFactory.full(9, backend, 1, 6);
            try {
                try (Qwen3OmniMoeTalkerSequence sequence = assembler.assemble(
                        conditioned, ids, new boolean[]{false,true,true},
                        assistant, pad, bos, eos, 4)) {
                    assertEquals(2, sequence.userTokenCount());
                    assertArrayEquals(new int[]{102,103,151671,151671,151671,151671,
                            151671,151671,151671,151671,151671},
                            sequence.inputTokenIds().toIntArray());
                    assertArrayEquals(new int[]{1,1,1,1,1,1,1,1,1,1,1},
                            sequence.attentionMask().toIntArray());
                    float[] values = sequence.inputEmbeddings().toFloatArray();
                    assertEquals(20, values[0], 1e-5f);
                    assertEquals(30, values[6], 1e-5f);
                    assertEquals(40, values[12], 1e-5f);
                    assertEquals(8, values[12 + 3*6], 1e-5f);
                    assertEquals(10, values[12 + 7*6], 1e-5f);
                    assertEquals(73, values[12 + 8*6], 1e-5f);
                    assertArrayEquals(new float[]{80,80,80,80,80,80,9,9,9,9,9,9},
                            sequence.trailingTextHidden().toFloatArray());
                }
            } finally {
                conditioned.release(); ids.release(); assistant.release();
                pad.release(); bos.release(); eos.release();
            }
        }
    }

    @Test
    void rejectsAssistantTextWithoutFourRequiredPrefixRows() {
        try (CpuBackend backend = new CpuBackend();
             Qwen3OmniMoeTalkerCodecHead head = new Qwen3OmniMoeTalkerCodecHead(
                     TensorFactory.zeros(backend, 8, 6))) {
            Qwen3OmniMoeTalkerSequenceAssembler assembler =
                    new Qwen3OmniMoeTalkerSequenceAssembler(config(), head);
            Tensor conditioned = TensorFactory.ones(backend, 1, 6);
            Tensor ids = TensorFactory.of(new int[]{1}, backend, 1);
            Tensor assistant = TensorFactory.ones(backend, 3, 6);
            Tensor control = TensorFactory.ones(backend, 1, 6);
            try {
                assertThrows(IllegalArgumentException.class, () -> assembler.assemble(
                        conditioned, ids, new boolean[]{true}, assistant,
                        control, control, control, 4));
            } finally {
                conditioned.release(); ids.release(); assistant.release(); control.release();
            }
        }
    }

    private static Qwen3OmniMoeConfig config() {
        Qwen3OmniMoeConfig.TextConfig text = new Qwen3OmniMoeConfig.TextConfig(
                6,4,2,3,1,2,1,2,2,1,16,32,1e-6,1_000_000.0);
        Qwen3OmniMoeConfig.CodePredictorConfig predictor =
                new Qwen3OmniMoeConfig.CodePredictorConfig(4,6,1,2,1,2,2,8);
        Qwen3OmniMoeConfig.TalkerConfig talker =
                new Qwen3OmniMoeConfig.TalkerConfig(text,predictor,2,3,1,1,1);
        Qwen3OmniMoeConfig.TokenIds tokens = new Qwen3OmniMoeConfig.TokenIds(
                1,2,3,4,5,6,7,8,9,2,3,1,10,11,12,0,1,2,151671,151672,151673);
        Qwen3OmniMoeConfig.ThinkerConfig thinker = new Qwen3OmniMoeConfig.ThinkerConfig(
                text,new Qwen3OmniMoeConfig.AudioEncoderConfig(4,1,1,4,4,4,4,1,1,1,4,0));
        Qwen3OmniMoeConfig.Code2WavConfig wav = new Qwen3OmniMoeConfig.Code2WavConfig(
                4,8,4,4,4,1,1,1,1,4,4,java.util.List.of(2),java.util.List.of(2));
        return new Qwen3OmniMoeConfig("qwen3_omni_moe",true,tokens,thinker,talker,wav);
    }
}
