package tech.kayys.aljabr.safetensor.loader;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.lang.foreign.Arena;
import java.util.LinkedHashMap;
import java.util.Map;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.models.qwen3omnimoe.Qwen3OmniMoeCodePredictorCheckpointMapper;
import tech.kayys.aljabr.models.qwen3omnimoe.Qwen3OmniMoeConfig;
import tech.kayys.aljabr.safetensor.qwen3omnimoe.Qwen3OmniMoeSafetensorBindings;

class Qwen3OmniMoeSafetensorBindingsTest {
    private static Qwen3OmniMoeConfig.TalkerConfig config() {
        Qwen3OmniMoeConfig.TextConfig text = new Qwen3OmniMoeConfig.TextConfig(
                6, 8, 0, 0, 1, 2, 1, 2, 0, 0, 16, 32, 1.0e-6, 1_000_000.0);
        Qwen3OmniMoeConfig.CodePredictorConfig predictor =
                new Qwen3OmniMoeConfig.CodePredictorConfig(4, 6, 1, 2, 1, 2, 3, 5);
        return new Qwen3OmniMoeConfig.TalkerConfig(text, predictor, 3, 8, 1, 1, 1);
    }

    @Test
    void bindsExpectedTensorViewsWithoutMaterializingPayloads() {
        Qwen3OmniMoeCodePredictorCheckpointMapper mapper =
                new Qwen3OmniMoeCodePredictorCheckpointMapper();
        Map<String, SafetensorTensor> tensors = new LinkedHashMap<>();
        try (Arena arena = Arena.ofConfined()) {
            mapper.expectedTensors(config()).forEach((name, spec) -> {
                long elements = 1;
                for (int dimension : spec.shape()) {
                    elements = Math.multiplyExact(elements, dimension);
                }
                long bytes = Math.multiplyExact(elements, SafetensorDType.F32.byteSize());
                SafetensorTensorInfo info = SafetensorTensorInfo.of(
                        name, SafetensorDType.F32, toLongs(spec.shape()), 0, bytes);
                tensors.put(name, new SafetensorTensor(info, arena.allocate(bytes)));
            });

            Qwen3OmniMoeSafetensorBindings.Binding binding =
                    new Qwen3OmniMoeSafetensorBindings().bind(config(), tensors, tensors.size());
            String parameter = "code_predictor.model.codec_embedding.0.weight";
            String checkpointName = "talker.code_predictor.model.codec_embedding.0.weight";
            assertSame(tensors.get(checkpointName), binding.tensorForParameter(parameter));
            assertEquals(checkpointName, binding.checkpointNameForParameter(parameter));
        } finally {
            tensors.values().forEach(SafetensorTensor::close);
        }
    }

    @Test
    void rejectsUnsupportedDtypeBeforeOpeningModelTensors() {
        Qwen3OmniMoeCodePredictorCheckpointMapper mapper =
                new Qwen3OmniMoeCodePredictorCheckpointMapper();
        Map<String, SafetensorTensor> tensors = new LinkedHashMap<>();
        try (Arena arena = Arena.ofConfined()) {
            mapper.expectedTensors(config()).forEach((name, spec) -> {
                SafetensorDType dtype = name.endsWith("codec_embedding.0.weight")
                        ? SafetensorDType.F64 : SafetensorDType.F32;
                long elements = 1;
                for (int dimension : spec.shape()) {
                    elements = Math.multiplyExact(elements, dimension);
                }
                long bytes = Math.multiplyExact(elements, dtype.byteSize());
                SafetensorTensorInfo info = SafetensorTensorInfo.of(
                        name, dtype, toLongs(spec.shape()), 0, bytes);
                tensors.put(name, new SafetensorTensor(info, arena.allocate(bytes)));
            });

            assertThrows(IllegalArgumentException.class,
                    () -> new Qwen3OmniMoeSafetensorBindings().bind(
                            config(), tensors, tensors.size()));
        } finally {
            tensors.values().forEach(SafetensorTensor::close);
        }
    }

    private static long[] toLongs(int[] values) {
        long[] result = new long[values.length];
        for (int index = 0; index < values.length; index++) {
            result[index] = values[index];
        }
        return result;
    }
}
