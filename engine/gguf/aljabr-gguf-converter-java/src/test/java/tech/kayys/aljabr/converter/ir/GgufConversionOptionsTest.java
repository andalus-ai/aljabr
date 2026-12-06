package tech.kayys.aljabr.converter.ir;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import tech.kayys.aljabr.gguf.core.GgmlType;
import tech.kayys.aljabr.spi.model.ir.CompatibilityReport;
import tech.kayys.aljabr.spi.model.ir.ConversionPlan;
import tech.kayys.aljabr.spi.model.ir.ConversionRequest;
import tech.kayys.aljabr.spi.model.ir.ModelDescriptor;
import tech.kayys.aljabr.spi.model.ir.ModelIdentity;
import tech.kayys.aljabr.spi.model.ir.PayloadReference;
import tech.kayys.aljabr.spi.model.ir.TensorDescriptor;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.*;

class GgufConversionOptionsTest {

    @TempDir
    Path temporaryDirectory;

    @Test
    void defaultsToPreservingEachSourceTensorType() throws Exception {
        var options = GgufConversionOptions.from(
                ConversionRequest.to(temporaryDirectory.resolve("model.gguf").toUri()));

        assertEquals(Optional.empty(), options.outputType());
    }

    @Test
    void parsesExplicitOutputTypeCaseInsensitively() throws Exception {
        var request = new ConversionRequest(
                temporaryDirectory.resolve("model.gguf").toUri(),
                false,
                Map.of(GgufConversionOptions.OUTPUT_TYPE, "q8_0"));

        assertEquals(Optional.of(GgmlType.Q8_0),
                GgufConversionOptions.from(request).outputType());
    }

    @Test
    void rejectsUnknownAndBlankOptions() {
        var unknown = new ConversionRequest(
                temporaryDirectory.resolve("unknown.gguf").toUri(),
                false,
                Map.of("aljabr.gguf.unknown", "value"));
        var blankType = new ConversionRequest(
                temporaryDirectory.resolve("blank.gguf").toUri(),
                false,
                Map.of(GgufConversionOptions.OUTPUT_TYPE, "  "));

        assertThrows(IOException.class, () -> GgufConversionOptions.from(unknown));
        assertThrows(IOException.class, () -> GgufConversionOptions.from(blankType));
    }

    @Test
    void rejectsUnsupportedRequantizationBeforeCreatingOutput() throws Exception {
        Path source = temporaryDirectory.resolve("weights.bin");
        Files.write(source, new byte[8]);
        var tensor = new TensorDescriptor(
                "weight", "F32", List.of(2L), "contiguous", null,
                new PayloadReference(source.toUri(), "weights", 0L, 8L,
                        PayloadReference.OffsetBasis.CONTAINER));
        var model = new ModelDescriptor(
                ModelIdentity.of("requantization-check"),
                "decoder",
                "safetensors",
                Map.of(),
                Map.of(),
                List.of(tensor));
        var plan = new ConversionPlan(
                model.identity(),
                "safetensors",
                "gguf",
                new CompatibilityReport(CompatibilityReport.ConversionFidelity.FULL, List.of()));
        Path output = temporaryDirectory.resolve("must-not-exist.gguf");
        var request = new ConversionRequest(
                output.toUri(),
                false,
                Map.of(GgufConversionOptions.OUTPUT_TYPE, "IQ4_XS"));

        IOException failure = assertThrows(IOException.class,
                () -> new AmirGgufConversionExecutor().execute(model, plan, request));

        assertTrue(failure.getMessage().contains("No Java GGUF conversion kernel"));
        assertFalse(Files.exists(output));
    }

    @Test
    void convertsF32ToSupportedTargetsThroughTheStreamingExecutor() throws Exception {
        Path source = temporaryDirectory.resolve("f32-weights.bin");
        java.nio.ByteBuffer values = java.nio.ByteBuffer.allocate(256 * Float.BYTES)
                .order(java.nio.ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < 256; i++) values.putFloat(i == 0 ? 127.0f : (i == 1 ? -127.0f : i / 10.0f));
        Files.write(source, values.array());

        for (String outputType : List.of("F16", "Q2_K", "Q3_K", "Q4_0", "Q4_1", "Q4_K", "Q5_0", "Q5_1", "Q5_K", "Q6_K", "Q8_0")) {
            var payload = new PayloadReference(source.toUri(), "weights", 0L, values.capacity(),
                    PayloadReference.OffsetBasis.CONTAINER);
            var tensor = TensorDescriptor.typed(
                    "weight",
                    tech.kayys.aljabr.spi.model.ir.TensorType.of(
                            tech.kayys.aljabr.spi.model.ir.TensorDataType.F32,
                            tech.kayys.aljabr.spi.model.ir.TensorShape.of(256L)),
                    payload, Map.of());
            var model = new ModelDescriptor(
                    ModelIdentity.of("f32-to-" + outputType.toLowerCase()),
                    "decoder", "safetensors", Map.of(), Map.of(), List.of(tensor));
            var plan = new ConversionPlan(
                    model.identity(), "safetensors", "gguf",
                    new CompatibilityReport(CompatibilityReport.ConversionFidelity.FULL, List.of()));
            Path output = temporaryDirectory.resolve("converted-" + outputType.toLowerCase() + ".gguf");
            var request = new ConversionRequest(
                    output.toUri(), false,
                    Map.of(GgufConversionOptions.OUTPUT_TYPE, outputType));

            var result = new AmirGgufConversionExecutor().execute(model, plan, request);

            long expectedBytes = switch (outputType) {
                case "F16" -> 512L;
                case "Q2_K" -> 84L;
                case "Q3_K" -> 110L;
                case "Q4_0" -> 144L;
                case "Q4_1" -> 160L;
                case "Q4_K" -> 144L;
                case "Q5_0" -> 176L;
                case "Q5_1" -> 192L;
                case "Q5_K" -> 176L;
                case "Q6_K" -> 210L;
                case "Q8_0" -> 272L;
                default -> throw new IllegalArgumentException(outputType);
            };
            assertEquals(expectedBytes, result.payloadBytes());
            try (var reader = new tech.kayys.aljabr.converter.java.gguf.GgufReader(output)) {
                var parsed = reader.read();
                var converted = parsed.findTensor("weight").orElseThrow();
                assertEquals(tech.kayys.aljabr.gguf.core.GgmlType.fromLabel(outputType), converted.type());
                assertEquals(expectedBytes, converted.dataSize());
            }
            var convertedDescriptor = new AmirModelDescriptorReader().read(output).tensors().getFirst();
            assertEquals(outputType, convertedDescriptor.dataType(),
                    "source typed metadata must not override the target GGUF storage type");
        }
    }

    @Test
    void acceptsExplicitOutputTypeWhenItAlreadyMatchesEveryTensor() throws Exception {
        Path source = temporaryDirectory.resolve("source.bin");
        Files.write(source, new byte[8]);
        var tensor = new TensorDescriptor(
                "weight", "F32", List.of(2L), "contiguous", null,
                new PayloadReference(source.toUri(), "weights", 0L, 8L,
                        PayloadReference.OffsetBasis.CONTAINER));
        var model = new ModelDescriptor(
                ModelIdentity.of("preserved-type"),
                "decoder",
                "safetensors",
                Map.of(),
                Map.of(),
                List.of(tensor));
        var plan = new ConversionPlan(
                model.identity(),
                "safetensors",
                "gguf",
                new CompatibilityReport(CompatibilityReport.ConversionFidelity.FULL, List.of()));
        Path output = temporaryDirectory.resolve("preserved-type.gguf");
        var request = new ConversionRequest(
                output.toUri(),
                false,
                Map.of(GgufConversionOptions.OUTPUT_TYPE, "F32"));

        var result = new AmirGgufConversionExecutor().execute(model, plan, request);

        assertEquals(1, result.tensorCount());
        assertTrue(Files.isRegularFile(output));
    }
}
