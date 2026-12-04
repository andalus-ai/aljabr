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
    void rejectsRequantizationBeforeCreatingOutput() throws Exception {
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
                Map.of(GgufConversionOptions.OUTPUT_TYPE, "Q8_0"));

        IOException failure = assertThrows(IOException.class,
                () -> new AmirGgufConversionExecutor().execute(model, plan, request));

        assertTrue(failure.getMessage().contains("no compatible conversion kernel"));
        assertFalse(Files.exists(output));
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
