package tech.kayys.aljabr.converter.ir;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import tech.kayys.aljabr.converter.java.gguf.GgufReader;
import tech.kayys.aljabr.gguf.core.GgufModel;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import tech.kayys.aljabr.spi.model.ir.AssetCollection;
import tech.kayys.aljabr.spi.model.ir.AssetReference;
import tech.kayys.aljabr.spi.model.ir.ComponentCollection;
import tech.kayys.aljabr.spi.model.ir.TensorType;
import tech.kayys.aljabr.spi.model.ir.TensorShape;
import tech.kayys.aljabr.spi.model.ir.TensorDataType;
import tech.kayys.aljabr.spi.model.ir.GraphValue;
import tech.kayys.aljabr.spi.model.ir.GraphSignature;
import tech.kayys.aljabr.spi.model.ir.GraphDescriptor;
import tech.kayys.aljabr.spi.model.ir.GraphCollection;
import tech.kayys.aljabr.spi.model.ir.ComponentGraphBinding;
import tech.kayys.aljabr.spi.model.ir.ConfigurationValue;
import tech.kayys.aljabr.spi.model.ir.ModelComponent;
import tech.kayys.aljabr.spi.model.ir.ModelComponentKind;
import tech.kayys.aljabr.spi.model.ir.CompatibilityReport;
import tech.kayys.aljabr.spi.model.ir.ConversionPlan;
import tech.kayys.aljabr.spi.model.ir.ConversionRequest;
import tech.kayys.aljabr.spi.model.ir.ModelDescriptor;
import tech.kayys.aljabr.spi.model.ir.ModelIdentity;
import tech.kayys.aljabr.spi.model.ir.MetadataValue;
import tech.kayys.aljabr.spi.model.ir.ModelConversionExecutors;
import tech.kayys.aljabr.spi.model.ir.PayloadReference;
import tech.kayys.aljabr.spi.model.ir.TensorDescriptor;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.*;

class AmirGgufConversionExecutorTest {

    @TempDir
    Path temporaryDirectory;

    @Test
    void discoversAsTargetFormatExecutor() {
        var executor = new AmirGgufConversionExecutor();
        assertTrue(executor.supports("safetensors", "gguf"));
        assertTrue(executor.supports("gguf", "GGUF"));
        assertFalse(executor.supports("safetensors", "safetensors"));
    }

    @Test
    void discoversProviderThroughModelConversionExecutorService() {
        assertInstanceOf(AmirGgufConversionExecutor.class,
                ModelConversionExecutors.find("safetensors", "gguf").orElseThrow());
    }

    @Test
    void streamsSafetensorsPayloadIntoGgufAndCarriesMetadata() throws Exception {
        Path source = writeSafetensors();
        var payload = new PayloadReference(source.toUri(), source.getFileName().toString(),
                0L, 8L, PayloadReference.OffsetBasis.DATA_SECTION);
        var tensor = new TensorDescriptor("weight", "F32", List.of(2L), "unknown", null, payload,
                Map.of("vendor.layout", "row-major"));
        var model = new ModelDescriptor(ModelIdentity.of("tiny"), "decoder", "safetensors",
                Map.of("model_type", "decoder"), Map.of("vendor.source", "checkpoint-v1"), List.of(tensor));
        var plan = plan(model, CompatibilityReport.ConversionFidelity.FULL);
        Path output = temporaryDirectory.resolve("out/model.gguf");

        var result = new AmirGgufConversionExecutor().execute(
                model, plan, ConversionRequest.to(output.toUri()));

        assertEquals("safetensors", result.sourceFormat());
        assertEquals("gguf", result.targetFormat());
        assertEquals(output.toAbsolutePath().normalize().toUri(), result.output());
        assertEquals(1, result.tensorCount());
        assertEquals(8L, result.payloadBytes());
        assertTrue(result.untransferredMetadataKeys().isEmpty());

        byte[] written = Files.readAllBytes(output);
        ByteBuffer header = ByteBuffer.wrap(written).order(ByteOrder.LITTLE_ENDIAN);
        assertEquals(0x46554747, header.getInt());
        assertEquals(3, header.getInt());
        assertEquals(1L, header.getLong());
        assertTrue(new String(written, java.nio.charset.StandardCharsets.ISO_8859_1)
                .contains("aljabr.source.metadata.model_type"));
        long dataStart = dataStart(written);
        assertArrayEquals(new byte[] {1, 2, 3, 4, 5, 6, 7, 8},
                java.util.Arrays.copyOfRange(written, Math.toIntExact(dataStart),
                        Math.toIntExact(dataStart + 8)));
    }

    @Test
    void roundTripsSafetensorsPayloadThroughGgufWithoutChangingScalarBytes() throws Exception {
        Path source = writeSafetensors();
        var payload = new PayloadReference(source.toUri(), source.getFileName().toString(),
                0L, 8L, PayloadReference.OffsetBasis.DATA_SECTION);
        var tensor = new TensorDescriptor("weight", "F32", List.of(2L), "contiguous", null, payload);
        var model = new ModelDescriptor(ModelIdentity.of("payload-roundtrip"), "decoder", "safetensors",
                Map.of(), Map.of(), List.of(tensor));
        Path gguf = temporaryDirectory.resolve("payload-roundtrip.gguf");
        Path safetensors = temporaryDirectory.resolve("payload-roundtrip.safetensors");

        new AmirGgufConversionExecutor().execute(model,
                plan(model, CompatibilityReport.ConversionFidelity.FULL),
                ConversionRequest.to(gguf.toUri()));

        ModelDescriptor restoredGguf = new AmirModelDescriptorReader().read(gguf);
        SafetensorsTargetCapability capability = new SafetensorsTargetCapability();
        var reversePlan = new ConversionPlan(
                restoredGguf.identity(), "gguf", "safetensors",
                capability.assess(restoredGguf), capability.planTransformations(restoredGguf));
        new AmirGgufToSafetensorsConversionExecutor().execute(
                restoredGguf, reversePlan, ConversionRequest.to(safetensors.toUri()));

        byte[] converted = Files.readAllBytes(safetensors);
        JsonObject tensorHeader = JsonParser.parseString(new String(
                converted, Long.BYTES,
                Math.toIntExact(ByteBuffer.wrap(converted).order(ByteOrder.LITTLE_ENDIAN).getLong()),
                java.nio.charset.StandardCharsets.UTF_8)).getAsJsonObject().getAsJsonObject("weight");
        assertEquals("F32", tensorHeader.get("dtype").getAsString());
        assertEquals(List.of(2), tensorHeader.getAsJsonArray("shape").asList().stream()
                .map(value -> value.getAsInt()).toList());
        int dataStart = Math.toIntExact(Long.BYTES
                + ByteBuffer.wrap(converted).order(ByteOrder.LITTLE_ENDIAN).getLong());
        assertArrayEquals(new byte[] {1, 2, 3, 4, 5, 6, 7, 8},
                java.util.Arrays.copyOfRange(converted, dataStart, dataStart + 8));
    }

    @Test
    void roundTripsMultidimensionalSafetensorsShapeThroughGguf() throws Exception {
        byte[] values = ByteBuffer.allocate(24).order(ByteOrder.LITTLE_ENDIAN)
                .putFloat(1).putFloat(2).putFloat(3).putFloat(4).putFloat(5).putFloat(6).array();
        byte[] header = "{\"weight\":{\"dtype\":\"F32\",\"shape\":[2,3],\"data_offsets\":[0,24]}}"
                .getBytes(java.nio.charset.StandardCharsets.UTF_8);
        int padding = (int) ((8 - (Long.BYTES + header.length) % 8) % 8);
        byte[] padded = java.util.Arrays.copyOf(header, header.length + padding);
        java.util.Arrays.fill(padded, header.length, padded.length, (byte) ' ');
        ByteBuffer file = ByteBuffer.allocate(Long.BYTES + padded.length + values.length)
                .order(ByteOrder.LITTLE_ENDIAN);
        file.putLong(padded.length).put(padded).put(values);
        Path source = temporaryDirectory.resolve("matrix.safetensors");
        Files.write(source, file.array());

        var payload = new PayloadReference(source.toUri(), source.getFileName().toString(),
                0L, values.length, PayloadReference.OffsetBasis.DATA_SECTION);
        var tensor = new TensorDescriptor("weight", "F32", List.of(2L, 3L), "contiguous", null, payload);
        var model = new ModelDescriptor(ModelIdentity.of("matrix-roundtrip"), "decoder", "safetensors",
                Map.of(), Map.of(), List.of(tensor));
        Path gguf = temporaryDirectory.resolve("matrix-roundtrip.gguf");
        Path restored = temporaryDirectory.resolve("matrix-roundtrip.safetensors");

        new AmirGgufConversionExecutor().execute(model,
                plan(model, CompatibilityReport.ConversionFidelity.FULL),
                ConversionRequest.to(gguf.toUri()));

        ModelDescriptor restoredGguf = new AmirModelDescriptorReader().read(gguf);
        SafetensorsTargetCapability capability = new SafetensorsTargetCapability();
        var reversePlan = new ConversionPlan(
                restoredGguf.identity(), "gguf", "safetensors",
                capability.assess(restoredGguf), capability.planTransformations(restoredGguf));
        new AmirGgufToSafetensorsConversionExecutor().execute(
                restoredGguf, reversePlan, ConversionRequest.to(restored.toUri()));

        byte[] converted = Files.readAllBytes(restored);
        JsonObject tensorHeader = JsonParser.parseString(new String(
                converted, Long.BYTES,
                Math.toIntExact(ByteBuffer.wrap(converted).order(ByteOrder.LITTLE_ENDIAN).getLong()),
                java.nio.charset.StandardCharsets.UTF_8)).getAsJsonObject().getAsJsonObject("weight");
        assertEquals(List.of(2, 3), tensorHeader.getAsJsonArray("shape").asList().stream()
                .map(value -> value.getAsInt()).toList());
        int dataStart = Math.toIntExact(Long.BYTES
                + ByteBuffer.wrap(converted).order(ByteOrder.LITTLE_ENDIAN).getLong());
        assertArrayEquals(values, java.util.Arrays.copyOfRange(converted, dataStart, dataStart + values.length));
    }

    @Test
    void roundTripsTypedAssetsAndComponentsThroughGguf() throws Exception {
        Path source = writeSafetensors();
        var payload = new PayloadReference(source.toUri(), source.getFileName().toString(),
                0L, 8L, PayloadReference.OffsetBasis.DATA_SECTION);
        var tensor = new TensorDescriptor("weight", "F32", List.of(2L), "contiguous", null, payload);
        var model = new ModelDescriptor(ModelIdentity.of("model-layers"), "decoder", "safetensors",
                Map.of(), Map.of(), List.of(tensor))
                .withGraphCollection(new GraphCollection(List.of(GraphDescriptor.of(
                        "vision-encoder",
                        List.of(new GraphValue("pixels", TensorType.of(
                                TensorDataType.F32, TensorShape.of(1)))),
                        List.of(),
                        new GraphSignature(Map.of("pixels", "pixels"), Map.of("embedding", "pixels"))))))
                .withAssetCollection(new AssetCollection(List.of(
                        AssetReference.of("tokenizer", "assets/tokenizer.json"))))
                .withComponentCollection(new ComponentCollection(List.of(new ModelComponent(
                        "text-tokenizer", ModelComponentKind.TOKENIZER,
                        Map.of("normalization", new ConfigurationValue.StringValue("NFKC")),
                        List.of("tokenizer"),
                        List.of(new ComponentGraphBinding("vision-encoder",
                                Map.of("image", "pixels"), Map.of("embedding", "embedding"))),
                        Map.of("vendor.impl", "custom")))));
        Path output = temporaryDirectory.resolve("model-layers.gguf");

        var result = new AmirGgufConversionExecutor().execute(model,
                plan(model, CompatibilityReport.ConversionFidelity.FULL),
                ConversionRequest.to(output.toUri()));

        assertTrue(result.untransferredMetadataKeys().isEmpty());
        ModelDescriptor restored = new AmirModelDescriptorReader().read(output);
        assertEquals(model.graphCollection(), restored.graphCollection());
        assertEquals(model.assetCollection(), restored.assetCollection());
        assertEquals(model.componentCollection(), restored.componentCollection());

        Path restoredSafetensors = temporaryDirectory.resolve("model-layers-roundtrip.safetensors");
        SafetensorsTargetCapability capability = new SafetensorsTargetCapability();
        var reversePlan = new ConversionPlan(restored.identity(), "gguf", "safetensors",
                capability.assess(restored), capability.planTransformations(restored));
        new AmirGgufToSafetensorsConversionExecutor().execute(
                restored, reversePlan, ConversionRequest.to(restoredSafetensors.toUri()));

        ModelDescriptor restoredFromSafetensors = new AmirModelDescriptorReader().read(restoredSafetensors);
        assertEquals(model.graphCollection(), restoredFromSafetensors.graphCollection());
        assertEquals(model.assetCollection(), restoredFromSafetensors.assetCollection());
        assertEquals(model.componentCollection(), restoredFromSafetensors.componentCollection());
    }

    @Test
    void partialPlanRequiresAcknowledgementAndRetainsOpaqueExtensions() throws Exception {
        Path source = writeSafetensors();
        var payload = new PayloadReference(source.toUri(), source.getFileName().toString(),
                0L, 8L, PayloadReference.OffsetBasis.DATA_SECTION);
        var model = new ModelDescriptor(ModelIdentity.of("partial"), "unknown", "safetensors",
                Map.of(), Map.of("vendor.note", "keep-as-metadata"),
                List.of(new TensorDescriptor("weight", "F32", List.of(2L), "unknown", null, payload)));
        var executor = new AmirGgufConversionExecutor();
        Path output = temporaryDirectory.resolve("partial.gguf");
        var plan = plan(model, CompatibilityReport.ConversionFidelity.PARTIAL);

        assertThrows(java.io.IOException.class, () -> executor.execute(
                model, plan, ConversionRequest.to(output.toUri())));
        var request = new ConversionRequest(output.toUri(), true, Map.of());
        var result = executor.execute(model, plan, request);

        assertTrue(Files.exists(output));
        assertTrue(result.untransferredMetadataKeys().isEmpty(),
                "opaque string extensions are retained as namespaced GGUF metadata");
    }

    @Test
    void rejectsPayloadByteLengthMismatchBeforeCreatingOutput() throws Exception {
        Path source = writeSafetensors();
        var payload = new PayloadReference(source.toUri(), source.getFileName().toString(),
                0L, 4L, PayloadReference.OffsetBasis.DATA_SECTION);
        var model = new ModelDescriptor(ModelIdentity.of("bad"), "decoder", "safetensors",
                Map.of(), Map.of(), List.of(
                        new TensorDescriptor("weight", "F32", List.of(2L), "unknown", null, payload)));
        Path output = temporaryDirectory.resolve("invalid.gguf");

        assertThrows(java.io.IOException.class, () -> new AmirGgufConversionExecutor().execute(
                model, plan(model, CompatibilityReport.ConversionFidelity.FULL),
                ConversionRequest.to(output.toUri())));
        assertFalse(Files.exists(output));
    }

    @Test
    void writesTypedAmirMetadataAsNativeGgufScalarAndArrayValues() throws Exception {
        Path source = writeSafetensors();
        var payload = new PayloadReference(source.toUri(), source.getFileName().toString(),
                0L, 8L, PayloadReference.OffsetBasis.DATA_SECTION);
        var tensor = new TensorDescriptor("weight", "F32", List.of(2L), "contiguous", null, payload);
        var typed = Map.<String, MetadataValue>of(
                "general.quantization_version",
                new MetadataValue.Scalar(MetadataValue.Kind.UINT32, 42L),
                "general.alignment",
                new MetadataValue.Scalar(MetadataValue.Kind.UINT32, 64L),
                "tokenizer.ggml.tokens",
                new MetadataValue.Array(MetadataValue.Kind.STRING, List.of(
                        MetadataValue.string("alpha"), MetadataValue.string("beta"))));
        var model = new ModelDescriptor(ModelIdentity.of("typed"), "decoder", "safetensors",
                Map.of(), Map.of(), List.of(tensor)).withTypedMetadata(typed);
        Path output = temporaryDirectory.resolve("typed.gguf");

        new AmirGgufConversionExecutor().execute(model,
                plan(model, CompatibilityReport.ConversionFidelity.FULL),
                ConversionRequest.to(output.toUri()));

        try (var reader = new tech.kayys.aljabr.gguf.loader.GGUFReader(output)) {
            var parsed = new tech.kayys.aljabr.gguf.loader.GGUFParser()
                    .parse(reader.segment(), reader.arena());
            var version = assertInstanceOf(tech.kayys.aljabr.gguf.core.GgufMetaValue.UInt32Val.class,
                    parsed.typedMetadata().get("general.quantization_version"));
            assertEquals(42L, version.value());
            var alignment = assertInstanceOf(tech.kayys.aljabr.gguf.core.GgufMetaValue.UInt32Val.class,
                    parsed.typedMetadata().get("general.alignment"));
            assertEquals(64L, alignment.value());
            assertEquals(0L, parsed.dataStart() % 64L);
            var tokens = assertInstanceOf(tech.kayys.aljabr.gguf.core.GgufMetaValue.ArrayVal.class,
                    parsed.typedMetadata().get("tokenizer.ggml.tokens"));
            assertEquals(tech.kayys.aljabr.gguf.core.GgufMetaType.STRING, tokens.elementType());
            assertEquals("beta", ((tech.kayys.aljabr.gguf.core.GgufMetaValue.StringVal)
                    tokens.elements().get(1)).value());
        }
    }

    @Test
    void roundTripsTypedMetadataArchitectureAndOpaqueExtensionsBetweenSafetensorsAndGguf() throws Exception {
        Path source = writeSafetensors();
        var payload = new PayloadReference(source.toUri(), source.getFileName().toString(),
                0L, 8L, PayloadReference.OffsetBasis.DATA_SECTION);
        var tensor = new TensorDescriptor("weight", "F32", List.of(2L), "contiguous", null, payload,
                Map.of("vendor.tensor-role", "projection"));
        var typedMetadata = Map.<String, MetadataValue>of(
                "general.description", MetadataValue.string("metadata round-trip fixture"),
                "general.quantization_version",
                new MetadataValue.Scalar(MetadataValue.Kind.UINT32, 7L),
                "tokenizer.ggml.tokens",
                new MetadataValue.Array(MetadataValue.Kind.STRING, List.of(
                        MetadataValue.string("alpha"), MetadataValue.string("beta"))));
        var architectureDescriptor = tech.kayys.aljabr.spi.model.ir.ArchitectureDescriptor.of(
                "decoder",
                tech.kayys.aljabr.spi.model.ir.ArchitectureFamily.custom("transformer.decoder"),
                new tech.kayys.aljabr.spi.model.ir.ArchitectureConfiguration(
                        Map.of("normalization", new ConfigurationValue.StringValue("RMSNorm")),
                        Map.of("vendor.config", "preserve-me")));
        var model = new ModelDescriptor(ModelIdentity.of("metadata-roundtrip"), "decoder", "safetensors",
                Map.of("framework", "fixture", "revision", "r17"),
                Map.of("vendor.model-note", "opaque-model-extension"), List.of(tensor))
                .withTypedMetadata(typedMetadata)
                .withArchitectureDescriptor(architectureDescriptor);
        Path gguf = temporaryDirectory.resolve("metadata-roundtrip.gguf");
        Path restoredSafetensors = temporaryDirectory.resolve("metadata-roundtrip.safetensors");

        new AmirGgufConversionExecutor().execute(model,
                plan(model, CompatibilityReport.ConversionFidelity.FULL),
                ConversionRequest.to(gguf.toUri()));

        ModelDescriptor parsedGguf = new AmirModelDescriptorReader().read(gguf);
        assertEquals("metadata round-trip fixture",
                ((MetadataValue.Scalar) parsedGguf.typedMetadata().get("general.description")).value());
        assertEquals(typedMetadata.get("tokenizer.ggml.tokens"),
                parsedGguf.typedMetadata().get("tokenizer.ggml.tokens"));
        model.metadata().forEach((key, value) -> assertEquals(value, parsedGguf.metadata().get(key)));
        assertEquals(model.extensions(), parsedGguf.extensions());
        assertEquals("projection", parsedGguf.tensors().getFirst().extensions().get("vendor.tensor-role"));
        assertEquals(architectureDescriptor, parsedGguf.architectureDescriptor().orElseThrow());

        SafetensorsTargetCapability capability = new SafetensorsTargetCapability();
        var reversePlan = new ConversionPlan(parsedGguf.identity(), "gguf", "safetensors",
                capability.assess(parsedGguf), capability.planTransformations(parsedGguf));
        new AmirGgufToSafetensorsConversionExecutor().execute(
                parsedGguf, reversePlan, ConversionRequest.to(restoredSafetensors.toUri()));

        ModelDescriptor restored = new AmirModelDescriptorReader().read(restoredSafetensors);
        typedMetadata.forEach((key, value) -> assertEquals(value, restored.typedMetadata().get(key)));
        model.metadata().forEach((key, value) -> assertEquals(value, restored.metadata().get(key)));
        assertEquals(model.extensions(), restored.extensions());
        assertEquals("projection", restored.tensors().getFirst().extensions().get("vendor.tensor-role"));
        assertEquals(architectureDescriptor, restored.architectureDescriptor().orElseThrow());
    }

    @Test
    void roundTripsTypedTensorShapeLayoutAndQuantizationMetadataBetweenSafetensorsAndGguf() throws Exception {
        Path source = writeSafetensors();
        var payload = new PayloadReference(source.toUri(), source.getFileName().toString(),
                0L, 8L, PayloadReference.OffsetBasis.DATA_SECTION);
        var tensorType = TensorType.of(TensorDataType.F32, TensorShape.of(2))
                .withLayout(new tech.kayys.aljabr.spi.model.ir.TensorLayout("strided", List.of(1L)));
        var tensor = TensorDescriptor.typed("weight", tensorType, payload, Map.of("vendor.role", "projection"));
        var model = new ModelDescriptor(ModelIdentity.of("typed-tensor-roundtrip"), "decoder", "safetensors",
                Map.of(), Map.of(), List.of(tensor));
        Path gguf = temporaryDirectory.resolve("typed-tensor-roundtrip.gguf");
        Path restoredSafetensors = temporaryDirectory.resolve("typed-tensor-roundtrip.safetensors");

        new AmirGgufConversionExecutor().execute(model,
                plan(model, CompatibilityReport.ConversionFidelity.FULL),
                ConversionRequest.to(gguf.toUri()));

        ModelDescriptor parsedGguf = new AmirModelDescriptorReader().read(gguf);
        assertEquals(tensorType, parsedGguf.tensors().getFirst().tensorType().orElseThrow());
        assertEquals("projection", parsedGguf.tensors().getFirst().extensions().get("vendor.role"));

        SafetensorsTargetCapability capability = new SafetensorsTargetCapability();
        var reversePlan = new ConversionPlan(parsedGguf.identity(), "gguf", "safetensors",
                capability.assess(parsedGguf), capability.planTransformations(parsedGguf));
        new AmirGgufToSafetensorsConversionExecutor().execute(
                parsedGguf, reversePlan, ConversionRequest.to(restoredSafetensors.toUri()));

        ModelDescriptor restored = new AmirModelDescriptorReader().read(restoredSafetensors);
        assertEquals(tensorType, restored.tensors().getFirst().tensorType().orElseThrow());
        assertEquals("projection", restored.tensors().getFirst().extensions().get("vendor.role"));
    }

    private Path writeSafetensors() throws Exception {
        byte[] header = "{\"weight\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}"
                .getBytes(java.nio.charset.StandardCharsets.UTF_8);
        int padding = (int) ((8 - (Long.BYTES + header.length) % 8) % 8);
        byte[] padded = java.util.Arrays.copyOf(header, header.length + padding);
        java.util.Arrays.fill(padded, header.length, padded.length, (byte) ' ');
        ByteBuffer file = ByteBuffer.allocate(Long.BYTES + padded.length + 8).order(ByteOrder.LITTLE_ENDIAN);
        file.putLong(padded.length).put(padded).put(new byte[] {1, 2, 3, 4, 5, 6, 7, 8});
        Path path = temporaryDirectory.resolve("source.safetensors");
        Files.write(path, file.array());
        return path;
    }

    private static long dataStart(byte[] gguf) {
        ByteBuffer buffer = ByteBuffer.wrap(gguf).order(ByteOrder.LITTLE_ENDIAN);
        buffer.position(16);
        long metadataCount = buffer.getLong();
        for (long i = 0; i < metadataCount; i++) {
            skipString(buffer);
            int type = buffer.getInt();
            switch (type) {
                case 0, 1, 7 -> buffer.position(buffer.position() + 1);
                case 2, 3 -> buffer.position(buffer.position() + 2);
                case 4, 5, 6 -> buffer.position(buffer.position() + 4);
                case 8 -> skipString(buffer);
                case 9 -> throw new AssertionError("unexpected metadata array");
                case 10, 11, 12 -> buffer.position(buffer.position() + 8);
                default -> throw new AssertionError("unknown metadata type " + type);
            }
        }
        long tensorCount = ByteBuffer.wrap(gguf).order(ByteOrder.LITTLE_ENDIAN).getLong(8);
        for (long i = 0; i < tensorCount; i++) {
            skipString(buffer);
            int dimensions = buffer.getInt();
            buffer.position(buffer.position() + dimensions * Long.BYTES + Integer.BYTES + Long.BYTES);
        }
        return (buffer.position() + 31L) & ~31L;
    }

    private static void skipString(ByteBuffer buffer) {
        long length = buffer.getLong();
        buffer.position(Math.toIntExact(buffer.position() + length));
    }

    private static ConversionPlan plan(ModelDescriptor model, CompatibilityReport.ConversionFidelity fidelity) {
        var diagnostics = fidelity == CompatibilityReport.ConversionFidelity.PARTIAL
                ? List.of(new CompatibilityReport.Diagnostic(
                        CompatibilityReport.Severity.WARNING, "OPAQUE_METADATA",
                        "Opaque extensions are carried in namespaced GGUF metadata"))
                : List.<CompatibilityReport.Diagnostic>of();
        return new ConversionPlan(model.identity(), model.sourceFormat(), "gguf",
                new CompatibilityReport(fidelity, diagnostics));
    }
    @TempDir Path temp;

    @Test
    void convertsSafetensorsPayloadWithoutMaterializingOrChangingBytes() throws Exception {
        Path source = temp.resolve("tensor.data");
        byte[] payload = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN)
                .putFloat(1.5f).putFloat(-3.0f).array();
        Files.write(source, payload);
        Path output = temp.resolve("model.gguf");

        var tensor = new TensorDescriptor("weight", "F32", List.of(2L), "contiguous",
                null, new PayloadReference(source.toUri(), "weights", 0, 8,
                PayloadReference.OffsetBasis.CONTAINER));
        var model = new ModelDescriptor(ModelIdentity.of("fixture"), "test", "safetensors",
                Map.of("framework", "fixture"), Map.of(), List.of(tensor));
        var compatibility = new CompatibilityReport(CompatibilityReport.ConversionFidelity.FULL, List.of());
        var plan = new ConversionPlan(model.identity(), "safetensors", "gguf", compatibility);
        var request = ConversionRequest.to(output.toUri());

        var result = new AmirGgufConversionExecutor().execute(model, plan, request);
        byte[] written = Files.readAllBytes(output);
        ByteBuffer header = ByteBuffer.wrap(written).order(ByteOrder.LITTLE_ENDIAN);

        assertEquals(0x46554747, header.getInt());
        assertEquals(3, header.getInt());
        assertEquals(1L, result.tensorCount());
        assertEquals(8L, result.payloadBytes());
        assertEquals("gguf", result.targetFormat());

        // Validate the complete output with Aljabr's existing GGUF reader,
        // not only by scanning for the source byte sequence.
        try (GgufReader reader = new GgufReader(output)) {
            GgufModel parsed = reader.read();
            var parsedTensor = parsed.findTensor("weight").orElseThrow();
            assertEquals(tech.kayys.aljabr.gguf.core.GgmlType.F32, parsedTensor.type());
            assertArrayEquals(new long[] {2L}, parsedTensor.shape());
            assertEquals(payload.length, parsedTensor.dataSize());
            assertArrayEquals(payload, java.util.Arrays.copyOfRange(
                    parsed.tensorData(), Math.toIntExact(parsedTensor.dataOffset()),
                    Math.toIntExact(parsedTensor.dataOffset() + parsedTensor.dataSize())));
            assertEquals("test", parsed.architecture());
        }
    }

    @Test
    void resolvesSafetensorsDataSectionRelativeOffsets() throws Exception {
        Path source = temp.resolve("container.safetensors");
        byte[] payload = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putFloat(7f).array();
        byte[] header = "{}".getBytes(java.nio.charset.StandardCharsets.UTF_8);
        ByteBuffer file = ByteBuffer.allocate(8 + header.length + payload.length).order(ByteOrder.LITTLE_ENDIAN);
        file.putLong(header.length).put(header).put(payload);
        Files.write(source, file.array());

        var tensor = new TensorDescriptor("scalar", "F32", List.of(1L), "contiguous", null,
                new PayloadReference(source.toUri(), "weights", 0, 4,
                        PayloadReference.OffsetBasis.DATA_SECTION));
        var model = new ModelDescriptor(ModelIdentity.of("offset-fixture"), "test", "safetensors",
                Map.of(), Map.of(), List.of(tensor));
        var report = new CompatibilityReport(CompatibilityReport.ConversionFidelity.FULL, List.of());
        Path output = temp.resolve("offset.gguf");
        new AmirGgufConversionExecutor().execute(model,
                new ConversionPlan(model.identity(), "safetensors", "gguf", report),
                ConversionRequest.to(output.toUri()));
        assertTrue(Files.size(output) > payload.length);
    }

    @Test
    void convertsAmirScalarShapeToExplicitSingleElementGgufDimension() throws Exception {
        Path source = temp.resolve("scalar.bin");
        byte[] payload = ByteBuffer.allocate(4).order(ByteOrder.LITTLE_ENDIAN).putFloat(2.5f).array();
        Files.write(source, payload);
        var tensor = new TensorDescriptor("scalar", "F32", List.of(), "contiguous", null,
                new PayloadReference(source.toUri(), "weights", 0, payload.length,
                        PayloadReference.OffsetBasis.CONTAINER));
        var model = new ModelDescriptor(ModelIdentity.of("scalar-fixture"), "test", "safetensors",
                Map.of(), Map.of(), List.of(tensor));
        var report = new CompatibilityReport(CompatibilityReport.ConversionFidelity.FULL, List.of());
        Path output = temp.resolve("scalar.gguf");

        var result = new AmirGgufConversionExecutor().execute(model,
                new ConversionPlan(model.identity(), "safetensors", "gguf", report),
                ConversionRequest.to(output.toUri()));

        assertEquals(1L, result.tensorCount());
        assertEquals(4L, result.payloadBytes());
        try (GgufReader reader = new GgufReader(output)) {
            GgufModel parsed = reader.read();
            var parsedTensor = parsed.findTensor("scalar").orElseThrow();
            assertArrayEquals(new long[] {1L}, parsedTensor.shape());
            assertEquals(4L, parsedTensor.dataSize());
            assertArrayEquals(payload, java.util.Arrays.copyOfRange(
                    parsed.tensorData(), Math.toIntExact(parsedTensor.dataOffset()),
                    Math.toIntExact(parsedTensor.dataOffset() + parsedTensor.dataSize())));
        }
    }

    @Test
    void refusesImplicitQuantizationAndUnsupportedOptions() throws Exception {
        Path source = temp.resolve("quant.bin");
        Files.write(source, new byte[1]);
        var tensor = new TensorDescriptor("weight", "U8", List.of(1L), "contiguous", null,
                new PayloadReference(source.toUri(), "weights", 0, 1,
                        PayloadReference.OffsetBasis.CONTAINER));
        var model = new ModelDescriptor(ModelIdentity.of("unsupported"), "test", "safetensors",
                Map.of(), Map.of(), List.of(tensor));
        var report = new CompatibilityReport(CompatibilityReport.ConversionFidelity.FULL, List.of());
        var plan = new ConversionPlan(model.identity(), "safetensors", "gguf", report);
        assertThrows(java.io.IOException.class, () -> new AmirGgufConversionExecutor().execute(
                model, plan, new ConversionRequest(temp.resolve("bad.gguf").toUri(), false,
                        Map.of("gguf.quantization", "Q4_K"))));
    }

}
