package tech.kayys.aljabr.converter.ir;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.spi.model.ir.CompatibilityReport;
import tech.kayys.aljabr.spi.model.ir.ConversionPlan;
import tech.kayys.aljabr.spi.model.ir.ModelIdentity;
import tech.kayys.aljabr.spi.model.ir.ModelDescriptor;
import tech.kayys.aljabr.spi.model.ir.MetadataValue;
import tech.kayys.aljabr.spi.model.ir.TransformationStep;

import java.io.IOException;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class SafetensorsTransformationDispatcherTest {

    @Test
    void resolvesPayloadShapeAndDequantizationOperationsBeforeWriting() throws Exception {
        ConversionPlan plan = plan(List.of(
                step("/tensors/layer.weight/payload", TransformationStep.Action.PRESERVE),
                step("/tensors/layer.weight/shape", TransformationStep.Action.REWRITE),
                step("/tensors/quantized.weight/dataType", TransformationStep.Action.DEQUANTIZE),
                step("/extensions/vendor", TransformationStep.Action.REWRITE)));

        SafetensorsTransformationDispatcher.AppliedPlan applied =
                SafetensorsTransformationDispatcher.dispatch(plan);

        assertTrue(applied.has("/tensors/layer.weight/payload", TransformationStep.Action.PRESERVE));
        assertTrue(applied.has("/tensors/layer.weight/shape", TransformationStep.Action.REWRITE));
        assertTrue(applied.has("/tensors/quantized.weight/dataType", TransformationStep.Action.DEQUANTIZE));
        assertTrue(applied.has("/extensions/vendor", TransformationStep.Action.REWRITE));
    }

    @Test
    void rejectsPlansWithOperationsOutsideTheSafetensorsAdapterContract() {
        ConversionPlan plan = plan(List.of(
                step("/tensors/layer.weight/payload", TransformationStep.Action.CONVERT)));

        IOException error = assertThrows(IOException.class,
                () -> SafetensorsTransformationDispatcher.dispatch(plan));

        assertTrue(error.getMessage().contains("No transformation strategy"));
    }

    @Test
    void requireReportsMissingPlannedOperation() throws Exception {
        SafetensorsTransformationDispatcher.AppliedPlan applied =
                SafetensorsTransformationDispatcher.dispatch(plan(List.of(
                        step("/tensors/layer.weight/payload", TransformationStep.Action.PRESERVE))));

        IOException error = assertThrows(IOException.class,
                () -> applied.require("/tensors/layer.weight/shape", TransformationStep.Action.REWRITE));

        assertTrue(error.getMessage().contains("/tensors/layer.weight/shape"));
    }


    @Test
    void metadataEncoderEmitsOnlyMetadataTransformationsPresentInThePlan() throws Exception {
        ModelDescriptor model = new ModelDescriptor(ModelIdentity.of("metadata-filter"), "llama", "gguf",
                Map.of("general.name", "demo"), Map.of(), List.of())
                .withTypedMetadata(Map.of("general.alignment",
                        new MetadataValue.Scalar(MetadataValue.Kind.UINT32, 32L)));
        ConversionPlan plan = new ConversionPlan(model.identity(), "gguf", "safetensors",
                new CompatibilityReport(CompatibilityReport.ConversionFidelity.FULL, List.of()),
                List.of(step("/metadata/general.name", TransformationStep.Action.REWRITE)));

        Map<String, String> metadata = SafetensorsMetadataEncoder.encode(
                model, SafetensorsTransformationDispatcher.dispatch(plan));

        assertEquals("demo", metadata.get("aljabr.source.metadata.general.name"));
        assertFalse(metadata.keySet().stream().anyMatch(key ->
                key.startsWith(AmirTypedMetadataCodec.PREFIX)));
    }

    private static ConversionPlan plan(List<TransformationStep> steps) {
        return new ConversionPlan(ModelIdentity.of("safetensors-dispatch-test"), "gguf", "safetensors",
                new CompatibilityReport(CompatibilityReport.ConversionFidelity.PARTIAL, List.of()), steps);
    }

    private static TransformationStep step(String path, TransformationStep.Action action) {
        return new TransformationStep(path, action, "source", "target", "test operation");
    }
}
