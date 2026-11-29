package tech.kayys.aljabr.converter.ir;

import tech.kayys.aljabr.spi.model.ir.ModelDescriptor;
import tech.kayys.aljabr.spi.model.ir.TensorDescriptor;

import java.nio.charset.StandardCharsets;
import java.util.Base64;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Encodes the AMIR metadata envelope for Safetensors according to the
 * preflighted transformation plan. It performs no payload or file I/O.
 */
final class SafetensorsMetadataEncoder {
    private SafetensorsMetadataEncoder() { }

    static Map<String, String> encode(
            ModelDescriptor model, SafetensorsTransformationDispatcher.AppliedPlan transformations) {
        Map<String, String> values = new LinkedHashMap<>();
        values.put("aljabr.source.format", "gguf");
        values.put("aljabr.source.architecture", model.architecture());

        model.metadata().forEach((key, value) -> {
            if (transformations.has("/metadata/" + pointerSegment(key),
                    tech.kayys.aljabr.spi.model.ir.TransformationStep.Action.REWRITE)) {
                AmirSourceMetadataCodec.putUnique(values, "aljabr.source.metadata." + key, value,
                        "Safetensors source metadata");
            }
        });
        model.extensions().forEach((key, value) -> {
            if (transformations.has("/extensions/" + pointerSegment(key),
                    tech.kayys.aljabr.spi.model.ir.TransformationStep.Action.REWRITE)) {
                AmirSourceMetadataCodec.putUnique(values, "aljabr.source.extension." + key, value,
                        "Safetensors source extension");
            }
        });

        Map<String, tech.kayys.aljabr.spi.model.ir.MetadataValue> typedMetadata = new LinkedHashMap<>();
        model.typedMetadata().forEach((key, value) -> {
            if (transformations.has("/typedMetadata/" + pointerSegment(key),
                    tech.kayys.aljabr.spi.model.ir.TransformationStep.Action.REWRITE)) {
                typedMetadata.put(key, value);
            }
        });
        AmirTypedMetadataCodec.encode(typedMetadata).forEach((key, value) ->
                AmirSourceMetadataCodec.putUnique(values, key, value, "Safetensors typed metadata"));

        List<TensorDescriptor> typedTensors = model.tensors().stream()
                .filter(tensor -> transformations.has(
                        "/tensors/" + pointerSegment(tensor.name()) + "/type",
                        tech.kayys.aljabr.spi.model.ir.TransformationStep.Action.REWRITE))
                .toList();
        AmirTensorTypeCodec.encode(typedTensors).forEach((key, value) ->
                AmirSourceMetadataCodec.putUnique(values, key, value, "Safetensors typed tensor metadata"));

        model.architectureDescriptor().ifPresent(descriptor -> {
            if (transformations.has("/architectureDescriptor",
                    tech.kayys.aljabr.spi.model.ir.TransformationStep.Action.REWRITE)) {
                AmirSourceMetadataCodec.putUnique(values, AmirArchitectureDescriptorCodec.KEY,
                        AmirArchitectureDescriptorCodec.encode(descriptor),
                        "Safetensors architecture descriptor");
            }
        });

        AmirModelLayerCodec.encode(model).forEach((key, value) -> {
            String path = switch (key) {
                case AmirModelLayerCodec.GRAPHS_KEY -> "/graphs";
                case AmirModelLayerCodec.ASSETS_KEY -> "/assets";
                case AmirModelLayerCodec.COMPONENTS_KEY -> "/components";
                default -> null;
            };
            if (path != null && transformations.has(path,
                    tech.kayys.aljabr.spi.model.ir.TransformationStep.Action.REWRITE)) {
                AmirSourceMetadataCodec.putUnique(values, key, value, "Safetensors model layer metadata");
            }
        });

        for (TensorDescriptor tensor : model.tensors()) {
            tensor.extensions().forEach((key, value) -> {
                String path = "/tensors/" + pointerSegment(tensor.name())
                        + "/extensions/" + pointerSegment(key);
                if (transformations.has(path,
                        tech.kayys.aljabr.spi.model.ir.TransformationStep.Action.REWRITE)) {
                    AmirSourceMetadataCodec.putUnique(values,
                            "aljabr.source.tensor." + keyPart(tensor.name()) + "." + keyPart(key),
                            value, "Safetensors tensor extension");
                }
            });
        }
        return Map.copyOf(values);
    }

    private static String keyPart(String value) {
        return Base64.getUrlEncoder().withoutPadding().encodeToString(value.getBytes(StandardCharsets.UTF_8));
    }

    private static String pointerSegment(String value) {
        return value.replace("~", "~0").replace("/", "~1");
    }
}
