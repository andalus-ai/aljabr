package tech.kayys.aljabr.converter.ir;

import tech.kayys.aljabr.gguf.core.GgmlType;
import tech.kayys.aljabr.spi.model.ir.TensorDescriptor;

import java.io.IOException;
import java.util.Map;

/** Resolves the Java-native tensor encoders supported by the GGUF converter. */
final class GgufTensorPayloadTransformerRegistry {
    @FunctionalInterface
    private interface Factory {
        GgufTensorPayloadTransformer create(TensorDescriptor tensor, long[] shape) throws IOException;
    }

    private record Conversion(GgmlType source, GgmlType target) {}

    private static final Map<Conversion, Factory> FACTORIES = Map.ofEntries(
            Map.entry(new Conversion(GgmlType.F32, GgmlType.F16),
                    (tensor, shape) -> new F32ToF16TensorTransformer()),
            Map.entry(new Conversion(GgmlType.F32, GgmlType.Q2_K),
                    (tensor, shape) -> requireBlockAlignedFastestDimension(
                            tensor, shape, GgmlType.Q2_K, new F32ToQ2_KTensorTransformer())),
            Map.entry(new Conversion(GgmlType.F32, GgmlType.Q3_K),
                    (tensor, shape) -> requireBlockAlignedFastestDimension(
                            tensor, shape, GgmlType.Q3_K, new F32ToQ3_KTensorTransformer())),
            Map.entry(new Conversion(GgmlType.F32, GgmlType.Q4_0),
                    (tensor, shape) -> requireBlockAlignedFastestDimension(
                            tensor, shape, GgmlType.Q4_0, new F32ToQ4_0TensorTransformer())),
            Map.entry(new Conversion(GgmlType.F32, GgmlType.Q4_K),
                    (tensor, shape) -> requireBlockAlignedFastestDimension(
                            tensor, shape, GgmlType.Q4_K, new F32ToQ4_KTensorTransformer())),
            Map.entry(new Conversion(GgmlType.F32, GgmlType.Q4_1),
                    (tensor, shape) -> requireBlockAlignedFastestDimension(
                            tensor, shape, GgmlType.Q4_1, new F32ToQ4_1TensorTransformer())),
            Map.entry(new Conversion(GgmlType.F32, GgmlType.Q5_0),
                    (tensor, shape) -> requireBlockAlignedFastestDimension(
                            tensor, shape, GgmlType.Q5_0, new F32ToQ5_0TensorTransformer())),
            Map.entry(new Conversion(GgmlType.F32, GgmlType.Q5_1),
                    (tensor, shape) -> requireBlockAlignedFastestDimension(
                            tensor, shape, GgmlType.Q5_1, new F32ToQ5_1TensorTransformer())),
            Map.entry(new Conversion(GgmlType.F32, GgmlType.Q5_K),
                    (tensor, shape) -> requireBlockAlignedFastestDimension(
                            tensor, shape, GgmlType.Q5_K, new F32ToQ5_KTensorTransformer())),
            Map.entry(new Conversion(GgmlType.F32, GgmlType.Q6_K),
                    (tensor, shape) -> requireBlockAlignedFastestDimension(
                            tensor, shape, GgmlType.Q6_K, new F32ToQ6_KTensorTransformer())),
            Map.entry(new Conversion(GgmlType.F32, GgmlType.Q8_0),
                    (tensor, shape) -> requireBlockAlignedFastestDimension(
                            tensor, shape, GgmlType.Q8_0, new F32ToQ8_0TensorTransformer())));

    private GgufTensorPayloadTransformerRegistry() {}

    static GgufTensorPayloadTransformer resolve(
            TensorDescriptor tensor, long[] shape, GgmlType sourceType, GgmlType targetType) throws IOException {
        if (sourceType == targetType) return null;
        Factory factory = FACTORIES.get(new Conversion(sourceType, targetType));
        if (factory == null) {
            throw new IOException("No Java GGUF conversion kernel is registered for "
                    + sourceType.label + " to " + targetType.label + " (tensor '" + tensor.name() + "')");
        }
        return factory.create(tensor, shape);
    }

    private static GgufTensorPayloadTransformer requireBlockAlignedFastestDimension(
            TensorDescriptor tensor, long[] shape, GgmlType type,
            GgufTensorPayloadTransformer transformer) throws IOException {
        if (shape.length == 0 || shape[0] % type.blockSize != 0) {
            throw new IOException(type.label + " tensor '" + tensor.name()
                    + "' requires its fastest-changing dimension to be a multiple of " + type.blockSize);
        }
        return transformer;
    }
}
