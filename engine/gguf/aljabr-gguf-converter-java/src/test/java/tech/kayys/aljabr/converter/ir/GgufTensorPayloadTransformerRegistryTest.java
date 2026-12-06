package tech.kayys.aljabr.converter.ir;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.gguf.core.GgmlType;
import tech.kayys.aljabr.spi.model.ir.TensorDescriptor;

import java.io.IOException;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class GgufTensorPayloadTransformerRegistryTest {

    @Test
    void resolvesRegisteredF32TargetEncoders() throws Exception {
        var tensor = new TensorDescriptor("weight", "F32", List.of(256L), "contiguous", null, null);

        assertInstanceOf(F32ToF16TensorTransformer.class,
                GgufTensorPayloadTransformerRegistry.resolve(tensor, new long[] {256}, GgmlType.F32, GgmlType.F16));
        assertInstanceOf(F32ToQ2_KTensorTransformer.class,
                GgufTensorPayloadTransformerRegistry.resolve(tensor, new long[] {256}, GgmlType.F32, GgmlType.Q2_K));
        assertInstanceOf(F32ToQ3_KTensorTransformer.class,
                GgufTensorPayloadTransformerRegistry.resolve(tensor, new long[] {256}, GgmlType.F32, GgmlType.Q3_K));
        assertInstanceOf(F32ToQ4_0TensorTransformer.class,
                GgufTensorPayloadTransformerRegistry.resolve(tensor, new long[] {256}, GgmlType.F32, GgmlType.Q4_0));
        assertInstanceOf(F32ToQ4_KTensorTransformer.class,
                GgufTensorPayloadTransformerRegistry.resolve(tensor, new long[] {256}, GgmlType.F32, GgmlType.Q4_K));
        assertInstanceOf(F32ToQ4_1TensorTransformer.class,
                GgufTensorPayloadTransformerRegistry.resolve(tensor, new long[] {256}, GgmlType.F32, GgmlType.Q4_1));
        assertInstanceOf(F32ToQ5_0TensorTransformer.class,
                GgufTensorPayloadTransformerRegistry.resolve(tensor, new long[] {256}, GgmlType.F32, GgmlType.Q5_0));
        assertInstanceOf(F32ToQ5_1TensorTransformer.class,
                GgufTensorPayloadTransformerRegistry.resolve(tensor, new long[] {256}, GgmlType.F32, GgmlType.Q5_1));
        assertInstanceOf(F32ToQ5_KTensorTransformer.class,
                GgufTensorPayloadTransformerRegistry.resolve(tensor, new long[] {256}, GgmlType.F32, GgmlType.Q5_K));
        assertInstanceOf(F32ToQ6_KTensorTransformer.class,
                GgufTensorPayloadTransformerRegistry.resolve(tensor, new long[] {256}, GgmlType.F32, GgmlType.Q6_K));
        assertInstanceOf(F32ToQ8_0TensorTransformer.class,
                GgufTensorPayloadTransformerRegistry.resolve(tensor, new long[] {256}, GgmlType.F32, GgmlType.Q8_0));
    }

    @Test
    void preservesSourceRepresentationWithoutTransformer() throws Exception {
        var tensor = new TensorDescriptor("weight", "F32", List.of(16L), "contiguous", null, null);
        assertNull(GgufTensorPayloadTransformerRegistry.resolve(
                tensor, new long[] {16}, GgmlType.F32, GgmlType.F32));
    }

    @Test
    void rejectsQuantizedRowsWhoseFastestDimensionBreaksBlockBoundaries() {
        var tensor = new TensorDescriptor("weight", "F32", List.of(16L, 2L), "contiguous", null, null);
        for (GgmlType target : List.of(GgmlType.Q2_K, GgmlType.Q3_K, GgmlType.Q4_0, GgmlType.Q4_1, GgmlType.Q5_0,
                GgmlType.Q5_1, GgmlType.Q5_K, GgmlType.Q4_K, GgmlType.Q6_K, GgmlType.Q8_0)) {
            assertThrows(IOException.class, () -> GgufTensorPayloadTransformerRegistry.resolve(
                    tensor, new long[] {16, 2}, GgmlType.F32, target), target.label);
        }
    }

    @Test
    void allowsMultipleCompleteKQuantRows() throws Exception {
        var tensor = new TensorDescriptor("weight", "F32", List.of(256L, 2L), "contiguous", null, null);
        for (GgmlType target : List.of(GgmlType.Q2_K, GgmlType.Q3_K, GgmlType.Q4_K, GgmlType.Q5_K, GgmlType.Q6_K)) {
            assertNotNull(GgufTensorPayloadTransformerRegistry.resolve(
                    tensor, new long[] {256, 2}, GgmlType.F32, target), target.label);
        }
    }

    @Test
    void allowsMultipleCompleteLegacyQuantizedRows() throws Exception {
        var tensor = new TensorDescriptor("weight", "F32", List.of(32L, 2L), "contiguous", null, null);
        for (GgmlType target : List.of(GgmlType.Q4_0, GgmlType.Q4_1, GgmlType.Q5_0,
                GgmlType.Q5_1, GgmlType.Q8_0)) {
            assertNotNull(GgufTensorPayloadTransformerRegistry.resolve(
                    tensor, new long[] {32, 2}, GgmlType.F32, target), target.label);
        }
    }
}
