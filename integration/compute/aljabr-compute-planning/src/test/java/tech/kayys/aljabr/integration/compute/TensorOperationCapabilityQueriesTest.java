package tech.kayys.aljabr.integration.compute;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.lang.reflect.Proxy;
import java.util.Map;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.core.tensor.DType;
import tech.kayys.aljabr.core.tensor.DeviceType;
import tech.kayys.aljabr.core.tensor.Shape;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorLayout;

class TensorOperationCapabilityQueriesTest {

    @Test
    void layerNormDerivesNormalizedElementCountAndOptionalParameterLayouts() {
        Tensor input = tensor(DType.F32, new Shape(2, 3, 4));
        Tensor weight = tensor(DType.F32, new Shape(3, 4));
        Map<String, String> constraints = TensorOperationCapabilityQueries.layerNormConstraints(
                input, new long[] {3, 4}, weight, null, 1.0e-5f);

        assertEquals("12", constraints.get("normalized_numel"));
        assertEquals("F32", constraints.get("weight_dtype"));
        assertEquals("12", constraints.get("weight_numel"));
        assertEquals("true", constraints.get("weight_contiguous"));
        assertEquals("0", constraints.get("weight_storage_offset"));
        assertEquals("false", constraints.get("bias_present"));
        assertEquals("1.0E-5", constraints.get("eps"));
    }

    @Test
    void rmsNormDerivesFinalDimensionAndMarksRequiredWeightPresent() {
        Tensor input = tensor(DType.F32, new Shape(2, 5, 16));
        Tensor weight = tensor(DType.F32, new Shape(16));

        Map<String, String> constraints = TensorOperationCapabilityQueries.rmsNormConstraints(
                input, weight, 1.0e-6f);

        assertEquals("16", constraints.get("last_dim"));
        assertEquals("true", constraints.get("weight_present"));
        assertEquals("16", constraints.get("weight_numel"));
    }

    @Test
    void batchNormExplicitlyDescribesAbsentRunningStatistics() {
        Tensor input = tensor(DType.F32, new Shape(8, 12, 16, 16));

        Map<String, String> constraints = TensorOperationCapabilityQueries.batchNormConstraints(
                input, null, null, null, null, false, 0.1f, 1.0e-5f);

        assertEquals("12", constraints.get("channels"));
        assertEquals("false", constraints.get("training"));
        assertEquals("false", constraints.get("running_stats_present"));
        assertEquals("false", constraints.get("running_mean_present"));
        assertEquals("false", constraints.get("running_var_present"));
        assertFalse(constraints.containsKey("running_mean_dtype"));
        assertFalse(constraints.containsKey("running_var_dtype"));
    }

    @Test
    void batchNormDescribesBothRunningStatisticsWhenPresent() {
        Tensor input = tensor(DType.F32, new Shape(8, 12, 16, 16));
        Tensor mean = tensor(DType.F32, new Shape(12));
        Tensor variance = tensor(DType.F32, new Shape(12));

        Map<String, String> constraints = TensorOperationCapabilityQueries.batchNormConstraints(
                input, null, null, mean, variance, false, 0.1f, 1.0e-5f);

        assertEquals("true", constraints.get("running_stats_present"));
        assertEquals("F32", constraints.get("running_mean_dtype"));
        assertEquals("12", constraints.get("running_mean_numel"));
        assertEquals("F32", constraints.get("running_var_dtype"));
        assertEquals("12", constraints.get("running_var_numel"));
    }

    @Test
    void rejectsIncompleteRunningStatisticsPair() {
        Tensor input = tensor(DType.F32, new Shape(8, 12, 16, 16));
        Tensor mean = tensor(DType.F32, new Shape(12));

        assertThrows(IllegalArgumentException.class,
                () -> TensorOperationCapabilityQueries.batchNormConstraints(
                        input, null, null, mean, null, false, 0.1f, 1.0e-5f));
    }

    @Test
    void rejectsInvalidNormalizedShapeInsteadOfEmittingMisleadingMetadata() {
        Tensor input = tensor(DType.F32, new Shape(2, 3, 4));

        assertThrows(IllegalArgumentException.class,
                () -> TensorOperationCapabilityQueries.layerNormConstraints(
                        input, new long[] {3, 0}, null, null, 1.0e-5f));
        assertThrows(IllegalArgumentException.class,
                () -> TensorOperationCapabilityQueries.layerNormConstraints(
                        input, new long[] {2, 4}, null, null, 1.0e-5f));
        assertThrows(IllegalArgumentException.class,
                () -> TensorOperationCapabilityQueries.layerNormConstraints(
                        input, new long[0], null, null, 1.0e-5f));
    }

    @Test
    void rejectsNormalizationParametersWithIncorrectShapes() {
        Tensor input = tensor(DType.F32, new Shape(2, 3, 4));
        Tensor wrongLayerNormWeight = tensor(DType.F32, new Shape(12));
        Tensor wrongRmsNormWeight = tensor(DType.F32, new Shape(4, 4));
        Tensor wrongBatchNormWeight = tensor(DType.F32, new Shape(3, 4));

        assertThrows(IllegalArgumentException.class,
                () -> TensorOperationCapabilityQueries.layerNormConstraints(
                        input, new long[] {3, 4}, wrongLayerNormWeight, null, 1.0e-5f));
        assertThrows(IllegalArgumentException.class,
                () -> TensorOperationCapabilityQueries.rmsNormConstraints(
                        input, wrongRmsNormWeight, 1.0e-6f));
        assertThrows(IllegalArgumentException.class,
                () -> TensorOperationCapabilityQueries.batchNormConstraints(
                        input, wrongBatchNormWeight, null, null, null, false, 0.1f, 1.0e-5f));
    }

    @Test
    void validatesOptionalTensorLayoutBeforePublishingMetadata() {
        Tensor input = tensor(DType.F32, new Shape(2, 3, 4));
        Tensor malformed = tensor(DType.F32, new Shape(3, 4),
                new TensorLayout(new Shape(12), new long[] {1}, 0));

        assertThrows(IllegalArgumentException.class,
                () -> TensorOperationCapabilityQueries.layerNormConstraints(
                        input, new long[] {3, 4}, malformed, null, 1.0e-5f));
    }

    private static Tensor tensor(DType dtype, Shape shape) {
        return tensor(dtype, shape, TensorLayout.contiguous(shape));
    }

    private static Tensor tensor(DType dtype, Shape shape, TensorLayout layout) {
        return (Tensor) Proxy.newProxyInstance(
                Tensor.class.getClassLoader(),
                new Class<?>[] {Tensor.class},
                (proxy, method, args) -> switch (method.getName()) {
                    case "dtype" -> dtype;
                    case "shape" -> shape;
                    case "layout" -> layout;
                    case "device" -> DeviceType.CPU;
                    case "toString" -> "Tensor[" + dtype + "," + shape + "]";
                    default -> null;
                });
    }
}
