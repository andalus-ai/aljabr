package tech.kayys.aljabr.integration.compute;

import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.runtime.compute.ComputeRuntime;
import tech.kayys.aljabr.spi.provider.OperationSupportDescriptor;

/**
 * Operation-aware capability queries that derive provider constraints from
 * tensor descriptors and the arguments of common tensor operations.
 *
 * <p>This is an inspection adapter, not an execution planner: it never
 * dispatches an operation, chooses a fallback, or changes the runtime's
 * selected backend. Optional tensors are represented explicitly so providers
 * can distinguish an absent argument from missing metadata.</p>
 */
public final class TensorOperationCapabilityQueries {

    private TensorOperationCapabilityQueries() {
    }

    /** Queries matrix multiplication using both actual operand descriptors. */
    public static OperationSupportDescriptor matmul(
            ComputeRuntime runtime, Tensor left, Tensor right, boolean transposeRight) {
        return TensorCapabilityPlanner.query(
                runtime, "tensor.matmul", List.of(
                        Objects.requireNonNull(left, "left"),
                        Objects.requireNonNull(right, "right")),
                Map.of("transpose_rhs", Boolean.toString(transposeRight)));
    }

    /** Queries LayerNorm, deriving the normalized element count and affine layouts. */
    public static OperationSupportDescriptor layerNorm(
            ComputeRuntime runtime, Tensor input, long[] normalizedShape,
            Tensor weight, Tensor bias, float eps) {
        return TensorCapabilityPlanner.query(runtime, "tensor.layer_norm", List.of(
                Objects.requireNonNull(input, "input")),
                layerNormConstraints(input, normalizedShape, weight, bias, eps));
    }

    /** Queries RMSNorm, deriving its final dimension and weight layout. */
    public static OperationSupportDescriptor rmsNorm(
            ComputeRuntime runtime, Tensor input, Tensor weight, float eps) {
        return TensorCapabilityPlanner.query(runtime, "tensor.rms_norm", List.of(
                Objects.requireNonNull(input, "input")),
                rmsNormConstraints(input, weight, eps));
    }

    /**
     * Queries BatchNorm. Running statistics must either both be present or
     * both be absent; the latter is supported by the CPU fallback.
     */
    public static OperationSupportDescriptor batchNorm(
            ComputeRuntime runtime, Tensor input, Tensor weight, Tensor bias,
            Tensor runningMean, Tensor runningVar, boolean training,
            float momentum, float eps) {
        return TensorCapabilityPlanner.query(runtime, "tensor.batch_norm", List.of(
                Objects.requireNonNull(input, "input")),
                batchNormConstraints(input, weight, bias, runningMean, runningVar,
                        training, momentum, eps));
    }

    static Map<String, String> layerNormConstraints(
            Tensor input, long[] normalizedShape, Tensor weight, Tensor bias, float eps) {
        Objects.requireNonNull(input, "input");
        long normalizedNumel = positiveProduct(normalizedShape, "normalizedShape");
        validateTrailingShape(input, normalizedShape, "normalizedShape");
        validateParameterShape(weight, normalizedShape, "weight");
        validateParameterShape(bias, normalizedShape, "bias");
        Map<String, String> constraints = new LinkedHashMap<>();
        constraints.put("normalized_numel", Long.toString(normalizedNumel));
        constraints.put("eps", Float.toString(eps));
        addOptionalTensor(constraints, "weight", weight);
        addOptionalTensor(constraints, "bias", bias);
        return Map.copyOf(constraints);
    }

    static Map<String, String> rmsNormConstraints(Tensor input, Tensor weight, float eps) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(weight, "weight");
        int rank = input.shape().rank();
        if (rank == 0) {
            throw new IllegalArgumentException("RMSNorm input must have rank greater than zero");
        }
        long lastDim = input.shape().dims()[rank - 1];
        validateVectorParameter(weight, lastDim, "weight");
        Map<String, String> constraints = new LinkedHashMap<>();
        constraints.put("last_dim", Long.toString(lastDim));
        constraints.put("eps", Float.toString(eps));
        addOptionalTensor(constraints, "weight", weight);
        return Map.copyOf(constraints);
    }

    static Map<String, String> batchNormConstraints(
            Tensor input, Tensor weight, Tensor bias, Tensor runningMean, Tensor runningVar,
            boolean training, float momentum, float eps) {
        Objects.requireNonNull(input, "input");
        if ((runningMean == null) != (runningVar == null)) {
            throw new IllegalArgumentException(
                    "runningMean and runningVar must either both be present or both be absent");
        }
        int rank = input.shape().rank();
        if (rank < 2) {
            throw new IllegalArgumentException("BatchNorm input must have rank of at least two");
        }
        long channels = input.shape().dims()[1];
        validateVectorParameter(weight, channels, "weight");
        validateVectorParameter(bias, channels, "bias");
        validateVectorParameter(runningMean, channels, "runningMean");
        validateVectorParameter(runningVar, channels, "runningVar");
        Map<String, String> constraints = new LinkedHashMap<>();
        constraints.put("channels", Long.toString(channels));
        constraints.put("training", Boolean.toString(training));
        constraints.put("momentum", Float.toString(momentum));
        constraints.put("eps", Float.toString(eps));
        constraints.put("running_stats_present", Boolean.toString(runningMean != null));
        addOptionalTensor(constraints, "weight", weight);
        addOptionalTensor(constraints, "bias", bias);
        addOptionalTensor(constraints, "running_mean", runningMean);
        addOptionalTensor(constraints, "running_var", runningVar);
        return Map.copyOf(constraints);
    }

    private static void validateTrailingShape(Tensor input, long[] normalizedShape, String name) {
        long[] inputShape = input.shape().dims();
        if (normalizedShape.length > inputShape.length) {
            throw new IllegalArgumentException(name + " rank must not exceed input rank");
        }
        int offset = inputShape.length - normalizedShape.length;
        for (int i = 0; i < normalizedShape.length; i++) {
            if (inputShape[offset + i] != normalizedShape[i]) {
                throw new IllegalArgumentException(name + " must match the trailing input dimensions");
            }
        }
    }

    private static void validateParameterShape(Tensor parameter, long[] expectedShape, String name) {
        if (parameter != null && !Arrays.equals(parameter.shape().dims(), expectedShape)) {
            throw new IllegalArgumentException(name + " shape must match normalizedShape");
        }
    }

    private static void validateVectorParameter(Tensor parameter, long expectedSize, String name) {
        if (parameter == null) return;
        long[] dimensions = parameter.shape().dims();
        if (dimensions.length != 1 || dimensions[0] != expectedSize) {
            throw new IllegalArgumentException(name + " must be a vector matching the channel dimension");
        }
    }

    private static void addOptionalTensor(Map<String, String> constraints, String name, Tensor tensor) {
        constraints.put(name + "_present", Boolean.toString(tensor != null));
        if (tensor == null) return;
        Objects.requireNonNull(tensor.layout(), name + ".layout()");
        Objects.requireNonNull(tensor.shape(), name + ".shape()");
        if (!tensor.layout().shape().equals(tensor.shape())) {
            throw new IllegalArgumentException(name + " layout shape does not match tensor shape");
        }
        constraints.put(name + "_dtype", tensor.dtype().name());
        constraints.put(name + "_numel", Long.toString(tensor.shape().numel()));
        constraints.put(name + "_contiguous", Boolean.toString(tensor.layout().isContiguous()));
        constraints.put(name + "_storage_offset", Long.toString(tensor.layout().storageOffset()));
    }

    private static long positiveProduct(long[] dimensions, String name) {
        Objects.requireNonNull(dimensions, name);
        if (dimensions.length == 0) throw new IllegalArgumentException(name + " must not be empty");
        long product = 1;
        try {
            for (long dimension : dimensions) {
                if (dimension <= 0) throw new IllegalArgumentException(name + " dimensions must be positive");
                product = Math.multiplyExact(product, dimension);
            }
        } catch (ArithmeticException overflow) {
            throw new IllegalArgumentException(name + " element count overflows a long", overflow);
        }
        return product;
    }
}
