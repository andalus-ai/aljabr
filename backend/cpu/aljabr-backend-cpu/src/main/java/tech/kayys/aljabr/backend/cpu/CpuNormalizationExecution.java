package tech.kayys.aljabr.backend.cpu;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Objects;
import java.util.function.LongFunction;

import tech.kayys.aljabr.core.memory.HostAccessibleStorage;
import tech.kayys.aljabr.core.tensor.Shape;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorLayout;

/**
 * CPU layer, RMS and batch normalization execution.
 *
 * <p>This component owns normalization validation and numerical execution;
 * the backend facade retains output allocation policy and tensor construction.</p>
 */
final class CpuNormalizationExecution {
    @FunctionalInterface
    interface OutputFactory {
        Tensor create(Shape shape, HostAccessibleStorage storage);
    }

    private final LongFunction<HostAccessibleStorage> outputAllocator;
    private final OutputFactory outputFactory;

    CpuNormalizationExecution(LongFunction<HostAccessibleStorage> outputAllocator, OutputFactory outputFactory) {
        this.outputAllocator = Objects.requireNonNull(outputAllocator, "outputAllocator");
        this.outputFactory = Objects.requireNonNull(outputFactory, "outputFactory");
    }

    private static MemorySegment seg(Tensor tensor) {
        return CpuTensorStorageAccess.segment(tensor);
    }

    public Tensor layerNorm(Tensor input, long[] normalizedShape, Tensor weight, Tensor bias, float eps) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(normalizedShape, "normalizedShape");
        CpuTensorLayoutAccess.requireF32(input);
        requireNormalizationEpsilon(eps);
        Shape shape = input.shape();
        long[] dimensions = shape.dims();
        if (normalizedShape.length == 0 || normalizedShape.length > dimensions.length) {
            throw new IllegalArgumentException("normalizedShape must be a non-empty suffix of the input shape");
        }
        long hiddenDim = 1;
        for (int i = 0; i < normalizedShape.length; i++) {
            long expected = normalizedShape[i];
            long actual = dimensions[dimensions.length - normalizedShape.length + i];
            if (expected <= 0 || expected != actual) {
                throw new IllegalArgumentException("normalizedShape must match the trailing input dimensions");
            }
            hiddenDim = Math.multiplyExact(hiddenDim, expected);
        }
        validateNormParameter(weight, normalizedShape, "weight");
        validateNormParameter(bias, normalizedShape, "bias");
        long elements = shape.numel();
        HostAccessibleStorage output = outputAllocator.apply(Math.multiplyExact(elements, (long) Float.BYTES));
        if (elements == 0) return outputFactory.create(shape, output);

        MemorySegment source = seg(input), destination = output.segment();
        MemorySegment scale = weight == null ? null : seg(weight);
        MemorySegment shift = bias == null ? null : seg(bias);
        TensorLayout layout = input.layout();
        long rows = elements / hiddenDim;
        for (long row = 0; row < rows; row++) {
            long rowStart = Math.multiplyExact(row, hiddenDim);
            double sum = 0d;
            for (long column = 0; column < hiddenDim; column++) {
                sum += CpuTensorLayoutAccess.readLogical(source, dimensions, layout,
                        Math.addExact(rowStart, column));
            }
            double mean = sum / hiddenDim;
            double squaredDifferenceSum = 0d;
            for (long column = 0; column < hiddenDim; column++) {
                double difference = CpuTensorLayoutAccess.readLogical(source, dimensions, layout,
                        Math.addExact(rowStart, column)) - mean;
                squaredDifferenceSum += difference * difference;
            }
            double inverseStd = 1d / Math.sqrt(squaredDifferenceSum / hiddenDim + eps);
            for (long column = 0; column < hiddenDim; column++) {
                long logicalIndex = Math.addExact(rowStart, column);
                float value = CpuTensorLayoutAccess.readLogical(source, dimensions, layout, logicalIndex);
                double normalized = (value - mean) * inverseStd;
                if (scale != null) normalized *= scale.get(ValueLayout.JAVA_FLOAT,
                        Math.multiplyExact(column, Float.BYTES));
                if (shift != null) normalized += shift.get(ValueLayout.JAVA_FLOAT,
                        Math.multiplyExact(column, Float.BYTES));
                destination.set(ValueLayout.JAVA_FLOAT,
                        Math.multiplyExact(logicalIndex, Float.BYTES), (float) normalized);
            }
        }
        return outputFactory.create(shape, output);
    }

    public Tensor rmsNorm(Tensor input, Tensor weight, float eps) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(weight, "weight");
        CpuTensorLayoutAccess.requireF32(input);
        CpuTensorLayoutAccess.requireF32(weight);
        requireNormalizationEpsilon(eps);
        if (weight.shape().rank() != 1) {
            throw new IllegalArgumentException("RMSNorm weight must be a rank-1 vector");
        }
        long hiddenDim = weight.shape().dim(0);
        if (hiddenDim <= 0 || input.shape().rank() == 0
                || input.shape().dim(input.shape().rank() - 1) != hiddenDim) {
            throw new IllegalArgumentException("RMSNorm weight length must match the input's final dimension");
        }
        validateNormParameter(weight, new long[] {hiddenDim}, "weight");
        long elements = input.numel();
        HostAccessibleStorage output = outputAllocator.apply(Math.multiplyExact(elements, (long) Float.BYTES));
        if (elements == 0) return outputFactory.create(input.shape(), output);

        MemorySegment source = seg(input), scale = seg(weight), destination = output.segment();
        long[] dimensions = input.shape().dims();
        TensorLayout layout = input.layout();
        long rows = elements / hiddenDim;
        for (long row = 0; row < rows; row++) {
            long rowStart = Math.multiplyExact(row, hiddenDim);
            double sumSquares = 0d;
            for (long column = 0; column < hiddenDim; column++) {
                float value = CpuTensorLayoutAccess.readLogical(source, dimensions, layout,
                        Math.addExact(rowStart, column));
                sumSquares += (double) value * value;
            }
            double inverseRms = 1d / Math.sqrt(sumSquares / hiddenDim + eps);
            for (long column = 0; column < hiddenDim; column++) {
                long logicalIndex = Math.addExact(rowStart, column);
                float value = CpuTensorLayoutAccess.readLogical(source, dimensions, layout, logicalIndex);
                float gamma = scale.get(ValueLayout.JAVA_FLOAT,
                        Math.multiplyExact(column, Float.BYTES));
                destination.set(ValueLayout.JAVA_FLOAT,
                        Math.multiplyExact(logicalIndex, Float.BYTES), (float) ((double) value * inverseRms * gamma));
            }
        }
        return outputFactory.create(input.shape(), output);
    }

    private static void validateNormParameter(Tensor parameter, long[] expectedShape, String name) {
        if (parameter == null) return;
        CpuTensorLayoutAccess.requireF32(parameter);
        if (!java.util.Arrays.equals(parameter.shape().dims(), expectedShape)) {
            throw new IllegalArgumentException(name + " shape must match the expected normalization shape");
        }
        TensorLayout layout = parameter.layout();
        if (!layout.isContiguous() || layout.storageOffset() != 0) {
            throw new IllegalArgumentException(name + " must use contiguous zero-offset storage");
        }
    }

    private static void requireNormalizationEpsilon(float eps) {
        if (!Float.isFinite(eps) || eps < 0f) {
            throw new IllegalArgumentException("Normalization epsilon must be finite and non-negative");
        }
    }

    public Tensor batchNorm(Tensor input, Tensor weight, Tensor bias,
            Tensor runningMean, Tensor runningVar,
            boolean training, float momentum, float eps) {
        Objects.requireNonNull(input, "input");
        CpuTensorLayoutAccess.requireF32(input);
        if (input.shape().rank() < 2) {
            throw new IllegalArgumentException("BatchNorm input must have rank >= 2 ([N, C, ...])");
        }
        if (!Float.isFinite(momentum) || momentum < 0f || momentum > 1f) {
            throw new IllegalArgumentException("BatchNorm momentum must be finite and in [0, 1]");
        }
        if (!Float.isFinite(eps) || eps < 0f) {
            throw new IllegalArgumentException("BatchNorm epsilon must be finite and non-negative");
        }

        long[] dimensions = input.shape().dims();
        long batches = dimensions[0];
        long channels = dimensions[1];
        if (channels <= 0) {
            throw new IllegalArgumentException("BatchNorm channel dimension must be positive");
        }
        long spatialSize = 1;
        for (int i = 2; i < dimensions.length; i++) {
            spatialSize = Math.multiplyExact(spatialSize, dimensions[i]);
        }
        long samplesPerChannel = Math.multiplyExact(batches, spatialSize);
        validateBatchNormVector(weight, channels, "weight");
        validateBatchNormVector(bias, channels, "bias");
        if ((runningMean == null) != (runningVar == null)) {
            throw new IllegalArgumentException("runningMean and runningVar must either both be present or both be null");
        }
        validateBatchNormVector(runningMean, channels, "runningMean");
        validateBatchNormVector(runningVar, channels, "runningVar");
        rejectSharedStorage(runningMean, runningVar, "runningMean", "runningVar");
        rejectSharedStorage(runningMean, input, "runningMean", "input");
        rejectSharedStorage(runningVar, input, "runningVar", "input");
        rejectSharedStorage(runningMean, weight, "runningMean", "weight");
        rejectSharedStorage(runningMean, bias, "runningMean", "bias");
        rejectSharedStorage(runningVar, weight, "runningVar", "weight");
        rejectSharedStorage(runningVar, bias, "runningVar", "bias");
        long elements = input.numel();
        MemorySegment source = elements == 0 ? null : seg(input);
        MemorySegment scale = weight == null ? null : seg(weight);
        MemorySegment shift = bias == null ? null : seg(bias);
        MemorySegment means = runningMean == null ? null : seg(runningMean);
        MemorySegment variances = runningVar == null ? null : seg(runningVar);
        TensorLayout layout = input.layout();

        // Validate every running-statistics entry before allocating output or
        // mutating any channel. This applies in evaluation as well as training.
        if (means != null) {
            for (long channel = 0; channel < channels; channel++) {
                long parameterOffset = Math.multiplyExact(channel, Float.BYTES);
                float oldMean = means.get(ValueLayout.JAVA_FLOAT, parameterOffset);
                float oldVariance = variances.get(ValueLayout.JAVA_FLOAT, parameterOffset);
                if (!Float.isFinite(oldMean) || !Float.isFinite(oldVariance) || oldVariance < 0f) {
                    throw new IllegalArgumentException(
                            "BatchNorm running statistics must be finite and variance non-negative");
                }
            }
        }

        // With zero epsilon, a zero population variance makes the denominator
        // zero. Reject it before allocating output or updating running state.
        if (elements > 0 && eps == 0f) {
            for (long channel = 0; channel < channels; channel++) {
                double variance;
                if (!training && means != null) {
                    variance = variances.get(ValueLayout.JAVA_FLOAT,
                            Math.multiplyExact(channel, Float.BYTES));
                } else {
                    double sum = 0d;
                    for (long batch = 0; batch < batches; batch++) {
                        long base = Math.multiplyExact(
                                Math.addExact(Math.multiplyExact(batch, channels), channel), spatialSize);
                        for (long spatial = 0; spatial < spatialSize; spatial++) {
                            sum += CpuTensorLayoutAccess.readLogical(source, dimensions, layout,
                                    Math.addExact(base, spatial));
                        }
                    }
                    double mean = sum / samplesPerChannel;
                    double squaredDifferenceSum = 0d;
                    for (long batch = 0; batch < batches; batch++) {
                        long base = Math.multiplyExact(
                                Math.addExact(Math.multiplyExact(batch, channels), channel), spatialSize);
                        for (long spatial = 0; spatial < spatialSize; spatial++) {
                            double difference = CpuTensorLayoutAccess.readLogical(source, dimensions, layout,
                                    Math.addExact(base, spatial)) - mean;
                            squaredDifferenceSum += difference * difference;
                        }
                    }
                    variance = squaredDifferenceSum / samplesPerChannel;
                }
                if (variance == 0d) {
                    throw new IllegalArgumentException(
                            "BatchNorm variance plus epsilon must be positive for every channel");
                }
            }
        }

        // Preflight every candidate before mutating caller-owned running statistics.
        // F32 inputs can have a finite F64 variance that is not representable as F32.
        if (elements > 0 && training && means != null && momentum > 0f) {
            for (long channel = 0; channel < channels; channel++) {
                double sum = 0d;
                for (long batch = 0; batch < batches; batch++) {
                    long base = Math.multiplyExact(
                            Math.addExact(Math.multiplyExact(batch, channels), channel), spatialSize);
                    for (long spatial = 0; spatial < spatialSize; spatial++) {
                        sum += CpuTensorLayoutAccess.readLogical(source, dimensions, layout,
                                Math.addExact(base, spatial));
                    }
                }
                double batchMean = sum / samplesPerChannel;
                double squaredDifferenceSum = 0d;
                for (long batch = 0; batch < batches; batch++) {
                    long base = Math.multiplyExact(
                            Math.addExact(Math.multiplyExact(batch, channels), channel), spatialSize);
                    for (long spatial = 0; spatial < spatialSize; spatial++) {
                        double difference = CpuTensorLayoutAccess.readLogical(source, dimensions, layout,
                                Math.addExact(base, spatial)) - batchMean;
                        squaredDifferenceSum += difference * difference;
                    }
                }
                double batchVariance = squaredDifferenceSum / samplesPerChannel;
                double unbiasedVariance = samplesPerChannel > 1
                        ? batchVariance * samplesPerChannel / (samplesPerChannel - 1d)
                        : batchVariance;
                long parameterOffset = Math.multiplyExact(channel, Float.BYTES);
                float oldMean = means.get(ValueLayout.JAVA_FLOAT, parameterOffset);
                float oldVariance = variances.get(ValueLayout.JAVA_FLOAT, parameterOffset);
                float nextMean = (float) ((1d - momentum) * oldMean + momentum * batchMean);
                float nextVariance = (float) ((1d - momentum) * oldVariance + momentum * unbiasedVariance);
                if (!Float.isFinite(nextMean) || !Float.isFinite(nextVariance) || nextVariance < 0f) {
                    throw new IllegalArgumentException(
                            "BatchNorm update would produce non-finite running statistics");
                }
            }
        }

        HostAccessibleStorage output = outputAllocator.apply(Math.multiplyExact(elements, (long) Float.BYTES));
        if (elements == 0) return outputFactory.create(input.shape(), output);
        MemorySegment destination = output.segment();

        for (long channel = 0; channel < channels; channel++) {
            double mean;
            double variance;
            if (training || means == null) {
                double sum = 0d;
                for (long batch = 0; batch < batches; batch++) {
                    long base = Math.multiplyExact(
                            Math.addExact(Math.multiplyExact(batch, channels), channel), spatialSize);
                    for (long spatial = 0; spatial < spatialSize; spatial++) {
                        sum += CpuTensorLayoutAccess.readLogical(source, dimensions, layout,
                                Math.addExact(base, spatial));
                    }
                }
                mean = sum / samplesPerChannel;

                double squaredDifferenceSum = 0d;
                for (long batch = 0; batch < batches; batch++) {
                    long base = Math.multiplyExact(
                            Math.addExact(Math.multiplyExact(batch, channels), channel), spatialSize);
                    for (long spatial = 0; spatial < spatialSize; spatial++) {
                        double difference = CpuTensorLayoutAccess.readLogical(source, dimensions, layout,
                                Math.addExact(base, spatial)) - mean;
                        squaredDifferenceSum += difference * difference;
                    }
                }
                variance = squaredDifferenceSum / samplesPerChannel;

                if (training && means != null) {
                    double runningVariance = samplesPerChannel > 1
                            ? variance * samplesPerChannel / (samplesPerChannel - 1d)
                            : variance;
                    long parameterOffset = Math.multiplyExact(channel, Float.BYTES);
                    float oldMean = means.get(ValueLayout.JAVA_FLOAT, parameterOffset);
                    float oldVariance = variances.get(ValueLayout.JAVA_FLOAT, parameterOffset);
                    if (momentum > 0f) {
                        means.set(ValueLayout.JAVA_FLOAT, parameterOffset,
                                (float) ((1d - momentum) * oldMean + momentum * mean));
                        variances.set(ValueLayout.JAVA_FLOAT, parameterOffset,
                                (float) ((1d - momentum) * oldVariance + momentum * runningVariance));
                    }
                }
            } else {
                long parameterOffset = Math.multiplyExact(channel, Float.BYTES);
                mean = means.get(ValueLayout.JAVA_FLOAT, parameterOffset);
                variance = variances.get(ValueLayout.JAVA_FLOAT, parameterOffset);
                if (!Double.isFinite(mean) || !Double.isFinite(variance) || variance < 0d) {
                    throw new IllegalArgumentException("BatchNorm running statistics must be finite and variance non-negative");
                }
            }

            double inverseStd = 1d / Math.sqrt(variance + eps);
            float gamma = scale == null ? 1f
                    : scale.get(ValueLayout.JAVA_FLOAT, Math.multiplyExact(channel, Float.BYTES));
            float beta = shift == null ? 0f
                    : shift.get(ValueLayout.JAVA_FLOAT, Math.multiplyExact(channel, Float.BYTES));
            for (long batch = 0; batch < batches; batch++) {
                long base = Math.multiplyExact(
                        Math.addExact(Math.multiplyExact(batch, channels), channel), spatialSize);
                for (long spatial = 0; spatial < spatialSize; spatial++) {
                    long logicalIndex = Math.addExact(base, spatial);
                    float value = CpuTensorLayoutAccess.readLogical(source, dimensions, layout, logicalIndex);
                    float normalized = (float) (((value - mean) * inverseStd) * gamma + beta);
                    destination.set(ValueLayout.JAVA_FLOAT,
                            Math.multiplyExact(logicalIndex, Float.BYTES), normalized);
                }
            }
        }
        return outputFactory.create(input.shape(), output);
    }


    /**
     * Running statistics are mutated during training and must not share their
     * backing storage with any tensor that the operation reads.
     *
     * <p>Storage identity is the backend-neutral alias signal exposed by the
     * tensor ownership contract. This deliberately rejects shared storage even
     * when two views currently address disjoint regions.</p>
     */
    private static void rejectSharedStorage(
            Tensor mutable, Tensor other, String mutableName, String otherName) {
        if (mutable != null && other != null && mutable.storage() == other.storage()) {
            throw new IllegalArgumentException(
                    "BatchNorm " + mutableName + " must not share backing storage with " + otherName);
        }
    }

    private static void validateBatchNormVector(Tensor tensor, long channels, String name) {
        if (tensor == null) return;
        CpuTensorLayoutAccess.requireF32(tensor);
        if (tensor.shape().rank() != 1 || tensor.shape().dim(0) != channels) {
            throw new IllegalArgumentException(name + " must be a rank-1 vector of length " + channels);
        }
        TensorLayout layout = tensor.layout();
        if (!layout.isContiguous() || layout.storageOffset() != 0) {
            throw new IllegalArgumentException(name + " must use contiguous zero-offset storage");
        }
    }
}
