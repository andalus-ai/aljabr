package tech.kayys.aljabr.backend.cpu;

import java.lang.foreign.MemorySegment;
import java.util.Objects;

import tech.kayys.aljabr.core.memory.HostAccessibleStorage;
import tech.kayys.aljabr.core.tensor.DType;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorLayout;
import tech.kayys.aljabr.core.tensor.internal.TensorOperationValidator;

/**
 * Owns CPU indexSelect validation, layout-aware traversal, and output lifecycle.
 *
 * <p>Backend allocation and tensor construction remain owned by {@link CpuBackend}.</p>
 */
final class CpuIndexSelectExecution {
    private final CpuBackend backend;

    CpuIndexSelectExecution(CpuBackend backend) {
        this.backend = Objects.requireNonNull(backend, "backend");
    }

    Tensor indexSelect(Tensor input, int axis, Tensor indices) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(indices, "indices");
        TensorOperationValidator.IndexSelectPlan plan =
                TensorOperationValidator.validateIndexSelect(input.shape(), indices.shape(), axis);
        if (input.backend() != backend || indices.backend() != backend) {
            throw new IllegalArgumentException("CPU indexSelect requires both tensors to use this backend");
        }
        if (input.dtype().isQuantized()) {
            throw new UnsupportedOperationException(
                    "CPU indexSelect does not yet support block-quantized tensors; actual dtype=" + input.dtype());
        }
        if (indices.dtype() != DType.I32) {
            throw new IllegalArgumentException(
                    "CPU indexSelect indices must use I32; actual dtype=" + indices.dtype());
        }

        int[] selected = indices.toIntArray();
        int selectedAxis = plan.axis();
        long axisSize = input.shape().dim(selectedAxis);
        for (int i = 0; i < selected.length; i++) {
            if (selected[i] < 0 || selected[i] >= axisSize) {
                throw new IndexOutOfBoundsException(
                        "index-select index " + selected[i] + " at position " + i
                                + " is outside axis " + selectedAxis + " with size " + axisSize);
            }
        }

        long[] dimensions = input.shape().dims();
        long outer = 1;
        long inner = 1;
        for (int i = 0; i < selectedAxis; i++) {
            outer = Math.multiplyExact(outer, dimensions[i]);
        }
        for (int i = selectedAxis + 1; i < dimensions.length; i++) {
            inner = Math.multiplyExact(inner, dimensions[i]);
        }

        long outputElements = plan.outputShape().numel();
        int elementBytes = input.dtype().blockByteSize();
        HostAccessibleStorage output = backend.allocateOutput(
                input.dtype().memoryFootprintBytes(outputElements));
        try {
            MemorySegment source = CpuTensorStorageAccess.segment(input);
            MemorySegment destination = output.segment();
            TensorLayout sourceLayout = input.layout();
            CpuIndexedAxisTraversal.forEach(outer, axisSize, inner, selected,
                    (outerIndex, selectionPosition, selectedIndex, innerIndex, logicalIndex, outputLogicalIndex) -> {
                        long sourceElementOffset = CpuTensorLayoutAccess.logicalElementOffset(
                                dimensions, sourceLayout, logicalIndex);
                        long sourceByteOffset = Math.multiplyExact(sourceElementOffset, elementBytes);
                        long destinationByteOffset = Math.multiplyExact(outputLogicalIndex, elementBytes);
                        MemorySegment.copy(source, sourceByteOffset, destination, destinationByteOffset, elementBytes);
                    });
            return backend.out(plan.outputShape(), input.dtype(), output);
        } catch (RuntimeException | Error failure) {
            output.release();
            throw failure;
        }
    }
}
