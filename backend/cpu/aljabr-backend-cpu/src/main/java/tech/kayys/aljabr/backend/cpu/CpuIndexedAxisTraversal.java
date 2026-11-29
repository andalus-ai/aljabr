package tech.kayys.aljabr.backend.cpu;

import java.util.Objects;

/**
 * Visits elements along one tensor axis in logical row-major order.
 *
 * <p>The helper owns only the common outer/selected/inner traversal. Callers
 * retain responsibility for validating destination indices, source layouts,
 * destination addressing, and operation-specific element transfer.</p>
 */
final class CpuIndexedAxisTraversal {
    private CpuIndexedAxisTraversal() {
    }

    /**
     * Traverses a gather operation: source coordinates use the selected tensor
     * index (the indexSelect contract).
     */
    static void forEach(
            long outerSize,
            long sourceAxisSize,
            long innerSize,
            int[] selected,
            ElementConsumer consumer) {
        forEach(outerSize, sourceAxisSize, innerSize, selected, consumer, false);
    }

    /**
     * Indexed-update traversal: source coordinates use selection order, while
     * destination coordinates continue to use the selected destination index.
     */
    static void forEachBySelectionPosition(
            long outerSize,
            long sourceAxisSize,
            long innerSize,
            int[] selected,
            ElementConsumer consumer) {
        forEach(outerSize, sourceAxisSize, innerSize, selected, consumer, true);
    }

    private static void forEach(
            long outerSize,
            long sourceAxisSize,
            long innerSize,
            int[] selected,
            ElementConsumer consumer,
            boolean sourceUsesSelectionPosition) {
        if (outerSize < 0 || sourceAxisSize < 0 || innerSize < 0) {
            throw new IllegalArgumentException("Indexed axis dimensions must not be negative");
        }
        Objects.requireNonNull(selected, "selected");
        Objects.requireNonNull(consumer, "consumer");

        for (long outerIndex = 0; outerIndex < outerSize; outerIndex++) {
            for (int selectionPosition = 0; selectionPosition < selected.length; selectionPosition++) {
                int selectedIndex = selected[selectionPosition];
                long sourceAxisCoordinate = sourceUsesSelectionPosition ? selectionPosition : selectedIndex;
                if (sourceAxisCoordinate < 0 || sourceAxisCoordinate >= sourceAxisSize) {
                    throw new IndexOutOfBoundsException(
                            "source-axis coordinate " + sourceAxisCoordinate
                                    + " at selection position " + selectionPosition
                                    + " is outside axis size " + sourceAxisSize);
                }
                long sourceBase = Math.multiplyExact(
                        Math.addExact(Math.multiplyExact(outerIndex, sourceAxisSize), sourceAxisCoordinate),
                        innerSize);
                for (long innerIndex = 0; innerIndex < innerSize; innerIndex++) {
                    long sourceLogicalIndex = Math.addExact(sourceBase, innerIndex);
                    long outputLogicalIndex = Math.addExact(
                            Math.multiplyExact(
                                    Math.addExact(Math.multiplyExact(outerIndex, selected.length), selectionPosition),
                                    innerSize),
                            innerIndex);
                    consumer.accept(outerIndex, selectionPosition, selectedIndex,
                            innerIndex, sourceLogicalIndex, outputLogicalIndex);
                }
            }
        }
    }

    @FunctionalInterface
    interface ElementConsumer {
        void accept(long outerIndex, int selectionPosition, int selectedIndex,
                long innerIndex, long sourceLogicalIndex, long outputLogicalIndex);
    }
}
