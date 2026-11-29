package tech.kayys.aljabr.backend.cpu;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.Test;

class CpuIndexedAxisTraversalTest {

    @Test
    void separatesSourceSelectionOrderFromDestinationIndices() {
        List<Long> sourceLogicalIndices = new ArrayList<>();
        List<Integer> destinationIndices = new ArrayList<>();
        List<Long> outputLogicalIndices = new ArrayList<>();

        CpuIndexedAxisTraversal.forEach(2, 2, 2,
                new int[] {2, 0},
                new int[] {0, 1},
                (outer, selectionPosition, selectedIndex, inner, sourceLogical, outputLogical) -> {
                    sourceLogicalIndices.add(sourceLogical);
                    destinationIndices.add(selectedIndex);
                    outputLogicalIndices.add(outputLogical);
                });

        assertEquals(List.of(0L, 1L, 2L, 3L, 4L, 5L, 6L, 7L), sourceLogicalIndices);
        assertEquals(List.of(2, 2, 0, 0, 2, 2, 0, 0), destinationIndices);
        assertEquals(List.of(0L, 1L, 2L, 3L, 4L, 5L, 6L, 7L), outputLogicalIndices);
    }

    @Test
    void indexSelectSourceCoordinatesFollowSelectedIndices() {
        List<Long> sourceLogicalIndices = new ArrayList<>();

        CpuIndexedAxisTraversal.forEach(1, 3, 2,
                new int[] {2, 0},
                new int[] {2, 0},
                (outer, selectionPosition, selectedIndex, inner, sourceLogical, outputLogical) ->
                        sourceLogicalIndices.add(sourceLogical));

        assertArrayEquals(new long[] {4, 5, 0, 1},
                sourceLogicalIndices.stream().mapToLong(Long::longValue).toArray());
    }
}
