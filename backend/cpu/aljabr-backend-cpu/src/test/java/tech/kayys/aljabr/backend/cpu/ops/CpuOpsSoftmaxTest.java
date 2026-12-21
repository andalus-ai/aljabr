package tech.kayys.aljabr.backend.cpu.ops;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

import org.junit.jupiter.api.Test;

class CpuOpsSoftmaxTest {

    @Test
    void finiteRowsAreNormalizedAndStableForLargeLogits() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment source = arena.allocate(12);
            MemorySegment destination = arena.allocate(12);
            source.setAtIndex(ValueLayout.JAVA_FLOAT, 0, 10_000.0f);
            source.setAtIndex(ValueLayout.JAVA_FLOAT, 1, 10_001.0f);
            source.setAtIndex(ValueLayout.JAVA_FLOAT, 2, 9_999.0f);

            CpuOps.softmax(source, destination, 0, 3);

            double sum = 0.0;
            for (long i = 0; i < 3; i++) {
                float value = destination.getAtIndex(ValueLayout.JAVA_FLOAT, i);
                assertEquals(true, Float.isFinite(value));
                sum += value;
            }
            assertEquals(1.0, sum, 1e-6);
            assertEquals(0.66524094f,
                    destination.getAtIndex(ValueLayout.JAVA_FLOAT, 1), 1e-6f);
        }
    }

    @Test
    void positiveInfinityLogitsShareProbabilityUniformly() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment source = arena.allocate(16);
            MemorySegment destination = arena.allocate(16);
            source.setAtIndex(ValueLayout.JAVA_FLOAT, 0, Float.POSITIVE_INFINITY);
            source.setAtIndex(ValueLayout.JAVA_FLOAT, 1, 4.0f);
            source.setAtIndex(ValueLayout.JAVA_FLOAT, 2, Float.POSITIVE_INFINITY);
            source.setAtIndex(ValueLayout.JAVA_FLOAT, 3, -2.0f);

            CpuOps.softmax(source, destination, 0, 4);

            assertEquals(0.5f, destination.getAtIndex(ValueLayout.JAVA_FLOAT, 0));
            assertEquals(0.0f, destination.getAtIndex(ValueLayout.JAVA_FLOAT, 1));
            assertEquals(0.5f, destination.getAtIndex(ValueLayout.JAVA_FLOAT, 2));
            assertEquals(0.0f, destination.getAtIndex(ValueLayout.JAVA_FLOAT, 3));
        }
    }

    @Test
    void nanInputIsRejectedBeforeDestinationIsModified() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment source = arena.allocate(8);
            MemorySegment destination = arena.allocate(8);
            source.setAtIndex(ValueLayout.JAVA_FLOAT, 0, 1.0f);
            source.setAtIndex(ValueLayout.JAVA_FLOAT, 1, Float.NaN);
            destination.setAtIndex(ValueLayout.JAVA_FLOAT, 0, 17.0f);
            destination.setAtIndex(ValueLayout.JAVA_FLOAT, 1, 19.0f);

            assertThrows(IllegalArgumentException.class, () -> CpuOps.softmax(source, destination, 0, 2));

            assertEquals(17.0f, destination.getAtIndex(ValueLayout.JAVA_FLOAT, 0));
            assertEquals(19.0f, destination.getAtIndex(ValueLayout.JAVA_FLOAT, 1));
        }
    }

    @Test
    void allNegativeInfinityAndEmptyRowsAreRejected() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment source = arena.allocate(4);
            MemorySegment destination = arena.allocate(4);
            source.setAtIndex(ValueLayout.JAVA_FLOAT, 0, Float.NEGATIVE_INFINITY);

            assertThrows(IllegalArgumentException.class, () -> CpuOps.softmax(source, destination, 0, 1));
            assertThrows(IllegalArgumentException.class, () -> CpuOps.softmax(source, destination, 0, 0));
        }
    }
}
