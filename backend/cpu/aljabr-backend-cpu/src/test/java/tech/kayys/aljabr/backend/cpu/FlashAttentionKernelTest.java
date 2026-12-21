package tech.kayys.aljabr.backend.cpu;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class FlashAttentionKernelTest {

    @Test
    void compatibilityEntryPointUsesCanonicalPositiveInfinitySemantics() {
        try (Arena arena = Arena.ofConfined()) {
            // The compatibility API is self-attention: Q, K, and V share seqLen.
            MemorySegment query = floats(arena, 1f, 1f, 1f);
            MemorySegment keys = floats(arena,
                    Float.POSITIVE_INFINITY, Float.POSITIVE_INFINITY, 0f);
            MemorySegment values = floats(arena, 2f, 8f, 100f);
            MemorySegment output = arena.allocate(3L * Float.BYTES, Float.BYTES);

            FlashAttentionKernel.forward(query, keys, values, output, 3, 1);

            assertArrayEquals(new float[] {5f, 5f, 5f},
                    new float[] {
                            output.get(ValueLayout.JAVA_FLOAT, 0L),
                            output.get(ValueLayout.JAVA_FLOAT, 1L * Float.BYTES),
                            output.get(ValueLayout.JAVA_FLOAT, 2L * Float.BYTES)
                    }, 1e-6f);
        }
    }

    @Test
    void compatibilityEntryPointRejectsNanScores() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment query = floats(arena, 1f);
            MemorySegment keys = floats(arena, Float.NaN);
            MemorySegment values = floats(arena, 7f);
            MemorySegment output = arena.allocate(1L * Float.BYTES, Float.BYTES);

            assertThrows(IllegalArgumentException.class,
                    () -> FlashAttentionKernel.forward(
                            query, keys, values, output, 1, 1));
        }
    }

    @Test
    void compatibilityEntryPointValidatesDimensionsAndSegmentCapacity() {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment oneFloat = floats(arena, 1f);
            assertThrows(IllegalArgumentException.class,
                    () -> FlashAttentionKernel.forward(
                            oneFloat, oneFloat, oneFloat, oneFloat, 1, 0));
            assertThrows(IllegalArgumentException.class,
                    () -> FlashAttentionKernel.forward(
                            oneFloat, oneFloat, oneFloat, oneFloat, 2, 1));
        }
    }

    private static MemorySegment floats(Arena arena, float... values) {
        MemorySegment segment = arena.allocate(
                (long) values.length * Float.BYTES, Float.BYTES);
        for (int i = 0; i < values.length; i++) {
            segment.set(ValueLayout.JAVA_FLOAT, (long) i * Float.BYTES, values[i]);
        }
        return segment;
    }
}
