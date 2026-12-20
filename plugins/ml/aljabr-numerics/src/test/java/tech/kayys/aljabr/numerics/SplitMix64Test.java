package tech.kayys.aljabr.numerics;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class SplitMix64Test {
    @Test
    void equalSeedsProduceEqualSequences() {
        RandomSource first = new SplitMix64(42L);
        RandomSource second = new SplitMix64(42L);
        for (int i = 0; i < 100; i++) {
            assertEquals(first.nextLong(), second.nextLong());
        }
    }

    @Test
    void boundedIntegersStayWithinRange() {
        int[] bounds = {1, 2, 3, 13, 1 << 16, Integer.MAX_VALUE};
        for (int bound : bounds) {
            RandomSource random = new SplitMix64(7L);
            for (int i = 0; i < 10_000; i++) {
                int value = random.nextInt(bound);
                assertTrue(value >= 0 && value < bound,
                        () -> "value " + value + " outside [0, " + bound + ")");
            }
        }
        assertThrows(IllegalArgumentException.class,
                () -> new SplitMix64(7L).nextInt(0));
        assertThrows(IllegalArgumentException.class,
                () -> new SplitMix64(7L).nextInt(-1));
    }

    @Test
    void doublesStayInUnitInterval() {
        RandomSource random = new SplitMix64(99L);
        for (int i = 0; i < 10_000; i++) {
            double value = random.nextDouble();
            assertTrue(value >= 0.0 && value < 1.0);
        }
    }

    @Test
    void splitCreatesReproducibleChildStreams() {
        RandomSource first = new SplitMix64(123L).split();
        RandomSource second = new SplitMix64(123L).split();
        for (int i = 0; i < 20; i++) {
            assertEquals(first.nextLong(), second.nextLong());
        }
    }

    @Test
    void splitConsumesOneParentOutputAndSeedsTheChildDeterministically() {
        SplitMix64 actualParent = new SplitMix64(123L);
        SplitMix64 expectedParent = new SplitMix64(123L);

        RandomSource child = actualParent.split();
        RandomSource expectedChild = new SplitMix64(expectedParent.nextLong());

        assertEquals(expectedParent.nextLong(), actualParent.nextLong());
        for (int i = 0; i < 20; i++) {
            assertEquals(expectedChild.nextLong(), child.nextLong());
        }
    }
}
