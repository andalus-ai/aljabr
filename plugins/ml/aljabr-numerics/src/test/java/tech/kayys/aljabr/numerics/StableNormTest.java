package tech.kayys.aljabr.numerics;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class StableNormTest {
    @Test
    void accumulatesLargeValuesWithoutIntermediateOverflow() {
        StableNorm norm = new StableNorm();
        norm.add(1.0e308);
        norm.add(1.0e308);

        assertEquals(Math.sqrt(2.0) * 1.0e308, norm.value(), 1.0e292);
    }

    @Test
    void accumulatesSmallValuesWithoutIntermediateUnderflow() {
        StableNorm norm = new StableNorm();
        norm.add(1.0e-308);
        norm.add(1.0e-308);

        assertEquals(Math.sqrt(2.0) * 1.0e-308, norm.value(), 1.0e-323);
        assertTrue(norm.value() > 0.0);
    }

    @Test
    void supportsIncrementalMixedScaleAndZeroValues() {
        StableNorm norm = new StableNorm();
        norm.add(0.0);
        norm.add(3.0);
        norm.add(4.0);
        norm.add(-12.0);

        assertEquals(13.0, norm.value(), 1.0e-14);
    }

    @Test
    void emptyAccumulatorHasZeroNorm() {
        assertEquals(0.0, new StableNorm().value());
    }

    @Test
    void rejectsNonFiniteValues() {
        StableNorm norm = new StableNorm();
        assertThrows(IllegalArgumentException.class, () -> norm.add(Double.NaN));
        assertThrows(IllegalArgumentException.class, () -> norm.add(Double.POSITIVE_INFINITY));
    }

    @Test
    void finalNormMayOverflowWhenMathematicalResultIsUnrepresentable() {
        StableNorm norm = new StableNorm();
        norm.add(Double.MAX_VALUE);
        norm.add(Double.MAX_VALUE);

        assertEquals(Double.POSITIVE_INFINITY, norm.value());
    }

    @Test
    void mergeCombinesExtremeScalesAndEmptyAccumulators() {
        StableNorm left = new StableNorm();
        left.addAll(new double[]{3.0e200, 4.0e200});

        StableNorm right = new StableNorm();
        right.add(12.0e200);

        StableNorm empty = new StableNorm();
        left.merge(empty);
        empty.merge(left);
        assertEquals(5.0e200, empty.value(), 1.0e186);

        left.merge(right);
        assertEquals(13.0e200, left.value(), 1.0e186);

        StableNorm copy = new StableNorm();
        copy.copyFrom(left);
        assertEquals(left.value(), copy.value());
    }
}
