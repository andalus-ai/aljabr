package tech.kayys.aljabr.backend.metal;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.core.tensor.Shape;

class MetalNormalizationValidationTest {

    @Test
    void layerNormDerivesRowsAndWidthFromTrailingDimensions() {
        assertArrayEquals(new int[] { 6, 20 },
                MetalComputeBackend.checkedLayerNormDimensions(new Shape(2, 3, 4, 5), new long[] { 4, 5 }));
    }

    @Test
    void layerNormRejectsEmptyOrMismatchedNormalizedShape() {
        Shape input = new Shape(2, 3, 4);
        assertThrows(IllegalArgumentException.class,
                () -> MetalComputeBackend.checkedLayerNormDimensions(input, new long[0]));
        assertThrows(IllegalArgumentException.class,
                () -> MetalComputeBackend.checkedLayerNormDimensions(input, new long[] { 3 }));
        assertThrows(IllegalArgumentException.class,
                () -> MetalComputeBackend.checkedLayerNormDimensions(input, new long[] { 0 }));
    }

    @Test
    void layerNormRejectsNativeDimensionOverflow() {
        assertThrows(ArithmeticException.class,
                () -> MetalComputeBackend.checkedLayerNormDimensions(
                        new Shape(1, 50_000, 50_000), new long[] { 50_000, 50_000 }));
    }

    @Test
    void rmsNormDerivesRowsAndWidthFromFinalDimension() {
        assertArrayEquals(new int[] { 6, 128 },
                MetalComputeBackend.checkedRmsNormDimensions(new Shape(2, 3, 128), new Shape(128)));
    }

    @Test
    void rmsNormRejectsScalarInputWrongWeightRankAndWidthMismatch() {
        assertThrows(IllegalArgumentException.class,
                () -> MetalComputeBackend.checkedRmsNormDimensions(new Shape(), new Shape(1)));
        assertThrows(IllegalArgumentException.class,
                () -> MetalComputeBackend.checkedRmsNormDimensions(new Shape(2, 4), new Shape(2, 2)));
        assertThrows(IllegalArgumentException.class,
                () -> MetalComputeBackend.checkedRmsNormDimensions(new Shape(2, 4), new Shape(3)));
    }
}
