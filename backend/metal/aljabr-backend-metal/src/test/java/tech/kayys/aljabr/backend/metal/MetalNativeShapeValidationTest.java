package tech.kayys.aljabr.backend.metal;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.core.tensor.Shape;

class MetalNativeShapeValidationTest {

    @Test
    void convertsNativeElementCountsWithoutTruncation() {
        assertEquals(12, MetalComputeBackend.checkedNativeElementCount(new Shape(3, 4)));
        assertEquals(0, MetalComputeBackend.checkedNativeElementCount(new Shape(0, 4)));
    }

    @Test
    void rejectsElementCountsOutsideNativeIntRange() {
        Shape oversized = new Shape(50_000, 50_000);
        assertThrows(ArithmeticException.class,
                () -> MetalComputeBackend.checkedNativeElementCount(oversized));
    }

    @Test
    void computesFloatStagingSizeUsingLongArithmetic() {
        assertEquals(48L, MetalComputeBackend.checkedNativeFloatBufferSize(12));
        assertThrows(IllegalArgumentException.class,
                () -> MetalComputeBackend.checkedNativeFloatBufferSize(-1));
    }
}
