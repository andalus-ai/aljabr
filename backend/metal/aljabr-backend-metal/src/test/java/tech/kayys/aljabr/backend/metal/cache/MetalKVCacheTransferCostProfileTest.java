package tech.kayys.aljabr.backend.metal.cache;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;

class MetalKVCacheTransferCostProfileTest {

    @Test
    void unknownProfileIsNotCalibrated() {
        var profile = MetalKVCacheTransferCostProfile.unknown("Apple GPU");
        assertFalse(profile.isCalibrated());
        assertTrue(profile.appliesTo("Apple GPU"));
        assertFalse(profile.appliesTo("Another GPU"));
    }

    @Test
    void calibratedProfileRequiresSamplesAndMatchesDeviceExactly() {
        var profile = new MetalKVCacheTransferCostProfile(
                "Apple GPU", 1_500L, 12_000_000_000L, 24);
        assertTrue(profile.isCalibrated());
        assertTrue(profile.appliesTo("Apple GPU"));
        assertFalse(profile.appliesTo("Apple GPU (other device)"));
    }

    @Test
    void rejectsThroughputWithoutSamples() {
        assertThrows(IllegalArgumentException.class,
                () -> new MetalKVCacheTransferCostProfile("Apple GPU", 0L, 1L, 0));
    }

    @Test
    void rejectsNegativeCalibrationValues() {
        assertThrows(IllegalArgumentException.class,
                () -> new MetalKVCacheTransferCostProfile("Apple GPU", -1L, 0L, 0));
    }
}
