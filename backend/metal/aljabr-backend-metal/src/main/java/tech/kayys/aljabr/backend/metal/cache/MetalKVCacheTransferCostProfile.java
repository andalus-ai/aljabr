package tech.kayys.aljabr.backend.metal.cache;

import java.util.Objects;

/**
 * Device-specific, empirically calibrated transfer cost model.
 *
 * <p>Profiles are produced by the opt-in Metal KV transfer benchmark and are
 * never inferred from device names or theoretical bus bandwidth. A zero
 * throughput means that no reliable calibration is available.</p>
 */
public record MetalKVCacheTransferCostProfile(
        String deviceId,
        long estimatedSetupNanos,
        long estimatedBytesPerSecond,
        int sampleCount) {

    public MetalKVCacheTransferCostProfile {
        Objects.requireNonNull(deviceId, "deviceId");
        if (deviceId.isBlank()) {
            throw new IllegalArgumentException("deviceId must not be blank");
        }
        if (estimatedSetupNanos < 0 || estimatedBytesPerSecond < 0 || sampleCount < 0) {
            throw new IllegalArgumentException("Calibration values must not be negative");
        }
        if (estimatedBytesPerSecond > 0 && sampleCount == 0) {
            throw new IllegalArgumentException("Measured throughput requires at least one sample");
        }
    }

    public static MetalKVCacheTransferCostProfile unknown(String deviceId) {
        return new MetalKVCacheTransferCostProfile(deviceId, 0L, 0L, 0);
    }

    public boolean appliesTo(String candidateDeviceId) {
        return deviceId.equals(candidateDeviceId);
    }

    public boolean isCalibrated() {
        return estimatedBytesPerSecond > 0 && sampleCount > 0;
    }
}
