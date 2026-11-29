package tech.kayys.aljabr.models;

import tech.kayys.aljabr.core.backend.ComputeBackend;

/**
 * Creates an owned attention child for a UNet stage.
 *
 * <p>The returned module is registered and owned by the stage. Factories
 * should be deterministic for a given configuration and must not retain
 * ownership of the returned module.</p>
 */
@FunctionalInterface
public interface UNetAttentionFactory {

    UNetAttentionBlock create(
            ComputeBackend backend,
            int channels,
            int heads,
            int headDim,
            int contextDim);

    /** Default implementation backed by the existing spatial transformer. */
    static UNetAttentionFactory spatialTransformer() {
        return SpatialTransformerAttentionBlock::new;
    }
}
