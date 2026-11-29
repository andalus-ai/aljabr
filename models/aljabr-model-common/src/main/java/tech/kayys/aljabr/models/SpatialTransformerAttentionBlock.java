package tech.kayys.aljabr.models;

import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.Tensor;

/** Default UNet attention adapter backed by {@link SpatialTransformer}. */
public final class SpatialTransformerAttentionBlock extends UNetAttentionBlock {

    private final SpatialTransformer delegate;

    public SpatialTransformerAttentionBlock(
            ComputeBackend backend, int channels, int heads, int headDim, int contextDim) {
        super(backend);
        this.delegate = register("spatial_transformer",
                new SpatialTransformer(backend, channels, heads, headDim, contextDim));
    }

    @Override
    public Tensor forward(Tensor input, Tensor context) {
        Objects.requireNonNull(input, "input must not be null");
        return delegate.forward(input, context);
    }
}
