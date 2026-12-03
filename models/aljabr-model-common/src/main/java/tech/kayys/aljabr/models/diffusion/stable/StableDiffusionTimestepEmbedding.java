package tech.kayys.aljabr.models.diffusion.stable;

import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.nn.Linear;
import tech.kayys.aljabr.core.nn.NNModule;
import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Diffusers-compatible two-layer Stable Diffusion timestep embedding MLP.
 *
 * <p>The input is the sinusoidal timestep projection, shaped
 * {@code [batch, projectionDimension]}. The sinusoidal projection itself is
 * deliberately a separate concern: it depends on backend trigonometric
 * primitives and scheduler timestep conventions. This module owns only the
 * trainable MLP and preserves the checkpoint namespaces
 * {@code time_embedding.linear_1.*} and {@code time_embedding.linear_2.*}
 * when registered by {@link StableDiffusionUNet2DConditionModel}.</p>
 */
public final class StableDiffusionTimestepEmbedding extends NNModule {

    private final int projectionDimension;
    private final int embeddingDimension;
    private final Linear linear1;
    private final Linear linear2;

    public StableDiffusionTimestepEmbedding(
            ComputeBackend backend,
            int projectionDimension,
            int embeddingDimension) {
        super(Objects.requireNonNull(backend, "backend must not be null"));
        if (projectionDimension <= 0 || embeddingDimension <= 0) {
            throw new IllegalArgumentException("timestep embedding dimensions must be positive");
        }
        this.projectionDimension = projectionDimension;
        this.embeddingDimension = embeddingDimension;
        this.linear1 = register("linear_1",
                new Linear(backend, projectionDimension, embeddingDimension, true));
        this.linear2 = register("linear_2",
                new Linear(backend, embeddingDimension, embeddingDimension, true));
    }

    @Override
    public Tensor forward(Tensor timestepProjection) {
        Objects.requireNonNull(timestepProjection, "timestepProjection must not be null");
        validateInputBackend(timestepProjection);
        if (timestepProjection.shape().rank() != 2
                || timestepProjection.shape().dim(1) != projectionDimension) {
            throw new IllegalArgumentException("timestep projection must have shape [N, "
                    + projectionDimension + "]");
        }
        Tensor hidden = linear1.forward(timestepProjection).silu();
        Tensor result = linear2.forward(hidden);
        if (result.shape().rank() != 2
                || result.shape().dim(0) != timestepProjection.shape().dim(0)
                || result.shape().dim(1) != embeddingDimension) {
            throw new IllegalStateException("timestep MLP returned an unexpected shape");
        }
        return result;
    }

    public int projectionDimension() {
        return projectionDimension;
    }

    public int embeddingDimension() {
        return embeddingDimension;
    }
}
