package tech.kayys.aljabr.models;

import tech.kayys.aljabr.core.nn.NNModule;
import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Backend-bound attention operation used by reusable UNet stages.
 *
 * <p>Implementations borrow input and context tensors and return a newly
 * owned output tensor, following the {@link NNModule} forward contract.
 * Implementations are registered as child modules by their owning stage so
 * parameters remain visible to model traversal and checkpoint tooling.</p>
 */
public abstract class UNetAttentionBlock extends NNModule {

    protected UNetAttentionBlock(tech.kayys.aljabr.core.backend.ComputeBackend backend) {
        super(backend);
    }

    /** Applies spatial attention to feature maps with optional conditioning context. */
    public abstract Tensor forward(Tensor input, Tensor context);

    @Override
    public final Tensor forward(Tensor input) {
        return forward(input, null);
    }
}
