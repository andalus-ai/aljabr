package tech.kayys.aljabr.core.nn;

import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Root-mean-square normalization over the final input dimension.
 *
 * <p>The scale parameter is learned and no bias is applied. Checkpoint-backed
 * callers may supply the scale tensor directly; the module takes ownership
 * of that tensor handle.</p>
 */
public class RMSNorm extends NNModule {
    private final int dim;
    private final float eps;

    /** @deprecated Use the constructor that accepts an explicit compute backend. */
    @Deprecated(since = "0.2.0", forRemoval = true)
    public RMSNorm(int dim, float eps) {
        this(null, dim, eps);
    }

    /** Creates an RMSNorm module with an initialized scale parameter. */
    public RMSNorm(ComputeBackend backend, int dim, float eps) {
        super(backend);
        validateConfiguration(dim, eps);
        this.dim = dim;
        this.eps = eps;
        registerParameter("weight", ones(dim));
    }

    /** Creates an RMSNorm module backed by a checkpoint scale tensor. */
    public RMSNorm(Tensor weight, float eps) {
        super(Objects.requireNonNull(weight, "weight must not be null").backend());
        if (weight.shape().rank() != 1 || weight.shape().dim(0) <= 0) {
            throw new IllegalArgumentException("RMSNorm weight must have shape [dim]");
        }
        validateConfiguration(Math.toIntExact(weight.shape().dim(0)), eps);
        this.dim = Math.toIntExact(weight.shape().dim(0));
        this.eps = eps;
        registerParameter("weight", weight);
    }

    @Override
    public Tensor forward(Tensor input) {
        Objects.requireNonNull(input, "input");
        validateInputBackend(input);
        if (input.shape().rank() < 1 || input.shape().dim(input.shape().rank() - 1) != dim) {
            throw new IllegalArgumentException("input final dimension must equal RMSNorm dim " + dim);
        }
        return input.rmsNorm(parameters.get("weight"), eps);
    }

    public int dim() { return dim; }
    public float eps() { return eps; }

    /** Descriptive aliases for newer call sites. */
    public int normalizedSize() { return dim; }
    public float epsilon() { return eps; }

    private static void validateConfiguration(int dim, float eps) {
        if (dim <= 0) {
            throw new IllegalArgumentException("dim must be positive");
        }
        if (!Float.isFinite(eps) || eps <= 0.0f) {
            throw new IllegalArgumentException("eps must be finite and positive");
        }
    }
}
