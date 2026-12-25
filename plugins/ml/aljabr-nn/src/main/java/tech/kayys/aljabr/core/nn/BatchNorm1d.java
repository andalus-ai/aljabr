package tech.kayys.aljabr.core.nn;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Batch normalization for inputs shaped [N, C] or [N, C, L].
 * Uses the shared batch-normalization tensor operation.
 */
public class BatchNorm1d extends NNModule {

    private final long numFeatures;
    private final float eps;
    private final float momentum;
    private final boolean affine;
    private final boolean trackRunningStats;

    /** @deprecated Use the constructor accepting an explicit compute backend. */
    @Deprecated(since = "0.2.0", forRemoval = true)
    public BatchNorm1d(long numFeatures) {
        this(null, numFeatures);
    }

    /** @deprecated Use the constructor accepting an explicit compute backend. */
    @Deprecated(since = "0.2.0", forRemoval = true)
    public BatchNorm1d(long numFeatures, float eps, float momentum,
            boolean affine, boolean trackRunningStats) {
        this(null, numFeatures, eps, momentum, affine, trackRunningStats);
    }

    public BatchNorm1d(ComputeBackend backend, long numFeatures) {
        this(backend, numFeatures, 1e-5f, 0.1f, true, true);
    }

    public BatchNorm1d(ComputeBackend backend, long numFeatures, float eps, float momentum,
            boolean affine, boolean trackRunningStats) {
        super(backend);
        if (numFeatures <= 0) {
            throw new IllegalArgumentException("BatchNorm1d numFeatures must be positive");
        }
        if (!Float.isFinite(eps) || eps < 0f) {
            throw new IllegalArgumentException("BatchNorm1d epsilon must be finite and non-negative");
        }
        if (!Float.isFinite(momentum) || momentum < 0f || momentum > 1f) {
            throw new IllegalArgumentException("BatchNorm1d momentum must be finite and in [0, 1]");
        }
        this.numFeatures = numFeatures;
        this.eps = eps;
        this.momentum = momentum;
        this.affine = affine;
        this.trackRunningStats = trackRunningStats;
        if (affine) {
            registerParameter("weight", ones(numFeatures));
            registerParameter("bias", zeros(numFeatures));
        }
        if (trackRunningStats) {
            registerBuffer("running_mean", zeros(numFeatures));
            registerBuffer("running_var", ones(numFeatures));
        }
    }

    @Override
    public Tensor forward(Tensor input) {
        validateInputBackend(input);
        int rank = input.shape().rank();
        if (rank != 2 && rank != 3) {
            throw new IllegalArgumentException("BatchNorm1d input must have rank 2 or 3");
        }
        if (input.shape().dims()[1] != numFeatures) {
            throw new IllegalArgumentException("BatchNorm1d input channel dimension must equal numFeatures");
        }
        Tensor weight = affine ? parameters.get("weight") : null;
        Tensor bias = affine ? parameters.get("bias") : null;
        Tensor runningMean = trackRunningStats ? buffers.get("running_mean") : null;
        Tensor runningVar = trackRunningStats ? buffers.get("running_var") : null;
        return input.batchNorm(weight, bias, runningMean, runningVar, training, momentum, eps);
    }

    public long numFeatures() { return numFeatures; }
    public float eps() { return eps; }
    public float momentum() { return momentum; }
    public boolean isAffine() { return affine; }
    public boolean isTrackRunningStats() { return trackRunningStats; }
}
