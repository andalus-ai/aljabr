package tech.kayys.aljabr.models.diffusion.stable;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.nn.NNModule;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

/**
 * Backend-executed sinusoidal timestep projection used by Stable Diffusion.
 *
 * <p>Implements the Diffusers {@code Timesteps} convention: exponentially
 * spaced frequencies, configurable frequency shift, and optional cosine-first
 * ordering. The input is a rank-one batch of timestep values or a
 * {@code [batch, 1]} tensor. All data-dependent arithmetic remains in tensor
 * operations; only the fixed frequency constants are prepared on the host.</p>
 */
public final class StableDiffusionSinusoidalTimestepProjection extends NNModule {

    private static final float DEFAULT_MAX_PERIOD = 10_000.0f;

    private final int embeddingDimension;
    private final boolean flipSinToCos;
    private final float frequencyShift;
    private final float maxPeriod;

    public StableDiffusionSinusoidalTimestepProjection(
            ComputeBackend backend,
            int embeddingDimension) {
        this(backend, embeddingDimension, true, 0.0f, DEFAULT_MAX_PERIOD);
    }

    public StableDiffusionSinusoidalTimestepProjection(
            ComputeBackend backend,
            int embeddingDimension,
            boolean flipSinToCos,
            float frequencyShift,
            float maxPeriod) {
        super(Objects.requireNonNull(backend, "backend must not be null"));
        if (embeddingDimension < 2) {
            throw new IllegalArgumentException("timestep projection dimension must be at least 2");
        }
        int halfDimension = embeddingDimension / 2;
        if (!Float.isFinite(frequencyShift) || frequencyShift < 0.0f
                || frequencyShift >= halfDimension) {
            throw new IllegalArgumentException(
                    "frequencyShift must be finite, non-negative, and smaller than half the embedding dimension");
        }
        if (!Float.isFinite(maxPeriod) || maxPeriod <= 1.0f) {
            throw new IllegalArgumentException("maxPeriod must be finite and greater than 1");
        }
        this.embeddingDimension = embeddingDimension;
        this.flipSinToCos = flipSinToCos;
        this.frequencyShift = frequencyShift;
        this.maxPeriod = maxPeriod;
    }

    @Override
    public Tensor forward(Tensor timestepValues) {
        Objects.requireNonNull(timestepValues, "timestepValues must not be null");
        validateInputBackend(timestepValues);
        if (timestepValues.dtype() != tech.kayys.aljabr.core.tensor.DType.F32) {
            throw new IllegalArgumentException("timestep values must use F32 dtype");
        }
        int batch;
        if (timestepValues.shape().rank() == 1) {
            batch = Math.toIntExact(timestepValues.shape().dim(0));
        } else if (timestepValues.shape().rank() == 2 && timestepValues.shape().dim(1) == 1) {
            batch = Math.toIntExact(timestepValues.shape().dim(0));
        } else {
            throw new IllegalArgumentException("timestep values must have shape [N] or [N, 1]");
        }
        if (batch <= 0) {
            throw new IllegalArgumentException("timestep batch must not be empty");
        }

        int halfDimension = embeddingDimension / 2;
        float[] frequencies = new float[halfDimension];
        float denominator = halfDimension - frequencyShift;
        for (int index = 0; index < halfDimension; index++) {
            float exponent = (float) (-Math.log(maxPeriod) * index / denominator);
            frequencies[index] = (float) Math.exp(exponent);
        }

        Tensor expandedTimesteps = timestepValues.reshape(batch, 1);
        Tensor frequencyTensor = TensorFactory.of(frequencies, computeBackend(), halfDimension);
        Tensor expandedFrequencies = frequencyTensor.unsqueeze(0);
        Tensor angles = expandedTimesteps.mul(expandedFrequencies);
        Tensor sine = angles.sin();
        Tensor cosine = angles.cos();
        Tensor padding = null;
        try {
            List<Tensor> components = new ArrayList<>(3);
            if (flipSinToCos) {
                components.add(cosine);
                components.add(sine);
            } else {
                components.add(sine);
                components.add(cosine);
            }
            if ((embeddingDimension & 1) != 0) {
                padding = TensorFactory.zeros(computeBackend(), batch, 1);
                components.add(padding);
            }
            return Tensor.cat(components, 1);
        } finally {
            if (padding != null) {
                padding.release();
            }
            cosine.release();
            sine.release();
            angles.release();
            expandedFrequencies.release();
            frequencyTensor.release();
            expandedTimesteps.release();
        }
    }

    public int embeddingDimension() {
        return embeddingDimension;
    }

    public boolean flipSinToCos() {
        return flipSinToCos;
    }

    public float frequencyShift() {
        return frequencyShift;
    }

    public float maxPeriod() {
        return maxPeriod;
    }
}
