package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

/**
 * Fixed sinusoidal position table used by the Qwen3-Omni audio tower.
 * Positions restart at zero for each convolution chunk, matching the
 * upstream audio encoder's [chunks, frames, hidden] addition.
 */
public final class Qwen3OmniMoeAudioSinusoidalPositions {
    public static final double DEFAULT_MAX_TIMESCALE = 10_000.0;

    private final int maximumPositions;
    private final int channels;
    private final float[] values;

    public Qwen3OmniMoeAudioSinusoidalPositions(int maximumPositions, int channels) {
        this(maximumPositions, channels, DEFAULT_MAX_TIMESCALE);
    }

    public Qwen3OmniMoeAudioSinusoidalPositions(
            int maximumPositions, int channels, double maximumTimescale) {
        if (maximumPositions <= 0) throw new IllegalArgumentException("maximumPositions must be positive");
        if (channels < 4 || channels % 2 != 0) {
            throw new IllegalArgumentException("channels must be even and at least four");
        }
        if (!Double.isFinite(maximumTimescale) || maximumTimescale <= 1.0) {
            throw new IllegalArgumentException("maximumTimescale must be finite and greater than one");
        }
        this.maximumPositions = maximumPositions;
        this.channels = channels;
        this.values = build(maximumPositions, channels, maximumTimescale);
    }

    public static Qwen3OmniMoeAudioSinusoidalPositions from(
            Qwen3OmniMoeConfig.AudioEncoderConfig config) {
        Objects.requireNonNull(config, "config");
        return new Qwen3OmniMoeAudioSinusoidalPositions(
                config.maximumSourcePositions(), config.modelDimension());
    }

    /**
     * Adds the same position prefix to every chunk in a rank-three tensor.
     * Input and result shapes are [chunks, encodedFrames, modelDimension].
     */
    public Tensor addToChunks(Tensor chunkEmbeddings) {
        Objects.requireNonNull(chunkEmbeddings, "chunkEmbeddings");
        if (chunkEmbeddings.shape().rank() != 3
                || chunkEmbeddings.shape().dim(0) <= 0
                || chunkEmbeddings.shape().dim(1) <= 0
                || chunkEmbeddings.shape().dim(1) > maximumPositions
                || chunkEmbeddings.shape().dim(2) != channels) {
            throw new IllegalArgumentException("chunkEmbeddings must have shape [chunks, frames<= "
                    + maximumPositions + ", " + channels + "]");
        }
        ComputeBackend backend = chunkEmbeddings.backend();
        int frames = Math.toIntExact(chunkEmbeddings.shape().dim(1));
        float[] prefix = new float[Math.multiplyExact(frames, channels)];
        System.arraycopy(values, 0, prefix, 0, prefix.length);
        try (Tensor positions = TensorFactory.of(prefix, backend, 1, frames, channels)) {
            return chunkEmbeddings.add(positions);
        }
    }

    public int maximumPositions() { return maximumPositions; }
    public int channels() { return channels; }

    private static float[] build(int positions, int channels, double maximumTimescale) {
        int half = channels / 2;
        double increment = Math.log(maximumTimescale) / (half - 1);
        double[] inverseTimescales = new double[half];
        for (int i = 0; i < half; i++) inverseTimescales[i] = Math.exp(-increment * i);
        float[] result = new float[Math.multiplyExact(positions, channels)];
        for (int position = 0; position < positions; position++) {
            int offset = position * channels;
            for (int i = 0; i < half; i++) {
                double phase = position * inverseTimescales[i];
                result[offset + i] = (float) Math.sin(phase);
                result[offset + half + i] = (float) Math.cos(phase);
            }
        }
        return result;
    }
}
