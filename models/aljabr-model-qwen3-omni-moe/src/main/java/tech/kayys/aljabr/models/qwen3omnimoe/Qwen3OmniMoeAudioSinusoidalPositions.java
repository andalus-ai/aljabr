package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.Objects;

import tech.kayys.aljabr.core.nn.SinusoidalPositionEncoding;
import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Qwen3-Omni audio position policy.
 *
 * <p>The numerical encoding is implemented by the reusable Aljabr NN
 * primitive. This model adapter keeps the checkpoint-derived maximum
 * position count and exposes chunk-oriented terminology at the model
 * boundary; the shared implementation broadcasts the same position prefix
 * independently across chunks.</p>
 */
public final class Qwen3OmniMoeAudioSinusoidalPositions {
    private final SinusoidalPositionEncoding encoding;

    public Qwen3OmniMoeAudioSinusoidalPositions(int maximumPositions, int channels) {
        this.encoding = new SinusoidalPositionEncoding(maximumPositions, channels);
    }

    public Qwen3OmniMoeAudioSinusoidalPositions(
            int maximumPositions, int channels, double maximumTimescale) {
        this.encoding = new SinusoidalPositionEncoding(maximumPositions, channels, maximumTimescale);
    }

    public static Qwen3OmniMoeAudioSinusoidalPositions from(
            Qwen3OmniMoeConfig.AudioEncoderConfig config) {
        Objects.requireNonNull(config, "config");
        return new Qwen3OmniMoeAudioSinusoidalPositions(
                config.maximumSourcePositions(), config.modelDimension());
    }

    /** Adds positions to [chunks, encodedFrames, modelDimension]. */
    public Tensor addToChunks(Tensor chunkEmbeddings) {
        Objects.requireNonNull(chunkEmbeddings, "chunkEmbeddings");
        if (chunkEmbeddings.shape().rank() != 3 || chunkEmbeddings.shape().dim(0) <= 0) {
            throw new IllegalArgumentException("chunkEmbeddings must have shape [chunks, frames, channels]");
        }
        return encoding.addTo(chunkEmbeddings);
    }

    public int maximumPositions() { return encoding.maximumPositions(); }
    public int channels() { return encoding.channels(); }
}
