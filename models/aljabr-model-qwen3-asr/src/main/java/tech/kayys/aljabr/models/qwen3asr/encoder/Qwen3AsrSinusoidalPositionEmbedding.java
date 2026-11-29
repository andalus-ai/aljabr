package tech.kayys.aljabr.models.qwen3asr.encoder;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import tech.kayys.aljabr.models.qwen3asr.Qwen3AsrConfig;

/** Fixed Qwen3-ASR sinusoidal audio positions; each convolution chunk restarts at zero. */
public final class Qwen3AsrSinusoidalPositionEmbedding {
    public static final double DEFAULT_MAX_TIMESCALE = 10_000.0;
    private final int length;
    private final int channels;
    private final float[][] table;

    public Qwen3AsrSinusoidalPositionEmbedding(int length, int channels) {
        this(length, channels, DEFAULT_MAX_TIMESCALE);
    }

    public Qwen3AsrSinusoidalPositionEmbedding(int length, int channels, double maxTimescale) {
        if (length <= 0) throw new IllegalArgumentException("length must be positive");
        if (channels < 4 || channels % 2 != 0)
            throw new IllegalArgumentException("channels must be even and at least four");
        if (!Double.isFinite(maxTimescale) || maxTimescale <= 1.0)
            throw new IllegalArgumentException("maxTimescale must be finite and greater than one");
        this.length = length;
        this.channels = channels;
        this.table = buildTable(length, channels, maxTimescale);
    }

    /** Derives the 13-position chunk table from the configured 100-frame window. */
    public static Qwen3AsrSinusoidalPositionEmbedding from(Qwen3AsrConfig.AudioEncoderConfig config) {
        Objects.requireNonNull(config, "config");
        int frames = Math.multiplyExact(config.windowFrames(), 2);
        for (int i = 0; i < 3; i++) frames = (frames + 1) / 2;
        return new Qwen3AsrSinusoidalPositionEmbedding(frames, config.modelDimension());
    }

    public int length() { return length; }
    public int channels() { return channels; }

    /** Returns a defensive copy of the requested table prefix. */
    public float[][] positions(int sequenceLength) {
        if (sequenceLength <= 0 || sequenceLength > length)
            throw new IllegalArgumentException("sequenceLength must be in [1, " + length + "]");
        float[][] copy = new float[sequenceLength][channels];
        for (int i = 0; i < sequenceLength; i++)
            System.arraycopy(table[i], 0, copy[i], 0, channels);
        return copy;
    }

    /** Adds positions to one chunk, beginning at position zero. Does not mutate input. */
    public float[][] addToChunk(float[][] hiddenStates) {
        validate(hiddenStates);
        float[][] result = new float[hiddenStates.length][channels];
        for (int t = 0; t < hiddenStates.length; t++)
            for (int c = 0; c < channels; c++)
                result[t][c] = hiddenStates[t][c] + table[t][c];
        return result;
    }

    /** Applies the table independently to every chunk; position indices reset per chunk. */
    public List<float[][]> addToChunks(List<float[][]> chunks) {
        Objects.requireNonNull(chunks, "chunks");
        if (chunks.isEmpty()) throw new IllegalArgumentException("chunks must not be empty");
        List<float[][]> result = new ArrayList<>(chunks.size());
        for (float[][] chunk : chunks) result.add(addToChunk(chunk));
        return List.copyOf(result);
    }

    private void validate(float[][] states) {
        if (states == null || states.length == 0 || states.length > length)
            throw new IllegalArgumentException("chunk length must be in [1, " + length + "]");
        for (int t = 0; t < states.length; t++) {
            if (states[t] == null || states[t].length != channels)
                throw new IllegalArgumentException("hiddenStates[" + t + "] must have width " + channels);
            for (float value : states[t])
                if (!Float.isFinite(value))
                    throw new IllegalArgumentException("hidden states must be finite");
        }
    }

    private static float[][] buildTable(int length, int channels, double maxTimescale) {
        int half = channels / 2;
        double increment = Math.log(maxTimescale) / (half - 1);
        double[] inverse = new double[half];
        for (int i = 0; i < half; i++) inverse[i] = Math.exp(-increment * i);
        float[][] result = new float[length][channels];
        for (int position = 0; position < length; position++) {
            for (int i = 0; i < half; i++) {
                double time = position * inverse[i];
                result[position][i] = (float) Math.sin(time);
                result[position][half + i] = (float) Math.cos(time);
            }
        }
        return result;
    }
}
