package tech.kayys.aljabr.core.nn;

import java.util.Objects;

import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

/**
 * Fixed sinusoidal position encoding for sequence tensors.
 *
 * <p>Supports {@code [sequence, channels]} and
 * {@code [batch, sequence, channels]} inputs. The same position prefix is
 * broadcast across the batch dimension. The encoding is deterministic,
 * parameter-free, and independent of any model checkpoint format.</p>
 */
public final class SinusoidalPositionEncoding {
    public static final double DEFAULT_MAXIMUM_TIMESCALE = 10_000.0;

    private final int maximumPositions;
    private final int channels;
    private final float[] table;

    public SinusoidalPositionEncoding(int maximumPositions, int channels) {
        this(maximumPositions, channels, DEFAULT_MAXIMUM_TIMESCALE);
    }

    public SinusoidalPositionEncoding(int maximumPositions, int channels, double maximumTimescale) {
        if (maximumPositions <= 0) throw new IllegalArgumentException("maximumPositions must be positive");
        if (channels < 4 || channels % 2 != 0) {
            throw new IllegalArgumentException("channels must be even and at least four");
        }
        if (!Double.isFinite(maximumTimescale) || maximumTimescale <= 1.0) {
            throw new IllegalArgumentException("maximumTimescale must be finite and greater than one");
        }
        this.maximumPositions = maximumPositions;
        this.channels = channels;
        this.table = build(maximumPositions, channels, maximumTimescale);
    }

    /** Adds position encodings along the sequence axis, returning a new tensor. */
    public Tensor addTo(Tensor input) {
        Objects.requireNonNull(input, "input");
        int sequenceAxis;
        if (input.shape().rank() == 2) sequenceAxis = 0;
        else if (input.shape().rank() == 3) sequenceAxis = 1;
        else throw new IllegalArgumentException("input must have rank two or three");

        int sequenceLength = Math.toIntExact(input.shape().dim(sequenceAxis));
        int featureDimension = Math.toIntExact(input.shape().dim(input.shape().rank() - 1));
        if (sequenceLength <= 0 || sequenceLength > maximumPositions || featureDimension != channels) {
            throw new IllegalArgumentException("input sequence length or channel dimension is incompatible "
                    + "with this position encoding");
        }

        float[] prefix = new float[Math.multiplyExact(sequenceLength, channels)];
        System.arraycopy(table, 0, prefix, 0, prefix.length);
        try (Tensor positions = input.shape().rank() == 2
                ? TensorFactory.of(prefix, input.backend(), sequenceLength, channels)
                : TensorFactory.of(prefix, input.backend(), 1, sequenceLength, channels)) {
            return input.add(positions);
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
