package tech.kayys.aljabr.diffusion.video;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/** Reusable, backend-neutral transformations for immutable packed video batches. */
public final class VideoFrameBatchTransforms {
    private VideoFrameBatchTransforms() {
    }

    /** Returns an immutable transform that converts the packed memory layout. */
    public static VideoFrameBatchTransform toLayout(VideoFrameBatchLayout target) {
        Objects.requireNonNull(target, "target");
        return input -> {
            Objects.requireNonNull(input, "input");
            if (input.layout() == target) {
                return input;
            }
            float[] converted = new float[input.valueCount()];
            for (int t = 0; t < input.frameCount(); t++) {
                for (int y = 0; y < input.height(); y++) {
                    for (int x = 0; x < input.width(); x++) {
                        for (int c = 0; c < input.channels(); c++) {
                            int index = index(input, target, t, y, x, c);
                            converted[index] = input.valueAt(t, y, x, c);
                        }
                    }
                }
            }
            return copyOf(input, target, converted);
        };
    }

    /**
     * Applies a scalar affine transform to every value: {@code value * scale + offset}.
     * No pixel-range or color-space convention is assumed.
     */
    public static VideoFrameBatchTransform affine(float scale, float offset) {
        requireFinite(scale, "scale");
        requireFinite(offset, "offset");
        return input -> mapValues(input, (value, channel) -> value * scale + offset);
    }

    /**
     * Normalizes each channel as {@code (value - mean[channel]) / standardDeviation[channel]}.
     * Both arrays must have one finite entry per channel; standard deviations
     * must be strictly positive. Arrays are defensively copied at construction.
     */
    public static VideoFrameBatchTransform normalize(float[] mean, float[] standardDeviation) {
        float[] means = Objects.requireNonNull(mean, "mean").clone();
        float[] deviations = Objects.requireNonNull(standardDeviation, "standardDeviation").clone();
        if (means.length == 0 || means.length != deviations.length) {
            throw new IllegalArgumentException("mean and standardDeviation must have the same non-zero length");
        }
        for (int c = 0; c < means.length; c++) {
            requireFinite(means[c], "mean[" + c + "]");
            requireFinite(deviations[c], "standardDeviation[" + c + "]");
            if (deviations[c] <= 0f) {
                throw new IllegalArgumentException("standardDeviation[" + c + "] must be positive");
            }
        }
        return input -> {
            Objects.requireNonNull(input, "input");
            if (input.channels() != means.length) {
                throw new IllegalArgumentException("normalization channel count " + means.length
                        + " does not match batch channel count " + input.channels());
            }
            return mapValues(input, (value, channel) -> (value - means[channel]) / deviations[channel]);
        };
    }

    /**
     * Composes transforms in declaration order. The returned transform validates
     * every intermediate result and preserves ordinary immutable value semantics.
     */
    public static VideoFrameBatchTransform compose(VideoFrameBatchTransform... transforms) {
        Objects.requireNonNull(transforms, "transforms");
        List<VideoFrameBatchTransform> ordered = new ArrayList<>(transforms.length);
        for (VideoFrameBatchTransform transform : transforms) {
            ordered.add(Objects.requireNonNull(transform, "transform"));
        }
        List<VideoFrameBatchTransform> pipeline = List.copyOf(ordered);
        return input -> {
            VideoFrameBatch current = Objects.requireNonNull(input, "input");
            for (VideoFrameBatchTransform transform : pipeline) {
                current = Objects.requireNonNull(transform.apply(current),
                        "batch transform returned null");
            }
            return current;
        };
    }

    private static VideoFrameBatch mapValues(VideoFrameBatch input, ValueMapper mapper) {
        Objects.requireNonNull(input, "input");
        float[] values = new float[input.valueCount()];
        for (int t = 0; t < input.frameCount(); t++) {
            for (int y = 0; y < input.height(); y++) {
                for (int x = 0; x < input.width(); x++) {
                    for (int c = 0; c < input.channels(); c++) {
                        float value = mapper.map(input.valueAt(t, y, x, c), c);
                        requireFinite(value, "transformed value");
                        values[index(input, input.layout(), t, y, x, c)] = value;
                    }
                }
            }
        }
        return copyOf(input, input.layout(), values);
    }

    private static int index(VideoFrameBatch batch, VideoFrameBatchLayout layout,
            int t, int y, int x, int c) {
        return layout == VideoFrameBatchLayout.THWC
                ? (((t * batch.height() + y) * batch.width() + x) * batch.channels() + c)
                : (((t * batch.channels() + c) * batch.height() + y) * batch.width() + x);
    }

    private static VideoFrameBatch copyOf(VideoFrameBatch source,
            VideoFrameBatchLayout layout, float[] values) {
        return new VideoFrameBatch(source.frameCount(), source.height(), source.width(),
                source.channels(), layout, values, source.metadata());
    }

    private static void requireFinite(float value, String name) {
        if (!Float.isFinite(value)) {
            throw new IllegalArgumentException(name + " must be finite");
        }
    }

    @FunctionalInterface
    private interface ValueMapper {
        float map(float value, int channel);
    }
}
