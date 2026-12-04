package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.Arrays;
import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.nn.Conv2d;
import tech.kayys.aljabr.core.nn.Linear;
import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Backend-native Qwen3-Omni acoustic convolution stem.
 *
 * <p>Consumes padded log-Mel chunks in NCHW layout
 * {@code [chunks, 1, melBins, paddedFrames]}. Three 3x3 stride-2,
 * padding-1 Conv2D layers with GELU are followed by a channel/frequency
 * projection. The result is {@code [chunks, encodedFrames, modelDimension]}.
 * Chunking, valid-token packing, positions, and attention remain separate
 * stages.</p>
 *
 * <p>Checkpoint tensor handles are transferred to this component and owned by
 * its Conv2D/Linear modules. Close this component to release them.</p>
 */
public final class Qwen3OmniMoeAudioConv2dFrontend implements AutoCloseable {
    private static final int KERNEL = 3;
    private static final int STRIDE = 2;
    private static final int PADDING = 1;

    private final Qwen3OmniMoeConfig.AudioEncoderConfig config;
    private final ComputeBackend backend;
    private final Conv2d conv1;
    private final Conv2d conv2;
    private final Conv2d conv3;
    private final Linear projection;
    private final long encodedFrequencyBins;

    public Qwen3OmniMoeAudioConv2dFrontend(
            Qwen3OmniMoeConfig.AudioEncoderConfig config,
            Weights weights) {
        this.config = Objects.requireNonNull(config, "config");
        Objects.requireNonNull(weights, "weights");
        this.backend = weights.conv1Weight().backend();
        this.encodedFrequencyBins = downsampleDimension(config.melBins());

        validateWeights(config, weights, backend, encodedFrequencyBins);
        long channels = config.downsampleHiddenSize();
        this.conv1 = new Conv2d(weights.conv1Weight(), weights.conv1Bias(),
                STRIDE, PADDING, 1, 1);
        this.conv2 = new Conv2d(weights.conv2Weight(), weights.conv2Bias(),
                STRIDE, PADDING, 1, 1);
        this.conv3 = new Conv2d(weights.conv3Weight(), weights.conv3Bias(),
                STRIDE, PADDING, 1, 1);
        this.projection = new Linear(weights.projectionWeight(), null);
    }

    /**
     * Encodes a batch of equally padded chunks.
     *
     * @param melChunks [chunks, 1, melBins, paddedFrames]
     * @return owned [chunks, encodedFrames, modelDimension] tensor
     */
    public Tensor compute(Tensor melChunks) {
        Objects.requireNonNull(melChunks, "melChunks");
        var shape = melChunks.shape();
        if (shape.rank() != 4 || shape.dim(0) <= 0 || shape.dim(1) != 1
                || shape.dim(2) != config.melBins() || shape.dim(3) <= 0) {
            throw new IllegalArgumentException("melChunks must have shape [chunks, 1, "
                    + config.melBins() + ", paddedFrames], got " + shape);
        }
        if (melChunks.backend() != backend) {
            throw new IllegalArgumentException("melChunks must use the checkpoint parameter backend");
        }

        long encodedFrames = downsampleDimension(shape.dim(3));
        long flattenedFrequency = Math.multiplyExact(config.downsampleHiddenSize(), encodedFrequencyBins);
        try (Tensor first = activate(conv1, melChunks);
             Tensor second = activate(conv2, first);
             Tensor third = activate(conv3, second);
             Tensor timeFirst = third.transpose(1, 3);
             Tensor channelFirst = timeFirst.transpose(2, 3);
             Tensor contiguous = channelFirst.contiguous();
             Tensor flattened = contiguous.reshape(shape.dim(0), encodedFrames, flattenedFrequency)) {
            return projection.forward(flattened);
        }
    }

    private static Tensor activate(Conv2d convolution, Tensor input) {
        try (Tensor convolved = convolution.forward(input)) {
            return convolved.gelu();
        }
    }

    /** Output extent for one 3x3, stride-2, padding-1 convolution. */
    public static long downsampleDimension(long inputDimension) {
        if (inputDimension <= 0) {
            throw new IllegalArgumentException("inputDimension must be positive");
        }
        long output = inputDimension;
        for (int stage = 0; stage < 3; stage++) {
            output = (output + 1) / 2;
        }
        return output;
    }

    private static void validateWeights(Qwen3OmniMoeConfig.AudioEncoderConfig config,
            Weights weights, ComputeBackend backend, long encodedFrequencyBins) {
        requireTensor(weights.conv1Bias(), backend, "conv1Bias");
        requireTensor(weights.conv2Weight(), backend, "conv2Weight");
        requireTensor(weights.conv2Bias(), backend, "conv2Bias");
        requireTensor(weights.conv3Weight(), backend, "conv3Weight");
        requireTensor(weights.conv3Bias(), backend, "conv3Bias");
        requireTensor(weights.projectionWeight(), backend, "projectionWeight");

        long channels = config.downsampleHiddenSize();
        requireShape(weights.conv1Weight(), new long[]{channels, 1, KERNEL, KERNEL}, "conv1Weight");
        requireShape(weights.conv1Bias(), new long[]{channels}, "conv1Bias");
        requireShape(weights.conv2Weight(), new long[]{channels, channels, KERNEL, KERNEL}, "conv2Weight");
        requireShape(weights.conv2Bias(), new long[]{channels}, "conv2Bias");
        requireShape(weights.conv3Weight(), new long[]{channels, channels, KERNEL, KERNEL}, "conv3Weight");
        requireShape(weights.conv3Bias(), new long[]{channels}, "conv3Bias");
        long projectionInput = Math.multiplyExact(channels, encodedFrequencyBins);
        requireShape(weights.projectionWeight(),
                new long[]{config.modelDimension(), projectionInput}, "projectionWeight");
    }

    private static void requireTensor(Tensor tensor, ComputeBackend backend, String name) {
        Objects.requireNonNull(tensor, name);
        if (tensor.backend() != backend) {
            throw new IllegalArgumentException(name + " must use the same backend as conv1Weight");
        }
    }

    private static void requireShape(Tensor tensor, long[] expected, String name) {
        var actual = tensor.shape();
        if (actual.rank() != expected.length) {
            throw new IllegalArgumentException(name + " must have shape "
                    + Arrays.toString(expected) + ", got " + actual);
        }
        for (int axis = 0; axis < expected.length; axis++) {
            if (actual.dim(axis) != expected[axis]) {
                throw new IllegalArgumentException(name + " must have shape "
                        + Arrays.toString(expected) + ", got " + actual);
            }
        }
    }

    @Override
    public void close() {
        RuntimeException failure = null;
        for (AutoCloseable module : new AutoCloseable[]{conv1, conv2, conv3, projection}) {
            try {
                module.close();
            } catch (Exception closeFailure) {
                RuntimeException wrapped = closeFailure instanceof RuntimeException runtime
                        ? runtime : new IllegalStateException("Failed to close audio convolution module", closeFailure);
                if (failure == null) failure = wrapped;
                else failure.addSuppressed(wrapped);
            }
        }
        if (failure != null) throw failure;
    }

    /** Checkpoint layouts: Conv2D [out,in,kH,kW], projection [out,in]. */
    public record Weights(
            Tensor conv1Weight, Tensor conv1Bias,
            Tensor conv2Weight, Tensor conv2Bias,
            Tensor conv3Weight, Tensor conv3Bias,
            Tensor projectionWeight) {
        public Weights {
            Objects.requireNonNull(conv1Weight, "conv1Weight");
            Objects.requireNonNull(conv1Bias, "conv1Bias");
            Objects.requireNonNull(conv2Weight, "conv2Weight");
            Objects.requireNonNull(conv2Bias, "conv2Bias");
            Objects.requireNonNull(conv3Weight, "conv3Weight");
            Objects.requireNonNull(conv3Bias, "conv3Bias");
            Objects.requireNonNull(projectionWeight, "projectionWeight");
        }
    }
}
