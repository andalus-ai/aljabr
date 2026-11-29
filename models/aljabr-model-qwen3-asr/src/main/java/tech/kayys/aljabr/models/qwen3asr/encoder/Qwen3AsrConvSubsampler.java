package tech.kayys.aljabr.models.qwen3asr.encoder;

import java.util.Objects;

import tech.kayys.aljabr.core.nn.Conv2d;
import tech.kayys.aljabr.core.nn.Linear;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.models.qwen3asr.Qwen3AsrConfig.AudioEncoderConfig;

/**
 * Qwen3-ASR's three-stage convolutional subsampler and feature projection.
 *
 * <p>Input is a batch of independent, fixed-width log-Mel chunks in NCHW
 * layout: {@code [chunks, 1, melBins, 2 * windowFrames]}. The output is
 * {@code [chunks, encodedFrames, modelDimension]}. Each convolution uses a
 * 3x3 kernel, stride 2, padding 1, and GELU. The flattened frequency/channel
 * dimension is projected with a bias-free linear layer.</p>
 *
 * <p>This component deliberately stops before positional embeddings and
 * transformer attention. Those are separate encoder stages. Checkpoint
 * tensors are supplied by the model loader; no random model parameters are
 * created here.</p>
 */
public final class Qwen3AsrConvSubsampler implements AutoCloseable {
    private static final int KERNEL_SIZE = 3;
    private static final int STRIDE = 2;
    private static final int PADDING = 1;

    private final AudioEncoderConfig config;
    private final Conv2d conv1;
    private final Conv2d conv2;
    private final Conv2d conv3;
    private final Linear projection;
    private final long encodedFrequencyBins;
    private final long encodedFrames;

    /**
     * Builds the subsampler and transfers ownership of all supplied checkpoint
     * tensors to the corresponding NN modules. Do not release or mutate those
     * tensors after successful construction; close this component to release
     * the owned parameters.
     */
    public Qwen3AsrConvSubsampler(AudioEncoderConfig config, Weights weights) {
        this.config = Objects.requireNonNull(config, "config");
        Objects.requireNonNull(weights, "weights");

        this.encodedFrequencyBins = downsampleDimension(config.numMelBins());
        this.encodedFrames = downsampleDimension(2L * config.windowFrames());
        long channels = config.downsampleHiddenSize();
        long flattenedFeatures = Math.multiplyExact(channels, encodedFrequencyBins);
        validateWeights(config, weights, channels, flattenedFeatures);

        this.conv1 = new Conv2d(weights.conv1Weight(), weights.conv1Bias(),
                STRIDE, PADDING, 1, 1);
        this.conv2 = new Conv2d(weights.conv2Weight(), weights.conv2Bias(),
                STRIDE, PADDING, 1, 1);
        this.conv3 = new Conv2d(weights.conv3Weight(), weights.conv3Bias(),
                STRIDE, PADDING, 1, 1);
        this.projection = new Linear(weights.projectionWeight(), null);
    }

    /**
     * Applies Conv2D x3, GELU after each stage, channels-last flattening, and
     * the bias-free encoder projection.
     *
     * @param melChunks tensor shaped [chunks, 1, numMelBins, 2 * windowFrames]
     * @return newly owned tensor shaped [chunks, encodedFrames, modelDimension]
     */
    public Tensor compute(Tensor melChunks) {
        Objects.requireNonNull(melChunks, "melChunks");
        var shape = melChunks.shape();
        long chunkFrames = 2L * config.windowFrames();
        if (shape.rank() != 4 || shape.dim(0) <= 0 || shape.dim(1) != 1
                || shape.dim(2) != config.numMelBins() || shape.dim(3) != chunkFrames) {
            throw new IllegalArgumentException("melChunks must have shape [chunks, 1, "
                    + config.numMelBins() + ", " + chunkFrames + "], got " + shape);
        }
        if (melChunks.backend() != conv1.computeBackend()) {
            throw new IllegalArgumentException("melChunks must use the checkpoint parameter backend");
        }

        try (Tensor first = activate(conv1, melChunks);
             Tensor second = activate(conv2, first);
             Tensor third = activate(conv3, second);
             Tensor timeFirst = third.transpose(1, 3);
             Tensor channelsFirst = timeFirst.transpose(2, 3);
             Tensor contiguous = channelsFirst.contiguous();
             Tensor flattened = contiguous.reshape(
                     shape.dim(0), encodedFrames,
                     config.downsampleHiddenSize() * encodedFrequencyBins)) {
            return projection.forward(flattened);
        }
    }

    private static Tensor activate(Conv2d convolution, Tensor input) {
        try (Tensor convolved = convolution.forward(input)) {
            return convolved.gelu();
        }
    }

    /** Output extent for a 3x3, stride-2, padding-1 convolution. */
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

    public long encodedFrames() {
        return encodedFrames;
    }

    public long encodedFrequencyBins() {
        return encodedFrequencyBins;
    }

    private static void validateWeights(AudioEncoderConfig config, Weights weights,
            long channels, long flattenedFeatures) {
        var backend = weights.conv1Weight().backend();
        requireTensor(weights.conv1Bias(), backend, "conv1Bias");
        requireTensor(weights.conv2Weight(), backend, "conv2Weight");
        requireTensor(weights.conv2Bias(), backend, "conv2Bias");
        requireTensor(weights.conv3Weight(), backend, "conv3Weight");
        requireTensor(weights.conv3Bias(), backend, "conv3Bias");
        requireTensor(weights.projectionWeight(), backend, "projectionWeight");

        requireShape(weights.conv1Weight(), new long[]{channels, 1, KERNEL_SIZE, KERNEL_SIZE}, "conv1Weight");
        requireShape(weights.conv1Bias(), new long[]{channels}, "conv1Bias");
        requireShape(weights.conv2Weight(), new long[]{channels, channels, KERNEL_SIZE, KERNEL_SIZE}, "conv2Weight");
        requireShape(weights.conv2Bias(), new long[]{channels}, "conv2Bias");
        requireShape(weights.conv3Weight(), new long[]{channels, channels, KERNEL_SIZE, KERNEL_SIZE}, "conv3Weight");
        requireShape(weights.conv3Bias(), new long[]{channels}, "conv3Bias");
        requireShape(weights.projectionWeight(),
                new long[]{config.modelDimension(), flattenedFeatures}, "projectionWeight");
    }

    private static void requireTensor(Tensor tensor, Object backend, String name) {
        Objects.requireNonNull(tensor, name);
        if (tensor.backend() != backend) {
            throw new IllegalArgumentException(name + " must use the same backend as conv1Weight");
        }
    }

    private static void requireShape(Tensor tensor, long[] expected, String name) {
        var actual = tensor.shape();
        if (actual.rank() != expected.length) {
            throw new IllegalArgumentException(name + " must have shape " + java.util.Arrays.toString(expected)
                    + ", got " + actual);
        }
        for (int axis = 0; axis < expected.length; axis++) {
            if (actual.dim(axis) != expected[axis]) {
                throw new IllegalArgumentException(name + " must have shape "
                        + java.util.Arrays.toString(expected) + ", got " + actual);
            }
        }
    }

    @Override
    public void close() {
        conv1.close();
        conv2.close();
        conv3.close();
        projection.close();
    }

    /** Checkpoint tensors in Conv2D [out,in,kH,kW] and Linear [out,in] layout. */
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
