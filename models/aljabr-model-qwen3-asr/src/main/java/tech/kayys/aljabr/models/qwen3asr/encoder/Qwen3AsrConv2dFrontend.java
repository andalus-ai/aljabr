package tech.kayys.aljabr.models.qwen3asr.encoder;

import java.util.Objects;
import tech.kayys.aljabr.models.qwen3asr.Qwen3AsrConfig;

/**
 * Scalar correctness reference for the Qwen3-ASR three-stage acoustic Conv2D
 * stem and channel/frequency projection. It is not a production performance
 * implementation; production execution must lower these operations to
 * Aljabr tensor and backend kernels.
 *
 * <p>Input is one log-Mel chunk in [melBin][frame] layout. Each convolution is
 * NCHW internally, uses a 3x3 kernel, stride 2 and one-cell zero padding,
 * followed by exact-form GELU (numerically approximated in this reference).
 * The final projection flattens channels then frequency for each time step.</p>
 */
public final class Qwen3AsrConv2dFrontend {
    private final int inputMelBins;
    private final int hiddenSize;
    private final Weights weights;

    public Qwen3AsrConv2dFrontend(int inputMelBins, int hiddenSize, Weights weights) {
        if (inputMelBins <= 0 || hiddenSize <= 0) {
            throw new IllegalArgumentException("inputMelBins and hiddenSize must be positive");
        }
        this.inputMelBins = inputMelBins;
        this.hiddenSize = hiddenSize;
        this.weights = Objects.requireNonNull(weights, "weights");
        int expectedFrequency = downsample(downsample(downsample(inputMelBins)));
        weights.validate(inputMelBins, hiddenSize, expectedFrequency);
    }

    public static Qwen3AsrConv2dFrontend from(
            Qwen3AsrConfig.AudioEncoderConfig config, Weights weights) {
        Objects.requireNonNull(config, "config");
        return new Qwen3AsrConv2dFrontend(config.numMelBins(), config.modelDimension(), weights);
    }

    /**
     * Encodes one chunk. The caller supplies exactly the configured number of
     * frames (normally 100); variable valid lengths are handled by the encoder
     * packing/mask stage, not by changing the convolution tensor geometry.
     *
     * @param logMel [inputMelBins][frames]
     * @return [ceil(frames/8)][hiddenSize]
     */
    public float[][] compute(float[][] logMel) {
        validateInput(logMel);
        float[][][] state = new float[1][inputMelBins][logMel[0].length];
        for (int f = 0; f < inputMelBins; f++) {
            System.arraycopy(logMel[f], 0, state[0][f], 0, logMel[f].length);
        }
        state = convolveGelu(state, weights.conv1);
        state = convolveGelu(state, weights.conv2);
        state = convolveGelu(state, weights.conv3);

        int channels = state.length;
        int frequency = state[0].length;
        int time = state[0][0].length;
        int flattened = channels * frequency;
        float[][] output = new float[time][hiddenSize];
        for (int t = 0; t < time; t++) {
            for (int out = 0; out < hiddenSize; out++) {
                float sum = 0.0f;
                for (int c = 0; c < channels; c++) {
                    for (int f = 0; f < frequency; f++) {
                        int in = c * frequency + f;
                        sum += state[c][f][t] * weights.projection[out][in];
                    }
                }
                output[t][out] = sum;
            }
        }
        if (flattened != weights.projection[0].length) {
            throw new IllegalStateException("convolution projection geometry changed unexpectedly");
        }
        return output;
    }

    private static float[][][] convolveGelu(float[][][] input, Conv2dWeights layer) {
        int inChannels = input.length;
        int inFrequency = input[0].length;
        int inTime = input[0][0].length;
        int outFrequency = downsample(inFrequency);
        int outTime = downsample(inTime);
        float[][][] output = new float[layer.outputChannels][outFrequency][outTime];
        for (int oc = 0; oc < layer.outputChannels; oc++) {
            for (int of = 0; of < outFrequency; of++) {
                for (int ot = 0; ot < outTime; ot++) {
                    float sum = layer.bias[oc];
                    for (int ic = 0; ic < inChannels; ic++) {
                        for (int ky = 0; ky < 3; ky++) {
                            int iy = of * 2 + ky - 1;
                            if (iy < 0 || iy >= inFrequency) continue;
                            for (int kx = 0; kx < 3; kx++) {
                                int ix = ot * 2 + kx - 1;
                                if (ix >= 0 && ix < inTime) {
                                    sum += input[ic][iy][ix] * layer.kernel[oc][ic][ky][kx];
                                }
                            }
                        }
                    }
                    output[oc][of][ot] = gelu(sum);
                }
            }
        }
        return output;
    }

    private static float gelu(float value) {
        // Abramowitz-Stegun erf approximation; production path uses Aljabr GELU.
        double x = value / Math.sqrt(2.0);
        double sign = Math.copySign(1.0, x);
        double z = Math.abs(x);
        double t = 1.0 / (1.0 + 0.3275911 * z);
        double p = (((((1.061405429 * t - 1.453152027) * t)
                + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
        double erf = sign * (1.0 - p * Math.exp(-z * z));
        return (float) (0.5 * value * (1.0 + erf));
    }

    private void validateInput(float[][] input) {
        if (input == null || input.length != inputMelBins || input[0] == null
                || input[0].length == 0) {
            throw new IllegalArgumentException("logMel must have shape ["
                    + inputMelBins + "][frames>0]");
        }
        int frames = input[0].length;
        for (int f = 0; f < input.length; f++) {
            if (input[f] == null || input[f].length != frames) {
                throw new IllegalArgumentException("logMel must be rectangular");
            }
            for (float value : input[f]) {
                if (!Float.isFinite(value)) {
                    throw new IllegalArgumentException("logMel must contain finite values");
                }
            }
        }
    }

    private static int downsample(int size) {
        return (size + 1) / 2;
    }

    /** Checkpoint weights are retained by reference; callers must not mutate them. */
    public record Weights(Conv2dWeights conv1, Conv2dWeights conv2,
            Conv2dWeights conv3, float[][] projection) {
        public Weights {
            Objects.requireNonNull(conv1, "conv1");
            Objects.requireNonNull(conv2, "conv2");
            Objects.requireNonNull(conv3, "conv3");
            Objects.requireNonNull(projection, "projection");
        }

        private void validate(int melBins, int hidden, int projectedFrequency) {
            conv1.validate(1);
            conv2.validate(conv1.outputChannels);
            conv3.validate(conv2.outputChannels);
            if (conv1.outputChannels != conv2.inputChannels
                    || conv2.outputChannels != conv3.inputChannels) {
                throw new IllegalArgumentException("convolution channel dimensions do not connect");
            }
            int flattened = conv3.outputChannels * projectedFrequency;
            if (projection.length != hidden) {
                throw new IllegalArgumentException("projection must have " + hidden + " output rows");
            }
            for (float[] row : projection) {
                if (row == null || row.length != flattened) {
                    throw new IllegalArgumentException("projection must have shape ["
                            + hidden + "][" + flattened + "]");
                }
                finite(row, "projection");
            }
            if (conv1.kernel[0].length != 1 || melBins <= 0) {
                throw new IllegalArgumentException("invalid first convolution input geometry");
            }
        }
    }

    /** OIHW kernel layout, matching the conventional Conv2D checkpoint layout. */
    public static final class Conv2dWeights {
        private final int outputChannels;
        private final int inputChannels;
        private final float[][][][] kernel;
        private final float[] bias;

        public Conv2dWeights(float[][][][] kernel, float[] bias) {
            this.kernel = Objects.requireNonNull(kernel, "kernel");
            this.bias = Objects.requireNonNull(bias, "bias");
            this.outputChannels = kernel.length;
            if (outputChannels == 0 || kernel[0] == null || kernel[0].length == 0) {
                throw new IllegalArgumentException("kernel must have non-empty output and input channels");
            }
            this.inputChannels = kernel[0].length;
            if (bias.length != outputChannels) {
                throw new IllegalArgumentException("convolution bias length must equal output channels");
            }
            validate(inputChannels);
        }

        private void validate(int expectedInputChannels) {
            if (inputChannels != expectedInputChannels) {
                throw new IllegalArgumentException("convolution input channel mismatch");
            }
            for (int o = 0; o < outputChannels; o++) {
                if (kernel[o] == null || kernel[o].length != inputChannels) {
                    throw new IllegalArgumentException("kernel must have consistent input channels");
                }
                for (int i = 0; i < inputChannels; i++) {
                    if (kernel[o][i] == null || kernel[o][i].length != 3) {
                        throw new IllegalArgumentException("Qwen3-ASR convolution kernels must be 3x3");
                    }
                    for (float[] row : kernel[o][i]) {
                        if (row == null || row.length != 3) {
                            throw new IllegalArgumentException("Qwen3-ASR convolution kernels must be 3x3");
                        }
                        finite(row, "kernel");
                    }
                }
            }
            finite(bias, "bias");
        }
    }

    private static void finite(float[] values, String name) {
        for (float value : values) {
            if (!Float.isFinite(value)) throw new IllegalArgumentException(name + " must be finite");
        }
    }
}
