package tech.kayys.aljabr.models.qwen3asr.encoder;

import java.util.Objects;
import tech.kayys.aljabr.models.qwen3asr.Qwen3AsrConfig;

/**
 * Scalar reference for the Qwen3-ASR audio encoder's post-normalization and
 * two-layer output projector.
 *
 * <p>Checkpoint tensors are retained by reference to avoid duplicating large
 * model allocations. Callers must treat them as immutable for this object's
 * lifetime. Production execution should lower these operations to Aljabr
 * tensor/backend primitives.</p>
 */
public final class Qwen3AsrAudioEncoderOutputHead
        implements Qwen3AsrAudioEncoder.OutputHead {
    public static final double DEFAULT_LAYER_NORM_EPSILON = 1.0e-5;

    private final int modelDimension;
    private final int outputDimension;
    private final double layerNormEpsilon;
    private final Weights weights;

    public Qwen3AsrAudioEncoderOutputHead(
            int modelDimension, int outputDimension, Weights weights) {
        this(modelDimension, outputDimension, DEFAULT_LAYER_NORM_EPSILON, weights);
    }

    public Qwen3AsrAudioEncoderOutputHead(
            int modelDimension, int outputDimension, double layerNormEpsilon,
            Weights weights) {
        if (modelDimension <= 0 || outputDimension <= 0) {
            throw new IllegalArgumentException("model and output dimensions must be positive");
        }
        if (!Double.isFinite(layerNormEpsilon) || layerNormEpsilon <= 0.0) {
            throw new IllegalArgumentException("layerNormEpsilon must be finite and positive");
        }
        this.modelDimension = modelDimension;
        this.outputDimension = outputDimension;
        this.layerNormEpsilon = layerNormEpsilon;
        this.weights = Objects.requireNonNull(weights, "weights");
        weights.validate(modelDimension, outputDimension);
    }

    public static Qwen3AsrAudioEncoderOutputHead from(
            Qwen3AsrConfig.AudioEncoderConfig config, Weights weights) {
        Objects.requireNonNull(config, "config");
        return new Qwen3AsrAudioEncoderOutputHead(
                config.modelDimension(), config.outputDimension(), weights);
    }

    @Override
    public float[][] apply(float[][] encodedHiddenStates) {
        validateInput(encodedHiddenStates);
        float[][] normalized = layerNorm(encodedHiddenStates);
        float[][] projected = linear(normalized, weights.projection1Weight,
                weights.projection1Bias);
        geluInPlace(projected);
        return linear(projected, weights.projection2Weight, weights.projection2Bias);
    }

    private float[][] layerNorm(float[][] input) {
        float[][] output = new float[input.length][modelDimension];
        for (int token = 0; token < input.length; token++) {
            double mean = 0.0;
            for (float value : input[token]) mean += value;
            mean /= modelDimension;

            double variance = 0.0;
            for (float value : input[token]) {
                double centered = value - mean;
                variance += centered * centered;
            }
            variance /= modelDimension;
            double inverseStd = 1.0 / Math.sqrt(variance + layerNormEpsilon);
            for (int dimension = 0; dimension < modelDimension; dimension++) {
                output[token][dimension] = (float) (
                        (input[token][dimension] - mean) * inverseStd
                                * weights.postNormScale[dimension]
                                + weights.postNormBias[dimension]);
            }
        }
        return output;
    }

    private static float[][] linear(float[][] input, float[][] matrix, float[] bias) {
        float[][] output = new float[input.length][matrix.length];
        for (int token = 0; token < input.length; token++) {
            for (int out = 0; out < matrix.length; out++) {
                float sum = bias[out];
                for (int in = 0; in < input[token].length; in++) {
                    sum += input[token][in] * matrix[out][in];
                }
                output[token][out] = sum;
            }
        }
        return output;
    }

    private static void geluInPlace(float[][] values) {
        for (float[] row : values) {
            for (int i = 0; i < row.length; i++) {
                double x = row[i] / Math.sqrt(2.0);
                row[i] = (float) (row[i] * 0.5 * (1.0 + erf(x)));
            }
        }
    }

    private static double erf(double x) {
        double sign = Math.copySign(1.0, x);
        double z = Math.abs(x);
        double t = 1.0 / (1.0 + 0.3275911 * z);
        double polynomial = (((((1.061405429 * t - 1.453152027) * t)
                + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
        return sign * (1.0 - polynomial * Math.exp(-z * z));
    }

    private void validateInput(float[][] input) {
        if (input == null || input.length == 0) {
            throw new IllegalArgumentException("encodedHiddenStates must not be empty");
        }
        for (int token = 0; token < input.length; token++) {
            if (input[token] == null || input[token].length != modelDimension) {
                throw new IllegalArgumentException("encodedHiddenStates rows must have width " + modelDimension);
            }
            for (float value : input[token]) {
                if (!Float.isFinite(value)) {
                    throw new IllegalArgumentException("encodedHiddenStates must contain finite values");
                }
            }
        }
    }

    /** Checkpoint parameters in [out_features][in_features] matrix layout. */
    public record Weights(
            float[] postNormScale,
            float[] postNormBias,
            float[][] projection1Weight,
            float[] projection1Bias,
            float[][] projection2Weight,
            float[] projection2Bias) {
        public Weights {
            Objects.requireNonNull(postNormScale, "postNormScale");
            Objects.requireNonNull(postNormBias, "postNormBias");
            Objects.requireNonNull(projection1Weight, "projection1Weight");
            Objects.requireNonNull(projection1Bias, "projection1Bias");
            Objects.requireNonNull(projection2Weight, "projection2Weight");
            Objects.requireNonNull(projection2Bias, "projection2Bias");
        }

        private void validate(int model, int output) {
            vector(postNormScale, model, "postNormScale");
            vector(postNormBias, model, "postNormBias");
            matrix(projection1Weight, model, model, "projection1Weight");
            vector(projection1Bias, model, "projection1Bias");
            matrix(projection2Weight, output, model, "projection2Weight");
            vector(projection2Bias, output, "projection2Bias");
        }

        private static void vector(float[] values, int size, String name) {
            if (values.length != size) {
                throw new IllegalArgumentException(name + " must have length " + size);
            }
            for (float value : values) {
                if (!Float.isFinite(value)) {
                    throw new IllegalArgumentException(name + " must contain finite values");
                }
            }
        }

        private static void matrix(float[][] values, int rows, int columns, String name) {
            if (values.length != rows) {
                throw new IllegalArgumentException(name + " must have " + rows + " rows");
            }
            for (float[] row : values) {
                if (row == null || row.length != columns) {
                    throw new IllegalArgumentException(name + " must have shape ["
                            + rows + "][" + columns + "]");
                }
                for (float value : row) {
                    if (!Float.isFinite(value)) {
                        throw new IllegalArgumentException(name + " must contain finite values");
                    }
                }
            }
        }
    }
}
