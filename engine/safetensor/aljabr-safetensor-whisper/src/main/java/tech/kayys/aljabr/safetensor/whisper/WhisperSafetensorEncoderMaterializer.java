package tech.kayys.aljabr.safetensor.whisper;

import java.util.Objects;

import tech.kayys.aljabr.models.whisper.WhisperEncoderLayerCpuReference;
import tech.kayys.aljabr.models.whisper.WhisperLargeV3Config;
import tech.kayys.aljabr.safetensor.loader.SafetensorTensor;

/**
 * Explicit, bounded conversion from validated Safetensors views to the dense
 * Java Whisper CPU reference parameter objects.
 *
 * <p>Materialization is intentionally layer-at-a-time. A large-v3 encoder has
 * hundreds of millions of parameters; eagerly copying the complete checkpoint
 * into Java float arrays can require multiple gigabytes of heap. Keep the
 * checkpoint open while materializing and executing each layer.</p>
 */
public final class WhisperSafetensorEncoderMaterializer {
    /** Default upper bound for one materialization operation (256 MiB). */
    public static final long DEFAULT_MAX_MATERIALIZED_BYTES = 256L * 1024 * 1024;

    private final long maxMaterializedBytes;

    public WhisperSafetensorEncoderMaterializer() {
        this(DEFAULT_MAX_MATERIALIZED_BYTES);
    }

    public WhisperSafetensorEncoderMaterializer(long maxMaterializedBytes) {
        if (maxMaterializedBytes <= 0) {
            throw new IllegalArgumentException("maxMaterializedBytes must be positive");
        }
        this.maxMaterializedBytes = maxMaterializedBytes;
    }

    /** Configured peak-heap budget for a single materialization operation. */
    public long maxMaterializedBytes() {
        return maxMaterializedBytes;
    }

    /**
     * Materializes exactly one encoder layer. Call once per layer and release
     * the returned object before materializing another when heap is constrained.
     */
    public WhisperEncoderLayerCpuReference.Weights materializeLayer(
            WhisperLargeV3Config config,
            WhisperSafetensorBindings.Binding binding,
            int layerIndex,
            float layerNormEpsilon) {
        requireInputs(config, binding);
        if (layerIndex < 0 || layerIndex >= config.encoderLayers()) {
            throw new IllegalArgumentException("encoder layer index out of range: " + layerIndex);
        }
        if (!(layerNormEpsilon > 0.0f) || !Float.isFinite(layerNormEpsilon)) {
            throw new IllegalArgumentException("layerNormEpsilon must be finite and positive");
        }

        String prefix = "encoder.layers." + layerIndex + ".";
        long elements = 0;
        String[] names = {
            "self_attn.q_proj.weight", "self_attn.q_proj.bias",
            "self_attn.k_proj.weight", "self_attn.k_proj.bias",
            "self_attn.v_proj.weight", "self_attn.v_proj.bias",
            "self_attn.out_proj.weight", "self_attn.out_proj.bias",
            "self_attn_layer_norm.weight", "self_attn_layer_norm.bias",
            "fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias",
            "final_layer_norm.weight", "final_layer_norm.bias"
        };
        for (String name : names) {
            elements = Math.addExact(elements, tensor(binding, prefix + name).numElements());
        }
        requireWithinBudget(elements);

        int hidden = config.dModel();
        int ffn = config.encoderFfnDim();
        return new WhisperEncoderLayerCpuReference.Weights(
                config.encoderAttentionHeads(),
                matrix(binding, prefix + "self_attn.q_proj.weight", hidden, hidden),
                vector(binding, prefix + "self_attn.q_proj.bias", hidden),
                matrix(binding, prefix + "self_attn.k_proj.weight", hidden, hidden),
                vector(binding, prefix + "self_attn.k_proj.bias", hidden),
                matrix(binding, prefix + "self_attn.v_proj.weight", hidden, hidden),
                vector(binding, prefix + "self_attn.v_proj.bias", hidden),
                matrix(binding, prefix + "self_attn.out_proj.weight", hidden, hidden),
                vector(binding, prefix + "self_attn.out_proj.bias", hidden),
                vector(binding, prefix + "self_attn_layer_norm.weight", hidden),
                vector(binding, prefix + "self_attn_layer_norm.bias", hidden),
                matrix(binding, prefix + "fc1.weight", ffn, hidden),
                vector(binding, prefix + "fc1.bias", ffn),
                matrix(binding, prefix + "fc2.weight", hidden, ffn),
                vector(binding, prefix + "fc2.bias", hidden),
                vector(binding, prefix + "final_layer_norm.weight", hidden),
                vector(binding, prefix + "final_layer_norm.bias", hidden),
                layerNormEpsilon);
    }

    /** Materializes convolution and position tensors for the audio frontend. */
    public FrontendParameters materializeFrontend(
            WhisperLargeV3Config config, WhisperSafetensorBindings.Binding binding) {
        requireInputs(config, binding);
        long elements = 2L * config.dModel() * config.numMelBins() * 3
                + 2L * config.dModel() * config.dModel() * 3
                + 2L * config.dModel()
                + (long) config.maxSourcePositions() * config.dModel();
        requireWithinBudget(elements);
        int d = config.dModel();
        return new FrontendParameters(
                reshapeTensor3d(binding, "encoder.conv1.weight", d, config.numMelBins(), 3),
                vector(binding, "encoder.conv1.bias", d),
                reshapeTensor3d(binding, "encoder.conv2.weight", d, d, 3),
                vector(binding, "encoder.conv2.bias", d),
                matrix(binding, "encoder.embed_positions.weight", config.maxSourcePositions(), d));
    }

    /** Materializes the encoder's final layer normalization parameters. */
    public FinalNormParameters materializeFinalNorm(
            WhisperLargeV3Config config, WhisperSafetensorBindings.Binding binding) {
        requireInputs(config, binding);
        requireWithinBudget(2L * config.dModel());
        return new FinalNormParameters(
                vector(binding, "encoder.layer_norm.weight", config.dModel()),
                vector(binding, "encoder.layer_norm.bias", config.dModel()));
    }

    private static void requireInputs(
            WhisperLargeV3Config config, WhisperSafetensorBindings.Binding binding) {
        Objects.requireNonNull(config, "config").requireLargeV3Architecture();
        Objects.requireNonNull(binding, "binding");
    }

    private void requireWithinBudget(long elements) {
        // Conversion creates a temporary flat array before the immutable reference
        // parameter object snapshots it, so budget conservatively for the flat, reshaped, and defensive-snapshot copies at peak.
        long bytes = Math.multiplyExact(elements, 3L * Float.BYTES);
        if (bytes > maxMaterializedBytes) {
            throw new IllegalArgumentException("Whisper parameter materialization requires "
                    + bytes + " bytes, exceeding configured limit " + maxMaterializedBytes
                    + "; increase the limit explicitly or materialize a smaller unit");
        }
        if (elements > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("Whisper parameter tensor group exceeds Java array limits");
        }
    }

    private static SafetensorTensor tensor(
            WhisperSafetensorBindings.Binding binding, String logicalName) {
        return binding.tensorForParameter(logicalName);
    }

    private static float[] vector(
            WhisperSafetensorBindings.Binding binding, String name, int expectedLength) {
        SafetensorTensor tensor = tensor(binding, name);
        if (tensor.numElements() != expectedLength) {
            throw new IllegalArgumentException("Unexpected vector length for " + name);
        }
        return tensor.toFloatArray();
    }

    private static float[][] matrix(
            WhisperSafetensorBindings.Binding binding, String name, int rows, int columns) {
        SafetensorTensor tensor = tensor(binding, name);
        requireShape(tensor, name, rows, columns);
        return reshapeMatrix(tensor.toFloatArray(), rows, columns);
    }

    private static void requireShape(SafetensorTensor tensor, String name, int... expected) {
        long[] actual = tensor.shape();
        if (actual.length != expected.length) {
            throw new IllegalArgumentException("Unexpected rank for " + name);
        }
        for (int i = 0; i < expected.length; i++) {
            if (actual[i] != expected[i]) {
                throw new IllegalArgumentException("Unexpected shape for " + name);
            }
        }
    }

    private static float[][][] reshapeTensor3d(
            WhisperSafetensorBindings.Binding binding, String name, int a, int b, int c) {
        SafetensorTensor tensor = tensor(binding, name);
        requireShape(tensor, name, a, b, c);
        float[] flat = tensor.toFloatArray();
        float[][][] result = new float[a][b][c];
        int offset = 0;
        for (int i = 0; i < a; i++) {
            for (int j = 0; j < b; j++) {
                System.arraycopy(flat, offset, result[i][j], 0, c);
                offset += c;
            }
        }
        return result;
    }

    static float[][] reshapeMatrix(float[] flat, int rows, int columns) {
        Objects.requireNonNull(flat, "flat");
        if (rows <= 0 || columns <= 0 || (long) rows * columns != flat.length) {
            throw new IllegalArgumentException("flat data length does not match matrix dimensions");
        }
        float[][] result = new float[rows][columns];
        for (int row = 0; row < rows; row++) {
            System.arraycopy(flat, row * columns, result[row], 0, columns);
        }
        return result;
    }

    /** Raw convolution and positional arrays; the consumer owns these heap copies. */
    public record FrontendParameters(
            float[][][] conv1Weight, float[] conv1Bias,
            float[][][] conv2Weight, float[] conv2Bias,
            float[][] positionalEmbedding) {
        public FrontendParameters {
            conv1Weight = copy(conv1Weight);
            conv1Bias = conv1Bias.clone();
            conv2Weight = copy(conv2Weight);
            conv2Bias = conv2Bias.clone();
            positionalEmbedding = copy(positionalEmbedding);
        }

        @Override public float[][][] conv1Weight() { return copy(conv1Weight); }
        @Override public float[] conv1Bias() { return conv1Bias.clone(); }
        @Override public float[][][] conv2Weight() { return copy(conv2Weight); }
        @Override public float[] conv2Bias() { return conv2Bias.clone(); }
        @Override public float[][] positionalEmbedding() { return copy(positionalEmbedding); }

        private static float[][][] copy(float[][][] source) {
            float[][][] result = new float[source.length][][];
            for (int i = 0; i < source.length; i++) {
                result[i] = new float[source[i].length][];
                for (int j = 0; j < source[i].length; j++) result[i][j] = source[i][j].clone();
            }
            return result;
        }
        private static float[][] copy(float[][] source) {
            float[][] result = new float[source.length][];
            for (int i = 0; i < source.length; i++) result[i] = source[i].clone();
            return result;
        }
    }

    /** Encoder post-stack layer normalization parameters. */
    public record FinalNormParameters(float[] weight, float[] bias) {
        public FinalNormParameters {
            weight = weight.clone();
            bias = bias.clone();
        }
        @Override public float[] weight() { return weight.clone(); }
        @Override public float[] bias() { return bias.clone(); }
    }
}
