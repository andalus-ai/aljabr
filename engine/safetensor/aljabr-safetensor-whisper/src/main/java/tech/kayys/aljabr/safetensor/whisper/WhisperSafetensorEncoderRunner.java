package tech.kayys.aljabr.safetensor.whisper;

import java.util.Objects;

import tech.kayys.aljabr.models.whisper.WhisperEncoderCpuReference;
import tech.kayys.aljabr.models.whisper.WhisperLargeV3Config;

/**
 * Connects the optional Safetensors adapter to the storage-independent
 * Whisper CPU reference encoder.
 *
 * <p>Frontend and final normalization parameters are materialized once.
 * Encoder layer parameters are materialized sequentially by the model's
 * provider callback, so this runner never intentionally retains all 32
 * layers at once. The checkpoint must remain open for the duration of this
 * call. This is a correctness/reference runner, not a production provider.</p>
 */
public final class WhisperSafetensorEncoderRunner {
    private final WhisperSafetensorEncoderMaterializer materializer;

    public WhisperSafetensorEncoderRunner() {
        this(new WhisperSafetensorEncoderMaterializer());
    }

    public WhisperSafetensorEncoderRunner(WhisperSafetensorEncoderMaterializer materializer) {
        this.materializer = Objects.requireNonNull(materializer, "materializer");
    }

    /**
     * Runs the full encoder from a previously validated checkpoint binding.
     *
     * @param config validated large-v3 configuration
     * @param binding checkpoint binding created while its checkpoint is open
     * @param logMel input [batch, melBin, frame]
     * @param layerNormEpsilon epsilon used by all encoder layer norms
     * @param keyMask optional [batch, encodedSequence] visibility mask
     */
    public float[][][] forward(
            WhisperLargeV3Config config,
            WhisperSafetensorBindings.Binding binding,
            float[][][] logMel,
            float layerNormEpsilon,
            boolean[][] keyMask) {
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(binding, "binding");
        WhisperSafetensorEncoderMaterializer.FrontendParameters frontend =
                materializer.materializeFrontend(config, binding);
        WhisperSafetensorEncoderMaterializer.FinalNormParameters finalNorm =
                materializer.materializeFinalNorm(config, binding);

        return WhisperEncoderCpuReference.forward(
                logMel,
                frontend.conv1Weight(), frontend.conv1Bias(),
                frontend.conv2Weight(), frontend.conv2Bias(),
                frontend.positionalEmbedding(),
                config.encoderLayers(),
                layerIndex -> materializer.materializeLayer(
                        config, binding, layerIndex, layerNormEpsilon),
                finalNorm.weight(), finalNorm.bias(),
                layerNormEpsilon, keyMask);
    }
}
