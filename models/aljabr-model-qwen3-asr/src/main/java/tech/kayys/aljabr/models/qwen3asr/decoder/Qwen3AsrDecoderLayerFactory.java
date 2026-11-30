package tech.kayys.aljabr.models.qwen3asr.decoder;

import java.util.Map;
import java.util.Objects;

import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.models.qwen.decoder.Qwen3DecoderLayer;
import tech.kayys.aljabr.models.qwen3asr.Qwen3AsrConfig;

/**
 * Bridges Qwen3-ASR text configuration and checkpoint parameters to the
 * shared Qwen3 decoder implementation.
 *
 * <p>This class contains no decoder math. It translates the ASR model's
 * configuration into the shared Qwen3 layer configuration and delegates
 * layer construction to that implementation.</p>
 */
public final class Qwen3AsrDecoderLayerFactory {
    private Qwen3AsrDecoderLayerFactory() {
    }

    /** Converts the embedded Qwen3 text-backbone geometry to shared Qwen3 configuration. */
    public static Qwen3DecoderLayer.Config decoderConfig(Qwen3AsrConfig config) {
        Objects.requireNonNull(config, "config");
        Qwen3AsrConfig.TextDecoderConfig text = config.text();
        float epsilon = (float) text.rmsNormEpsilon();
        float ropeTheta = (float) text.ropeTheta();
        if (!Float.isFinite(epsilon) || !Float.isFinite(ropeTheta)) {
            throw new IllegalArgumentException("Qwen3-ASR text numerical configuration exceeds float32 range");
        }
        return new Qwen3DecoderLayer.Config(
                text.hiddenSize(), text.intermediateSize(), text.attentionHeads(),
                text.keyValueHeads(), text.headDimension(), text.maxPositionEmbeddings(),
                epsilon, ropeTheta);
    }

    /**
     * Creates one shared Qwen3 decoder layer from the complete storage-neutral
     * text parameter map. The shared layer retains the selected tensors'
     * storage; the caller keeps ownership of the supplied map and tensors.
     */
    public static Qwen3DecoderLayer create(Qwen3AsrConfig config,
            Map<String, Tensor> textParameters, int layerIndex) {
        return new Qwen3DecoderLayer(decoderConfig(config),
                Objects.requireNonNull(textParameters, "textParameters"), layerIndex);
    }
}
