package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Objects;

import tech.kayys.aljabr.core.tensor.Tensor;

/** Assembles all configured audio transformer layers and the output head. */
public final class Qwen3OmniMoeAudioTransformerStackFactory {
    private Qwen3OmniMoeAudioTransformerStackFactory() {
    }

    /**
     * Builds a complete transformer stack from canonical parameter names.
     * The supplied parameter map remains owned by the caller.
     */
    public static Qwen3OmniMoeAudioTransformerStack from(
            Qwen3OmniMoeConfig.AudioEncoderConfig config,
            Map<String, Tensor> parameters) {
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(parameters, "parameters");
        List<Qwen3OmniMoeAudioTransformerLayer> layers = new ArrayList<>(config.layers());
        Qwen3OmniMoeAudioOutputHead outputHead = null;
        try {
            for (int index = 0; index < config.layers(); index++) {
                layers.add(Qwen3OmniMoeAudioTransformerLayerFactory.from(config, index, parameters));
            }
            outputHead = Qwen3OmniMoeAudioOutputHeadFactory.from(config, parameters);
            return new Qwen3OmniMoeAudioTransformerStack(layers, outputHead);
        } catch (RuntimeException | Error failure) {
            for (Qwen3OmniMoeAudioTransformerLayer layer : layers) {
                try {
                    layer.close();
                } catch (RuntimeException closeFailure) {
                    failure.addSuppressed(closeFailure);
                }
            }
            if (outputHead != null) {
                try {
                    outputHead.close();
                } catch (RuntimeException closeFailure) {
                    failure.addSuppressed(closeFailure);
                }
            }
            throw failure;
        }
    }
}
