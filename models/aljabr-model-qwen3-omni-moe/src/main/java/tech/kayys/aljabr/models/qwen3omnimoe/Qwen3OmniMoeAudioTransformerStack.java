package tech.kayys.aljabr.models.qwen3omnimoe;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

import tech.kayys.aljabr.audio.encoder.AudioEncoderPipeline;
import tech.kayys.aljabr.audio.encoder.AudioEncoderStage;
import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Executes the Qwen3-Omni audio transformer layers and final output head.
 *
 * <p>The input is the packed, position-enriched sequence produced after
 * Conv2D, conv_out, per-chunk sinusoidal positions, and valid-token packing.
 * Cumulative sequence boundaries describe independent inference windows.
 * The meaning and construction of those boundaries remain Qwen-specific;
 * stage ordering and tensor lifetime are delegated to the shared Aljabr
 * audio-encoder pipeline.</p>
 *
 * <p>This class intentionally does not own feature extraction, chunk planning,
 * or model-specific audio preprocessing.</p>
 */
public final class Qwen3OmniMoeAudioTransformerStack implements AutoCloseable {
    private final AudioEncoderPipeline<int[]> pipeline;

    Qwen3OmniMoeAudioTransformerStack(
            List<Qwen3OmniMoeAudioTransformerLayer> layers,
            Qwen3OmniMoeAudioOutputHead outputHead) {
        List<Qwen3OmniMoeAudioTransformerLayer> checkedLayers =
                List.copyOf(Objects.requireNonNull(layers, "layers"));
        if (checkedLayers.isEmpty()) {
            throw new IllegalArgumentException("audio transformer stack must not be empty");
        }
        Objects.requireNonNull(outputHead, "outputHead");

        List<AudioEncoderStage<int[]>> stages = new ArrayList<>(checkedLayers.size() + 1);
        for (int index = 0; index < checkedLayers.size(); index++) {
            Qwen3OmniMoeAudioTransformerLayer layer = checkedLayers.get(index);
            String stageName = "transformer-layer-" + index;
            stages.add(new AudioEncoderStage<>() {
                @Override
                public String name() {
                    return stageName;
                }

                @Override
                public Tensor compute(Tensor input, int[] cumulativeSequenceLengths) {
                    return layer.compute(input, cumulativeSequenceLengths);
                }

                @Override
                public void close() {
                    layer.close();
                }
            });
        }
        stages.add(new AudioEncoderStage<>() {
            @Override
            public String name() {
                return "output-head";
            }

            @Override
            public Tensor compute(Tensor input, int[] ignoredBoundaries) {
                return outputHead.compute(input);
            }

            @Override
            public void close() {
                outputHead.close();
            }
        });
        this.pipeline = new AudioEncoderPipeline<>(stages);
    }

    /**
     * @param packedPositionedHiddenStates [validTokens, modelDimension]
     * @param cumulativeSequenceLengths boundaries from zero to validTokens
     * @return caller-owned [validTokens, outputDimension] tensor
     */
    public Tensor compute(Tensor packedPositionedHiddenStates, int[] cumulativeSequenceLengths) {
        Objects.requireNonNull(packedPositionedHiddenStates, "packedPositionedHiddenStates");
        Objects.requireNonNull(cumulativeSequenceLengths, "cumulativeSequenceLengths");
        return pipeline.compute(packedPositionedHiddenStates, cumulativeSequenceLengths);
    }

    @Override
    public void close() {
        pipeline.close();
    }
}
