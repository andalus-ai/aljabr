package tech.kayys.aljabr.models.diffusion.stable;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * Deterministic skip-tensor production and consumption plan for a
 * Diffusers-style Stable Diffusion conditional UNet.
 *
 * <p>The plan models the skip stack independently of tensor execution. It
 * includes the initial convolution output, every down-path ResNet output,
 * and every downsampler output. Up-path ResNets consume that stack in LIFO
 * order. This is an architecture contract, not an executable model.</p>
 */
public final class StableDiffusionUNetSkipPlan {

    private final List<SkipTensor> produced;
    private final List<SkipConsumption> consumed;

    private StableDiffusionUNetSkipPlan(
            List<SkipTensor> produced, List<SkipConsumption> consumed) {
        this.produced = List.copyOf(produced);
        this.consumed = List.copyOf(consumed);
        if (this.produced.size() != this.consumed.size()) {
            throw new IllegalArgumentException("UNet skip plan is unbalanced: produced "
                    + this.produced.size() + " tensors but consumed " + this.consumed.size());
        }
    }

    public static StableDiffusionUNetSkipPlan from(StableDiffusionUNetConfig config) {
        Objects.requireNonNull(config, "config must not be null");
        List<SkipTensor> produced = new ArrayList<>();

        int firstChannels = config.blockOutChannels().getFirst();
        produced.add(new SkipTensor("conv_in", firstChannels, -1, -1, SkipKind.INPUT));

        for (StableDiffusionUNetConfig.DownStage stage : config.downStages()) {
            for (int resnet = 0; resnet < stage.residualBlocks(); resnet++) {
                produced.add(new SkipTensor(
                        "down_blocks." + stage.index() + ".resnets." + resnet,
                        stage.channels(), stage.index(), resnet, SkipKind.RESNET));
            }
            if (stage.hasDownsampler()) {
                // Diffusers Downsample2D preserves the current stage width.
                // The following stage's first ResNet performs any channel transition.
                produced.add(new SkipTensor(
                        "down_blocks." + stage.index() + ".downsamplers.0.conv",
                        stage.channels(), stage.index(), -1, SkipKind.DOWNSAMPLE));
            }
        }

        List<SkipConsumption> consumed = new ArrayList<>();
        int cursor = produced.size() - 1;
        int hiddenChannels = config.blockOutChannels().getLast();
        for (StableDiffusionUNetConfig.UpStage stage : config.upStages()) {
            for (int resnet = 0; resnet < stage.residualBlocks(); resnet++) {
                if (cursor < 0) {
                    throw new IllegalArgumentException("UNet up path consumes more skip tensors than down path produces");
                }
                SkipTensor skip = produced.get(cursor--);
                consumed.add(new SkipConsumption(
                        "up_blocks." + stage.index() + ".resnets." + resnet,
                        skip.sourcePath(), skip.channels(), hiddenChannels + skip.channels(),
                        stage.index(), resnet));
                hiddenChannels = stage.channels();
            }
        }
        if (cursor != -1) {
            throw new IllegalArgumentException("UNet down path leaves " + (cursor + 1)
                    + " unconsumed skip tensors");
        }
        return new StableDiffusionUNetSkipPlan(produced, consumed);
    }

    public List<SkipTensor> produced() { return produced; }
    public List<SkipConsumption> consumed() { return consumed; }
    public int skipTensorCount() { return produced.size(); }

    public enum SkipKind { INPUT, RESNET, DOWNSAMPLE }

    public record SkipTensor(
            String sourcePath, int channels, int downStageIndex,
            int residualIndex, SkipKind kind) {
        public SkipTensor {
            Objects.requireNonNull(sourcePath, "sourcePath must not be null");
            Objects.requireNonNull(kind, "kind must not be null");
            if (sourcePath.isBlank() || channels <= 0) {
                throw new IllegalArgumentException("skip source path and channel count must be valid");
            }
        }
    }

    public record SkipConsumption(
            String consumerPath, String sourcePath, int skipChannels,
            int concatenatedInputChannels, int upStageIndex, int residualIndex) {
        public SkipConsumption {
            Objects.requireNonNull(consumerPath, "consumerPath must not be null");
            Objects.requireNonNull(sourcePath, "sourcePath must not be null");
            if (consumerPath.isBlank() || sourcePath.isBlank()
                    || skipChannels <= 0 || concatenatedInputChannels < skipChannels) {
                throw new IllegalArgumentException("skip consumption dimensions and paths must be valid");
            }
        }
    }
}
