package tech.kayys.aljabr.models.diffusion.stable;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * Produces deterministic Diffusers checkpoint module paths from the
 * validated Stable Diffusion UNet family configuration.
 *
 * <p>This is a structural manifest only. It does not assert that the generic
 * UNet execution scaffold has these registered modules.</p>
 */
public final class StableDiffusionUNetTopology {

    public List<ModulePath> describe(StableDiffusionUNetConfig config) {
        Objects.requireNonNull(config, "config must not be null");
        List<ModulePath> paths = new ArrayList<>();
        int firstChannels = config.blockOutChannels().getFirst();
        paths.add(path("conv_in", ModuleKind.INPUT_CONVOLUTION, -1, -1,
                config.inChannels(), firstChannels, 0));

        // Diffusers timestep projection expands the sinusoidal embedding to
        // the configured time-embedding width.
        paths.add(path("time_embedding.linear_1", ModuleKind.TIME_EMBEDDING, -1, 0,
                firstChannels, config.timeEmbeddingDim(), 0));
        paths.add(path("time_embedding.linear_2", ModuleKind.TIME_EMBEDDING, -1, 1,
                config.timeEmbeddingDim(), config.timeEmbeddingDim(), 0));

        for (StableDiffusionUNetConfig.DownStage stage : config.downStages()) {
            int inputChannels = stage.index() == 0
                    ? firstChannels : config.blockOutChannels().get(stage.index() - 1);
            for (int layer = 0; layer < stage.residualBlocks(); layer++) {
                String prefix = "down_blocks." + stage.index();
                String resnetPath = prefix + ".resnets." + layer;
                paths.add(path(resnetPath, ModuleKind.RESNET, stage.index(), layer,
                        inputChannels, stage.channels(), 0));
                inputChannels = stage.channels();
                if (stage.type() == StableDiffusionUNetConfig.DownBlockType.CROSS_ATTENTION) {
                    paths.add(path(prefix + ".attentions." + layer, ModuleKind.ATTENTION,
                            stage.index(), layer, stage.channels(), stage.channels(),
                            stage.transformerDepth()));
                }
            }
            if (stage.hasDownsampler()) {
                int nextChannels = config.blockOutChannels().get(stage.index() + 1);
                paths.add(path("down_blocks." + stage.index() + ".downsamplers.0.conv",
                        ModuleKind.DOWNSAMPLE, stage.index(), 0, stage.channels(), nextChannels, 0));
            }
        }

        StableDiffusionUNetConfig.MidBlock mid = config.midBlock();
        int middleChannels = mid.channels();
        paths.add(path("mid_block.resnets.0", ModuleKind.RESNET,
                config.stageCount(), 0, middleChannels, middleChannels, 0));
        if (mid.hasCrossAttention()) {
            paths.add(path("mid_block.attentions.0", ModuleKind.ATTENTION,
                    config.stageCount(), 0, middleChannels, middleChannels, mid.transformerDepth()));
        }
        paths.add(path("mid_block.resnets.1", ModuleKind.RESNET,
                config.stageCount(), 1, middleChannels, middleChannels, 0));

        StableDiffusionUNetSkipPlan skipPlan = StableDiffusionUNetSkipPlan.from(config);
        int hiddenChannels = middleChannels;
        for (StableDiffusionUNetConfig.UpStage stage : config.upStages()) {
            String prefix = "up_blocks." + stage.index();
            for (int layer = 0; layer < stage.residualBlocks(); layer++) {
                StableDiffusionUNetSkipPlan.SkipConsumption skip =
                        skipPlan.consumed().stream()
                                .filter(item -> item.upStageIndex() == stage.index()
                                        && item.residualIndex() == layer)
                                .findFirst()
                                .orElseThrow(() -> new IllegalStateException(
                                        "Missing skip assignment for " + prefix + ".resnets." + layer));
                paths.add(path(prefix + ".resnets." + layer, ModuleKind.RESNET,
                        stage.index(), layer, skip.concatenatedInputChannels(), stage.channels(), 0));
                hiddenChannels = stage.channels();
                if (stage.type() == StableDiffusionUNetConfig.UpBlockType.CROSS_ATTENTION) {
                    paths.add(path(prefix + ".attentions." + layer, ModuleKind.ATTENTION,
                            stage.index(), layer, stage.channels(), stage.channels(),
                            stage.transformerDepth()));
                }
            }
            if (stage.hasUpsampler()) {
                int outputChannels = config.blockOutChannels().get(stage.sourceDownStageIndex() - 1);
                paths.add(path(prefix + ".upsamplers.0", ModuleKind.UPSAMPLE,
                        stage.index(), 0, hiddenChannels, outputChannels, 0));
                hiddenChannels = outputChannels;
            }
        }

        paths.add(path("conv_norm_out", ModuleKind.OUTPUT_NORMALIZATION,
                -1, -1, firstChannels, firstChannels, 0));
        paths.add(path("conv_out", ModuleKind.OUTPUT_CONVOLUTION,
                -1, -1, firstChannels, config.outChannels(), 0));
        return List.copyOf(paths);
    }

    private static ModulePath path(String name, ModuleKind kind, int stage, int layer,
            int inputChannels, int outputChannels, int transformerDepth) {
        return new ModulePath(name, kind, stage, layer, inputChannels, outputChannels, transformerDepth);
    }

    public record ModulePath(
            String path, ModuleKind kind, int stageIndex, int layerIndex,
            int inputChannels, int outputChannels, int transformerDepth) {
        public ModulePath {
            Objects.requireNonNull(path, "path must not be null");
            Objects.requireNonNull(kind, "kind must not be null");
            if (path.isBlank() || inputChannels <= 0 || outputChannels <= 0 || transformerDepth < 0) {
                throw new IllegalArgumentException("invalid UNet module path descriptor");
            }
        }
    }

    public enum ModuleKind {
        INPUT_CONVOLUTION, TIME_EMBEDDING, RESNET, ATTENTION, DOWNSAMPLE,
        UPSAMPLE, OUTPUT_NORMALIZATION, OUTPUT_CONVOLUTION
    }
}
