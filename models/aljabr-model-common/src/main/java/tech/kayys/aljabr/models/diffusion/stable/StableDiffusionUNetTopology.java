package tech.kayys.aljabr.models.diffusion.stable;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

import static tech.kayys.aljabr.models.diffusion.stable.StableDiffusionUNetConfig.BlockKind;

/**
 * Produces deterministic Diffusers checkpoint module paths from a validated
 * Stable Diffusion UNet family configuration.
 *
 * <p>The result is a structural manifest only. It does not assert that the
 * current generic {@code UNet2DConditional} has matching executable modules.</p>
 */
public final class StableDiffusionUNetTopology {

    public List<ModulePath> describe(StableDiffusionUNetConfig config) {
        Objects.requireNonNull(config, "config must not be null");
        List<ModulePath> paths = new ArrayList<>();
        paths.add(new ModulePath("conv_in", ModuleKind.INPUT_CONVOLUTION, -1, -1,
                config.inChannels(), config.blockOutChannels().getFirst(), 0));

        paths.add(new ModulePath("time_embedding.linear_1", ModuleKind.TIME_EMBEDDING, -1, 0,
                config.blockOutChannels().getFirst(), config.timeEmbeddingDim(), 0));
        paths.add(new ModulePath("time_embedding.linear_2", ModuleKind.TIME_EMBEDDING, -1, 1,
                config.timeEmbeddingDim(), config.timeEmbeddingDim(), 0));

        for (int stage = 0; stage < config.stageCount(); stage++) {
            int channels = config.blockOutChannels().get(stage);
            boolean attention = config.downBlockKinds().get(stage).isCrossAttention();
            for (int layer = 0; layer < config.layersPerBlock(); layer++) {
                String resnet = "down_blocks." + stage + ".resnets." + layer;
                paths.add(new ModulePath(resnet, ModuleKind.RESNET, stage, layer,
                        layer == 0 && stage == 0 ? channels : channels, channels, 0));
                if (attention) {
                    paths.add(new ModulePath("down_blocks." + stage + ".attentions." + layer,
                            ModuleKind.ATTENTION, stage, layer, channels, channels,
                            config.transformerDepth()));
                }
            }
            if (stage + 1 < config.stageCount()) {
                paths.add(new ModulePath("down_blocks." + stage + ".downsamplers.0.conv",
                        ModuleKind.DOWNSAMPLE, stage, 0, channels,
                        config.blockOutChannels().get(stage + 1), 0));
            }
        }

        int middleChannels = config.blockOutChannels().getLast();
        paths.add(new ModulePath("mid_block.resnets.0", ModuleKind.RESNET,
                config.stageCount(), 0, middleChannels, middleChannels, 0));
        if (config.midBlockHasAttention()) {
            paths.add(new ModulePath("mid_block.attentions.0", ModuleKind.ATTENTION,
                    config.stageCount(), 0, middleChannels, middleChannels,
                    config.transformerDepth()));
        }
        paths.add(new ModulePath("mid_block.resnets.1", ModuleKind.RESNET,
                config.stageCount(), 1, middleChannels, middleChannels, 0));

        for (int stage = 0; stage < config.stageCount(); stage++) {
            int diffusersStage = config.stageCount() - 1 - stage;
            int channels = config.blockOutChannels().get(diffusersStage);
            boolean attention = config.upBlockKinds().get(stage).isCrossAttention();
            int resnetCount = config.layersPerBlock() + 1;
            for (int layer = 0; layer < resnetCount; layer++) {
                paths.add(new ModulePath("up_blocks." + stage + ".resnets." + layer,
                        ModuleKind.RESNET, stage, layer, channels, channels, 0));
                if (attention) {
                    paths.add(new ModulePath("up_blocks." + stage + ".attentions." + layer,
                            ModuleKind.ATTENTION, stage, layer, channels, channels,
                            config.transformerDepth()));
                }
            }
            if (stage + 1 < config.stageCount()) {
                paths.add(new ModulePath("up_blocks." + stage + ".upsamplers.0",
                        ModuleKind.UPSAMPLE, stage, 0, channels,
                        config.blockOutChannels().get(config.stageCount() - 2 - stage), 0));
            }
        }

        int firstChannels = config.blockOutChannels().getFirst();
        paths.add(new ModulePath("conv_norm_out", ModuleKind.OUTPUT_NORMALIZATION,
                -1, -1, firstChannels, firstChannels, 0));
        paths.add(new ModulePath("conv_out", ModuleKind.OUTPUT_CONVOLUTION,
                -1, -1, firstChannels, config.outChannels(), 0));
        return List.copyOf(paths);
    }

    public record ModulePath(
            String path,
            ModuleKind kind,
            int stageIndex,
            int layerIndex,
            int inputChannels,
            int outputChannels,
            int transformerDepth) {
        public ModulePath {
            Objects.requireNonNull(path, "path must not be null");
            Objects.requireNonNull(kind, "kind must not be null");
            if (path.isBlank() || inputChannels <= 0 || outputChannels <= 0 || transformerDepth < 0) {
                throw new IllegalArgumentException("invalid UNet module path descriptor");
            }
        }
    }

    public enum ModuleKind {
        INPUT_CONVOLUTION,
        TIME_EMBEDDING,
        RESNET,
        ATTENTION,
        DOWNSAMPLE,
        UPSAMPLE,
        OUTPUT_NORMALIZATION,
        OUTPUT_CONVOLUTION
    }
}
