package tech.kayys.aljabr.models;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

<<<<<<< HEAD
=======
import java.util.List;

>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

class UNet2DConditionalBackendTest {

    @Test
    void propagatesBackendToTopLevelModulesAndParameters() {
        CpuBackend backend = new CpuBackend();
        try (UNet2DConditional model = new UNet2DConditional(backend, 4, 4, 8, 12)) {
            assertThat(model.computeBackend()).isSameAs(backend);
            assertThat(model.children().values())
                    .allSatisfy(child -> assertThat(child.computeBackend()).isSameAs(backend));
            assertThat(model.stateDict().values())
                    .allSatisfy(tensor -> assertThat(tensor.backend()).isSameAs(backend));
            assertThat(model.inChannels()).isEqualTo(4);
            assertThat(model.outChannels()).isEqualTo(4);
<<<<<<< HEAD
=======
            assertThat(model.stageCount()).isEqualTo(2);
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
        }
    }

    @Test
<<<<<<< HEAD
=======
    void acceptsCustomChannelWidthsAndDerivesAttentionHeadDimensions() {
        UNet2DConditionalConfig config = new UNet2DConditionalConfig(4, 4, 8, 12, 32, 64, 8);
        CpuBackend backend = new CpuBackend();
        try (UNet2DConditional model = new UNet2DConditional(backend, config)) {
            assertThat(model.config()).isSameAs(config);
            assertThat(config.baseHeadDim()).isEqualTo(4);
            assertThat(config.expandedHeadDim()).isEqualTo(8);
            assertThat(model.children().values())
                    .allSatisfy(child -> assertThat(child.computeBackend()).isSameAs(backend));
        }
    }

    @Test
    void buildsArbitraryDepthTopologyWithPerStageAttentionPolicies() {
        UNet2DConditionalConfig config = new UNet2DConditionalConfig(4, 4, 8, 12, List.of(
                new UNetStageConfig(32, 8),
                new UNetStageConfig(64, null),
                new UNetStageConfig(128, 8),
                new UNetStageConfig(256, null)));
        CpuBackend backend = new CpuBackend();

        try (UNet2DConditional model = new UNet2DConditional(backend, config)) {
            assertThat(model.stageCount()).isEqualTo(4);
            assertThat(model.children()).containsKeys(
                    "encoder_stage_0", "encoder_stage_1", "encoder_stage_2", "encoder_stage_3",
                    "downsample_0", "downsample_1", "downsample_2",
                    "decoder_stage_3", "decoder_stage_2", "decoder_stage_1", "decoder_stage_0");
            assertThat(config.stages()).hasSize(4);
            assertThat(config.stages().get(1).hasAttention()).isFalse();
            assertThat(config.stages().get(2).attentionHeadDim()).isEqualTo(16);
        }
    }


    @Test
    void supportsDifferentResidualBlockCountsPerStage() {
        UNet2DConditionalConfig config = new UNet2DConditionalConfig(4, 4, 8, 12, List.of(
                new UNetStageConfig(32, 8, 1),
                new UNetStageConfig(64, 8, 2),
                new UNetStageConfig(128, (Integer) null, 3)));
        CpuBackend backend = new CpuBackend();
        try (UNet2DConditional model = new UNet2DConditional(backend, config)) {
            assertThat(config.stages().stream().map(UNetStageConfig::residualBlocks))
                    .containsExactly(1, 2, 3);
            assertThat(model.children()).containsKeys(
                    "encoder_stage_0", "encoder_stage_1", "encoder_stage_2",
                    "decoder_stage_2", "decoder_stage_1", "decoder_stage_0");
        }
    }

    @Test
    void configuresBottleneckDepthAndAttentionIndependentlyFromResolutionStages() {
        UNet2DConditionalConfig config = new UNet2DConditionalConfig(4, 4, 8, 12, List.of(
                new UNetStageConfig(32, 8, 1),
                new UNetStageConfig(64, (Integer) null, 2),
                new UNetStageConfig(128, (Integer) null, 3)),
                new UNetMidBlockConfig(4, 8));
        CpuBackend backend = new CpuBackend();
        try (UNet2DConditional model = new UNet2DConditional(backend, config)) {
            assertThat(model.config().midBlock().residualBlocks()).isEqualTo(4);
            assertThat(model.config().midBlock().hasAttention()).isTrue();
            assertThat(model.children().get("mid").children()).containsKeys(
                    "resnet", "resnet_1", "resnet_2", "resnet_3",
                    "attention", "attention_1", "attention_2", "attention_3");
        }
    }

    @Test
    void disabledAttentionDoesNotCreateAttentionModules() {
        UNetStageConfig stage = new UNetStageConfig(64,UNetAttentionConfig.disabled(),2);
        CpuBackend backend = new CpuBackend();
        try (UNetEncoderBlock2D encoder = new UNetEncoderBlock2D(backend, 64, 64, 32, (Integer) null, 1, 12, 2)) {
            assertThat(encoder.hasAttention()).isFalse();
            assertThat(encoder.children()).doesNotContainKey("attention");
        }
    }

    @Test
    void rejectsInvalidAttentionPolicies() {
        assertThatThrownBy(() -> new UNetAttentionConfig(null,UNetAttentionConfig.Placement.AFTER_LAST_RESIDUAL))
                .isInstanceOf(IllegalArgumentException.class).hasMessageContaining("positive head count");
        assertThatThrownBy(() -> new UNetAttentionConfig(8,UNetAttentionConfig.Placement.DISABLED))
                .isInstanceOf(IllegalArgumentException.class).hasMessageContaining("must not specify heads");
        assertThatThrownBy(() -> new UNetStageConfig(64,UNetAttentionConfig.afterLastResidual(7),2))
                .isInstanceOf(IllegalArgumentException.class).hasMessageContaining("divisible by attentionHeads");
    }

    @Test
    void bottleneckCanDisableAttentionAndDefaultsRemainCompatible() {
        UNet2DConditionalConfig custom = new UNet2DConditionalConfig(4, 4, 8, 12, List.of(
                new UNetStageConfig(32, 8), new UNetStageConfig(64, 8)),
                new UNetMidBlockConfig(2, null));
        assertThat(custom.midBlock().residualBlocks()).isEqualTo(2);
        assertThat(custom.midBlock().hasAttention()).isFalse();

        UNet2DConditionalConfig legacy = new UNet2DConditionalConfig(4, 4, 8, 12, List.of(
                new UNetStageConfig(32, 8), new UNetStageConfig(64, 8)));
        assertThat(legacy.midBlock().residualBlocks()).isEqualTo(1);
        assertThat(legacy.midBlock().attentionHeads()).isEqualTo(8);
    }

    @Test
    void rejectsInvalidBottleneckPolicy() {
        assertThatThrownBy(() -> new UNetMidBlockConfig(0, null))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("residualBlocks");
        assertThatThrownBy(() -> new UNet2DConditionalConfig(4, 4, 8, 12, List.of(
                new UNetStageConfig(32, 8), new UNetStageConfig(64, null)),
                new UNetMidBlockConfig(2, 7)))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("divisible by mid-block attentionHeads");
    }

    @Test
    void rejectsInvalidStageTopologyAndAttentionDimensions() {
        assertThatThrownBy(() -> new UNet2DConditionalConfig(
                4, 4, 8, 12, List.of(new UNetStageConfig(32, 8))))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("at least two");
        assertThatThrownBy(() -> new UNetStageConfig(24, 8))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("divisible by 32");
        assertThatThrownBy(() -> new UNetStageConfig(64, (Integer) null, 0))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("residualBlocks");
        assertThatThrownBy(() -> new UNetStageConfig(64, 7))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("divisible by attentionHeads");
    }

    @Test
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    void rejectsInputsOwnedByAnotherBackendBeforeExecution() {
        CpuBackend backend = new CpuBackend();
        CpuBackend other = new CpuBackend();
        try (UNet2DConditional model = new UNet2DConditional(backend, 4, 4, 8, 12)) {
            Tensor latents = TensorFactory.of(new float[16], other, 1, 4, 2, 2);
            Tensor timestep = TensorFactory.of(new float[8], backend, 1, 8);
            try {
                assertThatThrownBy(() -> model.forward(latents, timestep, null))
                        .isInstanceOf(IllegalArgumentException.class)
                        .hasMessageContaining("backend");
            } finally {
                latents.release();
                timestep.release();
            }
        }
    }

    @Test
    void validatesLatentTimestepAndContextContracts() {
        CpuBackend backend = new CpuBackend();
        try (UNet2DConditional model = new UNet2DConditional(backend, 4, 4, 8, 12)) {
            Tensor latents = TensorFactory.of(new float[16], backend, 1, 4, 2, 2);
            Tensor wrongLatents = TensorFactory.of(new float[12], backend, 1, 3, 2, 2);
            Tensor wrongTimestep = TensorFactory.of(new float[7], backend, 1, 7);
            Tensor wrongContext = TensorFactory.of(new float[26], backend, 1, 2, 13);
            try {
                assertThatThrownBy(() -> model.forward(wrongLatents, wrongTimestep, null))
                        .isInstanceOf(IllegalArgumentException.class)
                        .hasMessageContaining("latents");
                Tensor timestep = TensorFactory.of(new float[8], backend, 1, 8);
                try {
                    assertThatThrownBy(() -> model.forward(latents, wrongTimestep, null))
                            .isInstanceOf(IllegalArgumentException.class)
                            .hasMessageContaining("timestep");
                    assertThatThrownBy(() -> model.forward(latents, timestep, wrongContext))
                            .isInstanceOf(IllegalArgumentException.class)
                            .hasMessageContaining("context");
                } finally {
                    timestep.release();
                }
            } finally {
                latents.release();
                wrongLatents.release();
                wrongTimestep.release();
                wrongContext.release();
            }
        }
    }

    @Test
    void rejectsInvalidModelDimensions() {
        CpuBackend backend = new CpuBackend();
        assertThatThrownBy(() -> new UNet2DConditional(backend, 0, 4, 8, 12))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("positive");
    }
<<<<<<< HEAD
=======

    @Test
    void rejectsChannelWidthsIncompatibleWithNormalizationOrAttention() {
        assertThatThrownBy(() -> new UNet2DConditionalConfig(4, 4, 8, 12, 32, 64, 6))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("attentionHeads");
        assertThatThrownBy(() -> new UNet2DConditionalConfig(4, 4, 8, 12, 24, 64, 8))
                .isInstanceOf(IllegalArgumentException.class)
                .hasMessageContaining("divisible by 32");
    }

    @Test
    void registersCustomAttentionImplementationsAsOwnedModules() {
        CpuBackend backend = new CpuBackend();
        UNetAttentionFactory factory = (b, channels, heads, headDim, contextDim) ->
                new TestAttentionBlock((CpuBackend) b);
        try (UNetEncoderBlock2D encoder = new UNetEncoderBlock2D(
                     backend, 64, 64, 32, 8, 8, 12, 1, factory);
             UNetDecoderBlock2D decoder = new UNetDecoderBlock2D(
                     backend, 64, 64, 64, 32, 8, 8, 12, 1, factory);
             UNetMidBlock2D mid = new UNetMidBlock2D(
                     backend, 64, 32, 8, 8, 12, factory)) {
            assertThat(encoder.children().get("attention")).isInstanceOf(TestAttentionBlock.class);
            assertThat(decoder.children().get("attention")).isInstanceOf(TestAttentionBlock.class);
            assertThat(mid.children().get("attention")).isInstanceOf(TestAttentionBlock.class);
            assertThat(encoder.children().get("attention").computeBackend()).isSameAs(backend);
            assertThat(decoder.children().get("attention").computeBackend()).isSameAs(backend);
            assertThat(mid.children().get("attention").computeBackend()).isSameAs(backend);
        }
    }

    @Test
    void selectsAttentionProviderFromModelConfigurationForEveryStage() {
        CpuBackend backend = new CpuBackend();
        UNetAttentionFactory factory = (b, channels, heads, headDim, contextDim) ->
                new TestAttentionBlock((CpuBackend) b);
        UNet2DConditionalConfig config = new UNet2DConditionalConfig(
                4, 4, 8, 12, List.of(
                        new UNetStageConfig(32, 4),
                        new UNetStageConfig(64, 4)), factory);

        try (UNet2DConditional model = new UNet2DConditional(backend, config)) {
            assertThat(model.config().attentionFactory()).isSameAs(factory);
            assertThat(model.children().get("encoder_stage_0").children().get("attention"))
                    .isInstanceOf(TestAttentionBlock.class);
            assertThat(model.children().get("encoder_stage_1").children().get("attention"))
                    .isInstanceOf(TestAttentionBlock.class);
            assertThat(model.children().get("mid").children().get("attention"))
                    .isInstanceOf(TestAttentionBlock.class);
            assertThat(model.children().get("decoder_stage_1").children().get("attention"))
                    .isInstanceOf(TestAttentionBlock.class);
            assertThat(model.children().get("decoder_stage_0").children().get("attention"))
                    .isInstanceOf(TestAttentionBlock.class);
        }
    }

    @Test
    void allowsAttentionProviderReplacementWithoutMutatingOriginalConfig() {
        UNet2DConditionalConfig original = new UNet2DConditionalConfig(
                4, 4, 8, 12, List.of(new UNetStageConfig(32, 4), new UNetStageConfig(64, 4)));
        UNetAttentionFactory replacement = (backend, channels, heads, headDim, contextDim) ->
                new TestAttentionBlock((CpuBackend) backend);
        UNet2DConditionalConfig customized = original.withAttentionFactory(replacement);

        assertThat(original.attentionFactory()).isNotSameAs(replacement);
        assertThat(customized.attentionFactory()).isSameAs(replacement);
        assertThat(customized.stages()).isEqualTo(original.stages());
    }

    @Test
    void attentionProviderReplacementPreservesExplicitMidBlockPolicy() {
        UNetMidBlockConfig midBlock = new UNetMidBlockConfig(3, null);
        UNet2DConditionalConfig original = new UNet2DConditionalConfig(
                4, 4, 8, 12, List.of(new UNetStageConfig(32, 4), new UNetStageConfig(64, 4)),
                midBlock);
        UNetAttentionFactory replacement = (backend, channels, heads, headDim, contextDim) ->
                new TestAttentionBlock((CpuBackend) backend);

        UNet2DConditionalConfig customized = original.withAttentionFactory(replacement);

        assertThat(customized.attentionFactory()).isSameAs(replacement);
        assertThat(customized.midBlock()).isSameAs(midBlock);
    }

    @Test
    void rejectsNullAttentionProviderInModelConfiguration() {
        assertThatThrownBy(() -> new UNet2DConditionalConfig(
                4, 4, 8, 12, List.of(new UNetStageConfig(32, 4), new UNetStageConfig(64, 4)),
                (UNetAttentionFactory) null))
                .isInstanceOf(NullPointerException.class)
                .hasMessageContaining("attentionFactory");
    }

    private static final class TestAttentionBlock extends UNetAttentionBlock {
        private TestAttentionBlock(CpuBackend backend) { super(backend); }
        @Override public Tensor forward(Tensor input, Tensor context) {
            throw new UnsupportedOperationException("test module is used only to verify registration");
        }
    }
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
}
