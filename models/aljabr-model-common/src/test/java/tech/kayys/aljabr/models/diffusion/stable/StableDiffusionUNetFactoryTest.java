package tech.kayys.aljabr.models.diffusion.stable;

import static org.assertj.core.api.Assertions.assertThat;

import java.util.List;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.nn.NNModule;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;
import tech.kayys.aljabr.models.UNetAttentionBlock;

class StableDiffusionUNetFactoryTest {

    @Test
    void buildsDownMidAndUpPathsFromTheFamilyConfiguration() {
        StableDiffusionUNetConfig config = new StableDiffusionUNetConfig(
                4, 4,
                List.of(32, 32),
                List.of(StableDiffusionUNetConfig.DownBlockType.CROSS_ATTENTION,
                        StableDiffusionUNetConfig.DownBlockType.RESNET_ONLY),
                List.of(1, 1),
                List.of(1, 1),
                List.of(1, 1),
                16, 32, 32, 1,
                StableDiffusionUNetConfig.ResnetTimeScaleShift.ADDITIVE);

        StableDiffusionUNet2DConditionModel model = StableDiffusionUNetFactory.create(
                new CpuBackend(), config, new IdentityModule(),
                (backend, channels, heads, headDim, contextDim) -> new IdentityAttention(backend));

        assertThat(model.downBlockCount()).isEqualTo(2);
        assertThat(model.upBlockCount()).isEqualTo(2);
        assertThat(model.skipPlan().skipTensorCount()).isEqualTo(4);
        assertThat(model.config()).isSameAs(config);
    }

    @Test
    void completeConditionalForwardPreservesLatentShapeAcrossDownAndUpPaths() {
        ComputeBackend backend = new CpuBackend();
        StableDiffusionUNetConfig config = new StableDiffusionUNetConfig(
                4, 4,
                List.of(32, 32),
                List.of(StableDiffusionUNetConfig.DownBlockType.CROSS_ATTENTION,
                        StableDiffusionUNetConfig.DownBlockType.RESNET_ONLY),
                List.of(1, 1),
                List.of(1, 1),
                List.of(1, 1),
                16, 32, 32, 1,
                StableDiffusionUNetConfig.ResnetTimeScaleShift.ADDITIVE);
        Tensor sample = TensorFactory.zeros(backend, 1, 4, 8, 8);
        Tensor timestep = TensorFactory.zeros(backend, 1, 32);
        Tensor context = TensorFactory.zeros(backend, 1, 2, 16);
        try {
            StableDiffusionUNet2DConditionModel model = StableDiffusionUNetFactory.create(
                    backend, config, new IdentityModule(),
                    (computeBackend, channels, heads, headDim, contextDim) ->
                            new IdentityAttention(computeBackend));

            Tensor prediction = model.forward(sample, timestep, context);
            try {
                assertThat(prediction.shape().toArray()).containsExactly(1L, 4L, 8L, 8L);
            } finally {
                prediction.release();
            }
        } finally {
            sample.release();
            timestep.release();
            context.release();
            backend.close();
        }
    }

    private static final class IdentityModule extends NNModule {
        @Override
        public Tensor forward(Tensor input) {
            return input;
        }
    }

    private static final class IdentityAttention extends UNetAttentionBlock {
        private IdentityAttention(ComputeBackend backend) {
            super(backend);
        }

        @Override
        public Tensor forward(Tensor input, Tensor context) {
            return input;
        }
    }
}
