package tech.kayys.aljabr.models.diffusion.stable;

import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.nn.NNModule;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.models.UNetAttentionFactory;

/**
 * Executable Stable Diffusion UNet bottleneck composition.
 *
 * <p>The mid block is constructed exclusively from the family execution plan,
 * keeping the bottleneck dimensions and attention layout consistent with the
 * down and up paths.</p>
 *
 * <p>The returned tensor is a borrowed graph value. The caller is responsible
 * for retaining the forward graph for as long as the value is needed.</p>
 */
public final class StableDiffusionUNetMidPath extends NNModule {

    private final StableDiffusionUNetConfig config;
    private final StableDiffusionUNetExecutionPlan executionPlan;
    private final StableDiffusionMidBlock2D block;

    public StableDiffusionUNetMidPath(
            ComputeBackend backend,
            StableDiffusionUNetConfig config,
            UNetAttentionFactory attentionFactory) {
        super(Objects.requireNonNull(backend, "backend must not be null"));
        this.config = Objects.requireNonNull(config, "config must not be null");
        this.executionPlan = StableDiffusionUNetExecutionPlan.from(config);
        StableDiffusionUNetExecutionPlan.MidStagePlan mid = executionPlan.midStage();

        if (!mid.hasCrossAttention()) {
            throw new IllegalArgumentException(
                    "the current Stable Diffusion mid-block implementation requires cross-attention");
        }
        if (mid.residualBlocks() < 2) {
            throw new IllegalArgumentException(
                    "the current mid-block implementation requires at least two ResNet blocks");
        }
        if (mid.transformerDepth() != 1) {
            throw new IllegalArgumentException(
                    "the current mid-path supports transformerDepth=1 only");
        }
        Objects.requireNonNull(attentionFactory, "attentionFactory must not be null");

        this.block = register("mid_block",
                new StableDiffusionMidBlock2D(
                        backend,
                        mid.channels(),
                        config.timeEmbeddingDim(),
                        mid.attentionHeads(),
                        mid.contextDimension(),
                        mid.transformerDepth(),
                        mid.residualBlocks() - 1,
                        attentionFactory));
    }

    /**
     * Runs the bottleneck using prepared timestep and encoder-context tensors.
     *
     * @param hidden down-path output [N, channels, H, W]
     * @param timeEmbedding prepared timestep embedding [N, timeEmbeddingDim]
     * @param context encoder context [N, sequenceLength, contextDimension]
     * @return bottleneck output [N, channels, H, W], borrowed from the forward graph
     */
    /**
     * This bottleneck requires hidden state, timestep conditioning, and encoder context.
     * Use {@link #forward(Tensor, Tensor, Tensor)} instead of the single-input module API.
     */
    @Override
    public Tensor forward(Tensor input) {
        throw new UnsupportedOperationException(
                "Stable Diffusion mid path requires hidden state, timestep conditioning, and encoder context");
    }

    public Tensor forward(Tensor hidden, Tensor timeEmbedding, Tensor context) {
        Objects.requireNonNull(hidden, "hidden must not be null");
        Objects.requireNonNull(timeEmbedding, "timeEmbedding must not be null");
        Objects.requireNonNull(context, "context must not be null");
        validateInputBackend(hidden);
        validateInputBackend(timeEmbedding);
        validateInputBackend(context);

        StableDiffusionUNetExecutionPlan.MidStagePlan mid = executionPlan.midStage();
        if (hidden.shape().rank() != 4 || hidden.shape().dim(1) != mid.channels()) {
            throw new IllegalArgumentException(
                    "hidden must have NCHW shape with " + mid.channels() + " channels");
        }
        if (timeEmbedding.shape().rank() != 2
                || timeEmbedding.shape().dim(0) != hidden.shape().dim(0)
                || timeEmbedding.shape().dim(1) != config.timeEmbeddingDim()) {
            throw new IllegalArgumentException("timeEmbedding must have shape [N, "
                    + config.timeEmbeddingDim() + "]");
        }
        if (context.shape().rank() != 3
                || context.shape().dim(0) != hidden.shape().dim(0)
                || context.shape().dim(2) != mid.contextDimension()) {
            throw new IllegalArgumentException("context must have shape [N, sequenceLength, "
                    + mid.contextDimension() + "]");
        }
        return block.forward(hidden, timeEmbedding, context);
    }

    public StableDiffusionUNetConfig config() {
        return config;
    }

    public StableDiffusionUNetExecutionPlan executionPlan() {
        return executionPlan;
    }

    public StableDiffusionMidBlock2D block() {
        return block;
    }
}
