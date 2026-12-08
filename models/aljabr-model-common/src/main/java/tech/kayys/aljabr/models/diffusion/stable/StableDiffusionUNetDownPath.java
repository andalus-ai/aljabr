package tech.kayys.aljabr.models.diffusion.stable;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.nn.Conv2d;
import tech.kayys.aljabr.core.nn.NNModule;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.models.UNetAttentionFactory;

/**
 * Executable Stable Diffusion UNet encoder/down path.
 *
 * <p>The path owns the input projection and ordered down blocks. It follows
 * {@link StableDiffusionUNetExecutionPlan} for stage dimensions and verifies
 * that the residual samples it emits match the canonical skip ledger.</p>
 *
 * <p>Returned tensors are borrowed graph values. The caller must keep the
 * forward graph alive for as long as the returned values are used; this
 * component does not transfer or duplicate tensor ownership.</p>
 */
public final class StableDiffusionUNetDownPath extends NNModule {

    private final StableDiffusionUNetConfig config;
    private final StableDiffusionUNetExecutionPlan executionPlan;
    private final Conv2d inputProjection;
    private final List<StableDiffusionDownBlock2D> stages;
    private final boolean usesCrossAttention;

    public StableDiffusionUNetDownPath(
            ComputeBackend backend,
            StableDiffusionUNetConfig config,
            UNetAttentionFactory attentionFactory) {
        super(Objects.requireNonNull(backend, "backend must not be null"));
        this.config = Objects.requireNonNull(config, "config must not be null");
        this.executionPlan = StableDiffusionUNetExecutionPlan.from(config);
        this.usesCrossAttention = config.downStages().stream()
                .anyMatch(stage -> stage.type() == StableDiffusionUNetConfig.DownBlockType.CROSS_ATTENTION);
        if (usesCrossAttention) {
            Objects.requireNonNull(attentionFactory, "attentionFactory is required for cross-attention stages");
        }

        int firstChannels = config.blockOutChannels().getFirst();
        this.inputProjection = register("conv_in",
                new Conv2d(backend, config.inChannels(), firstChannels, 3, 1, 1));

        List<StableDiffusionDownBlock2D> blocks = new ArrayList<>(executionPlan.downStages().size());
        for (int index = 0; index < executionPlan.downStages().size(); index++) {
            StableDiffusionUNetExecutionPlan.DownStagePlan plan =
                    executionPlan.downStages().get(index);
            StableDiffusionUNetConfig.DownStage stage = config.downStages().get(index);
            boolean crossAttention =
                    stage.type() == StableDiffusionUNetConfig.DownBlockType.CROSS_ATTENTION;
            StableDiffusionDownBlock2D block = register("down_blocks." + stage.index(),
                    new StableDiffusionDownBlock2D(
                            backend,
                            stage.index(),
                            plan.inputChannels(),
                            plan.outputChannels(),
                            plan.resnets().size(),
                            config.timeEmbeddingDim(),
                            crossAttention ? stage.attentionHeads() : 0,
                            crossAttention ? config.crossAttentionDim() : 0,
                            stage.transformerDepth(),
                            crossAttention,
                            plan.hasDownsampler(),
                            crossAttention ? attentionFactory : null));
            blocks.add(block);
        }
        this.stages = List.copyOf(blocks);
    }

    /**
     * This path requires timestep conditioning and, when configured, encoder context.
     * Use {@link #forward(Tensor, Tensor, Tensor)} instead of the single-input module API.
     */
    @Override
    public Tensor forward(Tensor input) {
        throw new UnsupportedOperationException(
                "Stable Diffusion down path requires timestep conditioning; use forward(input, timeEmbedding, context)");
    }

    /**
     * Runs the input projection and all down stages.
     *
     * @param input latent input with shape [N, inChannels, H, W]
     * @param timeEmbedding prepared timestep embedding with shape [N, timeEmbeddingDim]
     * @param context encoder context with shape [N, sequenceLength, crossAttentionDim]
     */
    public Output forward(Tensor input, Tensor timeEmbedding, Tensor context) {
        Objects.requireNonNull(input, "input must not be null");
        Objects.requireNonNull(timeEmbedding, "timeEmbedding must not be null");
        validateInputBackend(input);
        validateInputBackend(timeEmbedding);
        if (input.shape().rank() != 4 || input.shape().dim(1) != config.inChannels()) {
            throw new IllegalArgumentException("input must have NCHW shape with "
                    + config.inChannels() + " channels");
        }
        if (timeEmbedding.shape().rank() != 2
                || timeEmbedding.shape().dim(0) != input.shape().dim(0)
                || timeEmbedding.shape().dim(1) != config.timeEmbeddingDim()) {
            throw new IllegalArgumentException("timeEmbedding must have shape [N, "
                    + config.timeEmbeddingDim() + "]");
        }
        if (usesCrossAttention) {
            Objects.requireNonNull(context, "context is required by cross-attention stages");
            validateInputBackend(context);
            if (context.shape().rank() != 3
                    || context.shape().dim(0) != input.shape().dim(0)
                    || context.shape().dim(2) != config.crossAttentionDim()) {
                throw new IllegalArgumentException("context must have shape [N, sequenceLength, "
                        + config.crossAttentionDim() + "]");
            }
        } else if (context != null) {
            throw new IllegalArgumentException("context supplied to a down path without cross-attention");
        }

        Tensor hidden = inputProjection.forward(input);
        List<Tensor> residualSamples = new ArrayList<>(executionPlan.skipPlan().skipTensorCount());
        residualSamples.add(hidden);

        for (StableDiffusionDownBlock2D stage : stages) {
            StableDiffusionDownBlock2D.Output output = stage.forward(
                    hidden, timeEmbedding, stage.hasCrossAttention() ? context : null);
            hidden = output.hidden();
            residualSamples.addAll(output.residualSamples());
        }

        if (residualSamples.size() != executionPlan.skipPlan().skipTensorCount()) {
            throw new IllegalStateException("Down path emitted " + residualSamples.size()
                    + " skip tensors; execution plan requires "
                    + executionPlan.skipPlan().skipTensorCount());
        }
        return new Output(hidden, residualSamples);
    }

    public StableDiffusionUNetConfig config() {
        return config;
    }

    public StableDiffusionUNetExecutionPlan executionPlan() {
        return executionPlan;
    }

    public List<StableDiffusionDownBlock2D> stages() {
        return stages;
    }

    public int residualSampleCount() {
        return executionPlan.skipPlan().skipTensorCount();
    }

    public record Output(Tensor hidden, List<Tensor> residualSamples) {
        public Output {
            Objects.requireNonNull(hidden, "hidden must not be null");
            residualSamples = List.copyOf(Objects.requireNonNull(
                    residualSamples, "residualSamples must not be null"));
            if (residualSamples.isEmpty()) {
                throw new IllegalArgumentException("residualSamples must not be empty");
            }
        }
    }
}
