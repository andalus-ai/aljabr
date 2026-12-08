package tech.kayys.aljabr.models.diffusion.stable;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.nn.NNModule;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.models.UNetAttentionFactory;

/**
 * Executable Stable Diffusion UNet decoder/up path.
 *
 * <p>Consumes the down path's residual samples in reverse production order.
 * Stage construction and skip widths come exclusively from the immutable
 * family execution plan.</p>
 *
 * <p>The returned tensor and all intermediate tensors are borrowed forward
 * graph values. This component does not transfer or duplicate their ownership.</p>
 *
 * <p>The final family output normalization and projection are intentionally
 * outside this component; this path ends after the last up block.</p>
 */
public final class StableDiffusionUNetUpPath extends NNModule {

    private final StableDiffusionUNetConfig config;
    private final StableDiffusionUNetExecutionPlan executionPlan;
    private final List<StableDiffusionUpBlock2D> stages;
    private final boolean usesCrossAttention;

    public StableDiffusionUNetUpPath(
            ComputeBackend backend,
            StableDiffusionUNetConfig config,
            UNetAttentionFactory attentionFactory) {
        super(Objects.requireNonNull(backend, "backend must not be null"));
        this.config = Objects.requireNonNull(config, "config must not be null");
        this.executionPlan = StableDiffusionUNetExecutionPlan.from(config);
        this.usesCrossAttention = config.upStages().stream()
                .anyMatch(stage -> stage.type() == StableDiffusionUNetConfig.UpBlockType.CROSS_ATTENTION);
        if (usesCrossAttention) {
            Objects.requireNonNull(attentionFactory,
                    "attentionFactory is required for cross-attention stages");
        }

        List<StableDiffusionUpBlock2D> blocks =
                new ArrayList<>(executionPlan.upStages().size());
        int hiddenChannels = executionPlan.midStage().channels();
        for (int index = 0; index < executionPlan.upStages().size(); index++) {
            StableDiffusionUNetExecutionPlan.UpStagePlan plan =
                    executionPlan.upStages().get(index);
            StableDiffusionUNetConfig.UpStage stage = config.upStages().get(index);
            StableDiffusionUNetExecutionPlan.ResnetPlan firstResnet =
                    plan.resnets().getFirst();
            boolean crossAttention = firstResnet.hasCrossAttention();
            List<Integer> skipChannels = plan.resnets().stream()
                    .map(StableDiffusionUNetExecutionPlan.ResnetPlan::skipChannels)
                    .toList();

            StableDiffusionUpBlock2D block = register("up_blocks." + stage.index(),
                    new StableDiffusionUpBlock2D(
                            backend,
                            stage.index(),
                            hiddenChannels,
                            plan.outputChannels(),
                            skipChannels,
                            config.timeEmbeddingDim(),
                            crossAttention ? firstResnet.attentionHeads() : 0,
                            crossAttention ? firstResnet.contextDimension() : 0,
                            firstResnet.transformerDepth(),
                            crossAttention,
                            plan.hasUpsampler(),
                            crossAttention ? attentionFactory : null));
            blocks.add(block);
            hiddenChannels = plan.outputChannels();
        }
        this.stages = List.copyOf(blocks);
    }

    /**
     * This decoder requires hidden state, down-path residuals, timestep conditioning,
     * and encoder context when configured. Use the conditioned {@code forward} overload.
     */
    @Override
    public Tensor forward(Tensor input) {
        throw new UnsupportedOperationException(
                "Stable Diffusion up path requires residual samples and timestep conditioning");
    }

    /**
     * Runs all up stages, consuming the residual list emitted by the down path.
     *
     * @param hidden mid-path output [N, midChannels, H, W]
     * @param residualSamples down-path residuals in production order
     * @param timeEmbedding prepared timestep embedding [N, timeEmbeddingDim]
     * @param context encoder context [N, sequenceLength, crossAttentionDim]
     * @return final up-block output [N, lastStageChannels, H, W], borrowed from the forward graph
     */
    public Tensor forward(
            Tensor hidden,
            List<Tensor> residualSamples,
            Tensor timeEmbedding,
            Tensor context) {
        Objects.requireNonNull(hidden, "hidden must not be null");
        Objects.requireNonNull(residualSamples, "residualSamples must not be null");
        Objects.requireNonNull(timeEmbedding, "timeEmbedding must not be null");
        validateInputBackend(hidden);
        validateInputBackend(timeEmbedding);

        int expectedSkipCount = executionPlan.skipPlan().skipTensorCount();
        if (residualSamples.size() != expectedSkipCount) {
            throw new IllegalArgumentException("expected " + expectedSkipCount
                    + " residual samples but received " + residualSamples.size());
        }
        if (hidden.shape().rank() != 4
                || hidden.shape().dim(1) != executionPlan.midStage().channels()) {
            throw new IllegalArgumentException("hidden must have NCHW shape with "
                    + executionPlan.midStage().channels() + " channels");
        }
        if (timeEmbedding.shape().rank() != 2
                || timeEmbedding.shape().dim(0) != hidden.shape().dim(0)
                || timeEmbedding.shape().dim(1) != config.timeEmbeddingDim()) {
            throw new IllegalArgumentException("timeEmbedding must have shape [N, "
                    + config.timeEmbeddingDim() + "]");
        }
        if (usesCrossAttention) {
            Objects.requireNonNull(context, "context is required by cross-attention stages");
            validateInputBackend(context);
            if (context.shape().rank() != 3
                    || context.shape().dim(0) != hidden.shape().dim(0)
                    || context.shape().dim(2) != config.crossAttentionDim()) {
                throw new IllegalArgumentException("context must have shape [N, sequenceLength, "
                        + config.crossAttentionDim() + "]");
            }
        } else if (context != null) {
            throw new IllegalArgumentException("context supplied to an up path without cross-attention");
        }

        // The down path appends skips in production order; decoder blocks pop them LIFO.
        List<Tensor> reverseResiduals = new ArrayList<>(residualSamples.size());
        for (int index = residualSamples.size() - 1; index >= 0; index--) {
            Tensor residual = Objects.requireNonNull(
                    residualSamples.get(index), "residual sample " + index + " must not be null");
            validateInputBackend(residual);
            reverseResiduals.add(residual);
        }

        Tensor output = hidden;
        int cursor = 0;
        for (StableDiffusionUpBlock2D stage : stages) {
            int count = stage.residualSampleCount();
            List<Tensor> stageResiduals =
                    List.copyOf(reverseResiduals.subList(cursor, cursor + count));
            output = stage.forward(output, stageResiduals, timeEmbedding,
                    stage.hasCrossAttention() ? context : null);
            cursor += count;
        }
        if (cursor != expectedSkipCount) {
            throw new IllegalStateException("Up path consumed " + cursor
                    + " residual samples; execution plan requires " + expectedSkipCount);
        }
        return output;
    }

    public StableDiffusionUNetConfig config() {
        return config;
    }

    public StableDiffusionUNetExecutionPlan executionPlan() {
        return executionPlan;
    }

    public List<StableDiffusionUpBlock2D> stages() {
        return stages;
    }

    public int residualSampleCount() {
        return executionPlan.skipPlan().skipTensorCount();
    }

    public boolean usesCrossAttention() {
        return usesCrossAttention;
    }
}
