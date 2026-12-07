package tech.kayys.aljabr.safetensor.qwen3omnimoe;

import java.nio.file.Path;
import java.util.Objects;

import jakarta.enterprise.context.ApplicationScoped;
import jakarta.inject.Inject;
import tech.kayys.aljabr.models.qwen3omnimoe.Qwen3OmniMoeCodePredictorCheckpointMapper;
import tech.kayys.aljabr.models.qwen3omnimoe.Qwen3OmniMoeConfig;
import tech.kayys.aljabr.safetensor.loader.SafetensorShardLoader;

/**
 * Opens single-file or sharded Qwen3-Omni checkpoints through the shared
 * Safetensors loader. This adapter is limited to the residual code predictor;
 * the rest of the Talker checkpoint remains outside its scope.
 */
@ApplicationScoped
public final class Qwen3OmniMoeSafetensorLoader {
    private final SafetensorShardLoader shardLoader;
    private final Qwen3OmniMoeCodePredictorCheckpointMapper mapper;
    private final Qwen3OmniMoeSafetensorBindings bindings;

    @Inject
    public Qwen3OmniMoeSafetensorLoader(SafetensorShardLoader shardLoader) {
        this(shardLoader, new Qwen3OmniMoeCodePredictorCheckpointMapper(),
                new Qwen3OmniMoeSafetensorBindings());
    }

    Qwen3OmniMoeSafetensorLoader(
            SafetensorShardLoader shardLoader,
            Qwen3OmniMoeCodePredictorCheckpointMapper mapper,
            Qwen3OmniMoeSafetensorBindings bindings) {
        this.shardLoader = Objects.requireNonNull(shardLoader, "shardLoader");
        this.mapper = Objects.requireNonNull(mapper, "mapper");
        this.bindings = Objects.requireNonNull(bindings, "bindings");
    }

    /** Opens a checkpoint and retains its mapped shard session until closed. */
    public Qwen3OmniMoeSafetensorCheckpoint open(
            Path checkpoint, Qwen3OmniMoeConfig.TalkerConfig config) {
        Objects.requireNonNull(checkpoint, "checkpoint");
        Objects.requireNonNull(config, "config");
        SafetensorShardLoader.SafetensorShardSession session = shardLoader.open(checkpoint);
        return new Qwen3OmniMoeSafetensorCheckpoint(session, config, mapper, bindings);
    }
}
