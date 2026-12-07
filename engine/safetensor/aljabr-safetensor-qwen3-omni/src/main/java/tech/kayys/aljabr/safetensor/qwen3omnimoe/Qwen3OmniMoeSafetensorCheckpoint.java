package tech.kayys.aljabr.safetensor.qwen3omnimoe;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.models.qwen3omnimoe.Qwen3OmniMoeCodePredictor;
import tech.kayys.aljabr.models.qwen3omnimoe.Qwen3OmniMoeCodePredictorCheckpointMapper;
import tech.kayys.aljabr.models.qwen3omnimoe.Qwen3OmniMoeConfig;
import tech.kayys.aljabr.safetensor.loader.SafetensorShardLoader;
import tech.kayys.aljabr.safetensor.loader.SafetensorTensor;
import tech.kayys.aljabr.safetensor.tensor.SafetensorTensorBinding;

/**
 * Open Qwen3-Omni code-predictor checkpoint backed by mapped Safetensors.
 *
 * <p>The checkpoint owns the shard-session reference. Predictors opened from
 * it own independent tensor leases and may outlive this checkpoint.</p>
 */
public final class Qwen3OmniMoeSafetensorCheckpoint implements AutoCloseable {
    private final SafetensorShardLoader.SafetensorShardSession session;
    private final Qwen3OmniMoeConfig.TalkerConfig config;
    private final Qwen3OmniMoeCodePredictorCheckpointMapper mapper;
    private final Qwen3OmniMoeSafetensorBindings.Binding binding;
    private final AtomicBoolean closed = new AtomicBoolean();

    Qwen3OmniMoeSafetensorCheckpoint(
            SafetensorShardLoader.SafetensorShardSession session,
            Qwen3OmniMoeConfig.TalkerConfig config,
            Qwen3OmniMoeCodePredictorCheckpointMapper mapper,
            Qwen3OmniMoeSafetensorBindings bindings) {
        this.session = Objects.requireNonNull(session, "session");
        this.config = Objects.requireNonNull(config, "config");
        this.mapper = Objects.requireNonNull(mapper, "mapper");
        Objects.requireNonNull(bindings, "bindings");
        try {
            Map<String, SafetensorTensor> predictorTensors = new LinkedHashMap<>();
            for (String name : session.tensorNames()) {
                if (name.startsWith(Qwen3OmniMoeCodePredictorCheckpointMapper.CHECKPOINT_PREFIX)) {
                    predictorTensors.put(name, session.tensor(name));
                }
            }
            this.binding = bindings.bind(config, predictorTensors, session.tensorCount());
        } catch (RuntimeException | Error failure) {
            session.close();
            throw failure;
        }
    }

    /**
     * Opens a predictor whose parameters are backed directly by mapped
     * checkpoint storage. The returned predictor owns its tensors and must
     * be closed. It can outlive this checkpoint because each tensor retains
     * the underlying shard resources independently.
     */
    public Qwen3OmniMoeCodePredictor openPredictor(ComputeBackend backend) {
        ensureOpen();
        Objects.requireNonNull(backend, "backend");
        Map<String, Tensor> checkpointTensors = new LinkedHashMap<>();
        try {
            for (String checkpointName : binding.mapping().parameterBindings().keySet()) {
                checkpointTensors.put(checkpointName,
                        SafetensorTensorBinding.openTensor(session, checkpointName, backend));
            }
            Map<String, Tensor> parameters = mapper.mapParameters(config, checkpointTensors);
            return new Qwen3OmniMoeCodePredictor(config, parameters);
        } catch (RuntimeException | Error failure) {
            checkpointTensors.values().forEach(Tensor::release);
            throw failure;
        }
    }

    public Map<String, String> parameterBindings() {
        ensureOpen();
        return binding.mapping().parameterBindings();
    }

    public int expectedTensorCount() {
        ensureOpen();
        return binding.mapping().expectedTensorCount();
    }

    public int checkpointTensorCount() {
        ensureOpen();
        return session.tensorCount();
    }

    public boolean isClosed() {
        return closed.get();
    }

    @Override
    public void close() {
        if (closed.compareAndSet(false, true)) {
            session.close();
        }
    }

    private void ensureOpen() {
        if (closed.get()) {
            throw new IllegalStateException("Qwen3-Omni Safetensors checkpoint is closed");
        }
    }
}
