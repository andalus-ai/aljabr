package tech.kayys.aljabr.safetensor.qwen3asr;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;
import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.models.qwen3asr.Qwen3AsrConfig;
import tech.kayys.aljabr.safetensor.loader.SafetensorShardLoader;
import tech.kayys.aljabr.safetensor.loader.SafetensorTensor;
import tech.kayys.aljabr.safetensor.tensor.SafetensorTensorBinding;

/**
 * Open, lazy-shard-backed Qwen3-ASR audio checkpoint.
 *
 * <p>The checkpoint owns its Safetensors session. Tensor views returned from
 * this object are borrowed and must not outlive the checkpoint. Callers that
 * need longer-lived parameters should open owned Aljabr tensors or copy them
 * explicitly before closing this checkpoint.</p>
 */
public final class Qwen3AsrSafetensorCheckpoint implements AutoCloseable {
    private final SafetensorShardLoader.SafetensorShardSession session;
    private final Qwen3AsrSafetensorBindings.Binding binding;
    private final AtomicBoolean closed = new AtomicBoolean();

    Qwen3AsrSafetensorCheckpoint(SafetensorShardLoader.SafetensorShardSession session,
            Qwen3AsrConfig.AudioEncoderConfig config, Qwen3AsrSafetensorBindings binder) {
        this.session = Objects.requireNonNull(session, "session");
        Objects.requireNonNull(config, "config");
        Objects.requireNonNull(binder, "binder");
        try {
            Map<String, SafetensorTensor> audioTensors = new LinkedHashMap<>();
            for (String name : session.tensorNames()) {
                if (name.startsWith(tech.kayys.aljabr.models.qwen3asr.Qwen3AsrAudioCheckpointMapper.CHECKPOINT_PREFIX)) {
                    audioTensors.put(name, session.tensor(name));
                }
            }
            this.binding = binder.bind(config, audioTensors);
        } catch (RuntimeException | Error failure) {
            session.close();
            throw failure;
        }
    }

    /** Opens a single-file or sharded checkpoint and validates the audio tower metadata. */
    public static Qwen3AsrSafetensorCheckpoint open(SafetensorShardLoader loader,
            java.nio.file.Path checkpoint, Qwen3AsrConfig.AudioEncoderConfig config) {
        Objects.requireNonNull(loader, "loader");
        Objects.requireNonNull(checkpoint, "checkpoint");
        Objects.requireNonNull(config, "config");
        return new Qwen3AsrSafetensorCheckpoint(loader.open(checkpoint), config,
                new Qwen3AsrSafetensorBindings());
    }

    /** Returns a borrowed zero-copy tensor view; valid only until this checkpoint is closed. */
    public SafetensorTensor tensor(String parameterName) {
        ensureOpen();
        return binding.tensorForParameter(parameterName);
    }

    /**
     * Opens a parameter as an ordinary Aljabr tensor backed by the mapped
     * Safetensors bytes. The returned tensor owns a retained session lease and
     * may outlive this checkpoint; its caller must release it.
     *
     * <p>The selected backend controls subsequent operations. Binding itself
     * does not copy or convert the checkpoint payload.</p>
     */
    public Tensor openTensor(String parameterName, ComputeBackend backend) {
        ensureOpen();
        String checkpointName = binding.checkpointNameForParameter(parameterName);
        return SafetensorTensorBinding.openTensor(session, checkpointName,
                Objects.requireNonNull(backend, "backend"));
    }

    public String checkpointNameForParameter(String parameterName) {
        ensureOpen();
        return binding.checkpointNameForParameter(parameterName);
    }

    public Map<String, String> parameterBindings() {
        ensureOpen();
        return binding.mapping().parameterBindings();
    }

    public int expectedTensorCount() {
        ensureOpen();
        return binding.mapping().expectedTensorCount();
    }

    public boolean isClosed() {
        return closed.get();
    }

    @Override
    public void close() {
        if (closed.compareAndSet(false, true)) session.close();
    }

    private void ensureOpen() {
        if (closed.get()) throw new IllegalStateException("Qwen3-ASR Safetensors checkpoint is closed");
    }
}
