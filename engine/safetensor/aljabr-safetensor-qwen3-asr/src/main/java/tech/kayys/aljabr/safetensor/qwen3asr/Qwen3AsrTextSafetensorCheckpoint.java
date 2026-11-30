package tech.kayys.aljabr.safetensor.qwen3asr;

import java.nio.file.Path;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.models.qwen3asr.Qwen3AsrConfig;
import tech.kayys.aljabr.models.qwen3asr.Qwen3AsrTextCheckpointMapper;
import tech.kayys.aljabr.safetensor.loader.SafetensorShardLoader;
import tech.kayys.aljabr.safetensor.loader.SafetensorTensor;
import tech.kayys.aljabr.safetensor.tensor.SafetensorTensorBinding;

/**
 * Lazy-shard-backed, zero-copy Safetensors adapter for the Qwen3-ASR text
 * backbone. Audio-tower entries in the same checkpoint are deliberately
 * ignored; this adapter validates only the text namespace.
 *
 * <p>Borrowed SafetensorTensor views are valid only while this checkpoint
 * remains open. Tensors returned by openTensor own an independent
 * shard-session lease and may outlive this checkpoint.</p>
 */
public final class Qwen3AsrTextSafetensorCheckpoint implements AutoCloseable {
    private final SafetensorShardLoader.SafetensorShardSession session;
    private final Qwen3AsrTextCheckpointMapper.Mapping mapping;
    private final AtomicBoolean closed = new AtomicBoolean();

    Qwen3AsrTextSafetensorCheckpoint(
            SafetensorShardLoader.SafetensorShardSession session,
            Qwen3AsrConfig.TextDecoderConfig config,
            boolean tiedEmbeddings) {
        this.session = Objects.requireNonNull(session, "session");
        Objects.requireNonNull(config, "config");
        try {
            Map<String, Qwen3AsrTextCheckpointMapper.TensorMetadata> metadata = new LinkedHashMap<>();
            for (String name : session.tensorNames()) {
                if (!name.startsWith(Qwen3AsrTextCheckpointMapper.PREFIX)) continue;
                SafetensorTensor tensor = session.tensor(name);
                metadata.put(name, new Qwen3AsrTextCheckpointMapper.TensorMetadata(
                        tensor.dtype().jsonName(), tensor.shape()));
            }
            this.mapping = new Qwen3AsrTextCheckpointMapper()
                    .mapMetadata(config, tiedEmbeddings, metadata);
        } catch (RuntimeException | Error failure) {
            session.close();
            throw failure;
        }
    }

    /** Opens a single-file or indexed sharded checkpoint and validates its text backbone. */
    public static Qwen3AsrTextSafetensorCheckpoint open(
            SafetensorShardLoader loader, Path checkpoint,
            Qwen3AsrConfig.TextDecoderConfig config, boolean tiedEmbeddings) {
        Objects.requireNonNull(loader, "loader");
        Objects.requireNonNull(checkpoint, "checkpoint");
        Objects.requireNonNull(config, "config");
        return new Qwen3AsrTextSafetensorCheckpoint(loader.open(checkpoint), config, tiedEmbeddings);
    }

    /** Returns a borrowed zero-copy view, valid only until this checkpoint is closed. */
    public SafetensorTensor tensor(String parameterName) {
        ensureOpen();
        return session.tensor(checkpointNameForParameter(parameterName));
    }

    /**
     * Opens a normal Aljabr tensor over mapped checkpoint bytes. The returned
     * tensor owns a retained session lease; the caller must release it.
     */
    public Tensor openTensor(String parameterName, ComputeBackend backend) {
        ensureOpen();
        return SafetensorTensorBinding.openTensor(
                session, checkpointNameForParameter(parameterName),
                Objects.requireNonNull(backend, "backend"));
    }

    public String checkpointNameForParameter(String parameterName) {
        ensureOpen();
        Objects.requireNonNull(parameterName, "parameterName");
        return mapping.parameterBindings().entrySet().stream()
                .filter(entry -> entry.getValue().equals(parameterName))
                .map(Map.Entry::getKey)
                .findFirst()
                .orElseThrow(() -> new IllegalArgumentException(
                        "unknown Qwen3-ASR text parameter: " + parameterName));
    }

    public Map<String, String> parameterBindings() {
        ensureOpen();
        return mapping.parameterBindings();
    }

    public int expectedTensorCount() {
        ensureOpen();
        return mapping.parameterBindings().size();
    }

    public boolean tiedEmbeddings() {
        ensureOpen();
        return mapping.tiedEmbeddings();
    }

    public boolean isClosed() {
        return closed.get();
    }

    @Override
    public void close() {
        if (closed.compareAndSet(false, true)) session.close();
    }

    private void ensureOpen() {
        if (closed.get()) {
            throw new IllegalStateException("Qwen3-ASR text Safetensors checkpoint is closed");
        }
    }
}
