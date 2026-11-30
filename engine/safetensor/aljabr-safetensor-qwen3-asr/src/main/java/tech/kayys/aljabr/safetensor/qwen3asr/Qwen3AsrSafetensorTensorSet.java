package tech.kayys.aljabr.safetensor.qwen3asr;

import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Function;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Owned set of zero-copy Aljabr tensor handles for validated Qwen3-ASR
 * audio or text parameters in a Safetensors checkpoint.
 *
 * <p>Each tensor retains the mapped shard session independently. The set can
 * therefore remain usable after the originating checkpoint is closed. The
 * set owns every tensor it opens and releases them together on {@link #close()}.
 * Individual values returned by {@link #tensor(String)} are borrowed.</p>
 *
 * <p>This class binds storage only; it does not implement or duplicate model
 * operations. The model remains format-neutral and consumes ordinary Aljabr
 * {@link Tensor} values.</p>
 */
public final class Qwen3AsrSafetensorTensorSet implements AutoCloseable {
    private final Map<String, Tensor> parameters;
    private final AtomicBoolean closed = new AtomicBoolean();

    private Qwen3AsrSafetensorTensorSet(Map<String, Tensor> parameters) {
        this.parameters = Collections.unmodifiableMap(new LinkedHashMap<>(parameters));
    }

    /** Opens every validated audio parameter as an owned zero-copy tensor set. */
    public static Qwen3AsrSafetensorTensorSet open(
            Qwen3AsrSafetensorCheckpoint checkpoint, ComputeBackend backend) {
        Objects.requireNonNull(checkpoint, "checkpoint");
        Objects.requireNonNull(backend, "backend");
        return open(checkpoint.parameterBindings(), name -> checkpoint.openTensor(name, backend));
    }

    /** Opens every validated text parameter as an owned zero-copy tensor set. */
    public static Qwen3AsrSafetensorTensorSet open(
            Qwen3AsrTextSafetensorCheckpoint checkpoint, ComputeBackend backend) {
        Objects.requireNonNull(checkpoint, "checkpoint");
        Objects.requireNonNull(backend, "backend");
        return open(checkpoint.parameterBindings(), name -> checkpoint.openTensor(name, backend));
    }

    private static Qwen3AsrSafetensorTensorSet open(
            Map<String, String> bindings, Function<String, Tensor> opener) {
        Map<String, Tensor> opened = new LinkedHashMap<>();
        try {
            for (String parameterName : bindings.values()) {
                if (!opened.containsKey(parameterName)) opened.put(parameterName, opener.apply(parameterName));
            }
            return new Qwen3AsrSafetensorTensorSet(opened);
        } catch (RuntimeException | Error failure) {
            opened.values().forEach(Tensor::release);
            throw failure;
        }
    }

    /** Returns the borrowed parameter tensor; do not release it individually. */
    public Tensor tensor(String parameterName) {
        ensureOpen();
        Tensor tensor = parameters.get(Objects.requireNonNull(parameterName, "parameterName"));
        if (tensor == null) {
            throw new IllegalArgumentException("unknown Qwen3-ASR audio parameter: " + parameterName);
        }
        return tensor;
    }

    /** Returns an immutable map of borrowed parameter tensors. */
    public Map<String, Tensor> parameters() {
        ensureOpen();
        return parameters;
    }

    public int size() {
        ensureOpen();
        return parameters.size();
    }

    public boolean isClosed() {
        return closed.get();
    }

    @Override
    public void close() {
        if (closed.compareAndSet(false, true)) {
            parameters.values().forEach(Tensor::release);
        }
    }

    private void ensureOpen() {
        if (closed.get()) {
            throw new IllegalStateException("Qwen3-ASR tensor parameter set is closed");
        }
    }
}
