package tech.kayys.aljabr.core.tensor;

import java.util.Objects;
import tech.kayys.aljabr.core.memory.TensorStorage;

/**
 * Creates tensor handles that independently own the same backing storage.
 *
 * <p>This is a zero-copy ownership operation for eager tensors that expose
 * {@link Tensor#storage()}. The returned handle preserves shape, dtype, device,
 * backend, and layout, and owns one retained storage reference. It does not
 * copy values or inherit autograd history. Lazy tensors or implementations
 * that do not expose storage must be materialized explicitly before retaining.</p>
 */
public final class TensorOwnership {
    private TensorOwnership() {
    }

    /**
     * Retains an eager tensor's storage and returns a separately closeable
     * tensor handle over the same bytes.
     *
     * @param source live eager tensor whose storage is to be shared
     * @return newly owned tensor handle sharing the source storage
     */
    public static Tensor retain(Tensor source) {
        Objects.requireNonNull(source, "source");
        TensorStorage storage = source.storage();
        storage.retain();
        try {
            return new DefaultTensor(source.shape(), source.dtype(), source.device(),
                    storage, source.backend(), source.layout());
        } catch (RuntimeException | Error failure) {
            storage.release();
            throw failure;
        }
    }
}
