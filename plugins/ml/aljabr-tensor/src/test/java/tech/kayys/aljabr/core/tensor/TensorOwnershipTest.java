package tech.kayys.aljabr.core.tensor;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Proxy;
import java.util.concurrent.atomic.AtomicInteger;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.memory.TensorStorage;

/** Verifies the public retained-handle ownership operation. */
class TensorOwnershipTest {

    private static final class CountingStorage implements TensorStorage {
        private final long sizeBytes;
        private final AtomicInteger references = new AtomicInteger(1);

        private CountingStorage(long sizeBytes) {
            this.sizeBytes = sizeBytes;
        }

        @Override
        public long sizeBytes() {
            return sizeBytes;
        }

        @Override
        public void retain() {
            references.updateAndGet(current -> {
                if (current <= 0) {
                    throw new IllegalStateException("Storage has been released");
                }
                return Math.addExact(current, 1);
            });
        }

        @Override
        public void release() {
            references.updateAndGet(current -> {
                if (current <= 0) {
                    throw new IllegalStateException("Storage has already been released");
                }
                return current - 1;
            });
        }

        int referenceCount() {
            return references.get();
        }
    }

    private static ComputeBackend unusedBackend() {
        return (ComputeBackend) Proxy.newProxyInstance(
                ComputeBackend.class.getClassLoader(),
                new Class<?>[] { ComputeBackend.class },
                (proxy, method, args) -> {
                    throw new UnsupportedOperationException("Backend operations are not used by this test");
                });
    }

    @Test
    void retainedHandleOwnsStorageIndependentlyOfSourceTensor() {
        CountingStorage storage = new CountingStorage(Float.BYTES);
        DefaultTensor source = new DefaultTensor(
                new Shape(1), DType.F32, DeviceType.CPU, storage, unusedBackend());

        Tensor retained = TensorOwnership.retain(source);

        assertNotSame(source, retained);
        assertSame(storage, retained.storage());
        assertEquals(source.shape(), retained.shape());
        assertEquals(source.dtype(), retained.dtype());
        assertEquals(source.device(), retained.device());
        assertEquals(source.layout(), retained.layout());
        assertEquals(2, storage.referenceCount());

        source.release();

        assertEquals(1, storage.referenceCount());
        assertSame(storage, retained.storage());

        retained.release();
        assertEquals(0, storage.referenceCount());
    }

    @Test
    void failedRetainedHandleConstructionReleasesTheAdditionalReference() {
        CountingStorage storage = new CountingStorage(Float.BYTES);
        DefaultTensor source = new DefaultTensor(
                new Shape(1), DType.F32, DeviceType.CPU, storage, unusedBackend());

        Tensor inconsistentMetadata = (Tensor) Proxy.newProxyInstance(
                Tensor.class.getClassLoader(),
                new Class<?>[] { Tensor.class },
                (proxy, method, args) -> {
                    if (method.getName().equals("shape") && method.getParameterCount() == 0) {
                        return new Shape(2);
                    }
                    try {
                        return method.invoke(source, args);
                    } catch (InvocationTargetException failure) {
                        throw failure.getCause();
                    }
                });

        assertThrows(IllegalArgumentException.class,
                () -> TensorOwnership.retain(inconsistentMetadata));
        assertEquals(1, storage.referenceCount());

        source.release();
        assertEquals(0, storage.referenceCount());
    }
}
