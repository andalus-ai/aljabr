package tech.kayys.aljabr.backend.cpu;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;

import java.util.List;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

/**
 * Verifies that CPU tensors created by split and transpose retain their own
 * storage references and can outlive the tensors from which they were derived.
 */
class CpuDerivedViewStorageLifetimeTest {

    @Test
    void splitChunksRemainReadableAfterParentReleaseAndOwnStorageIndependently() {
        CpuBackend backend = new CpuBackend();
        Tensor source = TensorFactory.of(
                new float[] {
                        1f, 2f, 3f, 4f, 5f, 6f,
                        7f, 8f, 9f, 10f, 11f, 12f
                },
                backend,
                2,
                6);
        List<Tensor> chunks = null;
        try {
            chunks = source.split(1, 3);
            assertEquals(3, chunks.size());

            source.release();

            assertArrayEquals(new float[] {1f, 2f, 7f, 8f}, chunks.get(0).toFloatArray());
            assertArrayEquals(new float[] {3f, 4f, 9f, 10f}, chunks.get(1).toFloatArray());
            assertArrayEquals(new float[] {5f, 6f, 11f, 12f}, chunks.get(2).toFloatArray());

            // Releasing one chunk must not invalidate its siblings.
            chunks.get(0).release();
            assertArrayEquals(new float[] {3f, 4f, 9f, 10f}, chunks.get(1).toFloatArray());
            assertArrayEquals(new float[] {5f, 6f, 11f, 12f}, chunks.get(2).toFloatArray());
        } finally {
            if (chunks != null) {
                chunks.forEach(Tensor::release);
            }
            source.release();
            backend.close();
        }
    }

    @Test
    void transposedAndChainedSliceViewsRemainReadableAfterAncestorRelease() {
        CpuBackend backend = new CpuBackend();
        Tensor source = TensorFactory.of(
                new float[] {1f, 2f, 3f, 4f, 5f, 6f},
                backend,
                2,
                3);
        Tensor transposed = null;
        Tensor slice = null;
        try {
            transposed = source.transpose();
            assertArrayEquals(new float[] {1f, 4f, 2f, 5f, 3f, 6f},
                    transposed.toFloatArray());
            assertFalse(transposed.layout().isContiguous());

            slice = transposed.slice(new long[] {1, 0}, new long[] {2, 2});
            source.release();

            // The transpose retains the source allocation independently.
            assertArrayEquals(new float[] {1f, 4f, 2f, 5f, 3f, 6f},
                    transposed.toFloatArray());

            // The chained slice has its own reference, so it survives release
            // of both the original tensor and the intermediate transpose.
            transposed.release();
            transposed = null;
            assertArrayEquals(new float[] {2f, 5f, 3f, 6f}, slice.toFloatArray());
        } finally {
            if (slice != null) {
                slice.release();
            }
            if (transposed != null) {
                transposed.release();
            }
            source.release();
            backend.close();
        }
    }
}
