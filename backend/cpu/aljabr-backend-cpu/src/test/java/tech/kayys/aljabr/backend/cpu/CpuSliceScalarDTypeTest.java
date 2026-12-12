package tech.kayys.aljabr.backend.cpu;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.core.memory.CpuBuffer;
import tech.kayys.aljabr.core.memory.HostAccessibleStorage;
import tech.kayys.aljabr.core.tensor.DType;
import tech.kayys.aljabr.core.tensor.DefaultTensor;
import tech.kayys.aljabr.core.tensor.DeviceType;
import tech.kayys.aljabr.core.tensor.Shape;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorLayout;

/**
 * Scalar dtypes use element-based layouts, so CPU slicing can create retained
 * views without interpreting or converting the underlying element values.
 */
class CpuSliceScalarDTypeTest {

    @Test
    void sliceCreatesRetainedViewsForEveryUnquantizedScalarDtype() {
        try (CpuBackend backend = new CpuBackend()) {
            assertScalarSlice(backend, DType.F32, Float.BYTES);
            assertScalarSlice(backend, DType.F16, Short.BYTES);
            assertScalarSlice(backend, DType.BF16, Short.BYTES);
            assertScalarSlice(backend, DType.I32, Integer.BYTES);
            assertScalarSlice(backend, DType.I8, Byte.BYTES);
            assertScalarSlice(backend, DType.INT8, Byte.BYTES);
        }
    }

    @Test
    void sliceContinuesToRejectBlockQuantizedStorage() {
        try (CpuBackend backend = new CpuBackend()) {
            CpuBuffer storage = new CpuBuffer(DType.Q8_0.memoryFootprintBytes(32));
            Tensor source = new DefaultTensor(
                    new Shape(32), DType.Q8_0, DeviceType.CPU, storage, backend);
            try {
                assertThrows(UnsupportedOperationException.class,
                        () -> source.slice(new long[] {0}, new long[] {32}));
            } finally {
                source.release();
            }
        }
    }

    private static void assertScalarSlice(CpuBackend backend, DType dtype, int elementBytes) {
        CpuBuffer storage = new CpuBuffer(4L * elementBytes);
        MemorySegment segment = storage.segment();
        switch (dtype) {
            case F32 -> {
                for (int i = 0; i < 4; i++) {
                    segment.set(ValueLayout.JAVA_FLOAT, (long) i * Float.BYTES, i + 1.0f);
                }
            }
            case F16, BF16 -> {
                short[] values = dtype == DType.F16
                        ? new short[] {(short) 0x3c00, (short) 0x4000, (short) 0x4200, (short) 0x4400}
                        : new short[] {(short) 0x3f80, (short) 0x4000, (short) 0x4040, (short) 0x4080};
                for (int i = 0; i < values.length; i++) {
                    segment.set(ValueLayout.JAVA_SHORT, (long) i * Short.BYTES, values[i]);
                }
            }
            case I32 -> {
                for (int i = 0; i < 4; i++) {
                    segment.set(ValueLayout.JAVA_INT, (long) i * Integer.BYTES, (i + 1) * 10);
                }
            }
            case I8, INT8 -> {
                for (int i = 0; i < 4; i++) {
                    segment.set(ValueLayout.JAVA_BYTE, i, (byte) (i + 1));
                }
            }
            default -> throw new IllegalArgumentException("Unexpected test dtype: " + dtype);
        }

        Tensor source = new DefaultTensor(
                new Shape(4), dtype, DeviceType.CPU, storage, backend);
        Tensor view = null;
        try {
            view = source.slice(new long[] {1}, new long[] {2});
            assertEquals(dtype, view.dtype());
            assertEquals(new Shape(2), view.shape());
            assertEquals(1L, view.layout().storageOffset());
            assertEquals(1L, view.layout().strides()[0]);

            // A slice owns a retained reference to the same allocation and
            // remains valid after its source tensor is released.
            source.release();
            HostAccessibleStorage viewStorage = (HostAccessibleStorage) view.storage();
            MemorySegment values = viewStorage.segment();
            long firstOffset = view.layout().storageOffset() * elementBytes;
            switch (dtype) {
                case F32 -> {
                    assertEquals(2.0f, values.get(ValueLayout.JAVA_FLOAT, firstOffset));
                    assertEquals(3.0f, values.get(ValueLayout.JAVA_FLOAT, firstOffset + Float.BYTES));
                }
                case F16, BF16 -> {
                    assertEquals(0x4000,
                            Short.toUnsignedInt(values.get(ValueLayout.JAVA_SHORT, firstOffset)));
                    short expected = dtype == DType.F16 ? (short) 0x4200 : (short) 0x4040;
                    assertEquals(Short.toUnsignedInt(expected),
                            Short.toUnsignedInt(values.get(ValueLayout.JAVA_SHORT, firstOffset + Short.BYTES)));
                }
                case I32 -> {
                    assertEquals(20, values.get(ValueLayout.JAVA_INT, firstOffset));
                    assertEquals(30, values.get(ValueLayout.JAVA_INT, firstOffset + Integer.BYTES));
                }
                case I8, INT8 -> {
                    assertEquals(2, values.get(ValueLayout.JAVA_BYTE, firstOffset));
                    assertEquals(3, values.get(ValueLayout.JAVA_BYTE, firstOffset + Byte.BYTES));
                }
                default -> throw new IllegalArgumentException("Unexpected test dtype: " + dtype);
            }
        } finally {
            if (view != null) {
                view.release();
            }
            source.release();
        }
    }
}
