package tech.kayys.aljabr.backend.cpu;

import tech.kayys.aljabr.backend.cpu.ops.CpuOps;
import tech.kayys.aljabr.backend.cpu.ops.MatmulCpu;
import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.cache.KVCacheSession;
import tech.kayys.aljabr.cache.KVCacheAttentionBackend;
import tech.kayys.aljabr.core.tensor.*;
import tech.kayys.aljabr.core.tensor.internal.TensorOperationValidator;
import tech.kayys.aljabr.diagnostics.DiagnosticSink;
import tech.kayys.aljabr.core.memory.*;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.ThreadLocalRandom;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Pure-Java CPU backend for the Aljabr compute engine.
 *
 * <p>All pointwise operations delegate to {@link CpuOps}, which uses the JDK
 * Incubator Vector API where available. An optional {@link OffHeapBufferPool}
 * recycles off-heap memory across execution steps.</p>
 */
public final class CpuBackend implements ComputeBackend, KVCacheAttentionBackend {

    /** Defines whether this backend is responsible for closing an injected pool. */
    public enum PoolOwnership { BORROWED, OWNED }

    private final OffHeapBufferPool pool;
    private final PoolOwnership poolOwnership;
    private final TensorAllocator outputAllocator;
    private final TensorAllocationGuarantee outputAllocationGuarantee;
    private final AtomicBoolean closed = new AtomicBoolean();
    private final CpuAttentionExecution attentionExecution;
    private final CpuSpatialExecution spatialExecution;
    private final CpuReductionExecution reductionExecution;
    private final CpuNormalizationExecution normalizationExecution;
    private final CpuIndexSelectExecution indexSelectExecution;
    private final CpuIndexAddExecution indexAddExecution;

    public CpuBackend() {
        this(null, PoolOwnership.BORROWED, null);
    }

    /** Injects a shared pool; the caller retains responsibility for closing it. */
    public CpuBackend(OffHeapBufferPool pool) {
        this(pool, PoolOwnership.BORROWED, null);
    }

    /** Injects a pool with an explicit lifecycle ownership policy. */
    public CpuBackend(OffHeapBufferPool pool, PoolOwnership poolOwnership) {
        this(pool, poolOwnership, null);
    }

    /**
     * Injects a CPU output-storage allocator independently of the pool used by
     * the legacy {@link #allocate(long)} API. The allocator must return
     * host-accessible storage because current CPU kernels operate on
     * {@link MemorySegment} views.
     */
    public CpuBackend(
            OffHeapBufferPool pool,
            PoolOwnership poolOwnership,
            TensorAllocator outputAllocator) {
        this.pool = pool;
        this.poolOwnership = Objects.requireNonNull(poolOwnership, "poolOwnership");
        if (pool == null && poolOwnership == PoolOwnership.OWNED) {
            throw new IllegalArgumentException("An owned pool must not be null");
        }
        if (outputAllocator != null) {
            this.outputAllocator = outputAllocator;
            this.outputAllocationGuarantee = outputAllocator.allocationGuarantee();
        } else {
            // Without a pool, allocate() creates a new CpuBuffer for every
            // request. A pool may recycle released buffers, but its concurrent
            // uniqueness guarantee has not yet been made part of its contract.
            this.outputAllocator = new TensorAllocator() {
                @Override
                public TensorStorage allocate(long sizeBytes) {
                    return CpuBackend.this.allocate(sizeBytes);
                }

                @Override
                public TensorAllocationGuarantee allocationGuarantee() {
                    return pool == null
                            ? TensorAllocationGuarantee.DISTINCT_LIVE_ALLOCATIONS
                            : TensorAllocationGuarantee.UNKNOWN;
                }
            };
            this.outputAllocationGuarantee = this.outputAllocator.allocationGuarantee();
        }
        this.attentionExecution = new CpuAttentionExecution(this, this::allocateOutput, this::out);
        this.spatialExecution = new CpuSpatialExecution(this::allocateOutput, this::out);
        this.reductionExecution = new CpuReductionExecution(this::allocateOutput, this::out);
        this.normalizationExecution = new CpuNormalizationExecution(this::allocateOutput, this::out);
        this.indexSelectExecution = new CpuIndexSelectExecution(this);
        this.indexAddExecution = new CpuIndexAddExecution(this);
    }

    /**
     * Returns the configured allocator's guarantee for concurrently live
     * output allocations. This does not imply that every operation allocates:
     * view-producing and identity operations still have their own contracts.
     */
    public TensorAllocationGuarantee outputAllocationGuarantee() {
        return outputAllocationGuarantee;
    }

    /**
     * CPU storage guarantees for graph operations whose implementations are
     * explicitly view-producing or conditionally return their input.
     */
    @Override
    public tech.kayys.aljabr.core.backend.TensorOutputStorageContract outputStorageContract(
            tech.kayys.aljabr.core.tensor.lazy.OpType operation,
            List<tech.kayys.aljabr.core.tensor.lazy.GraphStructureKey.Argument> arguments) {
        Objects.requireNonNull(operation, "operation");
        return switch (operation) {
            // These operations construct retained views over the input storage.
            case SLICE, TRANSPOSE ->
                    tech.kayys.aljabr.core.backend.TensorOutputStorageContract.aliasesInput(0);
            case UNSQUEEZE, SQUEEZE, RESHAPE, FLATTEN, CAST, TO, DROPOUT ->
                    tech.kayys.aljabr.core.backend.TensorOutputStorageContract.mayAliasInput(0);

            // These CPU implementations always request a new output allocation.
            // The allocator guarantee is also required: allocating through a pool
            // or custom allocator is not enough unless concurrent uniqueness is
            // explicitly part of that allocator's contract.
            case ADD, SUB, MUL, DIV, ADD_SCALAR, MUL_SCALAR, DIV_SCALAR,
                    BLEND, WHERE, MATMUL,
                    RELU, SIGMOID, TANH, GELU, SILU, LOG, EXP,
                    POW, SIGN, ABS, SQRT, ZEROS_LIKE,
                    SUM, MEAN, MAX, SOFTMAX, LOG_SOFTMAX,
                    LAYER_NORM, RMS_NORM, BATCH_NORM,
                    INDEX_SELECT, INDEX_ADD,
                    CONV2D, MAX_POOL_2D, ADAPTIVE_AVG_POOL_2D,
                    UPSAMPLE_NEAREST_2D, EMBEDDING,
                    CROSS_ENTROPY, BINARY_CROSS_ENTROPY ->
                    outputAllocationGuarantee == TensorAllocationGuarantee.DISTINCT_LIVE_ALLOCATIONS
                            ? tech.kayys.aljabr.core.backend.TensorOutputStorageContract.freshOutput()
                            : tech.kayys.aljabr.core.backend.TensorOutputStorageContract.unknown();

            // Unreviewed operations deliberately remain conservative.
            default -> tech.kayys.aljabr.core.backend.TensorOutputStorageContract.unknown();
        };
    }

    @Override
    public void close() {
        if (closed.compareAndSet(false, true)
                && pool != null && poolOwnership == PoolOwnership.OWNED) {
            pool.close();
        }
    }

    // ── Internal helpers ──────────────────────────────────────────────────────

    /**
     * Allocates storage for CPU kernel outputs using the configured policy.
     * CPU kernels currently require host-accessible segments; device-local
     * storage belongs to a different backend implementation.
     */
    HostAccessibleStorage allocateOutput(long byteSize) {
        if (closed.get()) {
            throw new IllegalStateException("CPU backend is closed");
        }
        TensorStorage storage = Objects.requireNonNull(
                outputAllocator.allocate(byteSize), "CPU output allocator must not return null");
        if (!(storage instanceof HostAccessibleStorage hostStorage)) {
            storage.release();
            throw new IllegalArgumentException(
                    "CPU output allocator must return HostAccessibleStorage, got "
                            + storage.getClass().getName());
        }
        if (hostStorage.sizeBytes() < byteSize) {
            long available = hostStorage.sizeBytes();
            hostStorage.release();
            throw new IllegalStateException(
                    "CPU output allocator returned " + available + " bytes; " + byteSize + " required");
        }
        return hostStorage;
    }

    @Override
    public TensorStorage allocateStorage(long byteSize) {
        return allocateOutput(byteSize);
    }

    @Override
    public CpuBuffer allocate(long byteSize) {
        if (closed.get()) {
            throw new IllegalStateException("CPU backend is closed");
        }
        if (pool != null) {
            return new CpuBuffer(pool.acquire(byteSize), pool.arena(), pool);
        }
        return new CpuBuffer(byteSize);
    }

    private static HostAccessibleStorage hostStorage(Tensor tensor) {
        return CpuTensorStorageAccess.hostStorage(tensor);
    }

    private static MemorySegment seg(Tensor tensor) {
        return CpuTensorStorageAccess.segment(tensor);
    }

    private DefaultTensor out(Shape shape, HostAccessibleStorage buf) {
        return out(shape, DType.F32, buf);
    }

    DefaultTensor out(Shape shape, DType dtype, HostAccessibleStorage buf) {
        return new DefaultTensor(shape, dtype, DeviceType.CPU, buf, this);
    }
    // ── Arithmetic ────────────────────────────────────────────────────────────

    @Override
    public Tensor where(Tensor condition, Tensor selected, Tensor otherwise) {
        Objects.requireNonNull(condition, "condition");
        Objects.requireNonNull(selected, "selected");
        Objects.requireNonNull(otherwise, "otherwise");
        if (condition.backend() != selected.backend() || condition.backend() != otherwise.backend()) {
            throw new IllegalArgumentException("where operands must use the same backend instance");
        }
        if (condition.requiresGrad()) {
            throw new IllegalArgumentException("where condition masks cannot require gradients");
        }
        if (condition.dtype() != DType.I8 && condition.dtype() != DType.INT8) {
            throw new IllegalArgumentException("where condition mask must use I8 or INT8; actual dtype=" + condition.dtype());
        }
        DType dtype = selected.dtype();
        if (dtype != DType.F32 && dtype != DType.F16 && dtype != DType.BF16) {
            throw new UnsupportedOperationException("CPU where supports F32, F16, and BF16 values only");
        }
        if (otherwise.dtype() != dtype) {
            throw new IllegalArgumentException("where selected and otherwise tensors must have the same dtype");
        }

        long[] outputDims = TensorOperationValidator.validateBroadcast(condition.shape(), selected.shape()).outputDimensions();
        outputDims = TensorOperationValidator.validateBroadcast(new Shape(outputDims), otherwise.shape()).outputDimensions();
        Shape outputShape = new Shape(outputDims);
        long outputElements = outputShape.numel();
        if (outputElements == 0) {
            return out(outputShape, dtype, allocateOutput(dtype.memoryFootprintBytes(0)));
        }

        MemorySegment conditionSegment = requireHostSegment(condition, "where condition mask");
        MemorySegment selectedSegment = requireHostSegment(selected, "where selected input");
        MemorySegment otherwiseSegment = requireHostSegment(otherwise, "where otherwise input");
        TensorLayout conditionLayout = condition.layout();
        TensorLayout selectedLayout = selected.layout();
        TensorLayout otherwiseLayout = otherwise.layout();
        long[] conditionDims = condition.shape().dims();
        long[] selectedDims = selected.shape().dims();
        long[] otherwiseDims = otherwise.shape().dims();
        long[] conditionStrides = conditionLayout.strides();
        long[] selectedStrides = selectedLayout.strides();
        long[] otherwiseStrides = otherwiseLayout.strides();
        int elementBytes = dtype == DType.F32 ? Float.BYTES : Short.BYTES;

        HostAccessibleStorage output = allocateOutput(Math.multiplyExact(outputElements, elementBytes));
        try {
            MemorySegment destination = output.segment();
            for (long i = 0; i < outputElements; i++) {
                byte mask = readBroadcastMask(conditionSegment, conditionLayout.storageOffset(), conditionDims,
                        conditionStrides, outputDims, i);
                if (mask != 0 && mask != 1) {
                    throw new IllegalArgumentException("where mask values must be exactly 0 or 1; invalid logical index " + i);
                }
                float value = mask == 1
                        ? readBroadcast(selectedSegment, dtype, selectedLayout.storageOffset(), selectedDims,
                                selectedStrides, outputDims, i)
                        : readBroadcast(otherwiseSegment, dtype, otherwiseLayout.storageOffset(), otherwiseDims,
                                otherwiseStrides, outputDims, i);
                if (dtype == DType.F32) {
                    destination.set(ValueLayout.JAVA_FLOAT, Math.multiplyExact(i, Float.BYTES), value);
                } else {
                    short encoded = dtype == DType.F16
                            ? tech.kayys.aljabr.backend.cpu.ops.CpuFloatingPointConversions.toFloat16(value)
                            : tech.kayys.aljabr.backend.cpu.ops.CpuFloatingPointConversions.toBFloat16(value);
                    destination.set(ValueLayout.JAVA_SHORT, Math.multiplyExact(i, Short.BYTES), encoded);
                }
            }
            return out(outputShape, dtype, output);
        } catch (RuntimeException | Error failure) {
            output.release();
            throw failure;
        }
    }

    private static byte readBroadcastMask(
            MemorySegment source, long storageOffset, long[] inputDims, long[] inputStrides,
            long[] outputDims, long outputLinearIndex) {
        long remainder = outputLinearIndex;
        long elementOffset = storageOffset;
        int rankOffset = outputDims.length - inputDims.length;
        for (int axis = outputDims.length - 1; axis >= 0; axis--) {
            long coordinate = remainder % outputDims[axis];
            remainder /= outputDims[axis];
            int inputAxis = axis - rankOffset;
            if (inputAxis >= 0 && inputDims[inputAxis] != 1) {
                elementOffset = Math.addExact(elementOffset,
                        Math.multiplyExact(coordinate, inputStrides[inputAxis]));
            }
        }
        return source.get(ValueLayout.JAVA_BYTE, elementOffset);
    }

    @Override
    public Tensor blend(Tensor alpha, Tensor edited, Tensor original) {
        Objects.requireNonNull(alpha, "alpha");
        Objects.requireNonNull(edited, "edited");
        Objects.requireNonNull(original, "original");
        if (alpha.backend() != this || edited.backend() != this || original.backend() != this) {
            throw new IllegalArgumentException("blend operands must use this CPU backend instance");
        }
        DType dtype = edited.dtype();
        if (dtype != DType.F32 && dtype != DType.F16 && dtype != DType.BF16) {
            throw new UnsupportedOperationException("CPU blend supports F32, F16, and BF16 values only");
        }
        if (alpha.dtype() != dtype || original.dtype() != dtype) {
            throw new IllegalArgumentException("blend alpha, edited, and original tensors must have the same dtype");
        }

        long[] outputDims = TensorOperationValidator.validateBroadcast(alpha.shape(), edited.shape()).outputDimensions();
        outputDims = TensorOperationValidator.validateBroadcast(new Shape(outputDims), original.shape()).outputDimensions();
        Shape outputShape = new Shape(outputDims);
        long outputElements = outputShape.numel();
        if (outputElements == 0) {
            return out(outputShape, dtype, allocateOutput(dtype.memoryFootprintBytes(0)));
        }

        MemorySegment alphaSegment = requireHostSegment(alpha, "blend alpha");
        MemorySegment editedSegment = requireHostSegment(edited, "blend edited input");
        MemorySegment originalSegment = requireHostSegment(original, "blend original input");
        TensorLayout alphaLayout = alpha.layout();
        TensorLayout editedLayout = edited.layout();
        TensorLayout originalLayout = original.layout();
        long[] alphaDims = alpha.shape().dims();
        long[] editedDims = edited.shape().dims();
        long[] originalDims = original.shape().dims();
        long[] alphaStrides = alphaLayout.strides();
        long[] editedStrides = editedLayout.strides();
        long[] originalStrides = originalLayout.strides();
        int elementBytes = dtype == DType.F32 ? Float.BYTES : Short.BYTES;

        HostAccessibleStorage output = allocateOutput(Math.multiplyExact(outputElements, elementBytes));
        try {
            MemorySegment destination = output.segment();
            for (long i = 0; i < outputElements; i++) {
                float weight = readBroadcast(alphaSegment, dtype, alphaLayout.storageOffset(), alphaDims,
                        alphaStrides, outputDims, i);
                if (!Float.isFinite(weight) || weight < 0.0f || weight > 1.0f) {
                    throw new IllegalArgumentException(
                            "blend alpha values must be finite and within [0, 1]; invalid logical index " + i);
                }
                float editedValue = readBroadcast(editedSegment, dtype, editedLayout.storageOffset(), editedDims,
                        editedStrides, outputDims, i);
                float originalValue = readBroadcast(originalSegment, dtype, originalLayout.storageOffset(),
                        originalDims, originalStrides, outputDims, i);
                // All arithmetic is performed in F32; only the final result is rounded to the input dtype.
                float blended = weight * editedValue + (1.0f - weight) * originalValue;
                if (dtype == DType.F32) {
                    destination.set(ValueLayout.JAVA_FLOAT, Math.multiplyExact(i, Float.BYTES), blended);
                } else {
                    short encoded = dtype == DType.F16
                            ? tech.kayys.aljabr.backend.cpu.ops.CpuFloatingPointConversions.toFloat16(blended)
                            : tech.kayys.aljabr.backend.cpu.ops.CpuFloatingPointConversions.toBFloat16(blended);
                    destination.set(ValueLayout.JAVA_SHORT, Math.multiplyExact(i, Short.BYTES), encoded);
                }
            }
            return out(outputShape, dtype, output);
        } catch (RuntimeException | Error failure) {
            output.release();
            throw failure;
        }
    }

    private static MemorySegment requireHostSegment(Tensor tensor, String operation) {
        if (!(tensor.storage() instanceof HostAccessibleStorage hostStorage)) {
            throw new UnsupportedOperationException(operation + " requires host-accessible CPU storage");
        }
        return Objects.requireNonNull(hostStorage.segment(),
                "HostAccessibleStorage.segment() must not return null");
    }

    private static float readBroadcast(
            MemorySegment source,
            DType dtype,
            long storageOffset,
            long[] inputDims,
            long[] inputStrides,
            long[] outputDims,
            long outputLinearIndex) {
        long remainder = outputLinearIndex;
        long elementOffset = storageOffset;
        int rankOffset = outputDims.length - inputDims.length;
        for (int axis = outputDims.length - 1; axis >= 0; axis--) {
            long coordinate = remainder % outputDims[axis];
            remainder /= outputDims[axis];
            int inputAxis = axis - rankOffset;
            if (inputAxis >= 0 && inputDims[inputAxis] != 1) {
                elementOffset = Math.addExact(elementOffset,
                        Math.multiplyExact(coordinate, inputStrides[inputAxis]));
            }
        }
        if (dtype == DType.F32) {
            return source.get(ValueLayout.JAVA_FLOAT, Math.multiplyExact(elementOffset, Float.BYTES));
        }
        short encoded = source.get(ValueLayout.JAVA_SHORT, Math.multiplyExact(elementOffset, Short.BYTES));
        return dtype == DType.F16
                ? tech.kayys.aljabr.backend.cpu.ops.CpuFloatingPointConversions.fromFloat16(encoded)
                : tech.kayys.aljabr.backend.cpu.ops.CpuFloatingPointConversions.fromBFloat16(encoded);
    }

    @Override
    public Tensor add(Tensor a, Tensor b) {
        if (!a.shape().equals(b.shape()))
            return broadcastOp(a, b, 0);
        Shape s = a.shape();
        long n = s.numel();
        HostAccessibleStorage o = allocateOutput(n * 4);
        CpuTensorLayoutAccess.binary(a, b, o.segment(), n, CpuOps::add, (x, y) -> x + y);
        return out(s, o);
    }

    @Override
    public Tensor sub(Tensor a, Tensor b) {
        if (!a.shape().equals(b.shape()))
            return broadcastOp(a, b, 3);
        Shape s = a.shape();
        long n = s.numel();
        HostAccessibleStorage o = allocateOutput(n * 4);
        CpuTensorLayoutAccess.binary(a, b, o.segment(), n, CpuOps::sub, (x, y) -> x - y);
        return out(s, o);
    }

    @Override
    public Tensor mul(Tensor a, float scalar) {
        Shape s = a.shape();
        long n = s.numel();
        HostAccessibleStorage o = allocateOutput(n * 4);
        CpuTensorLayoutAccess.unary(a, o.segment(), n, (src, dst, count) -> CpuOps.mulScalar(src, scalar, dst, count), x -> x * scalar);
        return out(s, o);
    }

    @Override
    public Tensor mul(Tensor a, Tensor b) {
        if (!a.shape().equals(b.shape()))
            return broadcastOp(a, b, 1);
        Shape s = a.shape();
        long n = s.numel();
        HostAccessibleStorage o = allocateOutput(n * 4);
        CpuTensorLayoutAccess.binary(a, b, o.segment(), n, CpuOps::mul, (x, y) -> x * y);
        return out(s, o);
    }

    @Override
    public Tensor div(Tensor a, float scalar) {
        return mul(a, 1.0f / scalar);
    }

    @Override
    public Tensor div(Tensor a, Tensor b) {
        if (!a.shape().equals(b.shape()))
            return broadcastOp(a, b, 2);
        Shape s = a.shape();
        long n = s.numel();
        HostAccessibleStorage o = allocateOutput(n * 4);
        CpuTensorLayoutAccess.binary(a, b, o.segment(), n, CpuOps::div, (x, y) -> x / y);
        return out(s, o);
    }

    private Tensor broadcastOp(Tensor a, Tensor b, int op) {
        // Simple naive broadcasting for CPU fallback
        TensorOperationValidator.BroadcastPlan plan =
                TensorOperationValidator.validateBroadcast(a.shape(), b.shape());
        long[] shapeA = a.shape().dims();
        long[] shapeB = b.shape().dims();
        long[] outDims = plan.outputDimensions();
        int maxRank = outDims.length;
        long[] stridesA = new long[maxRank];
        long[] stridesB = new long[maxRank];
        long numel = plan.outputElements();

        long sa = 1, sb = 1;
        for (int i = 0; i < maxRank; i++) {
            int aIdx = shapeA.length - 1 - i;
            int bIdx = shapeB.length - 1 - i;
            long dimA = aIdx >= 0 ? shapeA[aIdx] : 1;
            long dimB = bIdx >= 0 ? shapeB[bIdx] : 1;
            stridesA[maxRank - 1 - i] = dimA == 1 ? 0 : sa;
            stridesB[maxRank - 1 - i] = dimB == 1 ? 0 : sb;
            if (aIdx >= 0)
                sa *= shapeA[aIdx];
            if (bIdx >= 0)
                sb *= shapeB[bIdx];
        }

        CpuTensorLayoutAccess.requireF32(a);
        CpuTensorLayoutAccess.requireF32(b);
        HostAccessibleStorage o = allocateOutput(Math.multiplyExact(numel, (long) Float.BYTES));
        MemorySegment segA = seg(a);
        MemorySegment segB = seg(b);
        MemorySegment segO = o.segment();
        TensorLayout layoutA = a.layout();
        TensorLayout layoutB = b.layout();

        for (long i = 0; i < numel; i++) {
            long flatA = 0;
            long flatB = 0;
            long remaining = i;
            for (int d = 0; d < maxRank; d++) {
                long div = 1;
                for (int j = d + 1; j < maxRank; j++)
                    div = Math.multiplyExact(div, outDims[j]);
                long idx = remaining / div;
                remaining %= div;
                flatA = Math.addExact(flatA, Math.multiplyExact(idx, stridesA[d]));
                flatB = Math.addExact(flatB, Math.multiplyExact(idx, stridesB[d]));
            }
            float valA = CpuTensorLayoutAccess.readLogical(segA, shapeA, layoutA, flatA);
            float valB = CpuTensorLayoutAccess.readLogical(segB, shapeB, layoutB, flatB);
            float res = switch (op) {
                case 0 -> valA + valB;
                case 1 -> valA * valB;
                case 2 -> valA / valB;
                case 3 -> valA - valB;
                default -> throw new IllegalArgumentException("Unsupported broadcast operation: " + op);
            };
            segO.set(ValueLayout.JAVA_FLOAT, Math.multiplyExact(i, Float.BYTES), res);
        }
        return out(new Shape(outDims), o);
    }

    @Override
    public Tensor addScalar(Tensor a, float scalar) {
        Shape s = a.shape();
        long n = s.numel();
        HostAccessibleStorage o = allocateOutput(n * 4);
        CpuTensorLayoutAccess.unary(a, o.segment(), n, (src, dst, count) -> CpuOps.addScalar(src, scalar, dst, count), x -> x + scalar);
        return out(s, o);
    }

    // ── Matmul ────────────────────────────────────────────────────────────────

    @Override
    public Tensor matmul(Tensor a, Tensor b) {
        long[] shapeA = a.shape().dims();
        long[] shapeB = b.shape().dims();
        if (shapeA.length < 2 || shapeB.length < 2) {
            throw new IllegalArgumentException("matmul requires at least 2D tensors");
        }
        if (a.dtype() != DType.F32 || b.dtype() != DType.F32) {
            throw new UnsupportedOperationException("CPU matmul currently supports F32 tensors only");
        }

        TensorOperationValidator.MatmulPlan plan =
                TensorOperationValidator.validateMatmul(a.shape(), b.shape());
        int batchRankA = shapeA.length - 2;
        int batchRankB = shapeB.length - 2;
        int batchRank = plan.batchDimensions().length;
        int outputRank = batchRank + 2;
        int m = Math.toIntExact(plan.rows());
        int k = Math.toIntExact(plan.inner());
        int n = Math.toIntExact(plan.columns());
        long[] outputBatchDims = plan.batchDimensions();
        long[] outDims = plan.outputDimensions();

        Shape outShape = new Shape(outDims);
        HostAccessibleStorage outBuf = allocateOutput(
                Math.multiplyExact(outShape.numel(), (long) Float.BYTES));
        MemorySegment output = outBuf.segment();
        output.fill((byte) 0);

        TensorLayout layoutA = a.layout();
        TensorLayout layoutB = b.layout();
        long[] stridesA = layoutA.strides();
        long[] stridesB = layoutB.strides();
        long batchCount = 1;
        for (long dimension : outputBatchDims) {
            batchCount = Math.multiplyExact(batchCount, dimension);
        }
        long outputMatrixBytes = Math.multiplyExact(Math.multiplyExact((long) m, n), Float.BYTES);
        MemorySegment left = seg(a);
        MemorySegment right = seg(b);

        for (long batch = 0; batch < batchCount; batch++) {
            long remaining = batch;
            long leftElementOffset = layoutA.storageOffset();
            long rightElementOffset = layoutB.storageOffset();
            for (int axis = batchRank - 1; axis >= 0; axis--) {
                long dimension = outputBatchDims[axis];
                long coordinate = remaining % dimension;
                remaining /= dimension;
                int axisA = axis - (batchRank - batchRankA);
                int axisB = axis - (batchRank - batchRankB);
                if (axisA >= 0 && shapeA[axisA] != 1) {
                    leftElementOffset = Math.addExact(leftElementOffset,
                            Math.multiplyExact(coordinate, stridesA[axisA]));
                }
                if (axisB >= 0 && shapeB[axisB] != 1) {
                    rightElementOffset = Math.addExact(rightElementOffset,
                            Math.multiplyExact(coordinate, stridesB[axisB]));
                }
            }

            MemorySegment leftMatrix = matrixSegment(
                    left, leftElementOffset, m, k,
                    stridesA[batchRankA], stridesA[batchRankA + 1]);
            MemorySegment rightMatrix = matrixSegment(
                    right, rightElementOffset, k, n,
                    stridesB[batchRankB], stridesB[batchRankB + 1]);
            long outputOffset = Math.multiplyExact(batch, outputMatrixBytes);
            MatmulCpu.matmul(leftMatrix, rightMatrix,
                    output.asSlice(outputOffset, outputMatrixBytes), m, n, k);
        }
        return out(outShape, outBuf);
    }

    /** Materializes a matrix view only when its inner matrix layout is not row-major contiguous. */
    private static MemorySegment matrixSegment(
            MemorySegment storage, long baseOffset, int rows, int columns,
            long rowStride, long columnStride) {
        long elements = Math.multiplyExact((long) rows, columns);
        long bytes = Math.multiplyExact(elements, Float.BYTES);
        if (columnStride == 1 && rowStride == columns) {
            return storage.asSlice(Math.multiplyExact(baseOffset, Float.BYTES), bytes);
        }
        float[] packed = new float[Math.toIntExact(elements)];
        for (int row = 0; row < rows; row++) {
            long rowOffset = Math.addExact(baseOffset, Math.multiplyExact((long) row, rowStride));
            for (int column = 0; column < columns; column++) {
                long elementOffset = Math.addExact(rowOffset,
                        Math.multiplyExact((long) column, columnStride));
                packed[row * columns + column] =
                        storage.get(ValueLayout.JAVA_FLOAT, Math.multiplyExact(elementOffset, Float.BYTES));
            }
        }
        return MemorySegment.ofArray(packed);
    }

    /**
     * Creates a storage-sharing shape view while balancing the retained storage
     * reference if tensor construction fails.
     */
    private Tensor shapeView(Tensor input, Shape outputShape, long[] outputStrides) {
        TensorStorage storage = input.storage();
        storage.retain();
        try {
            return new DefaultTensor(
                    outputShape, input.dtype(), input.device(), storage, this,
                    new TensorLayout(outputShape, outputStrides, input.layout().storageOffset()));
        } catch (RuntimeException | Error failure) {
            storage.release();
            throw failure;
        }
    }

    /**
     * Returns output strides when a reshape only inserts or removes singleton
     * dimensions, or {@code null} when the non-singleton dimension sequence
     * changes. Singleton strides are set to one because their coordinate is
     * always zero and therefore cannot affect the addressed storage elements.
     */
    private long[] singletonDimensionReshapeStrides(
            Shape inputShape, long[] inputStrides, Shape outputShape) {
        long[] inputDims = inputShape.dims();
        long[] outputDims = outputShape.dims();
        int inputIndex = 0;
        int outputIndex = 0;
        long[] outputStrides = new long[outputDims.length];

        while (outputIndex < outputDims.length) {
            if (outputDims[outputIndex] == 1) {
                outputStrides[outputIndex++] = 1;
                continue;
            }
            while (inputIndex < inputDims.length && inputDims[inputIndex] == 1) {
                inputIndex++;
            }
            if (inputIndex >= inputDims.length
                    || inputDims[inputIndex] != outputDims[outputIndex]) {
                return null;
            }
            outputStrides[outputIndex++] = inputStrides[inputIndex++];
        }
        while (inputIndex < inputDims.length) {
            if (inputDims[inputIndex++] != 1) {
                return null;
            }
        }
        return outputStrides;
    }

    // ── Shape ops ────────────────────────────────────────────────────────────

    @Override
    public Tensor reshape(Tensor a, long... newShape) {
        Shape outputShape = new Shape(newShape);
        if (outputShape.numel() != a.numel()) {
            throw new IllegalArgumentException(
                    "reshape must preserve the number of elements: input="
                            + a.numel() + ", output=" + outputShape.numel());
        }

        TensorLayout inputLayout = a.layout();
        // Reshaping to the identical logical shape cannot change element
        // order, so preserve even a non-contiguous view and its storage offset.
        if (a.shape().equals(outputShape)) {
            return shapeView(a, outputShape, inputLayout.strides());
        }
        // Inserting or removing singleton dimensions does not change the
        // logical coordinate sequence. Preserve the existing non-singleton
        // strides instead of materializing an otherwise valid strided view.
        if (!a.dtype().isQuantized()) {
            long[] singletonReshapeStrides = singletonDimensionReshapeStrides(
                    a.shape(), inputLayout.strides(), outputShape);
            if (singletonReshapeStrides != null) {
                return shapeView(a, outputShape, singletonReshapeStrides);
            }
        }
        if (!inputLayout.isContiguous()) {
            // Reshape preserves logical row-major order. Materialize only when
            // the source layout cannot be represented by canonical output strides.
            Tensor materialized = contiguous(a);
            try {
                return reshape(materialized, newShape);
            } finally {
                materialized.release();
            }
        }

        // A contiguous tensor may still be a view with a non-zero storage
        // offset. Preserve that offset while assigning the output's canonical
        // row-major strides.
        TensorLayout contiguousOutput = TensorLayout.contiguous(outputShape);
        TensorLayout outputLayout = new TensorLayout(
                outputShape, contiguousOutput.strides(), inputLayout.storageOffset());
        TensorStorage storage = a.storage();
        storage.retain();
        try {
            return new DefaultTensor(
                    outputShape, a.dtype(), a.device(), storage, this, outputLayout);
        } catch (RuntimeException | Error e) {
            storage.release();
            throw e;
        }
    }

    @Override
    public Tensor slice(Tensor a, long[] offsets, long[] sizes) {
        Shape inShape = a.shape();
        int rank = inShape.rank();
        if (rank == 0) {
            throw new IllegalArgumentException("Cannot slice a scalar tensor");
        }
        if (offsets == null || sizes == null || offsets.length != rank || sizes.length != rank) {
            throw new IllegalArgumentException(
                    "Slice offsets and sizes must both have one entry per tensor dimension");
        }
        if (a.dtype().isQuantized()) {
            throw new UnsupportedOperationException(
                    "CPU slice does not yet support block-quantized tensors; actual dtype is " + a.dtype());
        }

        Shape outShape = new Shape(sizes);
        long[] inDims = inShape.dims();
        TensorLayout inputLayout = a.layout();
        long[] inputStrides = inputLayout.strides();
        long outputOffset = inputLayout.storageOffset();
        for (int i = 0; i < rank; i++) {
            if (offsets[i] < 0 || offsets[i] > inDims[i]
                    || sizes[i] > inDims[i] - offsets[i]) {
                throw new IllegalArgumentException(
                        "Slice is outside tensor bounds at dimension " + i
                                + ": offset=" + offsets[i] + ", size=" + sizes[i]
                                + ", dimension=" + inDims[i]);
            }
            outputOffset = Math.addExact(
                    outputOffset, Math.multiplyExact(offsets[i], inputStrides[i]));
        }

        // A slice is a logical sub-view of the input: preserve its physical
        // strides and advance the storage offset by the requested coordinates.
        // This works for contiguous, offset, and already-strided input tensors.
        HostAccessibleStorage storage = hostStorage(a); // Reject device-only storage at the CPU boundary.
        if (outShape.numel() == 0) {
            // Empty views address no elements. Clamp their otherwise-unused
            // offset when multiple dimensions are sliced at their upper bound.
            long storageElements = storage.sizeBytes() / a.dtype().blockByteSize();
            outputOffset = Math.min(outputOffset, storageElements);
        }
        TensorLayout outputLayout = new TensorLayout(outShape, inputStrides, outputOffset);
        storage.retain();
        try {
            return new DefaultTensor(
                    outShape, a.dtype(), a.device(), storage, this, outputLayout);
        } catch (RuntimeException | Error failure) {
            storage.release();
            throw failure;
        }
    }

    @Override
    public List<Tensor> split(Tensor a, int axis, int parts) {
        Objects.requireNonNull(a, "input");
        TensorOperationValidator.SplitPlan plan =
                TensorOperationValidator.validateSplit(a.shape(), axis, parts);
        int normalizedAxis = plan.axis();
        long[] dims = a.shape().dims();
        long chunkSize = plan.chunkSize();
        List<Tensor> result = new ArrayList<>(parts);
        long[] offsets = new long[dims.length];
        long[] sizes = dims.clone();
        sizes[normalizedAxis] = chunkSize;
        try {
            for (int p = 0; p < parts; p++) {
                offsets[normalizedAxis] = Math.multiplyExact((long) p, chunkSize);
                result.add(slice(a, offsets.clone(), sizes.clone()));
            }
            return result;
        } catch (RuntimeException | Error failure) {
            for (Tensor tensor : result) {
                tensor.close();
            }
            throw failure;
        }
    }

    @Override
    public Tensor indexSelect(Tensor input, int axis, Tensor indices) {
        return indexSelectExecution.indexSelect(input, axis, indices);
    }

    @Override
    public Tensor indexAdd(Tensor input, int axis, Tensor indices, Tensor source) {
        return indexAddExecution.indexAdd(input, axis, indices, source);
    }

    @Override
    public Tensor flatten(Tensor a) {
        Objects.requireNonNull(a, "input");
        Shape outputShape = TensorOperationValidator.validateFlatten(a.shape());

        // Flattening is a view when all non-singleton dimensions form one
        // constant-stride logical sequence. This includes gapped storage
        // (for example [2, 3] with strides [6, 2]) but excludes transposes
        // and layouts whose row boundaries introduce a different stride.
        if (!a.dtype().isQuantized() && a.numel() > 1) {
            long[] dimensions = a.shape().dims();
            long[] strides = a.layout().strides();
            long flattenedStride = -1L;
            long innerElements = 1L;
            boolean viewCompatible = true;
            for (int axis = dimensions.length - 1; axis >= 0; axis--) {
                if (dimensions[axis] <= 1) {
                    continue;
                }
                if (flattenedStride < 0) {
                    flattenedStride = strides[axis];
                } else if (strides[axis]
                        != Math.multiplyExact(flattenedStride, innerElements)) {
                    viewCompatible = false;
                    break;
                }
                innerElements = Math.multiplyExact(innerElements, dimensions[axis]);
            }
            if (viewCompatible && flattenedStride >= 0) {
                return shapeView(a, outputShape, new long[] {flattenedStride});
            }
        }
        return reshape(a, outputShape.dims());
    }

    @Override
    public Tensor unsqueeze(Tensor a, int dim) {
        Objects.requireNonNull(a, "input");
        TensorOperationValidator.UnsqueezePlan plan =
                TensorOperationValidator.validateUnsqueeze(a.shape(), dim);
        if (a.dtype().isQuantized()) {
            return reshape(a, plan.outputShape().dims());
        }

        int axis = plan.axis();
        long[] inputStrides = a.layout().strides();
        long[] outputStrides = new long[inputStrides.length + 1];
        System.arraycopy(inputStrides, 0, outputStrides, 0, axis);
        outputStrides[axis] = axis == inputStrides.length
                ? 1L
                : Math.multiplyExact(inputStrides[axis], a.shape().dim(axis));
        System.arraycopy(inputStrides, axis, outputStrides, axis + 1,
                inputStrides.length - axis);
        return shapeView(a, plan.outputShape(), outputStrides);
    }

    @Override
    public Tensor squeeze(Tensor a) {
        Objects.requireNonNull(a, "input");
        Shape outputShape = TensorOperationValidator.validateSqueeze(a.shape());
        if (a.dtype().isQuantized()) {
            return reshape(a, outputShape.dims());
        }

        long[] inputDimensions = a.shape().dims();
        long[] inputStrides = a.layout().strides();
        long[] outputStrides = new long[outputShape.rank()];
        int outputAxis = 0;
        for (int axis = 0; axis < inputDimensions.length; axis++) {
            if (inputDimensions[axis] != 1) {
                outputStrides[outputAxis++] = inputStrides[axis];
            }
        }
        // The tensor API represents scalar/all-singleton squeeze results as
        // a one-element vector; its sole stride is immaterial to addressing.
        if (outputAxis == 0) {
            outputStrides[0] = 1L;
        }
        return shapeView(a, outputShape, outputStrides);
    }

    @Override
    public Tensor transpose(Tensor a) {
        Objects.requireNonNull(a, "input");
        TensorOperationValidator.TransposePlan plan =
                TensorOperationValidator.validateTranspose(a.shape());
        return transpose(a, plan.axis0(), plan.axis1());
    }

    @Override
    public Tensor transpose(Tensor a, int d0, int d1) {
        Objects.requireNonNull(a, "input");
        TensorOperationValidator.TransposePlan plan =
                TensorOperationValidator.validateTranspose(a.shape(), d0, d1);
        d0 = plan.axis0();
        d1 = plan.axis1();
        if (a.dtype().isQuantized()) {
            throw new UnsupportedOperationException(
                    "CPU transpose does not yet support block-quantized tensors; actual dtype is " + a.dtype());
        }

        // A transpose changes only logical dimension order. Preserve the
        // backing allocation and express the operation through swapped
        // element strides, including any existing storage offset.
        Shape outShape = plan.outputShape();
        TensorLayout inputLayout = a.layout();
        long[] outputStrides = inputLayout.strides();
        long stride = outputStrides[d0];
        outputStrides[d0] = outputStrides[d1];
        outputStrides[d1] = stride;

        TensorStorage storage = a.storage();
        storage.retain();
        try {
            return new DefaultTensor(
                    outShape, a.dtype(), a.device(), storage, this,
                    new TensorLayout(outShape, outputStrides, inputLayout.storageOffset()));
        } catch (RuntimeException | Error failure) {
            storage.release();
            throw failure;
        }
    }

    // ── Activations ───────────────────────────────────────────────────────────

    @Override
    public Tensor relu(Tensor a) {
        Shape s = a.shape();
        long n = s.numel();
        HostAccessibleStorage o = allocateOutput(n * 4);
        CpuTensorLayoutAccess.unary(a, o.segment(), n, CpuOps::relu, x -> Math.max(0f, x));
        return out(s, o);
    }

    @Override
    public Tensor sigmoid(Tensor a) {
        Shape s = a.shape();
        long n = s.numel();
        HostAccessibleStorage o = allocateOutput(n * 4);
        CpuTensorLayoutAccess.unary(a, o.segment(), n, CpuOps::sigmoid, x -> (float) (1d / (1d + Math.exp(-x))));
        return out(s, o);
    }

    @Override
    public Tensor tanh(Tensor a) {
        Shape s = a.shape();
        long n = s.numel();
        HostAccessibleStorage o = allocateOutput(n * 4);
        CpuTensorLayoutAccess.unary(a, o.segment(), n, CpuOps::tanh, x -> (float) Math.tanh(x));
        return out(s, o);
    }

    @Override
    public Tensor log(Tensor a) {
        Shape s = a.shape();
        long n = s.numel();
        HostAccessibleStorage o = allocateOutput(n * 4);
        CpuTensorLayoutAccess.unary(a, o.segment(), n, CpuOps::log, x -> (float) Math.log(x));
        return out(s, o);
    }

    @Override
    public Tensor exp(Tensor a) {
        Shape s = a.shape();
        long n = s.numel();
        HostAccessibleStorage o = allocateOutput(n * 4);
        CpuTensorLayoutAccess.unary(a, o.segment(), n, CpuOps::exp, x -> (float) Math.exp(x));
        return out(s, o);
    }

    @Override
    public Tensor softplus(Tensor a) {
        Shape shape = a.shape();
        long elements = shape.numel();
        HostAccessibleStorage output = allocateOutput(Math.multiplyExact(elements, Float.BYTES));
        CpuTensorLayoutAccess.unary(a, output.segment(), elements,
                (source, destination, count) -> {
                    for (long index = 0; index < count; index++) {
                        float value = source.get(ValueLayout.JAVA_FLOAT, index * Float.BYTES);
                        float result = value > 0.0f
                                ? (float) (value + Math.log1p(Math.exp(-value)))
                                : (float) Math.log1p(Math.exp(value));
                        destination.set(ValueLayout.JAVA_FLOAT, index * Float.BYTES, result);
                    }
                },
                x -> x > 0.0f
                        ? (float) (x + Math.log1p(Math.exp(-x)))
                        : (float) Math.log1p(Math.exp(x)));
        return out(shape, output);
    }

    @Override
    public Tensor sin(Tensor a) {
        Shape s = a.shape();
        long n = s.numel();
        HostAccessibleStorage o = allocateOutput(n * 4);
        CpuTensorLayoutAccess.unary(a, o.segment(), n, CpuOps::sin, x -> (float) Math.sin(x));
        return out(s, o);
    }

    @Override
    public Tensor cos(Tensor a) {
        Shape s = a.shape();
        long n = s.numel();
        HostAccessibleStorage o = allocateOutput(n * 4);
        CpuTensorLayoutAccess.unary(a, o.segment(), n, CpuOps::cos, x -> (float) Math.cos(x));
        return out(s, o);
    }

    @Override
    public Tensor silu(Tensor a) {
        Shape s = a.shape();
        long n = s.numel();
        HostAccessibleStorage o = allocateOutput(n * 4);
        CpuTensorLayoutAccess.unary(a, o.segment(), n, CpuOps::silu, x -> x / (1f + (float) Math.exp(-x)));
        return out(s, o);
    }

    @Override
    public Tensor gelu(Tensor a) {
        Shape s = a.shape();
        long n = s.numel();
        HostAccessibleStorage o = allocateOutput(n * 4);
        CpuTensorLayoutAccess.unary(a, o.segment(), n, CpuOps::gelu, x -> 0.5f * x * (1f + (float) Math.tanh(0.7978845608f * (x + 0.044715f * x * x * x))));
        return out(s, o);
    }

    // ── Normalization ─────────────────────────────────────────────────────────

    @Override
    public Tensor softmax(Tensor a) {
        return reductionExecution.softmax(a);
    }

    @Override
    public Tensor softmax(Tensor a, int dim) {
        return reductionExecution.softmax(a, dim);
    }

    @Override
    public Tensor logSoftmax(Tensor a, int dim) {
        return reductionExecution.logSoftmax(a, dim);
    }

    // ── Normalization ─────────────────────────────────────────────────────────

    @Override
    public Tensor layerNorm(Tensor input, long[] normalizedShape, Tensor weight, Tensor bias, float eps) {
        return normalizationExecution.layerNorm(input, normalizedShape, weight, bias, eps);
    }

    @Override
    public Tensor rmsNorm(Tensor input, Tensor weight, float eps) {
        return normalizationExecution.rmsNorm(input, weight, eps);
    }

    @Override
    public Tensor applyRoPE(Tensor input, float freqBase, int rotaryDimension,
            boolean isNeox, float positionScale, long[] positionIds) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(positionIds, "positionIds");
        if (input.dtype() != DType.F32) throw new UnsupportedOperationException("CPU RoPE currently supports F32 tensors only");
        if (input.shape().rank() != 4) throw new IllegalArgumentException("RoPE expects [batch, heads, sequence, headDim]");
        if (!Float.isFinite(freqBase) || freqBase <= 1f
                || !Float.isFinite(positionScale) || positionScale <= 0f) {
            throw new IllegalArgumentException("Invalid RoPE frequency base or position scale");
        }
        long batch=input.shape().dim(0), heads=input.shape().dim(1), sequence=input.shape().dim(2);
        int headDim=Math.toIntExact(input.shape().dim(3));
        if (positionIds.length != Math.multiplyExact(batch, sequence)) {
            throw new IllegalArgumentException("positionIds length must equal batch * sequence");
        }
        if (batch<=0 || heads<=0 || sequence<=0 || rotaryDimension<=0
                || (rotaryDimension&1)!=0 || rotaryDimension>headDim) {
            throw new IllegalArgumentException("rotaryDimension must be positive, even, and <= headDim");
        }
        for (long position : positionIds) if (position < 0) {
            throw new IllegalArgumentException("position IDs must be non-negative");
        }
        long elements=input.numel();
        long byteSize=Math.multiplyExact(elements, Float.BYTES);
        HostAccessibleStorage output=allocateOutput(byteSize);
        MemorySegment source=seg(input), destination=output.segment();
        copyLogicalToContiguous(input, source, destination);
        int half=rotaryDimension/2, sequenceInt=Math.toIntExact(sequence);
        for(long b=0;b<batch;b++) for(long h=0;h<heads;h++) for(int s=0;s<sequenceInt;s++) {
            double pos=positionIds[Math.toIntExact(b)*sequenceInt+s]/positionScale;
            long row=((b*heads+h)*sequence+s)*headDim;
            for(int pair=0;pair<half;pair++) {
                double angle=pos*Math.pow(freqBase,-2.0*pair/rotaryDimension);
                float cos=(float)Math.cos(angle), sin=(float)Math.sin(angle);
                int first=isNeox?pair:pair*2, second=isNeox?pair+half:pair*2+1;
                long fo=(row+first)*Float.BYTES, so=(row+second)*Float.BYTES;
                float x=CpuTensorLayoutAccess.readLogical(source, input.shape().dims(), input.layout(), row + first), y=CpuTensorLayoutAccess.readLogical(source, input.shape().dims(), input.layout(), row + second);
                destination.set(ValueLayout.JAVA_FLOAT,fo,x*cos-y*sin);
                destination.set(ValueLayout.JAVA_FLOAT,so,x*sin+y*cos);
            }
        }
        return out(input.shape(),output);
    }

    @Override
    public Tensor applyRoPE(Tensor input, int posOffset, float freqBase,
            int rotaryDimension, boolean isNeox, float positionScale) {
        Objects.requireNonNull(input, "input");
        if (input.dtype() != DType.F32) throw new UnsupportedOperationException("CPU RoPE currently supports F32 tensors only");
        if (input.shape().rank() != 4) throw new IllegalArgumentException("RoPE expects [batch, heads, sequence, headDim]");
        if (posOffset < 0 || !Float.isFinite(freqBase) || freqBase <= 1f
                || !Float.isFinite(positionScale) || positionScale <= 0f) {
            throw new IllegalArgumentException("Invalid RoPE offset, frequency base, or position scale");
        }
        long batch=input.shape().dim(0), heads=input.shape().dim(1), sequence=input.shape().dim(2);
        int headDim=Math.toIntExact(input.shape().dim(3));
        if (batch<=0 || heads<=0 || sequence<=0 || rotaryDimension<=0
                || (rotaryDimension&1)!=0 || rotaryDimension>headDim) {
            throw new IllegalArgumentException("rotaryDimension must be positive, even, and <= headDim");
        }
        long elements=input.numel();
        HostAccessibleStorage output=allocateOutput(Math.multiplyExact(elements, Float.BYTES));
        MemorySegment source=seg(input), destination=output.segment();
        copyLogicalToContiguous(input, source, destination);
        int half=rotaryDimension/2;
        for(long b=0;b<batch;b++) for(long h=0;h<heads;h++) for(long s=0;s<sequence;s++) {
            double pos=(posOffset+s)/positionScale;
            long row=((b*heads+h)*sequence+s)*headDim;
            for(int pair=0;pair<half;pair++) {
                double angle=pos*Math.pow(freqBase,-2.0*pair/rotaryDimension);
                float cos=(float)Math.cos(angle), sin=(float)Math.sin(angle);
                int first=isNeox?pair:pair*2, second=isNeox?pair+half:pair*2+1;
                long fo=(row+first)*Float.BYTES, so=(row+second)*Float.BYTES;
                float x=CpuTensorLayoutAccess.readLogical(source, input.shape().dims(), input.layout(), row + first), y=CpuTensorLayoutAccess.readLogical(source, input.shape().dims(), input.layout(), row + second);
                destination.set(ValueLayout.JAVA_FLOAT,fo,x*cos-y*sin);
                destination.set(ValueLayout.JAVA_FLOAT,so,x*sin+y*cos);
            }
        }
        return out(input.shape(),output);
    }

    @Override
    public Tensor applyRoPE(Tensor input, int posOffset, float freqBase, boolean isNeox) {
        Objects.requireNonNull(input, "input");
        if (input.backend() != this) {
            throw new IllegalArgumentException("RoPE input must belong to this CPU backend instance");
        }
        if (input.dtype() != DType.F32) {
            throw new UnsupportedOperationException("CPU RoPE currently supports F32 tensors only");
        }
        if (input.shape().rank() != 4) {
            throw new IllegalArgumentException("RoPE expects [batch, heads, sequence, headDim]");
        }
        if (posOffset < 0 || !Float.isFinite(freqBase) || freqBase <= 1.0f) {
            throw new IllegalArgumentException("posOffset must be non-negative and freqBase must be finite and > 1");
        }

        long batch = input.shape().dim(0);
        long heads = input.shape().dim(1);
        long sequence = input.shape().dim(2);
        int headDim = Math.toIntExact(input.shape().dim(3));
        if (batch <= 0 || heads <= 0 || sequence <= 0 || headDim <= 0 || (headDim & 1) != 0) {
            throw new IllegalArgumentException("RoPE requires positive dimensions and an even headDim");
        }

        long elements = input.numel();
        HostAccessibleStorage output = allocateOutput(Math.multiplyExact(elements, Float.BYTES));
        MemorySegment source = seg(input);
        MemorySegment destination = output.segment();
        copyLogicalToContiguous(input, source, destination);

        int halfDim = headDim / 2;
        for (long b = 0; b < batch; b++) {
            for (long h = 0; h < heads; h++) {
                for (long s = 0; s < sequence; s++) {
                    long position = Math.addExact(posOffset, s);
                    long row = ((b * heads + h) * sequence + s) * headDim;
                    for (int pair = 0; pair < halfDim; pair++) {
                        double exponent = -2.0 * pair / headDim;
                        double angle = position * Math.pow(freqBase, exponent);
                        float cos = (float) Math.cos(angle);
                        float sin = (float) Math.sin(angle);
                        int first = isNeox ? pair : pair * 2;
                        int second = isNeox ? pair + halfDim : pair * 2 + 1;
                        long firstOffset = (row + first) * Float.BYTES;
                        long secondOffset = (row + second) * Float.BYTES;
                        float x = CpuTensorLayoutAccess.readLogical(source, input.shape().dims(), input.layout(), row + first);
                        float y = CpuTensorLayoutAccess.readLogical(source, input.shape().dims(), input.layout(), row + second);
                        destination.set(ValueLayout.JAVA_FLOAT, firstOffset, x * cos - y * sin);
                        destination.set(ValueLayout.JAVA_FLOAT, secondOffset, x * sin + y * cos);
                    }
                }
            }
        }
        return out(input.shape(), output);
    }

    @Override
    public Tensor batchNorm(Tensor input, Tensor weight, Tensor bias,
            Tensor runningMean, Tensor runningVar,
            boolean training, float momentum, float eps) {
        return normalizationExecution.batchNorm(
                input, weight, bias, runningMean, runningVar, training, momentum, eps);
    }

    private static void copyLogicalToContiguous(
            Tensor input, MemorySegment source, MemorySegment destination) {
        long[] dimensions = input.shape().dims();
        TensorLayout layout = input.layout();
        for (long index = 0; index < input.numel(); index++) {
            float value = CpuTensorLayoutAccess.readLogical(source, dimensions, layout, index);
            destination.set(ValueLayout.JAVA_FLOAT, Math.multiplyExact(index, Float.BYTES), value);
        }
    }



    // ── Reductions ────────────────────────────────────────────────────────────

    @Override
    public Tensor sum(Tensor a) {
        return reductionExecution.sum(a);
    }

    @Override
    public Tensor sum(Tensor a, int dim, boolean keepDim) {
        return reductionExecution.sum(a, dim, keepDim);
    }

    @Override
    public Tensor mean(Tensor a) {
        return reductionExecution.mean(a);
    }

    @Override
    public Tensor mean(Tensor a, int dim, boolean keepDim) {
        return reductionExecution.mean(a, dim, keepDim);
    }

    @Override
    public Tensor max(Tensor a) {
        return reductionExecution.max(a);
    }

    @Override
    public Tensor max(Tensor a, int dim, boolean keepDim) {
        return reductionExecution.max(a, dim, keepDim);
    }

    @Override
    public ComputeBackend.MaxReductionResult maxWithIndex(Tensor a) {
        return reductionExecution.maxWithIndex(a);
    }

    @Override
    public ComputeBackend.AxisMaxReductionResult maxWithIndex(Tensor a, int dim, boolean keepDim) {
        return reductionExecution.maxWithIndex(a, dim, keepDim);
    }

    // ── Math ─────────────────────────────────────────────────────────────────

    @Override
    public Tensor pow(Tensor a, float exponent) {
        CpuTensorLayoutAccess.requireF32(a);
        Shape shape = a.shape();
        long elements = shape.numel();
        HostAccessibleStorage output = allocateOutput(Math.multiplyExact(elements, Float.BYTES));
        MemorySegment destination = output.segment();
        CpuTensorLayoutAccess.unary(a, destination, elements,
                (src, dst, count) -> {
                    for (long index = 0; index < count; index++) {
                        CpuOps.setF(dst, index, (float) Math.pow(CpuOps.getF(src, index), exponent));
                    }
                },
                value -> (float) Math.pow(value, exponent));
        return out(shape, output);
    }

    @Override
    public Tensor sign(Tensor a) {
        CpuTensorLayoutAccess.requireF32(a);
        Shape shape = a.shape();
        long elements = shape.numel();
        HostAccessibleStorage output = allocateOutput(Math.multiplyExact(elements, Float.BYTES));
        CpuTensorLayoutAccess.unary(a, output.segment(), elements,
                (src, dst, count) -> {
                    for (long index = 0; index < count; index++) {
                        CpuOps.setF(dst, index, Math.signum(CpuOps.getF(src, index)));
                    }
                },
                Math::signum);
        return out(shape, output);
    }

    @Override
    public Tensor abs(Tensor a) {
        CpuTensorLayoutAccess.requireF32(a);
        Shape shape = a.shape();
        long elements = shape.numel();
        HostAccessibleStorage output = allocateOutput(Math.multiplyExact(elements, Float.BYTES));
        CpuTensorLayoutAccess.unary(a, output.segment(), elements,
                (src, dst, count) -> {
                    for (long index = 0; index < count; index++) {
                        CpuOps.setF(dst, index, Math.abs(CpuOps.getF(src, index)));
                    }
                },
                Math::abs);
        return out(shape, output);
    }

    @Override
    public Tensor sqrt(Tensor a) {
        CpuTensorLayoutAccess.requireF32(a);
        Shape shape = a.shape();
        long elements = shape.numel();
        HostAccessibleStorage output = allocateOutput(Math.multiplyExact(elements, Float.BYTES));
        CpuTensorLayoutAccess.unary(a, output.segment(), elements,
                (src, dst, count) -> {
                    for (long index = 0; index < count; index++) {
                        CpuOps.setF(dst, index, (float) Math.sqrt(CpuOps.getF(src, index)));
                    }
                },
                value -> (float) Math.sqrt(value));
        return out(shape, output);
    }

    @Override
    public Tensor zerosLike(Tensor a) {
        Shape s = a.shape();
        HostAccessibleStorage o = allocateOutput(s.numel() * 4);
        o.segment().fill((byte) 0);
        return out(s, o);
    }

    @Override
    public Tensor cast(Tensor a, DType dtype) {
        if (a.dtype() == dtype)
            return a;

        long n = a.numel();
        HostAccessibleStorage outBuf = allocateOutput(dtype.memoryFootprintBytes(n));

        if (a.dtype() == DType.F32 && dtype == DType.Q8_0) {
            tech.kayys.aljabr.backend.cpu.ops.QuantizeOps.quantizeQ8_0(seg(a), outBuf.segment(), n);
        } else if (a.dtype() == DType.F32 && dtype == DType.Q4_0) {
            tech.kayys.aljabr.backend.cpu.ops.QuantizeOps.quantizeQ4_0(seg(a), outBuf.segment(), n);
        } else if (a.dtype() == DType.Q8_0 && dtype == DType.F32) {
            tech.kayys.aljabr.backend.cpu.ops.DequantizeOps.dequantizeQ8_0(seg(a), outBuf.segment(), n);
        } else if (a.dtype() == DType.Q4_0 && dtype == DType.F32) {
            tech.kayys.aljabr.backend.cpu.ops.DequantizeOps.dequantizeQ4_0(seg(a), outBuf.segment(), n);
        } else if (a.dtype() == DType.I32 && dtype == DType.F32) {
            MemorySegment source = seg(a);
            MemorySegment destination = outBuf.segment();
            long[] dimensions = a.shape().dims();
            TensorLayout layout = a.layout();
            for (long index = 0; index < n; index++) {
                long elementOffset = CpuTensorLayoutAccess.logicalElementOffset(
                        dimensions, layout, index);
                int value = source.get(ValueLayout.JAVA_INT,
                        Math.multiplyExact(elementOffset, Integer.BYTES));
                destination.set(ValueLayout.JAVA_FLOAT,
                        Math.multiplyExact(index, Float.BYTES), value);
            }
        } else if (a.dtype() == DType.F32 && (dtype == DType.F16 || dtype == DType.BF16)) {
            MemorySegment source = seg(a);
            MemorySegment destination = outBuf.segment();
            long[] dimensions = a.shape().dims();
            TensorLayout layout = a.layout();
            for (long index = 0; index < n; index++) {
                long elementOffset = CpuTensorLayoutAccess.logicalElementOffset(
                        dimensions, layout, index);
                float value = source.get(ValueLayout.JAVA_FLOAT,
                        Math.multiplyExact(elementOffset, Float.BYTES));
                short encoded = dtype == DType.F16
                        ? tech.kayys.aljabr.backend.cpu.ops.CpuFloatingPointConversions.toFloat16(value)
                        : tech.kayys.aljabr.backend.cpu.ops.CpuFloatingPointConversions.toBFloat16(value);
                destination.set(ValueLayout.JAVA_SHORT,
                        Math.multiplyExact(index, Short.BYTES), encoded);
            }
        } else if ((a.dtype() == DType.F16 || a.dtype() == DType.BF16) && dtype == DType.F32) {
            MemorySegment source = seg(a);
            MemorySegment destination = outBuf.segment();
            long[] dimensions = a.shape().dims();
            TensorLayout layout = a.layout();
            for (long index = 0; index < n; index++) {
                long elementOffset = CpuTensorLayoutAccess.logicalElementOffset(
                        dimensions, layout, index);
                short encoded = source.get(ValueLayout.JAVA_SHORT,
                        Math.multiplyExact(elementOffset, Short.BYTES));
                float value = a.dtype() == DType.F16
                        ? tech.kayys.aljabr.backend.cpu.ops.CpuFloatingPointConversions.fromFloat16(encoded)
                        : tech.kayys.aljabr.backend.cpu.ops.CpuFloatingPointConversions.fromBFloat16(encoded);
                destination.set(ValueLayout.JAVA_FLOAT,
                        Math.multiplyExact(index, Float.BYTES), value);
            }
        } else {
            outBuf.release();
            throw new UnsupportedOperationException("cast from " + a.dtype() + " to " + dtype + " not supported yet");
        }

        return new DefaultTensor(a.shape(), dtype, a.device(), outBuf, this);
    }

    @Override
    public Tensor to(Tensor a, DeviceType device) {
        if (a.device() == device)
            return a;
        throw new UnsupportedOperationException("Cross-device copy not supported in CpuBackend");
    }

    // ── Dropout ──────────────────────────────────────────────────────────────

    @Override
    public Tensor dropout(Tensor input, float p, boolean training) {
        if (!training || p == 0f)
            return input;
        Shape s = input.shape();
        long n = s.numel();
        CpuTensorLayoutAccess.requireF32(input);
        HostAccessibleStorage o = allocateOutput(Math.multiplyExact(n, Float.BYTES));
        MemorySegment source = seg(input);
        MemorySegment destination = o.segment();
        TensorLayout layout = input.layout();
        if (layout.isContiguous() && layout.storageOffset() == 0) {
            CpuOps.dropout(source, destination, n, p, ThreadLocalRandom.current().nextLong());
        } else {
            long state = ThreadLocalRandom.current().nextLong();
            state = state ^ (state << 13) | 1L;
            float scale = 1.0f / (1.0f - p);
            long[] dimensions = input.shape().dims();
            for (long index = 0; index < n; index++) {
                state ^= state >>> 12;
                state ^= state << 25;
                state ^= state >>> 27;
                float random = (float) ((state * 0x2545F4914F6CDD1DL) >>> 32) / 0xFFFFFFFFL;
                float value = CpuTensorLayoutAccess.readLogical(source, dimensions, layout, index);
                destination.set(ValueLayout.JAVA_FLOAT, Math.multiplyExact(index, Float.BYTES),
                        random < p ? 0f : value * scale);
            }
        }
        return out(s, o);
    }

    // ── Loss ─────────────────────────────────────────────────────────────────

    @Override
    public Tensor crossEntropy(Tensor pred, Tensor target) {
        // pred: [N, C] log-probabilities (after log_softmax); target: [N] class indices (I32)
        Objects.requireNonNull(pred, "pred");
        Objects.requireNonNull(target, "target");
        if (pred.dtype() != DType.F32 || target.dtype() != DType.I32) {
            throw new UnsupportedOperationException("crossEntropy requires F32 predictions and I32 class indices");
        }
        if (pred.shape().rank() != 2 || target.shape().rank() != 1) {
            throw new IllegalArgumentException("crossEntropy requires predictions [N, C] and targets [N]");
        }
        long batchSize = pred.shape().dim(0);
        long numClasses = pred.shape().dim(1);
        if (batchSize <= 0 || numClasses <= 0 || target.shape().dim(0) != batchSize) {
            throw new IllegalArgumentException("crossEntropy requires non-empty [N, C] predictions and matching [N] targets");
        }
        MemorySegment sp = seg(pred);
        MemorySegment st = seg(target);
        float loss = 0f;
        for (long i = 0; i < batchSize; i++) {
            long targetOffset = CpuTensorLayoutAccess.logicalElementOffset(
                    target.shape().dims(), target.layout(), i);
            int classIdx = st.get(ValueLayout.JAVA_INT,
                    Math.multiplyExact(targetOffset, Integer.BYTES));
            if (classIdx < 0 || classIdx >= numClasses) {
                throw new IllegalArgumentException(
                        "crossEntropy target class index " + classIdx + " is outside [0, " + numClasses + ")");
            }
            loss -= CpuTensorLayoutAccess.readLogical(sp, pred.shape().dims(), pred.layout(),
                    i * numClasses + classIdx);
        }
        loss /= batchSize;
        HostAccessibleStorage o = allocateOutput(Float.BYTES);
        o.segment().set(ValueLayout.JAVA_FLOAT, 0, loss);
        return out(new Shape(1), o);
    }

    @Override
    public Tensor binaryCrossEntropy(Tensor pred, Tensor target) {
        // pred: predicted probabilities; target: same-shaped binary labels in {0,1}
        Objects.requireNonNull(pred, "pred");
        Objects.requireNonNull(target, "target");
        if (pred.dtype() != DType.F32 || target.dtype() != DType.F32) {
            throw new UnsupportedOperationException("binaryCrossEntropy requires F32 predictions and targets");
        }
        if (pred.shape().rank() == 0 || !sameShape(pred.shape(), target.shape())) {
            throw new IllegalArgumentException("binaryCrossEntropy requires non-scalar predictions and matching target shape");
        }
        long n = pred.numel();
        if (n <= 0) {
            throw new IllegalArgumentException("binaryCrossEntropy requires non-empty tensors");
        }
        MemorySegment sp = seg(pred);
        MemorySegment st = seg(target);
        float loss = 0f;
        for (long i = 0; i < n; i++) {
            float p = Math.max(1e-7f, Math.min(1 - 1e-7f,
                    CpuTensorLayoutAccess.readLogical(sp, pred.shape().dims(), pred.layout(), i)));
            float t = CpuTensorLayoutAccess.readLogical(st, target.shape().dims(), target.layout(), i);
            if (!Float.isFinite(t) || (t != 0f && t != 1f)) {
                throw new IllegalArgumentException("binaryCrossEntropy targets must contain only finite 0 or 1 labels");
            }
            loss -= t * (float) Math.log(p) + (1 - t) * (float) Math.log(1 - p);
        }
        loss /= n;
        HostAccessibleStorage o = allocateOutput(Float.BYTES);
        o.segment().set(ValueLayout.JAVA_FLOAT, 0, loss);
        return out(new Shape(1), o);
    }

    private static boolean sameShape(Shape left, Shape right) {
        if (left.rank() != right.rank()) {
            return false;
        }
        for (int i = 0; i < left.rank(); i++) {
            if (left.dim(i) != right.dim(i)) {
                return false;
            }
        }
        return true;
    }

    // ── Attention ─────────────────────────────────────────────────────────────

    @Override
    public Tensor attention(Tensor Q, Tensor K, Tensor V) {
        return attentionExecution.attention(Q, K, V);
    }

    @Override
    public Tensor attention(Tensor Q, Tensor K, Tensor V, Tensor additiveMask, boolean causal) {
        return attentionExecution.attention(Q, K, V, additiveMask, causal);
    }

    @Override
    public Tensor attentionGqa(Tensor Q, Tensor K, Tensor V, Tensor additiveMask, boolean causal) {
        return attentionExecution.attentionGqa(Q, K, V, additiveMask, causal);
    }

    /**
     * Computes one CPU attention query head directly from a session-backed KV cache.
     *
     * <p>Unlike the tensor-based attention overloads, this path reads cache blocks
     * incrementally and does not materialize dense K/V tensors. The cache session
     * remains responsible for committed-prefix visibility and storage lifecycle.</p>
     *
     * @see CpuKVCacheStreamingAttention
     */
    @Override
    public float[] attentionFromCache(
            KVCacheSession session,
            int layer,
            float[] query,
            int queryHeadIndex,
            int queryHeadCount,
            int queryPosition,
            int firstKeyPosition,
            int tokenCount,
            boolean causal) {
        if (closed.get()) {
            throw new IllegalStateException("CPU backend is closed");
        }
        return CpuKVCacheStreamingAttention.compute(
                session, layer, query, queryHeadIndex, queryHeadCount,
                queryPosition, firstKeyPosition, tokenCount, causal);
    }

    // ── Conv / Pool ───────────────────────────────────────────────────────────

    @Override
    public Tensor conv2d(Tensor input, Tensor weight, Tensor bias,
            int stride, int padding, int dilation, int groups) {
        return spatialExecution.conv2d(input, weight, bias, stride, padding, dilation, groups);
    }

    @Override
    public Tensor upsampleNearest2d(Tensor input, int outputH, int outputW) {
        return spatialExecution.upsampleNearest2d(input, outputH, outputW);
    }

    @Override
    public Tensor maxPool2d(Tensor input, int kernelSize, int stride, int padding) {
        return spatialExecution.maxPool2d(input, kernelSize, stride, padding);
    }

    @Override
    public Tensor adaptiveAvgPool2d(Tensor input, int outputH, int outputW) {
        return spatialExecution.adaptiveAvgPool2d(input, outputH, outputW);
    }

    
    // ── Embedding ─────────────────────────────────────────────────────────────

    @Override
    public Tensor embedding(Tensor weight, Tensor input, long paddingIdx) {
        Objects.requireNonNull(weight, "weight");
        Objects.requireNonNull(input, "input");
        CpuTensorLayoutAccess.requireF32(weight);
        if (weight.shape().rank() != 2) {
            throw new IllegalArgumentException("embedding weight must have shape [vocabulary, embedding]");
        }
        if (input.dtype() != DType.I32 && input.dtype() != DType.I8 && input.dtype() != DType.F32) {
            throw new UnsupportedOperationException(
                    "CPU embedding indices must use I32, I8, or F32; actual dtype=" + input.dtype());
        }
        long[] inputDims = input.shape().dims();
        long vocabSize = weight.shape().dim(0);
        long embeddingDim = weight.shape().dim(1);
        if (vocabSize <= 0 || embeddingDim <= 0) {
            throw new IllegalArgumentException("embedding vocabulary and embedding dimensions must be positive");
        }

        long[] outputDims = new long[inputDims.length + 1];
        System.arraycopy(inputDims, 0, outputDims, 0, inputDims.length);
        outputDims[inputDims.length] = embeddingDim;

        long numTokens = input.numel();
        long outputElements = Math.multiplyExact(numTokens, embeddingDim);
        HostAccessibleStorage outBuf = allocateOutput(
                Math.multiplyExact(outputElements, (long) Float.BYTES));
        MemorySegment weightSegment = seg(weight);
        MemorySegment indexSegment = seg(input);
        MemorySegment outputSegment = outBuf.segment();
        TensorLayout weightLayout = weight.layout();
        TensorLayout indexLayout = input.layout();
        long[] weightDims = weight.shape().dims();
        try {
            for (long token = 0; token < numTokens; token++) {
                long indexElementOffset = CpuTensorLayoutAccess.logicalElementOffset(
                        inputDims, indexLayout, token);
                long indexByteOffset = Math.multiplyExact(indexElementOffset,
                        input.dtype().blockByteSize());
                long tokenId = switch (input.dtype()) {
                    case I32 -> indexSegment.get(ValueLayout.JAVA_INT, indexByteOffset);
                    case I8 -> indexSegment.get(ValueLayout.JAVA_BYTE, indexByteOffset);
                    case F32 -> (long) indexSegment.get(ValueLayout.JAVA_FLOAT, indexByteOffset);
                    default -> throw new UnsupportedOperationException("Unsupported embedding index dtype: " + input.dtype());
                };
                long outputOffset = Math.multiplyExact(
                        Math.multiplyExact(token, embeddingDim), (long) Float.BYTES);
                if (tokenId == paddingIdx || tokenId < 0 || tokenId >= vocabSize) {
                    outputSegment.asSlice(outputOffset,
                            Math.multiplyExact(embeddingDim, (long) Float.BYTES)).fill((byte) 0);
                    continue;
                }
                long weightStart = Math.multiplyExact(tokenId, embeddingDim);
                for (long column = 0; column < embeddingDim; column++) {
                    float value = CpuTensorLayoutAccess.readLogical(
                            weightSegment, weightDims, weightLayout,
                            Math.addExact(weightStart, column));
                    outputSegment.set(ValueLayout.JAVA_FLOAT,
                            Math.multiplyExact(Math.addExact(Math.multiplyExact(token, embeddingDim), column),
                                    Float.BYTES), value);
                }
            }
            return new DefaultTensor(new Shape(outputDims), DType.F32, DeviceType.CPU, outBuf, this);
        } catch (RuntimeException | Error failure) {
            outBuf.release();
            throw failure;
        }
    }

    // ── Misc ──────────────────────────────────────────────────────────────────

    @Override
    public Tensor contiguous(Tensor input) {
        Objects.requireNonNull(input, "input must not be null");
        long[] dimensions = input.shape().dims();
        return switch (input.dtype()) {
            case F32 -> TensorFactory.of(input.toFloatArray(), this, dimensions);
            case I32 -> TensorFactory.of(input.toIntArray(), this, dimensions);
            default -> throw new UnsupportedOperationException(
                    "CPU contiguous materialization currently supports F32 and I32; actual dtype="
                            + input.dtype());
        };
    }

    @Override
    public long numel(Tensor a) {
        return a.numel();
    }

    @Override
    public Tensor cat(List<Tensor> tensors, int axis) {
        TensorOperationValidator.CatPlan plan =
                TensorOperationValidator.validateCat(tensors, axis, DiagnosticSink.noop());
        if (plan.first().dtype() != DType.F32) {
            throw new UnsupportedOperationException("CPU cat currently supports F32 tensors only");
        }
        long[] outputDims = plan.outputDimensions();
        int normalizedAxis = plan.axis();
        Tensor first = plan.first();
        int rank = first.shape().rank();
        long outer = 1, inner = 1;
        for (int d = 0; d < normalizedAxis; d++) outer = Math.multiplyExact(outer, first.shape().dim(d));
        for (int d = normalizedAxis + 1; d < rank; d++) inner = Math.multiplyExact(inner, first.shape().dim(d));
        long outputElements = new Shape(outputDims).numel();
        if (outputElements > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("cat result is too large for a Java float[]: " + outputElements);
        }
        float[] output = new float[Math.toIntExact(outputElements)];
        int destination = 0;
        for (Tensor tensor : tensors) {
            CpuTensorLayoutAccess.requireF32(tensor);
        }
        for (long outerIndex = 0; outerIndex < outer; outerIndex++) {
            for (Tensor tensor : tensors) {
                long blockElements = Math.multiplyExact(tensor.shape().dim(normalizedAxis), inner);
                long sourceBase = Math.multiplyExact(outerIndex, blockElements);
                long[] dimensions = tensor.shape().dims();
                TensorLayout layout = tensor.layout();
                MemorySegment source = CpuTensorStorageAccess.segment(tensor);
                for (long element = 0; element < blockElements; element++) {
                    output[destination++] = CpuTensorLayoutAccess.readLogical(
                            source, dimensions, layout, Math.addExact(sourceBase, element));
                }
            }
        }
        return TensorFactory.of(output, this, outputDims);
    }


}
