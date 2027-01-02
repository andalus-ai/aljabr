package tech.kayys.aljabr.backend.metal;

import org.jboss.logging.Logger;
import tech.kayys.aljabr.metal.binding.MetalBinding;
import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.*;
import tech.kayys.aljabr.core.memory.CpuBuffer;
import tech.kayys.aljabr.core.memory.HostAccessibleStorage;
import tech.kayys.aljabr.core.memory.TensorStorage;
import tech.kayys.aljabr.core.memory.TensorAllocator;
import tech.kayys.aljabr.core.memory.TensorAllocationGuarantee;
import tech.kayys.aljabr.core.backend.TensorOutputStorageContract;
import tech.kayys.aljabr.core.tensor.lazy.GraphStructureKey;
import tech.kayys.aljabr.core.tensor.lazy.OpType;
import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.spi.provider.OperationSupport;
import tech.kayys.aljabr.spi.provider.OperationSupportDescriptor;

import java.lang.foreign.MemorySegment;
import java.util.List;
import java.util.Objects;
import java.util.Map;
import java.util.Set;
import java.util.function.Function;
import java.util.function.IntSupplier;
import java.util.function.Supplier;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Metal hardware-accelerated computation backend.
 */
public class MetalComputeBackend implements ComputeBackend {

    /**
     * Re-wraps a short-lived CPU fallback result with this backend identity.
     *
     * <p>The returned tensor adopts the result's existing storage reference;
     * no additional retain is performed because the fallback result is an
     * internal intermediate and must not be released separately.</p>
     */
    private Tensor borrowForCpu(Tensor tensor) {
        if (tensor == null) {
            return null;
        }

        final TensorStorage storage;
        try {
            storage = tensor.storage();
        } catch (UnsupportedOperationException storageNotExposed) {
            // Tensor.contiguous() promises a newly owned tensor with independent
            // storage, so the fallback scope may safely close this materialized copy.
            return tensor.contiguous();
        }

        // Always create an independently owned alias, including when the input
        // already uses cpuFallback. The caller closes this alias, never its input.
        storage.retain();
        try {
            return new DefaultTensor(
                    tensor.shape(), tensor.dtype(), DeviceType.CPU, storage, cpuFallback, tensor.layout());
        } catch (RuntimeException | Error constructionFailure) {
            storage.release();
            throw constructionFailure;
        }
    }

    private Tensor wrap(Tensor cpuRes) {
        Objects.requireNonNull(cpuRes, "CPU fallback result must not be null");
        try {
            TensorStorage storage = Objects.requireNonNull(
                    cpuRes.storage(), "CPU fallback tensor storage must not be null");
            return new DefaultTensor(cpuRes.shape(), cpuRes.dtype(), cpuRes.device(), storage, this, cpuRes.layout());
        } catch (UnsupportedOperationException storageNotExposed) {
            // Preserve support for Tensor implementations that do not expose
            // backing storage through the optional Tensor.storage() capability.
            return cpuRes;
        }
    }

    private java.util.List<Tensor> wrapList(java.util.List<Tensor> list) {
        java.util.List<Tensor> res = new java.util.ArrayList<>(list.size());
        for (Tensor t : list) {
            res.add(wrap(t));
        }
        return res;
    }

    private static final Logger LOG = Logger.getLogger(MetalComputeBackend.class);
    private static final String FORCE_CPU_PROPERTY = "aljabr.kernel.force.cpu";

    private final MetalBinding metalBinding;
    private final CpuBackend cpuFallback;
    private final boolean isNative;
    private final boolean forceCpu;
    private final TensorAllocator hostStagingAllocator;
    private final TensorAllocationGuarantee hostStagingAllocationGuarantee;
    private final MetalFallbackPolicy fallbackPolicy;
    private final MetalExecutionObserver executionObserver;

    public MetalComputeBackend() {
        this(null, MetalRuntimePolicy.ALLOW_CPU_FALLBACK, MetalFallbackPolicy.ALLOW_CPU_FALLBACK, MetalExecutionObserver.NO_OP);
    }

    /**
     * Creates a backend with an explicit allocator for host-accessible output staging.
     */
    public MetalComputeBackend(TensorAllocator hostStagingAllocator) {
        this(hostStagingAllocator, MetalRuntimePolicy.ALLOW_CPU_FALLBACK, MetalFallbackPolicy.ALLOW_CPU_FALLBACK, MetalExecutionObserver.NO_OP);
    }

    /**
     * REQUIRE_NATIVE rejects forced-CPU mode, a missing native library, or an
     * unavailable Metal device. It guarantees runtime initialization only;
     * individual operations may still use CPU kernels when no native kernel exists.
     */
    public MetalComputeBackend(TensorAllocator hostStagingAllocator, MetalRuntimePolicy runtimePolicy) {
        this(hostStagingAllocator, runtimePolicy, MetalFallbackPolicy.ALLOW_CPU_FALLBACK, MetalExecutionObserver.NO_OP);
    }

    /**
     * Creates a backend with independent runtime-initialization and per-operation fallback policies.
     * FAIL_IF_UNSUPPORTED rejects every operation that would otherwise execute through the CPU backend.
     */
    public MetalComputeBackend(
            TensorAllocator hostStagingAllocator,
            MetalRuntimePolicy runtimePolicy,
            MetalFallbackPolicy fallbackPolicy) {
        this(hostStagingAllocator, runtimePolicy, fallbackPolicy, MetalExecutionObserver.NO_OP);
    }

    /**
     * Creates a backend with opt-in execution reporting. Observer callbacks are isolated
     * from computation: observer failures are logged and never change operation results.
     */
    public MetalComputeBackend(
            TensorAllocator hostStagingAllocator,
            MetalRuntimePolicy runtimePolicy,
            MetalFallbackPolicy fallbackPolicy,
            MetalExecutionObserver executionObserver) {
        this.hostStagingAllocator = hostStagingAllocator != null
                ? hostStagingAllocator
                : new TensorAllocator() {
                    @Override
                    public TensorStorage allocate(long sizeBytes) {
                        return new CpuBuffer(sizeBytes);
                    }

                    @Override
                    public TensorAllocationGuarantee allocationGuarantee() {
                        return TensorAllocationGuarantee.DISTINCT_LIVE_ALLOCATIONS;
                    }
                };
        this.hostStagingAllocationGuarantee = this.hostStagingAllocator.allocationGuarantee();
        this.fallbackPolicy = Objects.requireNonNull(fallbackPolicy, "fallbackPolicy");
        this.executionObserver = Objects.requireNonNull(executionObserver, "executionObserver");
        Objects.requireNonNull(runtimePolicy, "runtimePolicy");
        this.forceCpu = Boolean.parseBoolean(System.getProperty(FORCE_CPU_PROPERTY, "false"));

        if (forceCpu) {
            if (runtimePolicy == MetalRuntimePolicy.REQUIRE_NATIVE) {
                throw new IllegalStateException("Native Metal runtime is required, but CPU mode was forced");
            }
            LOG.info("MetalComputeBackend forced into CPU mode by system properties.");
            MetalBinding.initializeFallback();
            this.metalBinding = MetalBinding.getInstance();
            this.isNative = false;
            this.cpuFallback = new CpuBackend();
            return;
        }

        boolean loaded = MetalBinding.initialize();
        if (!loaded && runtimePolicy == MetalRuntimePolicy.REQUIRE_NATIVE) {
            throw new IllegalStateException("Native Metal runtime is required, but the Metal library could not be loaded");
        }
        if (!loaded) {
            LOG.warn("Failed to initialize MetalBinding. MetalComputeBackend will operate in CPU fallback mode.");
            MetalBinding.initializeFallback();
        }

        this.metalBinding = MetalBinding.getInstance();
        this.metalBinding.init();
        this.isNative = metalBinding.isRuntimeActive();
        if (!isNative && runtimePolicy == MetalRuntimePolicy.REQUIRE_NATIVE) {
            throw new IllegalStateException("Native Metal runtime is required, but no active Metal device was initialized");
        }
        this.cpuFallback = new CpuBackend();
        LOG.infof("Initialized MetalComputeBackend [Device: %s, Unified Memory: %s]",
                metalBinding.deviceName(), metalBinding.isUnifiedMemory());
    }

    /**
     * Reports storage behavior shared by native execution and CPU fallback.
     *
     * <p>Alias contracts are inherited from the CPU implementation because
     * unsupported native paths delegate to it. A fresh-output contract is
     * retained only when the Metal staging allocator explicitly guarantees
     * disjoint concurrently-live allocations; native dispatch and fallback
     * must both satisfy that guarantee before graph planning may rely on it.</p>
     */
    @Override
    public TensorOutputStorageContract outputStorageContract(
            OpType operation, List<GraphStructureKey.Argument> arguments) {
        Objects.requireNonNull(operation, "operation");
        TensorOutputStorageContract fallbackContract =
                cpuFallback.outputStorageContract(operation, arguments);
        if (fallbackContract.behavior() == TensorOutputStorageContract.Behavior.FRESH_OUTPUT
                && hostStagingAllocationGuarantee != TensorAllocationGuarantee.DISTINCT_LIVE_ALLOCATIONS) {
            return TensorOutputStorageContract.unknown();
        }
        return fallbackContract;
    }

    /**
     * Exposes storage to the current native Metal FFM bridge.
     *
     * <p>The current bridge accepts host MemorySegments. Opaque device-local storage must not be
     * passed through this boundary until Metal-native buffer binding and
     * transfer operations are implemented.</p>
     */
    static MemorySegment metalSegment(Tensor tensor) {
        try {
            return MetalTensorStorageAccess.segment(tensor);
        } catch (UnsupportedOperationException failure) {
            throw new UnsupportedOperationException(
                    "Metal FFM dispatch requires host-accessible storage; opaque device-local storage "
                            + "requires a Metal-native binding path",
                    failure);
        }
    }

    /**
     * Converts a logical element count to the native bridge's 32-bit indexing range.
     * Native kernels accept int element counts; never truncate a large tensor shape.
     */
    static int checkedNativeElementCount(Shape shape) {
        Objects.requireNonNull(shape, "shape");
        return Math.toIntExact(shape.numel());
    }

    /** Validates LayerNorm's trailing dimensions and returns native [rows, width]. */
    static int[] checkedLayerNormDimensions(Shape shape, long[] normalizedShape) {
        Objects.requireNonNull(shape, "shape");
        Objects.requireNonNull(normalizedShape, "normalizedShape");
        long[] dimensions = shape.dims();
        if (normalizedShape.length == 0 || normalizedShape.length > dimensions.length) {
            throw new IllegalArgumentException("normalizedShape must be a non-empty suffix of the input shape");
        }
        long width = 1;
        for (int i = 0; i < normalizedShape.length; i++) {
            long expected = normalizedShape[i];
            long actual = dimensions[dimensions.length - normalizedShape.length + i];
            if (expected <= 0 || expected != actual) {
                throw new IllegalArgumentException("normalizedShape must match the trailing input dimensions");
            }
            width = Math.multiplyExact(width, expected);
        }
        long elements = shape.numel();
        long rows = elements / width;
        return new int[] { Math.toIntExact(rows), Math.toIntExact(width) };
    }

    /** Validates RMSNorm's final dimension and returns native [rows, width]. */
    static int[] checkedRmsNormDimensions(Shape shape, Shape weightShape) {
        Objects.requireNonNull(shape, "shape");
        Objects.requireNonNull(weightShape, "weightShape");
        if (shape.rank() == 0 || weightShape.rank() != 1) {
            throw new IllegalArgumentException("RMSNorm expects a non-scalar input and rank-1 weight");
        }
        long width = weightShape.dim(0);
        if (width <= 0 || shape.dim(shape.rank() - 1) != width) {
            throw new IllegalArgumentException("RMSNorm weight length must match the input's final dimension");
        }
        long rows = shape.numel() / width;
        return new int[] { Math.toIntExact(rows), Math.toIntExact(width) };
    }

    private static void validateNativeNormParameter(Tensor parameter, long expectedElements, String name) {
        if (parameter == null) return;
        if (parameter.dtype() != DType.F32 || parameter.numel() != expectedElements) {
            throw new IllegalArgumentException(name + " must be an F32 tensor with " + expectedElements + " elements");
        }
        TensorLayout layout = parameter.layout();
        if (!layout.isContiguous() || layout.storageOffset() != 0) {
            throw new IllegalArgumentException(name + " must use contiguous zero-offset storage");
        }
    }

    private static void validateNativeNormEpsilon(float eps) {
        if (!Float.isFinite(eps) || eps < 0f) {
            throw new IllegalArgumentException("Normalization epsilon must be finite and non-negative");
        }
    }

    /** Computes the host staging size for a native F32 output without overflow. */
    static long checkedNativeFloatBufferSize(int elementCount) {
        if (elementCount < 0) {
            throw new IllegalArgumentException("elementCount must not be negative");
        }
        return Math.multiplyExact((long) elementCount, Float.BYTES);
    }

    private long byteSize(DType dtype) {
        return switch (dtype) {
            case F32, I32 -> 4;
            case F16, BF16 -> 2;
            case I8, INT8, Q8_0 -> 1;
            case Q4_K, Q4_0 -> 0;
        };
    }

    /**
     * MetalBinding currently accepts host-addressable MemorySegments, so
     * outputs are host-accessible staging storage. This is deliberately not
     * represented as device-local Metal memory; a native device allocator
     * requires a separate TensorStorage implementation and binding contract.
     */
    private HostAccessibleStorage allocateHostStorage(long sizeBytes) {
        TensorStorage storage = Objects.requireNonNull(
                hostStagingAllocator.allocate(sizeBytes),
                "Metal host-staging allocator must not return null");
        if (!(storage instanceof HostAccessibleStorage hostStorage)) {
            storage.release();
            throw new IllegalArgumentException(
                    "Metal FFM output staging requires HostAccessibleStorage, got "
                            + storage.getClass().getName());
        }
        if (hostStorage.sizeBytes() < sizeBytes) {
            long available = hostStorage.sizeBytes();
            hostStorage.release();
            throw new IllegalStateException(
                    "Metal host-staging allocator returned " + available
                            + " bytes; " + sizeBytes + " required");
        }
        return hostStorage;
    }

    /**
     * Runs a native operation that writes into a newly allocated output buffer.
     * Ownership transfers to the result tensor only after a successful dispatch.
     * On native failure or an exception, the temporary output is released before
     * the CPU fallback is evaluated or the exception is propagated.
     */
    static Tensor dispatchOutput(
            HostAccessibleStorage output,
            IntSupplier dispatch,
            Supplier<Tensor> fallback,
            Function<HostAccessibleStorage, Tensor> resultFactory) {
        Objects.requireNonNull(output, "output must not be null");
        Objects.requireNonNull(dispatch, "dispatch must not be null");
        Objects.requireNonNull(fallback, "fallback must not be null");
        Objects.requireNonNull(resultFactory, "resultFactory must not be null");

        final int status;
        try {
            status = dispatch.getAsInt();
        } catch (RuntimeException | Error failure) {
            output.release();
            throw failure;
        }

        if (status != 0) {
            output.release();
            return fallback.get();
        }

        try {
            return resultFactory.apply(output);
        } catch (RuntimeException | Error failure) {
            output.release();
            throw failure;
        }
    }

    /**
     * Executes a CPU implementation only when the configured fallback policy permits it.
     * This is the single gate for unsupported native operations and failed native dispatches.
     */
    private <T> T fallback(String operation, Supplier<T> cpuExecution) {
        if (fallbackPolicy == MetalFallbackPolicy.FAIL_IF_UNSUPPORTED) {
            reportExecution(new MetalExecutionEvent(operation, MetalExecutionEvent.ExecutionPath.REJECTED,
                    "Native Metal execution is unavailable for this operation or input"));
            throw new UnsupportedOperationException(
                    "Metal operation '" + operation
                            + "' cannot execute natively and CPU fallback is disabled");
        }
        reportExecution(new MetalExecutionEvent(operation, MetalExecutionEvent.ExecutionPath.CPU_FALLBACK,
                "No usable native Metal implementation for this operation or input"));
        LOG.debugf("Metal operation '%s' is executing through the CPU fallback", operation);
        return cpuExecution.get();
    }

    private void reportExecution(MetalExecutionEvent event) {
        try {
            executionObserver.onExecution(event);
        } catch (RuntimeException observerFailure) {
            LOG.warnf(observerFailure, "Metal execution observer failed for operation '%s'", event.operation());
        }
    }

    private Tensor dispatchOutputObserved(
            String operation,
            HostAccessibleStorage output,
            IntSupplier dispatch,
            Supplier<Tensor> fallback,
            Function<HostAccessibleStorage, Tensor> resultFactory) {
        AtomicBoolean nativeDispatchSucceeded = new AtomicBoolean();
        Tensor result = dispatchOutput(output, () -> {
            try {
                int status = dispatch.getAsInt();
                nativeDispatchSucceeded.set(status == 0);
                return status;
            } catch (RuntimeException | Error dispatchFailure) {
                reportExecution(new MetalExecutionEvent(operation, MetalExecutionEvent.ExecutionPath.REJECTED,
                        "Native Metal dispatch threw " + dispatchFailure.getClass().getSimpleName()));
                throw dispatchFailure;
            }
        }, fallback, resultFactory);
        if (nativeDispatchSucceeded.get()) {
            reportExecution(new MetalExecutionEvent(operation, MetalExecutionEvent.ExecutionPath.METAL_NATIVE,
                    "Native Metal dispatch completed successfully"));
        }
        return result;
    }

    private static HostAccessibleStorage hostStorage(Tensor tensor) {
        return MetalTensorStorageAccess.hostStorage(tensor);
    }

    private static MemorySegment segment(Tensor tensor) {
        return hostStorage(tensor).segment();
    }

    private static MemorySegment optionalSegment(Tensor tensor) {
        return tensor == null ? MemorySegment.NULL : segment(tensor);
    }

    /**
     * Conservative pre-execution support query used by the provider session.
     * Only operations with a bound native entry point and recognized dtype
     * constraints are reported as native; known CPU implementations are
     * reported as delegated when fallback is permitted.
     */
    OperationSupportDescriptor operationSupport(String operationId, Map<String, String> constraints) {
        Objects.requireNonNull(constraints, "constraints");
        String operation = Objects.requireNonNull(operationId, "operationId").trim();
        if (operation.isEmpty()) {
            throw new IllegalArgumentException("operationId must not be blank");
        }

        String dtype = constraints.getOrDefault("dtype", "").trim().toLowerCase();
        String supportKernel = switch (operation) {
            case "tensor.where" -> {
                String maskDtype = constraints.getOrDefault("maskDtype", "").trim().toLowerCase();
                yield "f32".equals(dtype) && ("i8".equals(maskDtype) || "int8".equals(maskDtype))
                        ? "where" : null;
            }
            case "tensor.matmul" -> {
                String inputDtype = constraints.getOrDefault("inputDtype", dtype).trim().toLowerCase();
                String weightDtype = constraints.getOrDefault("weightDtype", dtype).trim().toLowerCase();
                if (!"f32".equals(inputDtype)) {
                    yield null;
                }
                yield switch (weightDtype) {
                    case "f32" -> "matmul";
                    case "q4_k" -> "matmul.q4_k";
                    case "q8_0" -> "matmul.q8_0";
                    default -> null;
                };
            }
            case "tensor.attention", "tensor.softmax", "tensor.silu", "tensor.gelu",
                    "tensor.layer_norm", "tensor.rms_norm", "tensor.rope", "tensor.sin", "tensor.cos" ->
                    "f32".equals(dtype) ? switch (operation) {
                        case "tensor.attention" -> "attention";
                        case "tensor.softmax" -> "softmax";
                        case "tensor.silu" -> "silu";
                        case "tensor.gelu" -> "gelu";
                        case "tensor.sin" -> "sin";
                        case "tensor.cos" -> "cos";
                        case "tensor.layer_norm" -> "layerNorm";
                        case "tensor.rms_norm" -> "rmsNorm";
                        default -> "applyRoPE";
                    } : null;
            default -> null;
        };
        if (supportKernel != null && metalBinding.supportsNativeOperation(supportKernel)) {
            return new OperationSupportDescriptor(operation, OperationSupport.NATIVE, null);
        }

        if (!isKnownOperation(operation)) {
            return new OperationSupportDescriptor(operation, OperationSupport.UNKNOWN, null);
        }
        if (fallbackPolicy == MetalFallbackPolicy.ALLOW_CPU_FALLBACK) {
            return new OperationSupportDescriptor(operation, OperationSupport.DELEGATED, "cpu-default");
        }
        return new OperationSupportDescriptor(operation, OperationSupport.UNSUPPORTED, null);
    }

    private static boolean isKnownOperation(String operation) {
        return Set.of(
                "tensor.add", "tensor.sub", "tensor.mul", "tensor.div", "tensor.add_scalar", "tensor.where",
                "tensor.matmul", "tensor.reshape", "tensor.attention", "tensor.softmax",
                "tensor.slice", "tensor.split", "tensor.pow", "tensor.mean", "tensor.abs",
                "tensor.cross_entropy", "tensor.binary_cross_entropy", "tensor.cast", "tensor.to",
                "tensor.zeros_like", "tensor.sqrt", "tensor.relu", "tensor.sigmoid", "tensor.tanh",
                "tensor.log", "tensor.exp", "tensor.silu", "tensor.flatten", "tensor.unsqueeze",
                "tensor.squeeze", "tensor.transpose", "tensor.gelu", "tensor.log_softmax",
                "tensor.sum", "tensor.max", "tensor.layer_norm", "tensor.rms_norm",
                "tensor.batch_norm", "tensor.conv2d", "tensor.upsample_nearest_2d",
                "tensor.max_pool2d", "tensor.adaptive_avg_pool2d", "tensor.dropout",
                "tensor.embedding", "tensor.rope", "tensor.cat", "tensor.sin", "tensor.cos").contains(operation);
    }

    @Override
    public DeviceType deviceType() {
        return isNative ? DeviceType.METAL : DeviceType.CPU;
    }

    @Override
    public Tensor where(Tensor condition, Tensor selected, Tensor otherwise) {
        Objects.requireNonNull(condition, "condition");
        Objects.requireNonNull(selected, "selected");
        Objects.requireNonNull(otherwise, "otherwise");

        Shape outputShape = broadcastShape(condition.shape(), selected.shape(), otherwise.shape());
        long outputElements = outputShape.numel();
        boolean nativeEligible = isNative && outputElements > 0
                && outputElements <= Integer.MAX_VALUE
                && (condition.dtype() == DType.I8 || condition.dtype() == DType.INT8)
                && selected.dtype() == DType.F32 && otherwise.dtype() == DType.F32
                && condition.backend() == this && selected.backend() == this && otherwise.backend() == this
                && condition.shape().rank() <= 16 && selected.shape().rank() <= 16
                && otherwise.shape().rank() <= 16
                && condition.storage() instanceof HostAccessibleStorage
                && selected.storage() instanceof HostAccessibleStorage
                && otherwise.storage() instanceof HostAccessibleStorage
                && metalBinding.supportsNativeOperation("where");
        if (!nativeEligible) {
            return fallback("where", () -> wrap(cpuFallback.where(condition, selected, otherwise)));
        }

        int n = Math.toIntExact(outputElements);
        MemorySegment conditionSource = segment(condition);
        validateBinaryMask(condition, conditionSource);
        long[] metadata = whereMetadata(outputShape, condition, selected, otherwise);
        try (java.lang.foreign.Arena arena = java.lang.foreign.Arena.ofConfined()) {
            MemorySegment metadataSegment = arena.allocate(
                    Math.multiplyExact((long) metadata.length, Long.BYTES), Long.BYTES);
            for (int i = 0; i < metadata.length; i++) {
                metadataSegment.setAtIndex(java.lang.foreign.ValueLayout.JAVA_LONG, i, metadata[i]);
            }
            HostAccessibleStorage output = allocateHostStorage(Math.multiplyExact((long) n, Float.BYTES));
            return dispatchOutputObserved("where", output,
                    () -> metalBinding.whereF32(output.segment(), conditionSource, segment(selected),
                            segment(otherwise), metadataSegment, outputShape.rank(), n),
                    () -> fallback("where", () -> wrap(cpuFallback.where(condition, selected, otherwise))),
                    storage -> new DefaultTensor(outputShape, DType.F32, selected.device(), storage, this));
        }
    }

    private static void validateBinaryMask(Tensor condition, MemorySegment source) {
        long[] dims = condition.shape().dims();
        long[] strides = condition.layout().strides();
        long base = condition.layout().storageOffset();
        long count = condition.shape().numel();
        for (long logical = 0; logical < count; logical++) {
            long remainder = logical;
            long physical = base;
            for (int axis = dims.length - 1; axis >= 0; axis--) {
                long coordinate = remainder % dims[axis];
                remainder /= dims[axis];
                physical += coordinate * strides[axis];
            }
            byte value = source.getAtIndex(java.lang.foreign.ValueLayout.JAVA_BYTE, physical);
            if (value != 0 && value != 1) {
                throw new IllegalArgumentException("where condition values must be exactly 0 or 1; found "
                        + value + " at logical index " + logical);
            }
        }
    }

    /*
     * Native ABI metadata: output dimensions, then each input's effective
     * broadcast strides, followed by each input's storage offset. All offsets
     * and strides are measured in elements, not bytes.
     */
    private static long[] whereMetadata(Shape outputShape, Tensor condition, Tensor selected, Tensor otherwise) {
        int rank = outputShape.rank();
        long[] metadata = new long[rank * 4 + 3];
        long[] outputDims = outputShape.dims();
        System.arraycopy(outputDims, 0, metadata, 0, rank);
        Tensor[] inputs = {condition, selected, otherwise};
        for (int input = 0; input < inputs.length; input++) {
            Tensor tensor = inputs[input];
            long[] dims = tensor.shape().dims();
            long[] strides = tensor.layout().strides();
            int leading = rank - dims.length;
            for (int axis = 0; axis < rank; axis++) {
                long effective = 0L;
                int inputAxis = axis - leading;
                if (inputAxis >= 0 && dims[inputAxis] != 1L) {
                    effective = strides[inputAxis];
                }
                metadata[rank + input * rank + axis] = effective;
            }
            metadata[rank * 4 + input] = tensor.layout().storageOffset();
        }
        return metadata;
    }

    private static Shape broadcastShape(Shape... shapes) {
        int rank = 0;
        for (Shape shape : shapes) rank = Math.max(rank, shape.rank());
        long[] result = new long[rank];
        java.util.Arrays.fill(result, 1L);
        for (Shape shape : shapes) {
            int offset = rank - shape.rank();
            for (int i = 0; i < shape.rank(); i++) {
                long dimension = shape.dim(i);
                long current = result[offset + i];
                if (current != dimension && current != 1L && dimension != 1L) {
                    throw new IllegalArgumentException("where operands are not broadcast-compatible: "
                            + java.util.Arrays.toString(shapes));
                }
                result[offset + i] = current == 1L ? dimension : current;
            }
        }
        return new Shape(result);
    }

    @Override
    public Tensor add(Tensor a, Tensor b) {
        return fallback("add", () -> wrap(cpuFallback.add(a, b)));
    }

    @Override
    public Tensor sub(Tensor a, Tensor b) {
        return fallback("sub", () -> wrap(cpuFallback.sub(a, b)));
    }

    @Override
    public Tensor mul(Tensor a, float scalar) {
        return fallback("mul", () -> wrap(cpuFallback.mul(a, scalar)));
    }

    @Override
    public Tensor mul(Tensor a, Tensor b) {
        return fallback("mul", () -> wrap(cpuFallback.mul(a, b)));
    }

    @Override
    public Tensor div(Tensor a, float scalar) {
        return fallback("div", () -> wrap(cpuFallback.div(a, scalar)));
    }

    @Override
    public Tensor div(Tensor a, Tensor b) {
        return fallback("div", () -> wrap(cpuFallback.div(a, b)));
    }

    @Override
    public Tensor addScalar(Tensor a, float scalar) {
        return fallback("addScalar", () -> wrap(cpuFallback.addScalar(a, scalar)));
    }

    @Override
    public Tensor matmul(Tensor a, Tensor b) {
        validateMatmulDimensions(a, b);

        if (!isNative) {
            return fallback("matmul", () -> wrap(cpuFallback.matmul(a, b)));
        }

        if (b.dtype() == DType.Q4_K || b.dtype() == DType.Q8_0) {
            return matmulQuantized(a, b);
        }

        // The current Metal entry point is a two-dimensional contiguous zero-offset F32 kernel.
        // Batched tensors, non-contiguous views (e.g. transpose), non-zero offsets, and
        // unsupported dtypes must use the validated CPU implementation rather than being
        // interpreted as dense row-major storage.
        if (a.dtype() != DType.F32 || b.dtype() != DType.F32
                || a.shape().rank() != 2 || b.shape().rank() != 2
                || !a.layout().isContiguous() || a.layout().storageOffset() != 0
                || !b.layout().isContiguous() || b.layout().storageOffset() != 0) {
            return fallback("matmul", () -> wrap(cpuFallback.matmul(a, b)));
        }

        int M = Math.toIntExact(a.shape().dim(0));
        int K = Math.toIntExact(a.shape().dim(1));
        int N = Math.toIntExact(b.shape().dim(1));

        Shape shapeC = new Shape(M, N);
        long sizeBytes = Math.multiplyExact(shapeC.numel(), (long) byteSize(a.dtype()));

        HostAccessibleStorage bufferC = allocateHostStorage(sizeBytes);
        return dispatchOutputObserved("matmul",
                bufferC,
                () -> metalBinding.matmul(bufferC.segment(), segment(a), segment(b), M, K, N, 1.0f, 0.0f),
                () -> fallback("matmul", () -> wrap(cpuFallback.matmul(a, b))),
                output -> new DefaultTensor(shapeC, a.dtype(), a.device(), output, this));
    }

    /**
     * Validates dimensions before native output allocation or dispatch.
     * Quantized right-hand weights use the transposed [N, K] layout consumed
     * by the Metal matvec kernels; ordinary matrices use [..., K, N].
     */
    private static void validateMatmulDimensions(Tensor a, Tensor b) {
        Objects.requireNonNull(a, "left matrix must not be null");
        Objects.requireNonNull(b, "right matrix must not be null");

        Shape left = a.shape();
        Shape right = b.shape();
        if (left.rank() < 2 || right.rank() < 2) {
            throw new IllegalArgumentException("matmul requires at least 2D tensors");
        }

        boolean quantizedRight = b.dtype() == DType.Q4_K || b.dtype() == DType.Q8_0;
        long leftInner = left.dim(left.rank() - 1);
        long rightInner = quantizedRight
                ? right.dim(right.rank() - 1)
                : right.dim(right.rank() - 2);
        if (leftInner != rightInner) {
            throw new IllegalArgumentException(
                    "matmul inner dimensions must match: " + leftInner + " != " + rightInner);
        }

        if (quantizedRight && (left.rank() != 2 || right.rank() != 2)) {
            throw new IllegalArgumentException(
                    "quantized Metal matmul requires rank-2 input and transposed rank-2 weights");
        }
    }

    private Tensor matmulQuantized(Tensor a, Tensor db) {
        int M = (int) a.shape().dim(a.shape().rank() - 2);
        int K = (int) a.shape().dim(a.shape().rank() - 1);
        int N = (int) db.shape().dim(0); // weight rows = output dim

        Shape shapeC = new Shape(M, N);
        HostAccessibleStorage bufferC = allocateHostStorage((long) M * N * 4);

        return dispatchOutputObserved("matmul",
                bufferC,
                () -> {
                    int status = 0;
                    if (db.dtype() == tech.kayys.aljabr.core.tensor.DType.Q4_K) {
                        for (int m = 0; m < M; m++) {
                            status = metalBinding.matvecTransposedRightQ4K(
                                    bufferC.segment().asSlice(m * N * 4L, N * 4L),
                                    segment(a).asSlice(m * K * 4L, K * 4L),
                                    segment(db), K, N);
                            if (status != 0) break;
                        }
                    } else if (db.dtype() == tech.kayys.aljabr.core.tensor.DType.Q8_0) {
                        for (int m = 0; m < M; m++) {
                            status = metalBinding.matvecTransposedRightQ8_0(
                                    bufferC.segment().asSlice(m * N * 4L, N * 4L),
                                    segment(a).asSlice(m * K * 4L, K * 4L),
                                    segment(db), K, N);
                            if (status != 0) break;
                        }
                    } else {
                        status = -1;
                    }
                    return status;
                },
                () -> fallback("matmul", () -> wrap(cpuFallback.matmul(a, db))),
                output -> new DefaultTensor(shapeC, tech.kayys.aljabr.core.tensor.DType.F32, a.device(), output, this));
    }

    @Override
    public Tensor reshape(Tensor a, long... newShape) {
        return fallback("reshape", () -> wrap(cpuFallback.reshape(a, newShape)));
    }

    @Override
    public Tensor attention(Tensor Q, Tensor K, Tensor V, Tensor additiveMask, boolean causal) {
        // Rank-4 masked/non-causal [B, H, S, D] attention uses the CPU reference
        // implementation until Metal's [B, T, H, D] flashAttention supports it.
        return fallback("attention", () -> {
            try (Tensor qCpu = borrowForCpu(Q);
                 Tensor kCpu = borrowForCpu(K);
                 Tensor vCpu = borrowForCpu(V);
                 Tensor maskCpu = borrowForCpu(additiveMask)) {
                return wrap(cpuFallback.attention(qCpu, kCpu, vCpu, maskCpu, causal));
            }
        });
    }

    @Override
    public Tensor attention(Tensor Q, Tensor K, Tensor V) {
        if (!isNative) {
            return fallback("attention", () -> {
                try (Tensor qCpu = borrowForCpu(Q);
                     Tensor kCpu = borrowForCpu(K);
                     Tensor vCpu = borrowForCpu(V)) {
                    return wrap(cpuFallback.attention(qCpu, kCpu, vCpu));
                }
            });
        }

        int B = (int) Q.shape().dim(0);
        int T = (int) Q.shape().dim(1);
        int H = (int) Q.shape().dim(2);
        int Hkv = (int) K.shape().dim(2);
        int D = (int) Q.shape().dim(3);
        int Skv = (int) K.shape().dim(1);

        Shape shapeOut = Q.shape();
        long sizeBytes = shapeOut.numel() * byteSize(Q.dtype());
        HostAccessibleStorage bufferOut = allocateHostStorage(sizeBytes);

        return dispatchOutputObserved("attention",
                bufferOut,
                () -> {
                    try (java.lang.foreign.Arena arena = java.lang.foreign.Arena.ofConfined()) {
                        java.lang.foreign.MemorySegment contextLens =
                                arena.allocate(java.lang.foreign.ValueLayout.JAVA_INT, B);
                        for (int b = 0; b < B; b++) {
                            contextLens.setAtIndex(java.lang.foreign.ValueLayout.JAVA_INT, b, Skv);
                        }
                        java.lang.foreign.MemorySegment empty = java.lang.foreign.MemorySegment.NULL;
                        if (H == Hkv) {
                            return metalBinding.flashAttention(bufferOut.segment(), segment(Q), segment(K),
                                    segment(V), B, T, H, D);
                        }
                        return metalBinding.attentionGqa(bufferOut.segment(), segment(Q), segment(K),
                                segment(V), empty, contextLens, B, T, H, Hkv, D, 16, 1024,
                                (float) (1.0 / Math.sqrt(D)), 1, 0.0f);
                    }
                },
                () -> fallback("attention", () -> {
                    try (Tensor qCpu = borrowForCpu(Q);
                         Tensor kCpu = borrowForCpu(K);
                         Tensor vCpu = borrowForCpu(V)) {
                        return wrap(cpuFallback.attention(qCpu, kCpu, vCpu));
                    }
                }),
                output -> new DefaultTensor(shapeOut, Q.dtype(), Q.device(), output, this));
    }

    @Override
    public Tensor softmax(Tensor a) {
        if (!isNative || a.dtype() != DType.F32 || !metalBinding.nativeElementwiseKernelsAvailable())
            return fallback("softmax", () -> wrap(cpuFallback.softmax(a)));

        Shape shape = a.shape();
        int n = checkedNativeElementCount(shape);
        HostAccessibleStorage bufferOut = allocateHostStorage(checkedNativeFloatBufferSize(n));

        return dispatchOutputObserved("softmax",
                bufferOut,
                () -> metalBinding.softmax(bufferOut.segment(), segment(a), n),
                () -> fallback("softmax", () -> wrap(cpuFallback.softmax(a))),
                output -> new DefaultTensor(shape, a.dtype(), a.device(), output, this));
    }

    @Override
    public Tensor slice(Tensor a, long[] offsets, long[] sizes) {
        return fallback("slice", () -> wrap(cpuFallback.slice(a, offsets, sizes)));
    }

    @Override
    public List<Tensor> split(Tensor a, int axis, int parts) {
        return fallback("split", () -> wrapList(cpuFallback.split(a, axis, parts)));
    }

    @Override
    public Tensor pow(Tensor a, float exponent) {
        return fallback("pow", () -> wrap(cpuFallback.pow(a, exponent)));
    }

    @Override
    public Tensor mean(Tensor a) {
        return fallback("mean", () -> wrap(cpuFallback.mean(a)));
    }

    @Override
    public Tensor abs(Tensor a) {
        return fallback("abs", () -> wrap(cpuFallback.abs(a)));
    }

    @Override
    public Tensor sign(Tensor a) {
        return fallback("sign", () -> wrap(cpuFallback.sign(a)));
    }

    @Override
    public Tensor indexSelect(Tensor input, int axis, Tensor indices) {
        return fallback("indexSelect", () -> {
            try (Tensor inputCpu = borrowForCpu(input);
                 Tensor indicesCpu = borrowForCpu(indices)) {
                return wrap(cpuFallback.indexSelect(inputCpu, axis, indicesCpu));
            }
        });
    }

    @Override
    public Tensor indexAdd(Tensor input, int axis, Tensor indices, Tensor source) {
        return fallback("indexAdd", () -> {
            try (Tensor inputCpu = borrowForCpu(input);
                 Tensor indicesCpu = borrowForCpu(indices);
                 Tensor sourceCpu = borrowForCpu(source)) {
                return wrap(cpuFallback.indexAdd(inputCpu, axis, indicesCpu, sourceCpu));
            }
        });
    }

    @Override
    public Tensor crossEntropy(Tensor pred, Tensor target) {
        return fallback("crossEntropy", () -> wrap(cpuFallback.crossEntropy(pred, target)));
    }

    @Override
    public Tensor binaryCrossEntropy(Tensor pred, Tensor target) {
        return fallback("binaryCrossEntropy", () -> wrap(cpuFallback.binaryCrossEntropy(pred, target)));
    }

    @Override
    public Tensor cast(Tensor a, tech.kayys.aljabr.core.tensor.DType dtype) {
        return fallback("cast", () -> wrap(cpuFallback.cast(a, dtype)));
    }

    @Override
    public Tensor to(Tensor a, tech.kayys.aljabr.core.tensor.DeviceType device) {
        if (device == DeviceType.METAL || device == DeviceType.CPU) {
            return a;
        }
        return fallback("to", () -> wrap(cpuFallback.to(a, device)));
    }

    @Override
    public Tensor zerosLike(Tensor a) {
        Shape shape = a.shape();
        long sizeBytes = shape.numel() * byteSize(a.dtype());
        HostAccessibleStorage buffer = allocateHostStorage(sizeBytes);
        return new DefaultTensor(shape, a.dtype(), a.device(), buffer, this);
    }

    @Override
    public Tensor sqrt(Tensor a) {
        return fallback("sqrt", () -> wrap(cpuFallback.sqrt(a)));
    }

    @Override
    public Tensor relu(Tensor a) {
        return fallback("relu", () -> wrap(cpuFallback.relu(a)));
    }

    @Override
    public Tensor sigmoid(Tensor a) {
        return fallback("sigmoid", () -> wrap(cpuFallback.sigmoid(a)));
    }

    @Override
    public Tensor tanh(Tensor a) {
        return fallback("tanh", () -> wrap(cpuFallback.tanh(a)));
    }

    @Override
    public Tensor log(Tensor a) {
        return fallback("log", () -> wrap(cpuFallback.log(a)));
    }

    @Override
    public Tensor exp(Tensor a) {
        return fallback("exp", () -> wrap(cpuFallback.exp(a)));
    }

    @Override
    public Tensor softplus(Tensor a) {
        return fallback("softplus", () -> wrap(cpuFallback.softplus(a)));
    }

    @Override
    public Tensor sin(Tensor a) { return unaryTrig("sin", a); }

    @Override
    public Tensor cos(Tensor a) { return unaryTrig("cos", a); }

    private Tensor unaryTrig(String operation, Tensor a) {
        Objects.requireNonNull(a, "tensor");
        if (!isNative || a.dtype() != DType.F32
                || !metalBinding.supportsNativeOperation(operation)) {
            return fallback(operation, () -> wrap(operation.equals("sin")
                    ? cpuFallback.sin(a) : cpuFallback.cos(a)));
        }
        Shape shape = a.shape();
        int n = Math.toIntExact(shape.numel());
        HostAccessibleStorage output = allocateHostStorage(Math.multiplyExact((long) n, Float.BYTES));
        return dispatchOutputObserved(operation, output,
                () -> operation.equals("sin")
                        ? metalBinding.sin(output.segment(), segment(a), n)
                        : metalBinding.cos(output.segment(), segment(a), n),
                () -> fallback(operation, () -> wrap(operation.equals("sin")
                        ? cpuFallback.sin(a) : cpuFallback.cos(a))),
                storage -> new DefaultTensor(shape, a.dtype(), a.device(), storage, this));
    }

    @Override
    public Tensor silu(Tensor a) {
        if (!isNative || a.dtype() != DType.F32 || !metalBinding.nativeElementwiseKernelsAvailable())
            return fallback("silu", () -> wrap(cpuFallback.silu(a)));

        Shape shape = a.shape();
        int n = checkedNativeElementCount(shape);
        HostAccessibleStorage bufferOut = allocateHostStorage(checkedNativeFloatBufferSize(n));

        return dispatchOutputObserved("silu",
                bufferOut,
                () -> metalBinding.silu(bufferOut.segment(), segment(a), n),
                () -> fallback("silu", () -> wrap(cpuFallback.silu(a))),
                output -> new DefaultTensor(shape, a.dtype(), a.device(), output, this));
    }

    @Override
    public Tensor flatten(Tensor a) {
        return fallback("flatten", () -> wrap(cpuFallback.flatten(a)));
    }

    @Override
    public Tensor unsqueeze(Tensor a, int dim) {
        return fallback("unsqueeze", () -> wrap(cpuFallback.unsqueeze(a, dim)));
    }

    @Override
    public Tensor squeeze(Tensor a) {
        return fallback("squeeze", () -> wrap(cpuFallback.squeeze(a)));
    }

    @Override
    public Tensor transpose(Tensor a) {
        return fallback("transpose", () -> wrap(cpuFallback.transpose(a)));
    }

    @Override
    public Tensor transpose(Tensor a, int d0, int d1) {
        return fallback("transpose", () -> wrap(cpuFallback.transpose(a, d0, d1)));
    }

    @Override
    public Tensor gelu(Tensor a) {
        if (!isNative || a.dtype() != DType.F32 || !metalBinding.nativeElementwiseKernelsAvailable())
            return fallback("gelu", () -> wrap(cpuFallback.gelu(a)));

        Shape shape = a.shape();
        int n = checkedNativeElementCount(shape);
        HostAccessibleStorage bufferOut = allocateHostStorage(checkedNativeFloatBufferSize(n));

        return dispatchOutputObserved("gelu",
                bufferOut,
                () -> metalBinding.gelu(bufferOut.segment(), segment(a), n),
                () -> fallback("gelu", () -> wrap(cpuFallback.gelu(a))),
                output -> new DefaultTensor(shape, a.dtype(), a.device(), output, this));
    }

    @Override
    public Tensor softmax(Tensor a, int dim) {
        if (!isNative || a.dtype() != DType.F32 || !metalBinding.nativeElementwiseKernelsAvailable())
            return fallback("softmax", () -> wrap(cpuFallback.softmax(a, dim)));

        int rank = a.shape().rank();
        int normalizedDim = dim < 0 ? dim + rank : dim;
        if (normalizedDim < 0 || normalizedDim >= rank) {
            return fallback("softmax", () -> wrap(cpuFallback.softmax(a, dim)));
        }

        if (normalizedDim == rank - 1) {
            int rows = 1;
            for (int i = 0; i < normalizedDim; i++) {
                rows *= a.shape().dim(i);
            }
            int cols = (int) a.shape().dim(normalizedDim);
            final int rowCount = rows;

            HostAccessibleStorage bufferOut = allocateHostStorage(rowCount * cols * 4L);
            return dispatchOutputObserved("softmax",
                    bufferOut,
                    () -> metalBinding.softmaxRows(bufferOut.segment(), segment(a), rowCount, cols),
                    () -> fallback("softmax", () -> wrap(cpuFallback.softmax(a, dim))),
                    output -> new DefaultTensor(a.shape(), a.dtype(), a.device(), output, this));
        }
        return fallback("softmax", () -> wrap(cpuFallback.softmax(a, dim)));
    }

    @Override
    public Tensor logSoftmax(Tensor a, int dim) {
        return fallback("logSoftmax", () -> wrap(cpuFallback.logSoftmax(a, dim)));
    }

    @Override
    public Tensor mean(Tensor a, int dim, boolean keepDim) {
        return fallback("mean", () -> wrap(cpuFallback.mean(a, dim, keepDim)));
    }

    @Override
    public Tensor sum(Tensor a) {
        return fallback("sum", () -> wrap(cpuFallback.sum(a)));
    }

    @Override
    public Tensor sum(Tensor a, int dim, boolean keepDim) {
        return fallback("sum", () -> wrap(cpuFallback.sum(a, dim, keepDim)));
    }

    @Override
    public Tensor max(Tensor a) {
        return fallback("max", () -> wrap(cpuFallback.max(a)));
    }

    @Override
    public Tensor max(Tensor a, int dim, boolean keepDim) {
        return fallback("max", () -> wrap(cpuFallback.max(a, dim, keepDim)));
    }

    @Override
    public ComputeBackend.AxisMaxReductionResult maxWithIndex(Tensor a, int dim, boolean keepDim) {
        return fallback("maxWithIndex", () -> {
            ComputeBackend.AxisMaxReductionResult reduction =
                    cpuFallback.maxWithIndex(a, dim, keepDim);
            return new ComputeBackend.AxisMaxReductionResult(
                    wrap(reduction.values()),
                    reduction.axis(),
                    reduction.keepDim(),
                    reduction.winningIndices());
        });
    }

    @Override
    public Tensor layerNorm(Tensor input, long[] normalizedShape, Tensor weight, Tensor bias, float eps) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(normalizedShape, "normalizedShape");
        validateNativeNormEpsilon(eps);
        Shape shape = input.shape();
        int[] dimensions = checkedLayerNormDimensions(shape, normalizedShape);
        final int normalizedWidth = dimensions[1];
        validateNativeNormParameter(weight, normalizedWidth, "weight");
        validateNativeNormParameter(bias, normalizedWidth, "bias");
        TensorLayout inputLayout = input.layout();
        if (!isNative || input.dtype() != DType.F32 || shape.numel() == 0
                || !inputLayout.isContiguous() || inputLayout.storageOffset() != 0
                || !metalBinding.nativeElementwiseKernelsAvailable())
            return fallback("layerNorm", () -> wrap(cpuFallback.layerNorm(input, normalizedShape, weight, bias, eps)));

        long sizeBytes = checkedNativeFloatBufferSize(checkedNativeElementCount(shape));
        HostAccessibleStorage bufferOut = allocateHostStorage(sizeBytes);
        final int rowCount = dimensions[0];
        return dispatchOutputObserved("layerNorm",
                bufferOut,
                () -> rowCount == 1
                        ? metalBinding.layerNorm(bufferOut.segment(), segment(input),
                                optionalSegment(weight), optionalSegment(bias), normalizedWidth, eps)
                        : metalBinding.layerNormRows(bufferOut.segment(), segment(input),
                                optionalSegment(weight), optionalSegment(bias), rowCount, normalizedWidth, eps),
                () -> fallback("layerNorm", () -> wrap(cpuFallback.layerNorm(input, normalizedShape, weight, bias, eps))),
                output -> new DefaultTensor(shape, input.dtype(), input.device(), output, this));
    }

    @Override
    public Tensor rmsNorm(Tensor input, Tensor weight, float eps) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(weight, "weight");
        validateNativeNormEpsilon(eps);
        Shape shape = input.shape();
        int[] dimensions = checkedRmsNormDimensions(shape, weight.shape());
        validateNativeNormParameter(weight, dimensions[1], "weight");
        TensorLayout inputLayout = input.layout();
        if (!isNative || input.dtype() != DType.F32 || shape.numel() == 0
                || !inputLayout.isContiguous() || inputLayout.storageOffset() != 0
                || !metalBinding.nativeElementwiseKernelsAvailable())
            return fallback("rmsNorm", () -> wrap(cpuFallback.rmsNorm(input, weight, eps)));

        final int rowCount = dimensions[0];
        final int normalizedWidth = dimensions[1];
        HostAccessibleStorage bufferOut = allocateHostStorage(
                checkedNativeFloatBufferSize(checkedNativeElementCount(shape)));
        return dispatchOutputObserved("rmsNorm",
                bufferOut,
                () -> rowCount == 1
                        ? metalBinding.rmsNorm(bufferOut.segment(), segment(input), segment(weight), normalizedWidth, eps, false)
                        : metalBinding.rmsNormRows(bufferOut.segment(), segment(input),
                                segment(weight), rowCount, normalizedWidth, eps, false),
                () -> fallback("rmsNorm", () -> wrap(cpuFallback.rmsNorm(input, weight, eps))),
                output -> new DefaultTensor(shape, input.dtype(), input.device(), output, this));
    }

    @Override
    public Tensor batchNorm(Tensor input, Tensor weight, Tensor bias, Tensor runningMean, Tensor runningVar,
            boolean training, float momentum, float eps) {
        return fallback("batchNorm", () -> wrap(cpuFallback.batchNorm(input, weight, bias, runningMean, runningVar, training, momentum, eps)));
    }

    @Override
    public Tensor conv2d(Tensor input, Tensor weight, Tensor bias, int stride, int padding, int dilation, int groups) {
        return fallback("conv2d", () -> wrap(cpuFallback.conv2d(input, weight, bias, stride, padding, dilation, groups)));
    }

    @Override
    public Tensor upsampleNearest2d(Tensor input, int outputH, int outputW) {
        return fallback("upsampleNearest2d", () -> wrap(cpuFallback.upsampleNearest2d(input, outputH, outputW)));
    }

    @Override
    public Tensor maxPool2d(Tensor input, int kernelSize, int stride, int padding) {
        return fallback("maxPool2d", () -> wrap(cpuFallback.maxPool2d(input, kernelSize, stride, padding)));
    }

    @Override
    public Tensor adaptiveAvgPool2d(Tensor input, int outputH, int outputW) {
        return fallback("adaptiveAvgPool2d", () -> wrap(cpuFallback.adaptiveAvgPool2d(input, outputH, outputW)));
    }

    @Override
    public Tensor dropout(Tensor input, float p, boolean training) {
        return fallback("dropout", () -> wrap(cpuFallback.dropout(input, p, training)));
    }

    @Override
    public Tensor embedding(Tensor weight, Tensor input, long paddingIdx) {
        return fallback("embedding", () -> wrap(cpuFallback.embedding(weight, input, paddingIdx)));
    }

    /**
     * Configurable RoPE currently uses the CPU implementation until the native
     * Metal kernel supports partial dimensions and linear position scaling.
     */
    @Override
    public Tensor applyRoPE(Tensor input, int posOffset, float freqBase,
            int rotaryDimension, boolean isNeox, float positionScale) {
        return fallback("applyRoPE", () -> wrap(cpuFallback.applyRoPE(
                input, posOffset, freqBase, rotaryDimension, isNeox, positionScale)));
    }

    /**
     * Explicit per-token positions currently use the CPU implementation until
     * the native Metal bridge accepts a position-ID buffer.
     */
    @Override
    public Tensor applyRoPE(Tensor input, float freqBase, int rotaryDimension,
            boolean isNeox, float positionScale, long[] positionIds) {
        return fallback("applyRoPE", () -> wrap(cpuFallback.applyRoPE(
                input, freqBase, rotaryDimension, isNeox, positionScale, positionIds)));
    }

    @Override
    public Tensor applyRoPE(Tensor input, int posOffset, float freqBase, boolean isNeox) {
        // The legacy native bridge only receives N and headDim. It cannot
        // distinguish batch, head, and sequence coordinates, so flattened
        // rank-3/rank-4 inputs would receive incorrect positions. Keep native
        // dispatch limited to [sequence, headDim] until the shape-aware kernel
        // and bridge are available.
        if (!isNative || input.dtype() != DType.F32 || input.shape().rank() != 2) {
            return fallback("applyRoPE", () -> wrap(cpuFallback.applyRoPE(input, posOffset, freqBase, isNeox)));
        }

        int n = Math.toIntExact(input.numel());
        int headDim = Math.toIntExact(input.shape().dim(input.shape().rank() - 1)); // Last dimension is headDim

        HostAccessibleStorage bufferOut = allocateHostStorage((long) n * 4);
        return dispatchOutputObserved("applyRoPE",
                bufferOut,
                () -> metalBinding.rope(bufferOut.segment(), segment(input), n, headDim, posOffset, freqBase,
                        isNeox),
                () -> fallback("applyRoPE", () -> wrap(cpuFallback.applyRoPE(input, posOffset, freqBase, isNeox))),
                output -> new DefaultTensor(input.shape(), DType.F32, DeviceType.METAL, output, this));
    }


    @Override
    public Tensor cat(List<Tensor> tensors, int axis) {
        return fallback("cat", () -> wrap(cpuFallback.cat(tensors, axis)));
    }

    @Override
    public long numel(Tensor a) {
        return cpuFallback.numel(a);
    }
}
