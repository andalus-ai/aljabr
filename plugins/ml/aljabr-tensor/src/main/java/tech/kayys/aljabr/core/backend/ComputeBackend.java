package tech.kayys.aljabr.core.backend;

import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.DeviceType;
import tech.kayys.aljabr.core.memory.Buffer;
import tech.kayys.aljabr.core.memory.CpuBuffer;
import tech.kayys.aljabr.core.memory.TensorStorage;
import tech.kayys.aljabr.core.memory.HostAccessibleStorage;
import java.lang.foreign.MemorySegment;
import java.util.List;

/**
 * Backend SPI for tensor compute operations.
 *
 * <p>
 * Implementations must provide hardware-specific kernels for all methods.
 * This interface mirrors the full op-set of {@code libtorch::nn::functional}
 * so that {@code aljabr-runner-libtorch} can swap its native LibTorch FFM calls
 * for pure aljabr backends without changing caller code.
 *
 * <p>
 * All methods receive fully-allocated tensors and return a new tensor
 * backed by memory appropriate for the backend (off-heap for CPU/GPU).
 * Operations are strictly mathematical; they do not modify the input
 * {@code Tensor}
 * instances.
 * 
 * <p>
 * Performance note: Backends are expected to leverage SIMD or GPU acceleration
 * where possible, keeping the heavy lifting completely off the Java heap to
 * minimize
 * GC pressure and maximize throughput.
 * @author bhangun
 */
public interface ComputeBackend extends AutoCloseable {

    /**
     * Returns the storage relationship guaranteed by this backend for an
     * operation output. The default is deliberately UNKNOWN: graph planners
     * must not infer fresh allocation or view semantics from operation names.
     *
     * <p>The arguments use the same immutable operation-argument representation
     * as the graph node. Backends should report a guarantee only when it holds
     * for every valid execution covered by that contract.</p>
     */
    default TensorOutputStorageContract outputStorageContract(
            tech.kayys.aljabr.core.tensor.lazy.OpType operation, java.util.List<tech.kayys.aljabr.core.tensor.lazy.GraphStructureKey.Argument> arguments) {
        java.util.Objects.requireNonNull(operation, "operation");
        return TensorOutputStorageContract.unknown();
    }

    /**
     * Reports physical allocation requirements for an operation output.
     * Logical bytes are an estimate, not a capacity guarantee. Backends must
     * return unknown requirements unless they can guarantee the properties
     * for all executions covered by the supplied operation and arguments.
     * Reuse permission does not establish lifetime or synchronization safety.
     */
    default StorageAllocationRequirements outputAllocationRequirements(
            tech.kayys.aljabr.core.tensor.lazy.OpType operation,
            java.util.List<tech.kayys.aljabr.core.tensor.lazy.GraphStructureKey.Argument> arguments,
            java.util.OptionalLong logicalBytes) {
        java.util.Objects.requireNonNull(operation, "operation");
        java.util.Objects.requireNonNull(arguments, "arguments");
        java.util.Objects.requireNonNull(logicalBytes, "logicalBytes");
        return StorageAllocationRequirements.unknown();
    }

    /**
     * Releases resources owned by this backend instance. Stateless backends
     * need not override this method. Provider sessions close each distinct
     * backend instance they own when the session is closed.
     */
    @Override
    default void close() {
        // Most CPU and compatibility backends do not own closeable resources.
    }


    /**
     * Allocates host-accessible storage for a tensor created from host data.
     *
     * <p>Legacy host-accessible allocation entry point. New tensor creation
     * should use {@link #allocateStorage(long)} so backends can return opaque
     * device-local storage without fabricating a host {@link Buffer}.</p>
     *
     * @param sizeBytes required storage capacity in bytes
     * @return a live buffer with at least {@code sizeBytes} capacity
     */
    default Buffer allocate(long sizeBytes) {
        return new CpuBuffer(sizeBytes);
    }

    /**
     * Allocates backend-neutral tensor storage.
     *
     * <p>The default preserves compatibility with host-buffer backends.
     * Device-memory backends should override this method and
     * {@link #copyFromHost(TensorStorage, MemorySegment, long)}.</p>
     */
    default TensorStorage allocateStorage(long sizeBytes) {
        return allocate(sizeBytes);
    }

    /**
     * Validates whether this backend can copy {@code source} into
     * {@code destination} without modifying either tensor. Device backends
     * should override this method when their storage compatibility rules differ
     * from the host-accessible default.
     */
    default void validateCopyInto(Tensor destination, Tensor source) {
        if (destination == null || source == null) {
            throw new NullPointerException("destination and source tensors must not be null");
        }
        if (!java.util.Arrays.equals(destination.shape().dims(), source.shape().dims())) {
            throw new IllegalArgumentException("Tensor copy shape mismatch: destination="
                    + destination.shape() + ", source=" + source.shape());
        }
        if (destination.dtype() != source.dtype()) {
            throw new IllegalArgumentException("Tensor copy dtype mismatch: destination="
                    + destination.dtype() + ", source=" + source.dtype());
        }
        long sizeBytes = destination.dtype().memoryFootprintBytes(destination.numel());
        TensorStorage destinationStorage = destination.storage();
        TensorStorage sourceStorage = source.storage();
        if (destinationStorage.sizeBytes() < sizeBytes || sourceStorage.sizeBytes() < sizeBytes) {
            throw new IllegalArgumentException("Tensor copy storage is smaller than required " + sizeBytes + " bytes");
        }
        if (!(destinationStorage instanceof HostAccessibleStorage)
                || !(sourceStorage instanceof HostAccessibleStorage)) {
            throw new UnsupportedOperationException("Backend " + getClass().getName()
                    + " must implement validateCopyInto for non-host-accessible tensor storage");
        }
    }

    /**
     * Copies the logical contents of {@code source} into the already allocated
     * {@code destination} tensor without replacing its storage or metadata.
     *
     * <p>The default implementation supports host-accessible storage. Backends
     * with opaque or device-local storage must override this method and perform
     * the appropriate storage transfer. The destination backend owns this
     * operation, so callers do not need to inspect concrete tensor or storage
     * implementations.</p>
     *
     * @param destination tensor whose contents will be replaced
     * @param source tensor supplying the contents
     * @throws IllegalArgumentException when tensor metadata or storage capacity
     *         is incompatible
     * @throws UnsupportedOperationException when this backend cannot access
     *         either storage representation
     */
    default void copyInto(Tensor destination, Tensor source) {
        if (destination == null || source == null) {
            throw new NullPointerException("destination and source tensors must not be null");
        }
        if (!java.util.Arrays.equals(destination.shape().dims(), source.shape().dims())) {
            throw new IllegalArgumentException("Tensor copy shape mismatch: destination="
                    + destination.shape() + ", source=" + source.shape());
        }
        if (destination.dtype() != source.dtype()) {
            throw new IllegalArgumentException("Tensor copy dtype mismatch: destination="
                    + destination.dtype() + ", source=" + source.dtype());
        }
        validateCopyInto(destination, source);
        long sizeBytes = destination.dtype().memoryFootprintBytes(destination.numel());
        TensorStorage destinationStorage = destination.storage();
        TensorStorage sourceStorage = source.storage();
        if (destinationStorage == sourceStorage || sizeBytes == 0) {
            return;
        }
        HostAccessibleStorage destinationHost = (HostAccessibleStorage) destinationStorage;
        HostAccessibleStorage sourceHost = (HostAccessibleStorage) sourceStorage;
        destinationHost.segment().asSlice(0, sizeBytes)
                .copyFrom(sourceHost.segment().asSlice(0, sizeBytes));
    }

    /**
     * Copies host data into backend-owned storage. The default implementation
     * supports host-accessible storage; device-memory backends must override
     * this method to perform an explicit host-to-device transfer.
     */
    default void copyFromHost(TensorStorage destination, MemorySegment source, long sizeBytes) {
        if (!(destination instanceof HostAccessibleStorage hostStorage)) {
            throw new UnsupportedOperationException(
                    "Backend " + getClass().getName()
                            + " must implement copyFromHost for non-host-accessible storage");
        }
        if (sizeBytes < 0 || sizeBytes > source.byteSize()
                || sizeBytes > hostStorage.sizeBytes()) {
            throw new IllegalArgumentException("Invalid host copy size: " + sizeBytes);
        }
        hostStorage.segment().asSlice(0, sizeBytes).copyFrom(source.asSlice(0, sizeBytes));
    }

    /**
     * Device identity used for tensors allocated by this backend.
     *
     * <p>Backends that transparently fall back to another device should
     * report the device actually used.</p>
     */
    default DeviceType deviceType() {
        return DeviceType.CPU;
    }

    /**
     * Creates an independently owned canonical row-major copy of the input's
     * logical values. Implementations must honor the input layout rather than
     * copying its physical storage range verbatim.
     *
     * <p>The returned tensor must preserve shape and dtype, use storage offset
     * zero and canonical contiguous strides, and not alias the input storage.
     * The default is unsupported so providers cannot accidentally expose an
     * incorrect raw-storage copy as a materialization implementation.</p>
     */
    default Tensor contiguous(Tensor input) {
        throw new UnsupportedOperationException(
                "Contiguous materialization is not supported by backend " + getClass().getName());
    }

    // ── Element-wise binary ───────────────────────────────────────────
    /** Selects {@code selected} where an I8/INT8 mask is 1, otherwise {@code otherwise}. */
    default Tensor where(Tensor condition, Tensor selected, Tensor otherwise) {
        throw new UnsupportedOperationException("Binary selection is not supported by backend " + getClass().getName());
    }

    /** Fused soft blend: alpha * edited + (1 - alpha) * original. */
    default Tensor blend(Tensor alpha, Tensor edited, Tensor original) {
        throw new UnsupportedOperationException("Soft blending is not supported by backend " + getClass().getName());
    }

    Tensor add(Tensor a, Tensor b);

    Tensor sub(Tensor a, Tensor b);

    Tensor mul(Tensor a, Tensor b);

    Tensor div(Tensor a, Tensor b);

    // ── Scalar operations ─────────────────────────────────────────────
    Tensor mul(Tensor a, float scalar);

    Tensor div(Tensor a, float scalar);

    Tensor addScalar(Tensor a, float scalar);

    // ── Linear algebra ────────────────────────────────────────────────
    Tensor matmul(Tensor a, Tensor b);

    Tensor embedding(Tensor weight, Tensor input, long paddingIdx);

    default Tensor applyRoPE(Tensor input, int posOffset, float freqBase, boolean isNeox) {
        throw new UnsupportedOperationException("RoPE is not supported by backend " + getClass().getName());
    }

    /** Configurable rotary embedding; default supports standard full-dimension RoPE only. */
    default Tensor applyRoPE(Tensor input, int posOffset, float freqBase,
            int rotaryDimension, boolean isNeox, float positionScale) {
        if (rotaryDimension != input.shape().dim(3) || positionScale != 1.0f) {
            throw new UnsupportedOperationException("Configurable RoPE is not supported by backend " + getClass().getName());
        }
        return applyRoPE(input, posOffset, freqBase, isNeox);
    }

    /**
     * Applies RoPE using explicit position IDs in batch-major [batch, sequence] order.
     * The array must contain exactly batch * sequence entries.
     */
    default Tensor applyRoPE(Tensor input, float freqBase, int rotaryDimension,
            boolean isNeox, float positionScale, long[] positionIds) {
        if (input == null || positionIds == null) throw new NullPointerException("input and positionIds are required");
        long batch = input.shape().dim(0), sequence = input.shape().dim(2);
        if (positionIds.length != Math.multiplyExact(batch, sequence)) {
            throw new IllegalArgumentException("positionIds length must equal batch * sequence");
        }
        long offset = positionIds[0];
        for (int b = 0; b < batch; b++) for (int s = 0; s < sequence; s++) {
            if (positionIds[b * Math.toIntExact(sequence) + s] != offset + s) {
                throw new UnsupportedOperationException("Backend does not support non-contiguous or batch-specific RoPE position IDs");
            }
        }
        return applyRoPE(input, Math.toIntExact(offset), freqBase, rotaryDimension, isNeox, positionScale);
    }

    // ── Shape manipulation ────────────────────────────────────────────
    /**
     * Concatenates tensors along an existing dimension.
     *
     * <p>The default is intentionally unsupported; a backend must provide a
     * storage-aware implementation rather than forcing tensors through host
     * arrays.</p>
     */
    default Tensor cat(List<Tensor> tensors, int axis) {
        throw new UnsupportedOperationException(
                "Tensor concatenation is not supported by backend " + getClass().getName());
    }

    Tensor reshape(Tensor a, long... newShape);

    Tensor slice(Tensor a, long[] offsets, long[] sizes);

    /** Axis-wise selection; providers must preserve index order and duplicates. */
    default Tensor indexSelect(Tensor input, int axis, Tensor indices) {
        throw new UnsupportedOperationException(
                "Index selection is not supported by backend " + getClass().getName());
    }

    /**
     * Adds values from {@code source} into {@code input} at the axis positions
     * specified by {@code indices}. The operation returns a new tensor and
     * does not mutate either input tensor. Backends may override this method
     * with a native implementation; the default fails explicitly when the
     * operation is unsupported.
     *
     * @param input destination values to copy before applying additions
     * @param axis axis indexed by {@code indices}
     * @param indices one-dimensional integer indices along {@code axis}
     * @param source values to add at the indexed positions
     * @return a new tensor containing the accumulated values
     */
    default Tensor indexAdd(Tensor input, int axis, Tensor indices, Tensor source) {
        throw new UnsupportedOperationException(
                "Index addition is not supported by backend " + getClass().getName());
    }


    /**
     * Returns equal, non-empty slices along an axis. Negative axes count from
     * the final dimension; the axis size must be evenly divisible by parts.
     */
    List<Tensor> split(Tensor a, int axis, int parts);

    Tensor flatten(Tensor a);

    /**
     * Inserts a singleton dimension at {@code dim}. Valid axes are in
     * {@code [-rank - 1, rank]}; negative axes are normalized against the
     * rank-plus-one output dimensions.
     */
    Tensor unsqueeze(Tensor a, int dim);

    /**
     * Removes all singleton dimensions. For compatibility, when every
     * dimension is removed (including scalar input), the result has shape [1].
     */
    Tensor squeeze(Tensor a);

    /** Swaps the final two dimensions. Inputs must have rank at least two. */
    Tensor transpose(Tensor a);

    /**
     * Swaps two dimensions. Axes in {@code [-rank, rank)} are valid;
     * negative axes count from the final dimension and equal axes are a no-op.
     */
    Tensor transpose(Tensor a, int dim0, int dim1);

    // ── Reduction ─────────────────────────────────────────────────────
    Tensor softmax(Tensor a);

    Tensor softmax(Tensor a, int dim);

    Tensor logSoftmax(Tensor a, int dim);

    Tensor mean(Tensor a);

    Tensor mean(Tensor a, int dim, boolean keepDim);

    Tensor sum(Tensor a);

    Tensor sum(Tensor a, int dim, boolean keepDim);

    Tensor max(Tensor a);

    /** Computes maximum values along one axis, optionally retaining that axis. */
    default Tensor max(Tensor a, int dim, boolean keepDim) {
        throw new UnsupportedOperationException(
                "Axis-wise maximum reduction is not supported by backend " + getClass().getName());
    }

    /**
     * Computes a global maximum and its first winning logical flat index.
     * The returned values tensor is owned by the caller and has shape [1].
     * Providers must reject NaN inputs because NaN ordering is not defined
     * by this indexed-reduction contract. Equal finite values select the
     * lowest logical flat index, independent of physical tensor layout.
     */
    default MaxReductionResult maxWithIndex(Tensor a) {
        throw new UnsupportedOperationException(
                "Indexed maximum reduction is not supported by backend " + getClass().getName());
    }

    /**
     * Computes maxima along one axis and returns the first winning logical flat
     * source index for every output element. NaN values are rejected so winner
     * selection is deterministic. The caller owns {@code values}; indices are
     * immutable metadata and are defensively copied.
     */
    default AxisMaxReductionResult maxWithIndex(Tensor a, int dim, boolean keepDim) {
        throw new UnsupportedOperationException(
                "Indexed axis-wise maximum reduction is not supported by backend " + getClass().getName());
    }

    /** Result of an indexed axis-wise maximum reduction. */
    record AxisMaxReductionResult(Tensor values, int axis, boolean keepDim, long[] winningIndices) {
        public AxisMaxReductionResult {
            java.util.Objects.requireNonNull(values, "values");
            winningIndices = java.util.Objects.requireNonNull(winningIndices, "winningIndices").clone();
            if (axis < 0) {
                throw new IllegalArgumentException("Reduction axis must be normalized and non-negative");
            }
            for (long index : winningIndices) {
                if (index < 0) throw new IllegalArgumentException("Winning indices must be non-negative");
            }
            if (values.numel() != winningIndices.length) {
                throw new IllegalArgumentException("Winning-index count must equal output element count");
            }
        }

        @Override
        public long[] winningIndices() {
            return winningIndices.clone();
        }
    }

    /** Result of a global maximum reduction. The caller owns {@code values}. */
    record MaxReductionResult(Tensor values, long index) {
        public MaxReductionResult {
            java.util.Objects.requireNonNull(values, "values");
            if (index < 0) {
                throw new IllegalArgumentException("Maximum index must be non-negative");
            }
        }
    }

    /** Element-wise sign; backends may override when the operation is supported. */
    default Tensor sign(Tensor a) {
        throw new UnsupportedOperationException("Sign is not supported by backend " + getClass().getName());
    }

    Tensor abs(Tensor a);

    // ── Activations ───────────────────────────────────────────────────
    Tensor relu(Tensor a);

    Tensor gelu(Tensor a);

    Tensor silu(Tensor a);

    Tensor sigmoid(Tensor a);

    Tensor tanh(Tensor a);

    Tensor sqrt(Tensor a);

    Tensor exp(Tensor a);

    /** Element-wise sine. Backends must implement this before advertising trigonometric support. */
    default Tensor sin(Tensor a) {
        throw new UnsupportedOperationException("Sine is not supported by " + getClass().getName());
    }

    /** Element-wise cosine. Backends must implement this before advertising trigonometric support. */
    default Tensor cos(Tensor a) {
        throw new UnsupportedOperationException("Cosine is not supported by " + getClass().getName());
    }

    Tensor log(Tensor a);

    /** Numerically stable element-wise softplus. */
    default Tensor softplus(Tensor a) {
        throw new UnsupportedOperationException("Softplus is not supported by backend " + getClass().getName());
    }

    Tensor pow(Tensor a, float exponent);

    // ── Normalization ─────────────────────────────────────────────────
    /**
     * Layer normalization over the last {@code normalizedShape.length} dimensions.
     *
     * @param input           input tensor of any shape
     * @param normalizedShape shape of the last N dims to normalize (e.g.
     *                        {@code [hiddenDim]})
     * @param weight          optional learnable scale (gamma), may be null
     * @param bias            optional learnable shift (beta), may be null
     * @param eps             small value for numerical stability (typically 1e-5)
     */
    Tensor layerNorm(Tensor input, long[] normalizedShape, Tensor weight, Tensor bias, float eps);

    /**
     * RMS normalization (used in Llama, Gemma, Mistral).
     *
     * @param input  input tensor [seq, hidden]
     * @param weight learnable scale (gamma)
     * @param eps    epsilon for numerical stability
     */
    Tensor rmsNorm(Tensor input, Tensor weight, float eps);

    /**
     * Batch normalization (used in CNNs).
     */
    Tensor batchNorm(Tensor input, Tensor weight, Tensor bias,
            Tensor runningMean, Tensor runningVar,
            boolean training, float momentum, float eps);

    // ── Convolution / Pooling ─────────────────────────────────────────
    /**
     * 2D convolution.
     *
     * @param input    [N, C_in, H, W]
     * @param weight   [C_out, C_in/groups, kH, kW]
     * @param bias     optional [C_out], may be null
     * @param stride   stride
     * @param padding  zero-padding
     * @param dilation dilation
     * @param groups   blocked connections
     */
    Tensor conv2d(Tensor input, Tensor weight, Tensor bias,
            int stride, int padding, int dilation, int groups);

    /**
     * Nearest-neighbor resize for NCHW tensors.
     *
     * <p>Backends may implement this operation natively. The default fails
     * explicitly so unsupported backends never silently return the input.</p>
     */
    default Tensor upsampleNearest2d(Tensor input, int outputH, int outputW) {
        throw new UnsupportedOperationException(
                "Nearest-neighbor 2D upsampling is not supported by backend " + getClass().getName());
    }

    /** 2D max pooling. */
    Tensor maxPool2d(Tensor input, int kernelSize, int stride, int padding);

    /** 2D adaptive average pooling. */
    Tensor adaptiveAvgPool2d(Tensor input, int outputH, int outputW);

    // ── Regularization ────────────────────────────────────────────────
    /**
     * Applies dropout during training (sets random elements to zero).
     * During inference ({@code training=false}) this is a no-op returning
     * {@code input} as-is.
     */
    Tensor dropout(Tensor input, float p, boolean training);

    // ── Loss functions ────────────────────────────────────────────────
    Tensor crossEntropy(Tensor pred, Tensor target);

    Tensor binaryCrossEntropy(Tensor pred, Tensor target);

    // ── Memory / device ───────────────────────────────────────────────
    Tensor attention(Tensor Q, Tensor K, Tensor V);

    /**
     * Grouped-query scaled dot-product attention for Q[B,Hq,Sq,D] and
     * K/V[B,Hkv,Sk,D]. Query heads must be divisible by KV heads.
     *
     * <p>Backends with a native GQA kernel should override this operation.
     * The default fails explicitly so model code never silently expands
     * device-resident K/V tensors on the Java side.</p>
     */
    default Tensor attentionGqa(Tensor Q, Tensor K, Tensor V, Tensor additiveMask, boolean causal) {
        throw new UnsupportedOperationException(
                "Grouped-query attention is not supported by backend " + getClass().getName());
    }

    /**
     * Attention with an optional additive [queryLength, keyLength] shared mask
     * or [batch, queryLength, keyLength] per-example mask. Negative infinity
     * suppresses a key. Causal mode permits keyIndex <= queryIndex.
     * Backends without masked attention support must fail explicitly.
     */
    default Tensor attention(Tensor Q, Tensor K, Tensor V, Tensor additiveMask, boolean causal) {
        if (additiveMask == null && !causal) return attention(Q, K, V);
        throw new UnsupportedOperationException(
                "Masked attention is not supported by backend " + getClass().getName());
    }

    Tensor zerosLike(Tensor a);

    Tensor cast(Tensor a, tech.kayys.aljabr.core.tensor.DType dtype);

    Tensor to(Tensor a, tech.kayys.aljabr.core.tensor.DeviceType device);

    long numel(Tensor a);
}
