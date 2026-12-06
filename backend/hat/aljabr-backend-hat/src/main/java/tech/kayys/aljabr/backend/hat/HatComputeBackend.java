package tech.kayys.aljabr.backend.hat;

import org.jboss.logging.Logger;
import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;
import java.util.List;
import java.lang.foreign.Arena;
import optkl.util.carriers.ArenaAndLookupCarrier;
import hat.Accelerator.Compute;
import jdk.incubator.code.Reflect;

/**
 * Hybrid HAT compute backend.
 *
 * <p>F32 rank-2 matrix multiplication is currently dispatched through Project
 * Babylon HAT. Operations without a HAT kernel are delegated to the CPU backend.
 * Those fallback operations intentionally return CPU-owned tensors whose
 * {@link Tensor#backend()} and device metadata identify the CPU backend that
 * performed the operation; results are not copied back into HAT storage.</p>
 *
 * <p>This is an explicit hybrid execution strategy, not a claim that every
 * operation runs on HAT. Callers that require HAT execution for a particular
 * operation must check backend capability before dispatch.</p>
 *
 * <p>HAT resource lifecycle is currently constrained by the upstream Babylon
 * API: {@code hat.Accelerator} and its {@code hat.backend.Backend} do not expose
 * a close contract. This backend therefore reuses one lazily-created
 * Accelerator for its lifetime and closes only the per-dispatch shared arenas
 * that it creates for temporary tensor buffers. Closing an Aljabr provider
 * session closes the session contract, but cannot explicitly dispose the
 * Accelerator's internal backend arena or cached compute contexts. Do not
 * construct an Accelerator per operation. Revisit this limitation when HAT
 * exposes an explicit backend/accelerator shutdown API.</p>
 */
public class HatComputeBackend implements ComputeBackend {
    private static final Logger LOG = Logger.getLogger(HatComputeBackend.class);
    private final CpuBackend cpuFallback;
<<<<<<< HEAD
=======
    private final boolean ownsCpuFallback;
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563

    /*
     * HAT's Java multi-threaded backend reuses mutable dispatch state, and
     * Accelerator caches ComputeContext instances in a non-concurrent map.
     * Keep one accelerator per Aljabr backend, but serialize access until HAT
     * exposes a verified concurrent-dispatch contract.
     */
    private final Object hatExecutionLock = new Object();
    private hat.Accelerator accelerator;

<<<<<<< HEAD
    public HatComputeBackend() {
        this(new CpuBackend());
    }

    /**
     * Creates a HAT backend using the supplied, explicitly owned CPU fallback.
     * Provider sessions may expose this same fallback instance under its own
     * backend id so operation-support metadata resolves to an actual backend.
     */
    public HatComputeBackend(CpuBackend cpuFallback) {
        LOG.info("Initializing HAT Compute Backend...");
        this.cpuFallback = java.util.Objects.requireNonNull(cpuFallback, "cpuFallback");
        LOG.info("HAT Compute Backend initialized successfully with CPU fallback.");
    }

=======
    /**
     * Creates a HAT backend with a CPU fallback owned by this backend.
     */
    public HatComputeBackend() {
        this(new CpuBackend(), true);
    }

    /**
     * Creates a HAT backend using a caller-owned CPU fallback.
     *
     * <p>The caller remains responsible for closing the supplied fallback.
     * Provider sessions may expose the same instance under its own backend id
     * and close both session-owned backends independently.</p>
     */
    public HatComputeBackend(CpuBackend cpuFallback) {
        this(cpuFallback, false);
    }

    private HatComputeBackend(CpuBackend cpuFallback, boolean ownsCpuFallback) {
        LOG.info("Initializing HAT Compute Backend...");
        this.cpuFallback = java.util.Objects.requireNonNull(cpuFallback, "cpuFallback");
        this.ownsCpuFallback = ownsCpuFallback;
        LOG.info("HAT Compute Backend initialized successfully with CPU fallback.");
    }

    /**
     * Releases resources owned by this backend. The Babylon Accelerator has no
     * upstream close contract; an internally-created CPU fallback is still
     * closed here. Injected fallbacks remain owned by their caller.
     */
    @Override
    public void close() {
        if (ownsCpuFallback) {
            cpuFallback.close();
        }
    }

>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    private UnsupportedOperationException unimplemented(String op) {
        return new UnsupportedOperationException("HAT backend does not yet implement: " + op);
    }

    @Override
    public Tensor add(Tensor a, Tensor b) {
        return cpuFallback.add(a, b);
    }

    @Override
    public Tensor sub(Tensor a, Tensor b) {
        return cpuFallback.sub(a, b);
    }

    @Override
    public Tensor mul(Tensor a, Tensor b) {
        return cpuFallback.mul(a, b);
    }

    @Override
    public Tensor matmul(Tensor a, Tensor b) {
        java.util.Objects.requireNonNull(a, "left matrix must not be null");
        java.util.Objects.requireNonNull(b, "right matrix must not be null");

        if (a.shape().rank() != 2 || b.shape().rank() != 2) {
            throw new IllegalArgumentException("HAT matmul currently supports rank-2 matrices only");
        }
        if (a.dtype() != tech.kayys.aljabr.core.tensor.DType.F32
                || b.dtype() != tech.kayys.aljabr.core.tensor.DType.F32) {
            throw new IllegalArgumentException("HAT matmul currently supports F32 tensors only");
        }

        long[] aShape = a.shape().dims();
        long[] bShape = b.shape().dims();
        int rows = Math.toIntExact(aShape[0]);
        int reductionSize = Math.toIntExact(aShape[1]);
        int rightReductionSize = Math.toIntExact(bShape[0]);
        int columns = Math.toIntExact(bShape[1]);
        if (reductionSize != rightReductionSize) {
            throw new IllegalArgumentException("Matrix dimension mismatch: "
                    + reductionSize + " != " + rightReductionSize);
        }

        int leftLength = Math.toIntExact(a.numel());
        int rightLength = Math.toIntExact(b.numel());
        int outputLength = Math.multiplyExact(rows, columns);
        float[] result = new float[outputLength];
        if (outputLength == 0 || reductionSize == 0) {
            return TensorFactory.of(result, this, rows, columns);
        }

        synchronized (hatExecutionLock) {
            if (accelerator == null) {
                accelerator = new hat.Accelerator(java.lang.invoke.MethodHandles.lookup());
            }

            /*
             * The stock Java HAT backend owns Arena.global(), so allocating
             * operation buffers through the Accelerator would retain every
             * allocation until process exit. Give these temporary buffers a
             * per-call shared arena instead. Shared (rather than confined) is
             * required because the HAT Java MT backend may access them from
             * worker threads. The arena is closed only after dispatch and
             * copy-out have completed.
             */
            try (Arena bufferArena = Arena.ofShared()) {
                ArenaAndLookupCarrier bufferCarrier =
                        ArenaAndLookupCarrier.of(
                                accelerator.lookup(), bufferArena);

                hat.buffer.F32Array hatA = hat.buffer.F32Array.create(
                        bufferCarrier, leftLength);
                hat.buffer.F32Array hatB = hat.buffer.F32Array.create(
                        bufferCarrier, rightLength);
                hat.buffer.F32Array hatC = hat.buffer.F32Array.create(bufferCarrier, outputLength);

                hatA.copyFrom(a.toFloatArray());
                hatB.copyFrom(b.toFloatArray());

                accelerator.compute((@Reflect Compute) cc ->
                        HatMatmulKernel.mxmF32Dispatch(
                                cc, hatA, hatB, hatC, rows, columns, reductionSize));
                hatC.copyTo(result);
            }
        }

        // Tensor.toFloatArray() returns a copy. Construct the result from the
        // computed HAT values instead of attempting to mutate that exported copy.
        return TensorFactory.of(result, this, rows, columns);
    }

    @Override
    public Tensor div(Tensor a, Tensor b) {
        return cpuFallback.div(a, b);
    }

    @Override
    public Tensor mul(Tensor a, float scalar) {
        return cpuFallback.mul(a, scalar);
    }

    @Override
    public Tensor div(Tensor a, float scalar) {
        return cpuFallback.div(a, scalar);
    }

    @Override
    public Tensor addScalar(Tensor a, float scalar) {
        return cpuFallback.addScalar(a, scalar);
    }

    @Override
    public Tensor embedding(Tensor weight, Tensor input, long paddingIdx) {
        return cpuFallback.embedding(weight, input, paddingIdx);
    }

    @Override
    public Tensor reshape(Tensor a, long... newShape) {
        return cpuFallback.reshape(a, newShape);
    }

    @Override
    public Tensor slice(Tensor a, long[] offsets, long[] sizes) {
        return cpuFallback.slice(a, offsets, sizes);
    }

    @Override
    public List<Tensor> split(Tensor a, int axis, int parts) {
        return cpuFallback.split(a, axis, parts);
    }

    @Override
    public Tensor flatten(Tensor a) {
        return cpuFallback.flatten(a);
    }

    @Override
    public Tensor unsqueeze(Tensor a, int dim) {
        return cpuFallback.unsqueeze(a, dim);
    }

    @Override
    public Tensor squeeze(Tensor a) {
        return cpuFallback.squeeze(a);
    }

    @Override
    public Tensor transpose(Tensor a) {
        return cpuFallback.transpose(a);
    }

    @Override
    public Tensor transpose(Tensor a, int dim0, int dim1) {
        return cpuFallback.transpose(a, dim0, dim1);
    }

    @Override
    public Tensor softmax(Tensor a) {
        return cpuFallback.softmax(a);
    }

    @Override
    public Tensor softmax(Tensor a, int dim) {
        return cpuFallback.softmax(a, dim);
    }

    @Override
    public Tensor logSoftmax(Tensor a, int dim) {
        return cpuFallback.logSoftmax(a, dim);
    }

    @Override
    public Tensor mean(Tensor a) {
        return cpuFallback.mean(a);
    }

    @Override
    public Tensor mean(Tensor a, int dim, boolean keepDim) {
        return cpuFallback.mean(a, dim, keepDim);
    }

    @Override
    public Tensor sum(Tensor a) {
        return cpuFallback.sum(a);
    }

    @Override
    public Tensor sum(Tensor a, int dim, boolean keepDim) {
        return cpuFallback.sum(a, dim, keepDim);
    }

    @Override
    public Tensor max(Tensor a) {
        return cpuFallback.max(a);
    }

    @Override
    public Tensor max(Tensor a, int dim, boolean keepDim) {
        return cpuFallback.max(a, dim, keepDim);
    }

    @Override
    public ComputeBackend.AxisMaxReductionResult maxWithIndex(Tensor a, int dim, boolean keepDim) {
        return cpuFallback.maxWithIndex(a, dim, keepDim);
    }

    @Override
    public Tensor sign(Tensor a) {
        return cpuFallback.sign(a);
    }

    @Override
    public Tensor abs(Tensor a) {
        return cpuFallback.abs(a);
    }

    @Override
    public Tensor relu(Tensor a) {
        return cpuFallback.relu(a);
    }

    @Override
    public Tensor gelu(Tensor a) {
        return cpuFallback.gelu(a);
    }

    @Override
    public Tensor silu(Tensor a) {
        return cpuFallback.silu(a);
    }

    @Override
    public Tensor sigmoid(Tensor a) {
        return cpuFallback.sigmoid(a);
    }

    @Override
    public Tensor tanh(Tensor a) {
        return cpuFallback.tanh(a);
    }

    @Override
    public Tensor sqrt(Tensor a) {
        return cpuFallback.sqrt(a);
    }

    @Override
    public Tensor exp(Tensor a) {
        return cpuFallback.exp(a);
    }

    @Override
    public Tensor log(Tensor a) {
        return cpuFallback.log(a);
    }

    @Override
    public Tensor pow(Tensor a, float exponent) {
        return cpuFallback.pow(a, exponent);
    }

    @Override
    public Tensor layerNorm(Tensor input, long[] normalizedShape, Tensor weight, Tensor bias, float eps) {
        return cpuFallback.layerNorm(input, normalizedShape, weight, bias, eps);
    }

    @Override
    public Tensor rmsNorm(Tensor input, Tensor weight, float eps) {
        return cpuFallback.rmsNorm(input, weight, eps);
    }

    @Override
    public Tensor batchNorm(Tensor input, Tensor weight, Tensor bias, Tensor runningMean, Tensor runningVar,
            boolean training, float momentum, float eps) {
        return cpuFallback.batchNorm(input, weight, bias, runningMean, runningVar, training, momentum, eps);
    }

    @Override
    public Tensor conv2d(Tensor input, Tensor weight, Tensor bias, int stride, int padding, int dilation, int groups) {
        return cpuFallback.conv2d(input, weight, bias, stride, padding, dilation, groups);
    }

    @Override
    public Tensor maxPool2d(Tensor input, int kernelSize, int stride, int padding) {
        return cpuFallback.maxPool2d(input, kernelSize, stride, padding);
    }

    @Override
    public Tensor adaptiveAvgPool2d(Tensor input, int outputH, int outputW) {
        return cpuFallback.adaptiveAvgPool2d(input, outputH, outputW);
    }

    @Override
    public Tensor dropout(Tensor input, float p, boolean training) {
<<<<<<< HEAD
        return cpuFallback.dropout(input, p, training);
=======
        if (!training || p == 0f) {
            return input;
        }
        return cpuFallback.dropout(input, p, true);
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    }

    @Override
    public Tensor crossEntropy(Tensor pred, Tensor target) {
        return cpuFallback.crossEntropy(pred, target);
    }

    @Override
    public Tensor binaryCrossEntropy(Tensor pred, Tensor target) {
        return cpuFallback.binaryCrossEntropy(pred, target);
    }

    /**
     * Materializes a tensor into storage owned by the CPU fallback. HAT tensors
     * currently use host-accessible storage, but the explicit copy also
     * satisfies CpuBackend's backend-instance ownership check. Opaque storage
     * must provide a future transfer implementation rather than being read
     * through an unsafe cast.
     */
    private Tensor stageForCpu(Tensor input, String name) {
        java.util.Objects.requireNonNull(input, name + " must not be null");
        if (input.dtype() != tech.kayys.aljabr.core.tensor.DType.F32) {
            throw new UnsupportedOperationException("CPU attention requires F32 " + name);
        }
        return TensorFactory.of(input.toFloatArray(), cpuFallback, input.shape().dims());
    }

    @Override
    public Tensor attention(Tensor Q, Tensor K, Tensor V) {
        return attention(Q, K, V, null, false);
    }

    @Override
    public Tensor attention(Tensor Q, Tensor K, Tensor V, Tensor additiveMask, boolean causal) {
        try (Tensor cpuQ = stageForCpu(Q, "Q");
                Tensor cpuK = stageForCpu(K, "K");
                Tensor cpuV = stageForCpu(V, "V")) {
            if (additiveMask == null) {
                return cpuFallback.attention(cpuQ, cpuK, cpuV, null, causal);
            }
            try (Tensor cpuMask = stageForCpu(additiveMask, "additiveMask")) {
                return cpuFallback.attention(cpuQ, cpuK, cpuV, cpuMask, causal);
            }
        }
    }

    @Override
    public Tensor attentionGqa(
            Tensor Q, Tensor K, Tensor V, Tensor additiveMask, boolean causal) {
        try (Tensor cpuQ = stageForCpu(Q, "Q");
                Tensor cpuK = stageForCpu(K, "K");
                Tensor cpuV = stageForCpu(V, "V")) {
            if (additiveMask == null) {
                return cpuFallback.attentionGqa(cpuQ, cpuK, cpuV, null, causal);
            }
            try (Tensor cpuMask = stageForCpu(additiveMask, "additiveMask")) {
                return cpuFallback.attentionGqa(cpuQ, cpuK, cpuV, cpuMask, causal);
            }
        }
    }

    @Override
    public Tensor cat(List<Tensor> tensors, int axis) {
        java.util.Objects.requireNonNull(tensors, "tensors must not be null");
        List<Tensor> staged = new java.util.ArrayList<>(tensors.size());
        try {
            for (int i = 0; i < tensors.size(); i++) {
                staged.add(stageForCpu(tensors.get(i), "tensors[" + i + "]"));
            }
            return cpuFallback.cat(staged, axis);
        } finally {
            for (Tensor tensor : staged) tensor.close();
        }
    }

    @Override
    public Tensor upsampleNearest2d(Tensor input, int outputH, int outputW) {
        try (Tensor cpuInput = stageForCpu(input, "input")) {
            return cpuFallback.upsampleNearest2d(cpuInput, outputH, outputW);
        }
    }

    @Override
    public Tensor zerosLike(Tensor a) {
        return cpuFallback.zerosLike(a);
    }

    @Override
    public Tensor cast(Tensor a, tech.kayys.aljabr.core.tensor.DType dtype) {
        java.util.Objects.requireNonNull(a, "tensor must not be null");
        java.util.Objects.requireNonNull(dtype, "dtype must not be null");
        if (a.dtype() == dtype) {
            // A no-op cast preserves the original tensor and its HAT ownership.
            return a;
        }
        throw new UnsupportedOperationException(
                "HAT backend does not yet stage tensors for CPU dtype conversion: "
                        + a.dtype() + " -> " + dtype);
    }

    @Override
    public Tensor to(Tensor a, tech.kayys.aljabr.core.tensor.DeviceType device) {
        java.util.Objects.requireNonNull(a, "tensor must not be null");
        java.util.Objects.requireNonNull(device, "device must not be null");
        if (a.device() == device) {
            // A no-op device transfer must not change backend ownership.
            return a;
        }
        throw new UnsupportedOperationException(
                "HAT backend does not yet implement device transfer: "
                        + a.device() + " -> " + device);
    }

    @Override
    public long numel(Tensor a) {
        return cpuFallback.numel(a);
    }

    @Override
    public Tensor applyRoPE(Tensor input, int position, float theta, boolean isNeox) {
        try (Tensor cpuInput = stageForCpu(input, "input")) {
            return cpuFallback.applyRoPE(cpuInput, position, theta, isNeox);
        }
    }
}