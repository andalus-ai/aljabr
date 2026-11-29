package tech.kayys.aljabr.core.nn;

import java.util.List;
import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.Tensor;

/**
 * Gated GELU projection used by diffusion transformer feed-forward networks.
 *
 * <p>For an input whose final dimension is {@code inputDim}, the projection
 * produces {@code 2 * hiddenDim} features, splits them into value and gate
 * halves, and returns {@code value * GELU(gate)}. All leading dimensions are
 * preserved.</p>
 *
 * <p>The module owns its projection parameters. Input is borrowed and output
 * is newly owned by the caller.</p>
 */
public final class GEGLU extends NNModule {

    private final long inputDim;
    private final long hiddenDim;
    private final Linear projection;

    public GEGLU(ComputeBackend backend, long inputDim, long hiddenDim) {
        super(backend);
        if (inputDim <= 0 || hiddenDim <= 0) {
            throw new IllegalArgumentException("inputDim and hiddenDim must be positive");
        }
        this.inputDim = inputDim;
        this.hiddenDim = hiddenDim;
        this.projection = registerModule(
                "projection", new Linear(backend, inputDim, Math.multiplyExact(hiddenDim, 2)));
    }

    @Override
    public Tensor forward(Tensor input) {
        Objects.requireNonNull(input, "input must not be null");
        validateInputBackend(input);
        if (input.shape().rank() < 2 || input.shape().dim(input.shape().rank() - 1) != inputDim) {
            throw new IllegalArgumentException(
                    "GEGLU expected final dimension " + inputDim + " but got " + input.shape());
        }

        long[] inputShape = input.shape().dims();
        long leadingElements = 1;
        for (int axis = 0; axis < inputShape.length - 1; axis++) {
            leadingElements = Math.multiplyExact(leadingElements, inputShape[axis]);
        }

        Tensor flattened = null;
        Tensor projected = null;
        List<Tensor> chunks = null;
        Tensor activatedGate = null;
        try {
            flattened = input.reshape(leadingElements, inputDim);
            projected = projection.forward(flattened);
            chunks = projected.split(1, 2);
            Tensor value = chunks.get(0);
            Tensor gate = chunks.get(1);
            activatedGate = gate.gelu();
            Tensor gated = value.mul(activatedGate);
            try {
                long[] outputShape = inputShape.clone();
                outputShape[outputShape.length - 1] = hiddenDim;
                return gated.reshape(outputShape);
            } finally {
                gated.release();
            }
        } finally {
            if (chunks != null) {
                chunks.forEach(Tensor::release);
            }
            if (activatedGate != null) activatedGate.release();
            if (projected != null) projected.release();
            if (flattened != null) flattened.release();
        }
    }

    public long inputDim() { return inputDim; }
    public long hiddenDim() { return hiddenDim; }
}
