package tech.kayys.aljabr.core.tensor.lazy;

import java.util.ArrayList;
import java.util.List;

import tech.kayys.aljabr.core.tensor.TensorFactory;

import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.autograd.BackwardFunction;

/**
 * Supplies local vector-Jacobian products for arithmetic graph operations.
 *
 * <p>Rules use backend-neutral Tensor operations. Binary arithmetic VJPs
 * reduce broadcasted contributions to each operand's original shape, while
 * unsupported operations remain unregistered.</p>
 */
public final class OperationBackwardFunctions {

    private OperationBackwardFunctions() {
    }

    public static BackwardFunction forOperation(OpType operation) {
        return switch (operation) {
            case CONTIGUOUS -> OperationBackwardFunctions::contiguous;
            case ADD -> OperationBackwardFunctions::add;
            case SUB -> OperationBackwardFunctions::subtract;
            case MUL -> OperationBackwardFunctions::multiply;
            case BLEND -> OperationBackwardFunctions::blend;
            case WHERE -> OperationBackwardFunctions::where;
            case DIV -> OperationBackwardFunctions::divide;
            case ADD_SCALAR -> OperationBackwardFunctions::addScalar;
            case MUL_SCALAR -> OperationBackwardFunctions::multiplyScalar;
            case DIV_SCALAR -> OperationBackwardFunctions::divideScalar;
            case MATMUL -> OperationBackwardFunctions::matmul;
            case RESHAPE, FLATTEN, UNSQUEEZE, SQUEEZE -> OperationBackwardFunctions::restoreInputShape;
            case TRANSPOSE -> OperationBackwardFunctions::transpose;
            case SLICE -> OperationBackwardFunctions::slice;
            case INDEX_SELECT -> OperationBackwardFunctions::indexSelect;
            case INDEX_ADD -> OperationBackwardFunctions::indexAdd;
            case CAT -> OperationBackwardFunctions::cat;
            case MEAN -> OperationBackwardFunctions::mean;
            case MAX -> OperationBackwardFunctions::max;
            case SUM -> OperationBackwardFunctions::sum;
            case RELU -> OperationBackwardFunctions::relu;
            case SILU -> OperationBackwardFunctions::silu;
            case GELU -> OperationBackwardFunctions::gelu;
            case SIGMOID -> OperationBackwardFunctions::sigmoid;
            case SOFTPLUS -> OperationBackwardFunctions::softplus;
            case TANH -> OperationBackwardFunctions::tanh;
            case EXP -> OperationBackwardFunctions::exp;
            case LOG -> OperationBackwardFunctions::log;
            case POW -> OperationBackwardFunctions::pow;
            case SIGN -> OperationBackwardFunctions::sign;
            case ABS -> OperationBackwardFunctions::abs;
            case SQRT -> OperationBackwardFunctions::sqrt;
            default -> null;
        };
    }

    /**
     * Materialization changes storage layout, not mathematical values. Its
     * vector-Jacobian product is therefore an identity copy of the upstream
     * gradient, with independent ownership for the graph executor.
     */
    private static Tensor[] contiguous(
            Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        return new Tensor[] { gradient.add(0.0f) };
    }

    /**
     * Reshape-like operations preserve element order, so their VJP restores
     * the exact shape of the original input. This also avoids squeeze's
     * all-singleton-dimensions behavior when undoing a single unsqueeze.
     */
    private static Tensor[] restoreInputShape(
            Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        return new Tensor[] { gradient.reshape(inputs.get(0).shape().dims()) };
    }

    /**
     * Embeds a sliced gradient back into the input domain. Padding is expressed
     * through backend concatenation so the VJP does not access host storage.
     * Backends that support slicing but not concatenation must provide the
     * corresponding backend capability before this VJP can execute.
     */
    private static Tensor[] slice(
            Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        Tensor input = inputs.get(0);
        long[] offsets = (long[]) arguments[0];
        long[] sizes = (long[]) arguments[1];
        if (offsets.length != input.shape().rank() || sizes.length != input.shape().rank()) {
            throw new IllegalArgumentException("Slice VJP metadata rank does not match input rank");
        }

        Tensor current = gradient;
        boolean ownsCurrent = false;
        try {
            for (int axis = 0; axis < offsets.length; axis++) {
                long beforeSize = offsets[axis];
                long afterSize = input.shape().dim(axis) - offsets[axis] - sizes[axis];
                if (beforeSize == 0 && afterSize == 0) {
                    continue;
                }

                long[] currentDims = current.shape().dims();
                List<Tensor> pieces = new ArrayList<>(3);
                Tensor before = null;
                Tensor after = null;
                Tensor expanded = null;
                try {
                    if (beforeSize > 0) {
                        long[] paddingDims = currentDims.clone();
                        paddingDims[axis] = beforeSize;
                        before = TensorFactory.zeros(input.backend(), paddingDims);
                        pieces.add(before);
                    }
                    pieces.add(current);
                    if (afterSize > 0) {
                        long[] paddingDims = currentDims.clone();
                        paddingDims[axis] = afterSize;
                        after = TensorFactory.zeros(input.backend(), paddingDims);
                        pieces.add(after);
                    }
                    expanded = input.backend().cat(pieces, axis);
                } finally {
                    if (before != null) before.release();
                    if (after != null) after.release();
                }

                if (ownsCurrent) current.release();
                current = expanded;
                ownsCurrent = true;
            }

            if (!ownsCurrent) {
                return new Tensor[] { gradient.add(0.0f) };
            }
            Tensor result = current;
            current = null;
            ownsCurrent = false;
            return new Tensor[] { result };
        } finally {
            if (ownsCurrent && current != null) current.release();
        }
    }


    /**
     * The VJP of indexSelect scatters the upstream slices back into the input
     * domain. indexAdd deliberately accumulates duplicate indices.
     */
    private static Tensor[] indexSelect(
            Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        Tensor input = inputs.get(0);
        Tensor indices = inputs.get(1);
        Tensor zeros = input.zerosLike();
        try {
            return new Tensor[] { zeros.indexAdd((int) arguments[0], indices, gradient), null };
        } finally {
            zeros.release();
        }
    }

    /**
     * The destination receives the upstream gradient unchanged; each source
     * slice receives the upstream values selected at its corresponding index.
     */
    private static Tensor[] indexAdd(
            Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        Tensor indices = inputs.get(1);
        Tensor destinationGradient = gradient.add(0.0f);
        try {
            Tensor sourceGradient = gradient.indexSelect((int) arguments[0], indices);
            return new Tensor[] { destinationGradient, null, sourceGradient };
        } catch (RuntimeException | Error failure) {
            destinationGradient.release();
            throw failure;
        }
    }

    /**
     * Routes each concatenated region of the upstream gradient to its source input.
     * The returned array follows the graph node's input order.
     */
    private static Tensor[] cat(
            Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        if (inputs.isEmpty()) {
            throw new IllegalArgumentException("CAT VJP requires at least one input");
        }
        int axis = (int) arguments[0];
        int rank = gradient.shape().rank();
        int normalizedAxis = normalizeDimension(axis, rank);
        Tensor[] gradients = new Tensor[inputs.size()];
        long offset = 0;
        try {
            for (int index = 0; index < inputs.size(); index++) {
                Tensor input = inputs.get(index);
                if (input.shape().rank() != rank) {
                    throw new IllegalArgumentException("CAT input rank does not match output rank");
                }
                long[] offsets = new long[rank];
                long[] sizes = input.shape().dims();
                offsets[normalizedAxis] = offset;
                gradients[index] = gradient.slice(offsets, sizes);
                offset = Math.addExact(offset, sizes[normalizedAxis]);
            }
            if (offset != gradient.shape().dim(normalizedAxis)) {
                throw new IllegalArgumentException("CAT input dimensions do not cover output gradient");
            }
            return gradients;
        } catch (RuntimeException | Error failure) {
            // A failed slice must remain the primary failure. Attempt every
            // release and attach cleanup failures rather than masking it or
            // abandoning later gradient slices.
            try {
                GraphExecutor.releaseAll(gradients);
            } catch (RuntimeException | Error cleanupFailure) {
                failure.addSuppressed(cleanupFailure);
            }
            throw failure;
        }
    }

    /** A dimension swap is its own inverse, including non-terminal axes. */
    private static Tensor[] transpose(
            Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        if (arguments.length == 0) {
            return new Tensor[] { gradient.transpose() };
        }
        return new Tensor[] { gradient.transpose((int) arguments[0], (int) arguments[1]) };
    }

    private static Tensor[] matmul(Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        Tensor left = inputs.get(0);
        Tensor right = inputs.get(1);
        int leftRank = left.shape().rank();
        int rightRank = right.shape().rank();
        Tensor rightTranspose = right.transpose(rightRank - 2, rightRank - 1);
        Tensor leftTranspose = left.transpose(leftRank - 2, leftRank - 1);
        Tensor leftExpandedGradient = null;
        Tensor rightExpandedGradient = null;
        try {
            leftExpandedGradient = gradient.matmul(rightTranspose);
            rightExpandedGradient = leftTranspose.matmul(gradient);
            Tensor leftGradient = reduceToInputShape(leftExpandedGradient, left);
            try {
                Tensor rightGradient = reduceToInputShape(rightExpandedGradient, right);
                return new Tensor[] { leftGradient, rightGradient };
            } catch (RuntimeException | Error failure) {
                leftGradient.release();
                throw failure;
            }
        } finally {
            rightTranspose.release();
            leftTranspose.release();
            if (leftExpandedGradient != null) leftExpandedGradient.release();
            if (rightExpandedGradient != null) rightExpandedGradient.release();
        }
    }

    /**
     * Global MAX routes the scalar upstream gradient to the backend-selected
     * first winning logical element. The saved index is supplied by GraphNode
     * metadata through the executor, not recomputed from potentially-mutated input.
     */
    private static Tensor[] max(
            Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        if (arguments.length == 0) {
            throw new UnsupportedOperationException(
                    "MAX backward requires a recorded winning-index reduction result");
        }
        Tensor input = inputs.get(0);
        if (arguments[0] instanceof Long winningIndex) {
            return scatterMaxGradient(input, gradient, new long[] { winningIndex });
        }
        if (arguments.length >= 3 && arguments[2] instanceof GraphNode.AxisMaxReductionMetadata metadata) {
            if (metadata.axis() != (int) arguments[0] || metadata.keepDim() != (boolean) arguments[1]) {
                throw new IllegalStateException("Axis-wise MAX metadata does not match recorded operation arguments");
            }
            return scatterMaxGradient(input, gradient, metadata.winningIndices());
        }
        throw new UnsupportedOperationException("MAX backward received an unsupported reduction metadata shape");
    }

    /**
     * Scatters each output gradient to its saved winning logical input index.
     * Flattening both tensors preserves the output's row-major correspondence
     * with the per-output indices regardless of keepDim.
     */
    private static Tensor[] scatterMaxGradient(Tensor input, Tensor gradient, long[] winningIndices) {
        if (winningIndices.length != gradient.numel()) {
            throw new IllegalStateException("MAX winner count " + winningIndices.length
                    + " does not match output gradient element count " + gradient.numel());
        }
        if (input.numel() > Integer.MAX_VALUE) {
            throw new UnsupportedOperationException(
                    "MAX backward currently requires an I32-addressable input element count");
        }
        int[] indexValues = new int[winningIndices.length];
        for (int i = 0; i < winningIndices.length; i++) {
            long index = winningIndices[i];
            if (index >= input.numel()) {
                throw new IllegalStateException("Recorded MAX index " + index
                        + " is outside input element count " + input.numel());
            }
            try {
                indexValues[i] = Math.toIntExact(index);
            } catch (ArithmeticException tooLarge) {
                throw new UnsupportedOperationException(
                        "MAX backward currently requires I32-addressable winning indices", tooLarge);
            }
        }

        Tensor indices = TensorFactory.of(indexValues, input.backend(), indexValues.length);
        Tensor zeroLike = null;
        Tensor zeros = null;
        Tensor flatGradient = null;
        Tensor scattered = null;
        try {
            zeroLike = input.zerosLike();
            zeros = zeroLike.reshape(input.numel());
            flatGradient = gradient.reshape(winningIndices.length);
            scattered = zeros.indexAdd(0, indices, flatGradient);
            Tensor inputGradient = scattered.reshape(input.shape().dims());
            scattered.release();
            scattered = null;
            return new Tensor[] { inputGradient };
        } catch (RuntimeException | Error failure) {
            if (scattered != null) {
                try { scattered.release(); } catch (RuntimeException | Error cleanup) {
                    failure.addSuppressed(cleanup);
                }
            }
            throw failure;
        } finally {
            indices.release();
            if (flatGradient != null) flatGradient.release();
            if (zeros != null) zeros.release();
            if (zeroLike != null) zeroLike.release();
        }
    }

    private static Tensor[] mean(Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        Tensor input = inputs.get(0);
        Tensor expanded = expandReductionGradient(gradient, input, arguments);
        long reductionSize = arguments.length == 0
                ? input.numel()
                : input.shape().dim(normalizeDimension((int) arguments[0], input.shape().rank()));
        try {
            return new Tensor[] { expanded.div((float) reductionSize) };
        } finally {
            expanded.release();
        }
    }

    private static Tensor[] sum(Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        return new Tensor[] { expandReductionGradient(gradient, inputs.get(0), arguments) };
    }

    private static Tensor expandReductionGradient(Tensor gradient, Tensor input, Object[] arguments) {
        Tensor expanded = gradient;
        boolean ownsExpanded = false;
        try {
            if (arguments.length != 0 && !(boolean) arguments[1]) {
                expanded = gradient.unsqueeze((int) arguments[0]);
                ownsExpanded = true;
            }
            Tensor ones = input.zerosLike().add(1.0f);
            try {
                return expanded.mul(ones);
            } finally {
                ones.release();
            }
        } finally {
            if (ownsExpanded) expanded.release();
        }
    }

    private static int normalizeDimension(int dimension, int rank) {
        int normalized = dimension < 0 ? rank + dimension : dimension;
        if (normalized < 0 || normalized >= rank) {
            throw new IllegalArgumentException("Reduction dimension " + dimension
                    + " is out of range for rank " + rank);
        }
        return normalized;
    }

    private static Tensor reduceToInputShape(Tensor gradient, Tensor input) {
        long[] inputDims = input.shape().dims();
        long[] gradientDims = gradient.shape().dims();
        if (java.util.Arrays.equals(inputDims, gradientDims)) return gradient.add(0.0f);
        if (inputDims.length > gradientDims.length) {
            throw new IllegalArgumentException("Cannot reduce gradient shape " + gradient.shape()
                    + " to input shape " + input.shape());
        }
        Tensor reduced = gradient;
        boolean ownsReduced = false;
        try {
            int leading = gradientDims.length - inputDims.length;
            for (int i = 0; i < leading; i++) {
                Tensor next = reduced.sum(0, false);
                if (ownsReduced) reduced.release();
                reduced = next;
                ownsReduced = true;
            }
            long[] currentDims = reduced.shape().dims();
            for (int axis = 0; axis < inputDims.length; axis++) {
                if (inputDims[axis] == currentDims[axis]) continue;
                if (inputDims[axis] != 1 || currentDims[axis] < 1) {
                    throw new IllegalArgumentException("Gradient shape " + gradient.shape()
                            + " is not broadcast-compatible with input shape " + input.shape());
                }
                Tensor next = reduced.sum(axis, true);
                if (ownsReduced) reduced.release();
                reduced = next;
                ownsReduced = true;
                currentDims = reduced.shape().dims();
            }
            return reduced.reshape(inputDims);
        } finally {
            if (ownsReduced) reduced.release();
        }
    }

    private static Tensor[] add(Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        return new Tensor[] {
                reduceToInputShape(gradient, inputs.get(0)),
                reduceToInputShape(gradient, inputs.get(1))
        };
    }

    private static Tensor[] subtract(Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        Tensor negative = gradient.mul(-1.0f);
        try {
            return new Tensor[] {
                    reduceToInputShape(gradient, inputs.get(0)),
                    reduceToInputShape(negative, inputs.get(1))
            };
        } finally {
            negative.release();
        }
    }

    private static Tensor[] multiply(Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        Tensor leftFull = gradient.mul(inputs.get(1));
        Tensor rightFull = null;
        try {
            rightFull = gradient.mul(inputs.get(0));
            return new Tensor[] {
                    reduceToInputShape(leftFull, inputs.get(0)),
                    reduceToInputShape(rightFull, inputs.get(1))
            };
        } finally {
            leftFull.release();
            if (rightFull != null) rightFull.release();
        }
    }

    private static Tensor[] where(Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        Tensor condition = inputs.get(0);
        Tensor zeros = null, selectedFull = null, otherwiseFull = null;
        Tensor selectedGradient = null, otherwiseGradient = null;
        try {
            zeros = gradient.zerosLike();
            selectedFull = tech.kayys.aljabr.core.tensor.TensorOps.where(condition, gradient, zeros);
            otherwiseFull = tech.kayys.aljabr.core.tensor.TensorOps.where(condition, zeros, gradient);
            selectedGradient = reduceToInputShape(selectedFull, inputs.get(1));
            otherwiseGradient = reduceToInputShape(otherwiseFull, inputs.get(2));
            Tensor[] result = { null, selectedGradient, otherwiseGradient };
            selectedGradient = null;
            otherwiseGradient = null;
            return result;
        } finally {
            if (zeros != null) zeros.release();
            if (selectedFull != null) selectedFull.release();
            if (otherwiseFull != null) otherwiseFull.release();
            if (selectedGradient != null) selectedGradient.release();
            if (otherwiseGradient != null) otherwiseGradient.release();
        }
    }

    private static Tensor[] blend(Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        Tensor alphaInput = inputs.get(0), editedInput = inputs.get(1), originalInput = inputs.get(2);
        // Keep backward arithmetic and accumulated gradients in F32 even when the
        // forward blend used F16/BF16 storage.
        Tensor alpha = null, edited = null, original = null;
        Tensor editedFull = null;
        Tensor negativeAlpha = null, oneMinusAlpha = null, originalFull = null;
        Tensor difference = null, alphaFull = null;
        Tensor alphaGradient = null, editedGradient = null, originalGradient = null;
        try {
            alpha = asFloat32(alphaInput);
            edited = asFloat32(editedInput);
            original = asFloat32(originalInput);
            editedFull = gradient.mul(alpha);
            negativeAlpha = alpha.mul(-1.0f);
            oneMinusAlpha = negativeAlpha.add(1.0f);
            originalFull = gradient.mul(oneMinusAlpha);
            difference = edited.sub(original);
            alphaFull = gradient.mul(difference);
            alphaGradient = reduceToInputShape(alphaFull, alpha);
            editedGradient = reduceToInputShape(editedFull, edited);
            originalGradient = reduceToInputShape(originalFull, original);
            Tensor[] result = { alphaGradient, editedGradient, originalGradient };
            alphaGradient = null;
            editedGradient = null;
            originalGradient = null;
            return result;
        } finally {
            if (alpha != null) alpha.release();
            if (edited != null) edited.release();
            if (original != null) original.release();
            if (editedFull != null) editedFull.release();
            if (negativeAlpha != null) negativeAlpha.release();
            if (oneMinusAlpha != null) oneMinusAlpha.release();
            if (originalFull != null) originalFull.release();
            if (difference != null) difference.release();
            if (alphaFull != null) alphaFull.release();
            if (alphaGradient != null) alphaGradient.release();
            if (editedGradient != null) editedGradient.release();
            if (originalGradient != null) originalGradient.release();
        }
    }

    private static Tensor asFloat32(Tensor tensor) {
        return tensor.dtype() == tech.kayys.aljabr.core.tensor.DType.F32
                ? tensor.add(0.0f)
                : tensor.cast(tech.kayys.aljabr.core.tensor.DType.F32);
    }

    private static Tensor[] divide(Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        Tensor numerator = inputs.get(0);
        Tensor denominator = inputs.get(1);
        Tensor denominatorSquared = denominator.mul(denominator);
        Tensor numeratorFull = null;
        Tensor numeratorGradient = null;
        Tensor denominatorNumerator = null;
        Tensor denominatorQuotient = null;
        Tensor denominatorNegative = null;
        Tensor denominatorGradient = null;
        try {
            numeratorFull = gradient.div(denominator);
            numeratorGradient = reduceToInputShape(numeratorFull, numerator);
            denominatorNumerator = gradient.mul(numerator);
            denominatorQuotient = denominatorNumerator.div(denominatorSquared);
            denominatorNegative = denominatorQuotient.mul(-1.0f);
            denominatorGradient = reduceToInputShape(denominatorNegative, denominator);
            return new Tensor[] { numeratorGradient, denominatorGradient };
        } catch (RuntimeException | Error failure) {
            if (numeratorGradient != null) numeratorGradient.release();
            if (denominatorGradient != null) denominatorGradient.release();
            throw failure;
        } finally {
            denominatorSquared.release();
            if (numeratorFull != null) numeratorFull.release();
            if (denominatorNumerator != null) denominatorNumerator.release();
            if (denominatorQuotient != null) denominatorQuotient.release();
            if (denominatorNegative != null) denominatorNegative.release();
        }
    }

    private static Tensor[] addScalar(Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        return new Tensor[] { gradient.add(0.0f) };
    }

    private static Tensor[] multiplyScalar(Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        return new Tensor[] { gradient.mul((float) arguments[0]) };
    }

    private static Tensor[] divideScalar(Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        return new Tensor[] { gradient.div((float) arguments[0]) };
    }
    /**
     * ReLU is locally linear on either side of zero. The sign of the
     * materialized output is therefore an exact 0/1 activation mask, including
     * the conventional zero derivative at the non-positive boundary.
     */
    private static Tensor[] relu(
            Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        Tensor activationMask = output.sign();
        try {
            return new Tensor[] { gradient.mul(activationMask) };
        } finally {
            activationMask.release();
        }
    }

    /**
     * SiLU(x) = x * sigmoid(x), hence its derivative can be expressed
     * using the materialized output y as sigmoid(x) + y * (1 - sigmoid(x)).
     * This keeps the rule backend-neutral and avoids recomputing SiLU.
     */
    private static Tensor[] silu(
            Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        Tensor sigmoid = inputs.get(0).sigmoid();
        Tensor zeroBase = null;
        Tensor ones = null;
        Tensor oneMinusSigmoid = null;
        Tensor outputTerm = null;
        try {
            zeroBase = sigmoid.zerosLike();
            ones = zeroBase.add(1.0f);
            oneMinusSigmoid = ones.sub(sigmoid);
            outputTerm = output.mul(oneMinusSigmoid);
            Tensor derivative = outputTerm.add(sigmoid);
            try {
                return new Tensor[] { gradient.mul(derivative) };
            } finally {
                derivative.release();
            }
        } finally {
            sigmoid.release();
            if (zeroBase != null) zeroBase.release();
            if (ones != null) ones.release();
            if (oneMinusSigmoid != null) oneMinusSigmoid.release();
            if (outputTerm != null) outputTerm.release();
        }
    }

    /**
     * VJP for the canonical tanh-approximate GELU used by the CPU and Metal
     * tensor backends:
     *
     * <pre>
     * GELU(x) = 0.5 x (1 + tanh(c (x + a x^3)))
     * c = sqrt(2 / pi), a = 0.044715
     * </pre>
     *
     * The derivative is evaluated analytically from the original input.
     * All intermediates are backend-neutral tensors and are released in
     * reverse construction order; the returned gradient remains caller-owned.
     */
    private static Tensor[] gelu(
            Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        Tensor input = inputs.get(0);
        List<Tensor> temporaries = new ArrayList<>(20);
        Throwable failure = null;
        try {
            Tensor inputSquared = input.mul(input);
            temporaries.add(inputSquared);
            Tensor inputCubed = inputSquared.mul(input);
            temporaries.add(inputCubed);
            Tensor scaledCubic = inputCubed.mul(0.044715f);
            temporaries.add(scaledCubic);
            Tensor innerArgument = input.add(scaledCubic);
            temporaries.add(innerArgument);
            Tensor inner = innerArgument.mul(0.7978845608f);
            temporaries.add(inner);
            Tensor tanh = inner.tanh();
            temporaries.add(tanh);

            Tensor zeroBase = input.zerosLike();
            temporaries.add(zeroBase);
            Tensor ones = zeroBase.add(1.0f);
            temporaries.add(ones);
            Tensor onePlusTanh = ones.add(tanh);
            temporaries.add(onePlusTanh);
            Tensor firstTerm = onePlusTanh.mul(0.5f);
            temporaries.add(firstTerm);

            Tensor tanhSquared = tanh.mul(tanh);
            temporaries.add(tanhSquared);
            Tensor oneMinusTanhSquared = ones.sub(tanhSquared);
            temporaries.add(oneMinusTanhSquared);
            Tensor threeInputSquared = inputSquared.mul(3.0f);
            temporaries.add(threeInputSquared);
            Tensor scaledCubicDerivative = threeInputSquared.mul(0.044715f);
            temporaries.add(scaledCubicDerivative);
            Tensor innerDerivative = scaledCubicDerivative.add(1.0f);
            temporaries.add(innerDerivative);
            Tensor scaledInnerDerivative = innerDerivative.mul(0.7978845608f);
            temporaries.add(scaledInnerDerivative);
            Tensor chain = oneMinusTanhSquared.mul(scaledInnerDerivative);
            temporaries.add(chain);
            Tensor inputChain = input.mul(chain);
            temporaries.add(inputChain);
            Tensor secondTerm = inputChain.mul(0.5f);
            temporaries.add(secondTerm);
            Tensor derivative = firstTerm.add(secondTerm);
            temporaries.add(derivative);

            return new Tensor[] { gradient.mul(derivative) };
        } catch (RuntimeException | Error backwardFailure) {
            failure = backwardFailure;
            throw backwardFailure;
        } finally {
            Tensor[] owned = new Tensor[temporaries.size()];
            for (int index = 0; index < temporaries.size(); index++) {
                owned[index] = temporaries.get(temporaries.size() - index - 1);
            }
            if (failure == null) {
                GraphExecutor.releaseAll(owned);
            } else {
                try {
                    GraphExecutor.releaseAll(owned);
                } catch (RuntimeException | Error cleanupFailure) {
                    failure.addSuppressed(cleanupFailure);
                }
            }
        }
    }

    /** Softplus has the smooth derivative sigmoid(x), including 0.5 at x=0. */
    private static Tensor[] softplus(
            Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        Tensor derivative = inputs.get(0).sigmoid();
        try {
            return new Tensor[] { gradient.mul(derivative) };
        } finally {
            derivative.release();
        }
    }

    private static Tensor[] sigmoid(Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        Tensor zeros = output.zerosLike();
        Tensor ones = null;
        Tensor oneMinusOutput = null;
        try {
            ones = zeros.add(1.0f);
            oneMinusOutput = ones.sub(output);
            return new Tensor[] { gradient.mul(output).mul(oneMinusOutput) };
        } finally {
            zeros.release();
            if (ones != null) {
                ones.release();
            }
            if (oneMinusOutput != null) {
                oneMinusOutput.release();
            }
        }
    }

    private static Tensor[] tanh(Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        Tensor squared = output.mul(output);
        Tensor negativeSquared = null;
        Tensor zeros = null;
        Tensor oneMinusSquared = null;
        try {
            negativeSquared = squared.mul(-1.0f);
            zeros = output.zerosLike();
            Tensor ones = zeros.add(1.0f);
            try {
                oneMinusSquared = ones.add(negativeSquared);
            } finally {
                ones.release();
            }
            return new Tensor[] { gradient.mul(oneMinusSquared) };
        } finally {
            squared.release();
            if (negativeSquared != null) {
                negativeSquared.release();
            }
            if (zeros != null) {
                zeros.release();
            }
            if (oneMinusSquared != null) {
                oneMinusSquared.release();
            }
        }
    }

    private static Tensor[] exp(Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        return new Tensor[] { gradient.mul(output) };
    }

    private static Tensor[] log(Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        return new Tensor[] { gradient.div(inputs.get(0)) };
    }

    /**
     * The element-wise absolute value has derivative sign(x) away from zero.
     * At zero this rule chooses the conventional zero subgradient. NaN
     * behavior follows the backend's sign operation.
     */
    private static Tensor[] abs(
            Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        Tensor sign = inputs.get(0).sign();
        try {
            return new Tensor[] { gradient.mul(sign) };
        } finally {
            sign.release();
        }
    }

    /** The sign function has zero derivative almost everywhere; use zero as its VJP. */
    private static Tensor[] sign(Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        return new Tensor[] { gradient.zerosLike() };
    }

    private static Tensor[] pow(Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        float exponent = (float) arguments[0];
        Tensor powered = inputs.get(0).pow(exponent - 1.0f);
        try {
            Tensor scaled = powered.mul(exponent);
            try {
                return new Tensor[] { gradient.mul(scaled) };
            } finally {
                scaled.release();
            }
        } finally {
            powered.release();
        }
    }

    private static Tensor[] sqrt(Tensor output, Tensor gradient, List<Tensor> inputs, Object[] arguments) {
        Tensor denominator = output.mul(2.0f);
        try {
            return new Tensor[] { gradient.div(denominator) };
        } finally {
            denominator.release();
        }
    }

}
