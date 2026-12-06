package tech.kayys.aljabr.core.nn;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorOwnership;

/**
 * Reusable multi-head self-attention for packed rank-two token sequences.
 *
 * <p>Input and output use {@code [tokens, hiddenSize]}. Optional cumulative
 * sequence boundaries partition the packed tokens into independent
 * non-causal attention sequences. This supports ragged batches and local
 * attention windows without allowing tokens from adjacent sequences to
 * attend to one another.</p>
 *
 * <p>Projection weights are supplied in standard linear layout
 * {@code [outFeatures, inFeatures]}. The module takes ownership of the
 * supplied tensor handles.</p>
 */
public final class MultiHeadSelfAttention extends NNModule {
    private final int hiddenSize;
    private final int numberOfHeads;
    private final int headDimension;
    private final Linear queryProjection;
    private final Linear keyProjection;
    private final Linear valueProjection;
    private final Linear outputProjection;

    public MultiHeadSelfAttention(
            Tensor queryWeight, Tensor queryBias,
            Tensor keyWeight, Tensor keyBias,
            Tensor valueWeight, Tensor valueBias,
            Tensor outputWeight, Tensor outputBias,
            int numberOfHeads, int headDimension) {
        super(backendOf(queryWeight));
        Objects.requireNonNull(queryWeight, "queryWeight");
        Objects.requireNonNull(keyWeight, "keyWeight");
        Objects.requireNonNull(valueWeight, "valueWeight");
        Objects.requireNonNull(outputWeight, "outputWeight");
        if (numberOfHeads <= 0 || headDimension <= 0) {
            throw new IllegalArgumentException("numberOfHeads and headDimension must be positive");
        }
        hiddenSize = Math.toIntExact(queryWeight.shape().dim(1));
        this.numberOfHeads = numberOfHeads;
        this.headDimension = headDimension;
        if (Math.multiplyExact(numberOfHeads, headDimension) != hiddenSize) {
            throw new IllegalArgumentException("numberOfHeads * headDimension must equal hiddenSize");
        }
        validateProjection("query", queryWeight, queryBias, hiddenSize, hiddenSize);
        validateProjection("key", keyWeight, keyBias, hiddenSize, hiddenSize);
        validateProjection("value", valueWeight, valueBias, hiddenSize, hiddenSize);
        validateProjection("output", outputWeight, outputBias, hiddenSize, hiddenSize);

        queryProjection = registerModule("query", new Linear(queryWeight, queryBias));
        keyProjection = registerModule("key", new Linear(keyWeight, keyBias));
        valueProjection = registerModule("value", new Linear(valueWeight, valueBias));
        outputProjection = registerModule("output", new Linear(outputWeight, outputBias));
    }

    @Override
    public Tensor forward(Tensor input) {
        Objects.requireNonNull(input, "input");
        if (input.shape().rank() != 2) {
            throw new IllegalArgumentException("input must have shape [tokens, hiddenSize]");
        }
        int tokenCount = Math.toIntExact(input.shape().dim(0));
        return forward(input, new int[]{0, tokenCount});
    }

    /**
     * Computes attention independently inside each packed sequence.
     *
     * @param input packed token states [totalTokens, hiddenSize]
     * @param cumulativeSequenceLengths strictly increasing offsets beginning
     *        at zero and ending at totalTokens
     * @return newly owned [totalTokens, hiddenSize] tensor
     */
    public Tensor forward(Tensor input, int[] cumulativeSequenceLengths) {
        Objects.requireNonNull(input, "input");
        validateInputBackend(input);
        validateInput(input, cumulativeSequenceLengths);

        try (Tensor queries = queryProjection.forward(input);
             Tensor keys = keyProjection.forward(input);
             Tensor values = valueProjection.forward(input)) {
            List<Tensor> segments = new ArrayList<>(cumulativeSequenceLengths.length - 1);
            try {
                for (int segment = 0; segment < cumulativeSequenceLengths.length - 1; segment++) {
                    int start = cumulativeSequenceLengths[segment];
                    int length = cumulativeSequenceLengths[segment + 1] - start;
                    try (Tensor qSlice = queries.slice(new long[]{start, 0}, new long[]{length, hiddenSize});
                         Tensor kSlice = keys.slice(new long[]{start, 0}, new long[]{length, hiddenSize});
                         Tensor vSlice = values.slice(new long[]{start, 0}, new long[]{length, hiddenSize});
                         Tensor qHeads = qSlice.reshape(length, numberOfHeads, headDimension).transpose(0, 1);
                         Tensor kHeads = kSlice.reshape(length, numberOfHeads, headDimension).transpose(0, 1);
                         Tensor vHeads = vSlice.reshape(length, numberOfHeads, headDimension).transpose(0, 1);
                         Tensor kTransposed = kHeads.transpose(1, 2);
                         Tensor scores = qHeads.matmul(kTransposed).div((float) Math.sqrt(headDimension));
                         Tensor probabilities = scores.softmax(-1);
                         Tensor context = probabilities.matmul(vHeads);
                         Tensor merged = context.transpose(0, 1).reshape(length, hiddenSize)) {
                        // Keep an owned handle after the try-with-resources scope closes merged.
                        segments.add(TensorOwnership.retain(merged));
                    }
                }
                try (Tensor packedContext = Tensor.cat(segments, 0)) {
                    return outputProjection.forward(packedContext);
                }
            } finally {
                segments.forEach(Tensor::release);
            }
        }
    }

    private void validateInput(Tensor input, int[] boundaries) {
        if (input.shape().rank() != 2 || input.shape().dim(0) <= 0
                || input.shape().dim(1) != hiddenSize) {
            throw new IllegalArgumentException("input must have shape [tokens, " + hiddenSize + "]");
        }
        if (boundaries == null || boundaries.length < 2 || boundaries[0] != 0
                || boundaries[boundaries.length - 1] != input.shape().dim(0)) {
            throw new IllegalArgumentException("sequence boundaries must start at zero and end at token count");
        }
        for (int i = 1; i < boundaries.length; i++) {
            if (boundaries[i] <= boundaries[i - 1]) {
                throw new IllegalArgumentException("sequence boundaries must be strictly increasing");
            }
        }
    }

    private static ComputeBackend backendOf(Tensor tensor) {
        return Objects.requireNonNull(tensor, "queryWeight").backend();
    }

    private static void validateProjection(
            String name, Tensor weight, Tensor bias, int outputSize, int inputSize) {
        if (weight.shape().rank() != 2 || weight.shape().dim(0) != outputSize
                || weight.shape().dim(1) != inputSize) {
            throw new IllegalArgumentException(name + " weight must have shape ["
                    + outputSize + ", " + inputSize + "]");
        }
        if (bias != null && (bias.shape().rank() != 1 || bias.shape().dim(0) != outputSize)) {
            throw new IllegalArgumentException(name + " bias must have shape [" + outputSize + "]");
        }
        if (weight.backend() != biasBackend(weight, bias)) {
            throw new IllegalArgumentException(name + " bias must use the weight backend");
        }
    }

    private static ComputeBackend biasBackend(Tensor weight, Tensor bias) {
        return bias == null ? weight.backend() : bias.backend();
    }

    public int hiddenSize() { return hiddenSize; }
    public int numberOfHeads() { return numberOfHeads; }
    public int headDimension() { return headDimension; }
}
