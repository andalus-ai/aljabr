package tech.kayys.aljabr.backend.cpu;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class CpuBatchedAttentionTest {

    @Test
    void attentionDotProductPreservesCancellationResidual() {
        CpuBackend backend = new CpuBackend();
        Tensor query = TensorFactory.of(new float[] {1f, 1f, 1f}, backend, 1, 1, 1, 3);
        Tensor key = TensorFactory.of(new float[] {
                1.0e8f, 1f, -1.0e8f,
                0f, 0f, 0f
        }, backend, 1, 1, 2, 3);
        Tensor value = TensorFactory.of(new float[] {
                0f, 0f, 0f,
                10f, 0f, 0f
        }, backend, 1, 1, 2, 3);
        Tensor output = null;
        try {
            output = backend.attention(query, key, value, null, false);
            double score = 1d / Math.sqrt(3d);
            float expected = (float) (10d / (1d + Math.exp(score)));
            assertArrayEquals(new float[] {expected, 0f, 0f}, output.toFloatArray(), 1.0e-5f);
        } finally {
            if (output != null) output.release();
            value.release();
            key.release();
            query.release();
            backend.close();
        }
    }

    @Test
    void computesIndependentAttentionForEachBatchAndHead() {
        CpuBackend backend = new CpuBackend();
        Tensor query = TensorFactory.of(new float[8], backend, 1, 2, 2, 2);
        Tensor key = TensorFactory.of(new float[12], backend, 1, 2, 3, 2);
        Tensor value = TensorFactory.of(new float[] {
                1, 3, 3, 5, 5, 7,
                2, 4, 4, 6, 6, 8
        }, backend, 1, 2, 3, 2);

        Tensor output = backend.attention(query, key, value);
        assertArrayEquals(new float[] {
                3, 5, 3, 5,
                4, 6, 4, 6
        }, output.toFloatArray(), 1e-5f);

        output.release();
        value.release();
        key.release();
        query.release();
    }

    @Test
    void groupedQueryAttentionSharesEachKeyValueHeadAcrossItsQueryHeads() {
        CpuBackend backend = new CpuBackend();
        Tensor query = TensorFactory.of(new float[2], backend, 1, 2, 1, 1);
        Tensor key = TensorFactory.of(new float[2], backend, 1, 1, 2, 1);
        Tensor value = TensorFactory.of(new float[] {2f, 8f}, backend, 1, 1, 2, 1);
        Tensor output = null;
        try {
            output = backend.attentionGqa(query, key, value, null, false);
            assertArrayEquals(new float[] {5f, 5f}, output.toFloatArray(), 1e-6f);
        } finally {
            if (output != null) output.release();
            value.release();
            key.release();
            query.release();
            backend.close();
        }
    }

    @Test
    void rejectsIncompatibleBatchHeadAndFeatureDimensions() {
        CpuBackend backend = new CpuBackend();
        Tensor query = TensorFactory.of(new float[8], backend, 1, 2, 2, 2);
        Tensor key = TensorFactory.of(new float[6], backend, 1, 1, 3, 2);
        Tensor value = TensorFactory.of(new float[12], backend, 1, 2, 3, 2);

        assertThrows(IllegalArgumentException.class, () -> backend.attention(query, key, value));

        value.release();
        key.release();
        query.release();
    }

    @Test
    void additiveMaskSuppressesMaskedKeyAndCausalModeRestrictsFutureKeys() {
        CpuBackend backend = new CpuBackend();
        Tensor query = TensorFactory.of(new float[2], backend, 1, 1, 2, 1);
        Tensor key = TensorFactory.of(new float[2], backend, 1, 1, 2, 1);
        Tensor value = TensorFactory.of(new float[] {2f, 8f}, backend, 1, 1, 2, 1);
        Tensor mask = TensorFactory.of(new float[] {0f, Float.NEGATIVE_INFINITY, 0f, Float.NEGATIVE_INFINITY}, backend, 2, 2);
        Tensor masked = null;
        Tensor causal = null;
        try {
            masked = backend.attention(query, key, value, mask, false);
            assertArrayEquals(new float[] {2f, 2f}, masked.toFloatArray(), 1e-6f);
            causal = backend.attention(query, key, value, null, true);
            assertArrayEquals(new float[] {2f, 5f}, causal.toFloatArray(), 1e-6f);
        } finally {
            if (causal != null) causal.release();
            if (masked != null) masked.release();
            mask.release(); value.release(); key.release(); query.release();
        }
    }

    @Test
    void causalAttentionAlignsShortQueryToEndOfCachedKeySequence() {
        CpuBackend backend = new CpuBackend();
        Tensor query = TensorFactory.of(new float[2], backend, 1, 1, 2, 1);
        Tensor key = TensorFactory.of(new float[4], backend, 1, 1, 4, 1);
        Tensor value = TensorFactory.of(new float[] {1f, 3f, 5f, 7f}, backend, 1, 1, 4, 1);
        Tensor output = null;
        try {
            output = backend.attention(query, key, value, null, true);
            // Bottom-right causal alignment: q0 sees keys 0..2; q1 sees keys 0..3.
            assertArrayEquals(new float[] {3f, 4f}, output.toFloatArray(), 1e-6f);
        } finally {
            if (output != null) output.release();
            value.release();
            key.release();
            query.release();
        }
    }

    @Test
    void causalAttentionReturnsZeroForQueriesBeforeTheCachedKeyWindow() {
        CpuBackend backend = new CpuBackend();
        Tensor query = TensorFactory.of(new float[3], backend, 1, 1, 3, 1);
        Tensor key = TensorFactory.of(new float[2], backend, 1, 1, 2, 1);
        Tensor value = TensorFactory.of(new float[] {2f, 8f}, backend, 1, 1, 2, 1);
        Tensor output = null;
        try {
            output = backend.attention(query, key, value, null, true);
            // Bottom-right alignment gives q0 no visible keys, q1 key 0, and q2 keys 0..1.
            assertArrayEquals(new float[] {0f, 2f, 5f}, output.toFloatArray(), 1e-6f);
        } finally {
            if (output != null) output.release();
            value.release();
            key.release();
            query.release();
        }
    }

    @Test
    void validatesAdditiveMaskEntriesEvenWhenCausalModeWouldSkipTheirKeys() {
        CpuBackend backend = new CpuBackend();
        Tensor query = TensorFactory.of(new float[2], backend, 1, 1, 2, 1);
        Tensor key = TensorFactory.of(new float[2], backend, 1, 1, 2, 1);
        Tensor value = TensorFactory.of(new float[] {2f, 8f}, backend, 1, 1, 2, 1);
        // Bottom-right causal alignment excludes key 1 for query 0.
        Tensor mask = TensorFactory.of(
                new float[] {0f, Float.NaN, 0f, 0f}, backend, 2, 2);
        try {
            assertThrows(IllegalArgumentException.class,
                    () -> backend.attention(query, key, value, mask, true));
        } finally {
            mask.release();
            value.release();
            key.release();
            query.release();
        }
    }

    @Test
    void rejectsNaNInAdditiveMaskBeforeAttentionExecution() {
        CpuBackend backend = new CpuBackend();
        Tensor query = TensorFactory.of(new float[2], backend, 1, 1, 2, 1);
        Tensor key = TensorFactory.of(new float[2], backend, 1, 1, 2, 1);
        Tensor value = TensorFactory.of(new float[] {2f, 8f}, backend, 1, 1, 2, 1);
        Tensor mask = TensorFactory.of(
                new float[] {0f, Float.NaN, 0f, 0f}, backend, 2, 2);
        try {
            assertThrows(IllegalArgumentException.class,
                    () -> backend.attention(query, key, value, mask, false));
        } finally {
            mask.release();
            value.release();
            key.release();
            query.release();
        }
    }

    @Test
    void rejectsPositiveInfinityInAdditiveMaskBeforeAttentionExecution() {
        CpuBackend backend = new CpuBackend();
        Tensor query = TensorFactory.of(new float[2], backend, 1, 1, 2, 1);
        Tensor key = TensorFactory.of(new float[2], backend, 1, 1, 2, 1);
        Tensor value = TensorFactory.of(new float[] {2f, 8f}, backend, 1, 1, 2, 1);
        Tensor mask = TensorFactory.of(
                new float[] {0f, 0f, Float.POSITIVE_INFINITY, 0f}, backend, 2, 2);
        try {
            assertThrows(IllegalArgumentException.class,
                    () -> backend.attention(query, key, value, mask, false));
        } finally {
            mask.release();
            value.release();
            key.release();
            query.release();
        }
    }

    @Test
    void returnsZeroWhenEveryKeyIsMasked() {
        CpuBackend backend = new CpuBackend();
        Tensor query = TensorFactory.of(new float[1], backend, 1, 1, 1, 1);
        Tensor key = TensorFactory.of(new float[2], backend, 1, 1, 2, 1);
        Tensor value = TensorFactory.of(new float[] {2f, 8f}, backend, 1, 1, 2, 1);
        Tensor mask = TensorFactory.of(new float[] {Float.NEGATIVE_INFINITY, Float.NEGATIVE_INFINITY}, backend, 1, 2);
        Tensor output = null;
        try {
            output = backend.attention(query, key, value, mask, false);
            assertArrayEquals(new float[] {0f}, output.toFloatArray(), 1e-6f);
        } finally {
            if (output != null) output.release();
            mask.release(); value.release(); key.release(); query.release();
        }
    }

    @Test
    void singleExpOnlineSoftmaxHandlesRepeatedRunningMaximumUpdates() {
        CpuBackend backend = new CpuBackend();
        float[] logits = {0f, 2f, 1f, 3f, -1f};
        float[] values = {1f, 2f, 3f, 4f, 5f};
        Tensor query = TensorFactory.of(new float[] {1f}, backend, 1, 1, 1, 1);
        Tensor key = TensorFactory.of(logits, backend, 1, 1, logits.length, 1);
        Tensor value = TensorFactory.of(values, backend, 1, 1, values.length, 1);
        Tensor output = null;
        try {
            output = backend.attention(query, key, value);
            double maximum = Double.NEGATIVE_INFINITY;
            for (float logit : logits) maximum = Math.max(maximum, logit);
            double denominator = 0d;
            double weighted = 0d;
            for (int i = 0; i < logits.length; i++) {
                double weight = Math.exp(logits[i] - maximum);
                denominator += weight;
                weighted += weight * values[i];
            }
            assertArrayEquals(new float[] {(float) (weighted / denominator)},
                    output.toFloatArray(), 1e-6f);
        } finally {
            if (output != null) output.release();
            value.release();
            key.release();
            query.release();
        }
    }

    @Test
    void onlineSoftmaxMatchesStableReferenceForLongerKeySequence() {
        CpuBackend backend = new CpuBackend();
        float[] qValues = {0.7f, -0.3f};
        float[] kValues = {
                0.2f, 0.8f,
                -0.4f, 0.1f,
                0.9f, -0.2f,
                0.3f, 0.5f,
                -0.7f, -0.6f
        };
        float[] vValues = {
                1f, 2f,
                3f, -1f,
                -2f, 4f,
                0.5f, 0.25f,
                5f, -3f
        };
        Tensor query = TensorFactory.of(qValues, backend, 1, 1, 1, 2);
        Tensor key = TensorFactory.of(kValues, backend, 1, 1, 5, 2);
        Tensor value = TensorFactory.of(vValues, backend, 1, 1, 5, 2);
        Tensor output = null;
        try {
            output = backend.attention(query, key, value);
            double[] logits = new double[5];
            double max = Double.NEGATIVE_INFINITY;
            for (int i = 0; i < 5; i++) {
                logits[i] = (qValues[0] * kValues[i * 2] + qValues[1] * kValues[i * 2 + 1])
                        / Math.sqrt(2d);
                max = Math.max(max, logits[i]);
            }
            double denominator = 0d;
            double expected0 = 0d;
            double expected1 = 0d;
            for (int i = 0; i < 5; i++) {
                double probability = Math.exp(logits[i] - max);
                denominator += probability;
                expected0 += probability * vValues[i * 2];
                expected1 += probability * vValues[i * 2 + 1];
            }
            assertArrayEquals(new float[] {
                    (float) (expected0 / denominator), (float) (expected1 / denominator)
            }, output.toFloatArray(), 1e-5f);
        } finally {
            if (output != null) output.release();
            value.release();
            key.release();
            query.release();
        }
    } 
    @Test
    void parallelizesIndependentHeadsAndPreservesMaskAndCausalSemantics() {
        CpuBackend backend = new CpuBackend();
        int heads = 4;
        int sequence = 32;
        int dimension = 64;
        float[] queries = new float[heads * sequence * dimension];
        float[] keys = new float[heads * sequence * dimension];
        float[] values = new float[heads * sequence * dimension];
        for (int head = 0; head < heads; head++) {
            java.util.Arrays.fill(values,
                    head * sequence * dimension,
                    (head + 1) * sequence * dimension,
                    head + 1f);
        }
        float[] maskValues = new float[sequence * sequence];
        for (int query = 0; query < sequence; query++) {
            for (int key = 0; key < sequence; key++) {
                if ((key & 1) != 0) {
                    maskValues[query * sequence + key] = Float.NEGATIVE_INFINITY;
                }
            }
        }

        Tensor query = TensorFactory.of(queries, backend, 1, heads, sequence, dimension);
        Tensor key = TensorFactory.of(keys, backend, 1, heads, sequence, dimension);
        Tensor value = TensorFactory.of(values, backend, 1, heads, sequence, dimension);
        Tensor mask = TensorFactory.of(maskValues, backend, sequence, sequence);
        Tensor output = null;
        try {
            output = backend.attention(query, key, value, mask, true);
            float[] actual = output.toFloatArray();
            for (int head = 0; head < heads; head++) {
                float expected = head + 1f;
                int groupStart = head * sequence * dimension;
                for (int i = 0; i < sequence * dimension; i++) {
                    org.junit.jupiter.api.Assertions.assertEquals(
                            expected, actual[groupStart + i], 1e-6f);
                }
            }
        } finally {
            if (output != null) output.release();
            mask.release();
            value.release();
            key.release();
            query.release();
        }
    }


    @Test
    void perExampleAdditiveMaskDoesNotLeakAcrossBatchItems() {
        CpuBackend backend = new CpuBackend();
        Tensor query = TensorFactory.of(new float[4], backend, 2, 1, 2, 1);
        Tensor key = TensorFactory.of(new float[4], backend, 2, 1, 2, 1);
        Tensor value = TensorFactory.of(new float[] {2f, 8f, 2f, 8f}, backend, 2, 1, 2, 1);
        Tensor mask = TensorFactory.of(new float[] {
                0f, Float.NEGATIVE_INFINITY, 0f, Float.NEGATIVE_INFINITY,
                Float.NEGATIVE_INFINITY, 0f, Float.NEGATIVE_INFINITY, 0f
        }, backend, 2, 2, 2);
        Tensor output = null;
        try {
            output = backend.attention(query, key, value, mask, false);
            assertArrayEquals(new float[] {2f, 2f, 8f, 8f},
                    output.toFloatArray(), 1e-6f);
        } finally {
            if (output != null) output.release();
            mask.release();
            value.release();
            key.release();
            query.release();
            backend.close();
        }
    }


    @Test
    void positiveInfinityScoresShareProbabilityAndOverrideFiniteScores() {
        CpuBackend backend = new CpuBackend();
        Tensor query = TensorFactory.of(new float[] {1f}, backend, 1, 1, 1, 1);
        Tensor key = TensorFactory.of(new float[] {
                Float.POSITIVE_INFINITY, Float.POSITIVE_INFINITY, 0f
        }, backend, 1, 1, 3, 1);
        Tensor value = TensorFactory.of(new float[] {2f, 8f, 100f}, backend, 1, 1, 3, 1);
        Tensor output = null;
        try {
            output = backend.attention(query, key, value, null, false);
            assertArrayEquals(new float[] {5f}, output.toFloatArray(), 1e-6f);
        } finally {
            if (output != null) output.release();
            value.release();
            key.release();
            query.release();
            backend.close();
        }
    }

    @Test
    void rejectsNanAttentionScoresInsteadOfReturningContaminatedOutput() {
        CpuBackend backend = new CpuBackend();
        Tensor query = TensorFactory.of(new float[] {1f}, backend, 1, 1, 1, 1);
        Tensor key = TensorFactory.of(new float[] {Float.NaN}, backend, 1, 1, 1, 1);
        Tensor value = TensorFactory.of(new float[] {7f}, backend, 1, 1, 1, 1);
        try {
            assertThrows(IllegalArgumentException.class,
                    () -> backend.attention(query, key, value, null, false));
        } finally {
            value.release();
            key.release();
            query.release();
            backend.close();
        }
    }

    @Test
    void negativeInfinityScoresAreExcludedLikeMaskedKeys() {
        CpuBackend backend = new CpuBackend();
        Tensor query = TensorFactory.of(new float[] {1f}, backend, 1, 1, 1, 1);
        Tensor key = TensorFactory.of(new float[] {
                Float.NEGATIVE_INFINITY, 0f
        }, backend, 1, 1, 2, 1);
        Tensor value = TensorFactory.of(new float[] {99f, 7f}, backend, 1, 1, 2, 1);
        Tensor output = null;
        try {
            output = backend.attention(query, key, value, null, false);
            assertArrayEquals(new float[] {7f}, output.toFloatArray(), 1e-6f);
        } finally {
            if (output != null) output.release();
            value.release();
            key.release();
            query.release();
            backend.close();
        }
    }

    @Test
    void groupedQueryAttentionMatchesIndependentStableReference() {
        CpuBackend backend = new CpuBackend();
        int queryHeads = 4, kvHeads = 2, queryLength = 2, keyLength = 3, dimension = 2;
        float[] queries = {
                0.2f, 0.7f, -0.3f, 0.8f, 0.9f, -0.1f, 0.4f, 0.5f,
                -0.6f, 0.3f, 0.1f, 0.2f, 0.8f, 0.4f, -0.5f, 0.7f
        };
        float[] keys = {
                0.1f, 0.5f, 0.6f, -0.2f, -0.4f, 0.9f,
                0.7f, 0.3f, -0.8f, 0.2f, 0.5f, -0.6f
        };
        float[] values = {
                1f, 2f, 3f, -1f, -2f, 4f,
                5f, 0.5f, -3f, 2f, 6f, -4f
        };
        Tensor query = TensorFactory.of(queries, backend, 1, queryHeads, queryLength, dimension);
        Tensor key = TensorFactory.of(keys, backend, 1, kvHeads, keyLength, dimension);
        Tensor value = TensorFactory.of(values, backend, 1, kvHeads, keyLength, dimension);
        Tensor output = null;
        try {
            output = backend.attentionGqa(query, key, value, null, false);
            float[] expected = new float[queryHeads * queryLength * dimension];
            int headsPerKv = queryHeads / kvHeads;
            for (int head = 0; head < queryHeads; head++) {
                int kvHead = head / headsPerKv;
                for (int q = 0; q < queryLength; q++) {
                    double max = Double.NEGATIVE_INFINITY;
                    double[] scores = new double[keyLength];
                    for (int k = 0; k < keyLength; k++) {
                        double dot = 0d;
                        for (int d = 0; d < dimension; d++) {
                            dot += (double) queries[(head * queryLength + q) * dimension + d]
                                    * keys[(kvHead * keyLength + k) * dimension + d];
                        }
                        scores[k] = dot / Math.sqrt(dimension);
                        max = Math.max(max, scores[k]);
                    }
                    double denominator = 0d;
                    double[] weighted = new double[dimension];
                    for (int k = 0; k < keyLength; k++) {
                        double weight = Math.exp(scores[k] - max);
                        denominator += weight;
                        for (int d = 0; d < dimension; d++) {
                            weighted[d] += weight * values[(kvHead * keyLength + k) * dimension + d];
                        }
                    }
                    for (int d = 0; d < dimension; d++) {
                        expected[(head * queryLength + q) * dimension + d]
                                = (float) (weighted[d] / denominator);
                    }
                }
            }
            assertArrayEquals(expected, output.toFloatArray(), 1.0e-5f);
        } finally {
            if (output != null) output.release();
            value.release();
            key.release();
            query.release();
            backend.close();
        }
    }

}
