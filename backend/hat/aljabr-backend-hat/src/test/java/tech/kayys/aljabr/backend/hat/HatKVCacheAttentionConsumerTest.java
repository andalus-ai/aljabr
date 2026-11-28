package tech.kayys.aljabr.backend.hat;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.cache.KVCacheLayout;
import tech.kayys.aljabr.cache.KVCacheReadView;

import static org.junit.jupiter.api.Assertions.assertEquals;

class HatKVCacheAttentionConsumerTest {

    @Test
    void stagedDecodeMatchesStableSoftmaxReference() {
        HatKVCacheAttentionConsumer consumer = new HatKVCacheAttentionConsumer();
        try (KVCacheReadView view = new ArrayReadView(1, 1, 2,
                new float[] { 0.0f, (float) Math.log(3.0) },
                new float[] { 2.0f, 6.0f })) {
            float[] output = consumer.decode(view, 0, new float[] { 1.0f },
                    1, 1, true, 1.0f);
            assertEquals(5.0f, output[0], 1e-4f);
        }
    }

    @Test
    void causalDecodeExcludesPositionsAfterQueryPosition() {
        HatKVCacheAttentionConsumer consumer = new HatKVCacheAttentionConsumer();
        try (KVCacheReadView view = new ArrayReadView(1, 1, 2,
                new float[] { 0.0f, (float) Math.log(3.0) },
                new float[] { 2.0f, 6.0f })) {
            float[] output = consumer.decode(view, 0, new float[] { 1.0f },
                    1, 0, true, 1.0f);
            assertEquals(2.0f, output[0], 1e-4f);
        }
    }

    @Test
    void reportsExplicitHostStagingAndCopyOutBytes() {
        HatKVCacheAttentionConsumer consumer = new HatKVCacheAttentionConsumer();
        try (KVCacheReadView view = new ArrayReadView(1, 1, 2,
                new float[] { 0.0f, (float) Math.log(3.0) },
                new float[] { 2.0f, 6.0f })) {
            var result = consumer.decodeWithMetrics(view, 0, new float[] { 1.0f },
                    1, 1, true, 1.0f);
            assertEquals(5.0f, result.output()[0], 1e-4f);
            assertEquals(2L * 2L * Float.BYTES, result.kvBytesStaged());
            assertEquals(Float.BYTES, result.queryBytesStaged());
            assertEquals(Float.BYTES, result.outputBytesCopied());
        }
    }

    @Test
    void groupedQueryAttentionMatchesReferenceForMultipleHeadsAndDimensions() {
        int sequenceLength = 5;
        int kvHeads = 2;
        int queryHeads = 4;
        int headDimension = 3;
        float[] keys = new float[sequenceLength * kvHeads * headDimension];
        float[] values = new float[keys.length];
        float[] query = new float[queryHeads * headDimension];
        for (int i = 0; i < keys.length; i++) {
            keys[i] = (float) (Math.sin(i * 0.37) * 1.7);
            values[i] = (float) (Math.cos(i * 0.23) * 2.1);
        }
        for (int i = 0; i < query.length; i++) {
            query[i] = (float) (Math.sin(i * 0.19) * 0.9);
        }

        HatKVCacheAttentionConsumer consumer = new HatKVCacheAttentionConsumer();
        try (KVCacheReadView view = new ArrayReadView(kvHeads, headDimension,
                sequenceLength, keys, values)) {
            float[] actual = consumer.decode(view, 0, query, queryHeads,
                    sequenceLength - 1, true, (float) (1.0 / Math.sqrt(headDimension)));
            float[] expected = reference(query, keys, values, queryHeads, kvHeads,
                    headDimension, sequenceLength, sequenceLength - 1,
                    (float) (1.0 / Math.sqrt(headDimension)));
            assertArrayEquals(expected, actual, 2e-4f);
        }
    }

    @Test
    void longSequenceAndLargeScoresRemainNumericallyStable() {
        int sequenceLength = 257;
        int headDimension = 4;
        float[] keys = new float[sequenceLength * headDimension];
        float[] values = new float[keys.length];
        float[] query = new float[headDimension];
        for (int i = 0; i < sequenceLength; i++) {
            for (int d = 0; d < headDimension; d++) {
                keys[i * headDimension + d] = (i % 7 - 3) * 8.0f + d;
                values[i * headDimension + d] = (float) Math.sin(i * 0.11 + d);
            }
        }
        for (int d = 0; d < headDimension; d++) {
            query[d] = 24.0f - d * 3.0f;
        }

        HatKVCacheAttentionConsumer consumer = new HatKVCacheAttentionConsumer();
        float scale = (float) (1.0 / Math.sqrt(headDimension));
        try (KVCacheReadView view = new ArrayReadView(1, headDimension,
                sequenceLength, keys, values)) {
            float[] actual = consumer.decode(view, 0, query, 1,
                    sequenceLength - 1, true, scale);
            float[] expected = reference(query, keys, values, 1, 1,
                    headDimension, sequenceLength, sequenceLength - 1, scale);
            assertArrayEquals(expected, actual, 3e-4f);
        }
    }

    private static float[] reference(float[] query, float[] keys, float[] values,
            int queryHeads, int kvHeads, int headDimension, int sequenceLength,
            int lastPosition, float scale) {
        float[] output = new float[queryHeads * headDimension];
        int kvStride = kvHeads * headDimension;
        int groupSize = queryHeads / kvHeads;
        for (int qh = 0; qh < queryHeads; qh++) {
            int kvHead = qh / groupSize;
            double max = Double.NEGATIVE_INFINITY;
            double denominator = 0.0;
            double[] weighted = new double[headDimension];
            for (int position = 0; position <= lastPosition; position++) {
                int keyOffset = position * kvStride + kvHead * headDimension;
                double score = 0.0;
                for (int d = 0; d < headDimension; d++) {
                    score += query[qh * headDimension + d] * keys[keyOffset + d];
                }
                score *= scale;
                if (score > max) {
                    double rescale = Math.exp(max - score);
                    denominator *= rescale;
                    for (int d = 0; d < headDimension; d++) weighted[d] *= rescale;
                    max = score;
                }
                double weight = Math.exp(score - max);
                denominator += weight;
                for (int d = 0; d < headDimension; d++) {
                    weighted[d] += weight * values[keyOffset + d];
                }
            }
            for (int d = 0; d < headDimension; d++) {
                output[qh * headDimension + d] = (float) (weighted[d] / denominator);
            }
        }
        return output;
    }

    private static void assertArrayEquals(float[] expected, float[] actual, float tolerance) {
        org.junit.jupiter.api.Assertions.assertEquals(expected.length, actual.length);
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i], actual[i], tolerance, "output index " + i);
        }
    }

    private static final class ArrayReadView implements KVCacheReadView {
        private final KVCacheLayout layout;
        private final int sequenceLength;
        private final float[] keys;
        private final float[] values;
        private boolean closed;

        private ArrayReadView(int kvHeads, int headDimension, int sequenceLength,
                float[] keys, float[] values) {
            this.layout = KVCacheLayout.uniform(1, sequenceLength, kvHeads, headDimension);
            this.sequenceLength = sequenceLength;
            this.keys = keys;
            this.values = values;
        }

        @Override
        public KVCacheLayout layout() {
            ensureOpen();
            return layout;
        }

        @Override
        public int visibleSequenceLength() {
            ensureOpen();
            return sequenceLength;
        }

        @Override
        public void readKeyRange(int layer, int firstPosition, int tokenCount,
                float[] destination, int destinationOffset) {
            ensureOpen();
            int offset = firstPosition * layout.kvHeads(layer) * layout.headDimension(layer);
            int length = tokenCount * layout.kvHeads(layer) * layout.headDimension(layer);
            System.arraycopy(keys, offset, destination, destinationOffset, length);
        }

        @Override
        public void readValueRange(int layer, int firstPosition, int tokenCount,
                float[] destination, int destinationOffset) {
            ensureOpen();
            int offset = firstPosition * layout.kvHeads(layer) * layout.headDimension(layer);
            int length = tokenCount * layout.kvHeads(layer) * layout.headDimension(layer);
            System.arraycopy(values, offset, destination, destinationOffset, length);
        }

        @Override
        public void close() {
            closed = true;
        }

        private void ensureOpen() {
            if (closed) throw new IllegalStateException("view is closed");
        }
    }
}
