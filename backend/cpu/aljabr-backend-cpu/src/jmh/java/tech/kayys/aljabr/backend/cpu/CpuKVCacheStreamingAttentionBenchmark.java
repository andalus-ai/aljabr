package tech.kayys.aljabr.backend.cpu;

import java.util.Random;
import java.util.concurrent.TimeUnit;

import org.openjdk.jmh.annotations.Benchmark;
import org.openjdk.jmh.annotations.BenchmarkMode;
import org.openjdk.jmh.annotations.Fork;
import org.openjdk.jmh.annotations.Level;
import org.openjdk.jmh.annotations.Measurement;
import org.openjdk.jmh.annotations.Mode;
import org.openjdk.jmh.annotations.OutputTimeUnit;
import org.openjdk.jmh.annotations.Param;
import org.openjdk.jmh.annotations.Scope;
import org.openjdk.jmh.annotations.Setup;
import org.openjdk.jmh.annotations.State;
import org.openjdk.jmh.annotations.TearDown;
import org.openjdk.jmh.annotations.Warmup;

import tech.kayys.aljabr.cache.BlockCompressedKVCacheStorage;
import tech.kayys.aljabr.cache.HeapKVCacheStorage;
import tech.kayys.aljabr.cache.KVCacheLayout;
import tech.kayys.aljabr.cache.KVCacheSession;
import tech.kayys.aljabr.cache.KVCacheStorage;
import tech.kayys.aljabr.cache.quantization.TurboQuantProdKVCacheCodec;

/**
 * End-to-end benchmark for CPU attention over a populated KV-cache session.
 *
 * <p>The measured operation includes session range validation, storage reads,
 * block decoding where applicable, online softmax, GQA head mapping, and output
 * allocation. Cache population and compression are performed during trial
 * setup, outside the measured method.</p>
 *
 * <p>The heap provider exercises the session's compatibility range-read path;
 * the block-compressed provider exercises native attention-block delivery and
 * decodes each intersecting K/V block together. Results are provider-specific
 * and should not be interpreted as a pure codec comparison.</p>
 *
 * <p>Run with {@code ./gradlew :backend:cpu:aljabr-backend-cpu:jmh}.</p>
 */
@State(Scope.Thread)
@BenchmarkMode(Mode.Throughput)
@OutputTimeUnit(TimeUnit.SECONDS)
@Warmup(iterations = 5, time = 1)
@Measurement(iterations = 8, time = 1)
@Fork(2)
public class CpuKVCacheStreamingAttentionBenchmark {

    private static final int LAYER = 0;
    private static final int KV_HEADS = 8;
    private static final int QUERY_HEADS = 32;
    private static final int QUERY_HEAD_INDEX = 17;
    private static final int BLOCK_SIZE = 32;

    @Param({"128", "512", "1024"})
    public int sequenceLength;

    @Param({"64", "128"})
    public int headDimension;

    @Param({"heap", "block-compressed"})
    public String storageFormat;

    private KVCacheStorage storage;
    private KVCacheSession session;
    private float[] query;

    @Setup(Level.Trial)
    public void setUp() {
        KVCacheLayout layout = KVCacheLayout.uniform(
                1, sequenceLength, KV_HEADS, headDimension);
        storage = switch (storageFormat) {
            case "heap" -> new HeapKVCacheStorage(layout);
            case "block-compressed" -> new BlockCompressedKVCacheStorage(
                    layout, new TurboQuantProdKVCacheCodec(4, 211L), BLOCK_SIZE);
            default -> throw new IllegalArgumentException(
                    "Unsupported KV cache storage format: " + storageFormat);
        };
        session = new KVCacheSession(storage);

        int elements = Math.multiplyExact(
                sequenceLength, layout.layerStride(LAYER));
        float[] keys = new float[elements];
        float[] values = new float[elements];
        Random random = new Random(0x4B564341434845L);
        for (int i = 0; i < elements; i++) {
            keys[i] = (float) random.nextGaussian();
            values[i] = (float) random.nextGaussian();
        }
        session.writeRange(LAYER, 0, sequenceLength, keys, 0, values, 0);
        session.commit(sequenceLength);

        query = new float[headDimension];
        for (int i = 0; i < query.length; i++) {
            query[i] = (float) random.nextGaussian();
        }
    }

    @TearDown(Level.Trial)
    public void tearDown() {
        if (storage != null) {
            storage.close();
        }
    }

    /**
     * Runs one causal query over the full committed prefix. Query position is
     * the final cached position, so all committed keys are visible.
     */
    @Benchmark
    public float[] streamingAttention() {
        return CpuKVCacheStreamingAttention.compute(
                session,
                LAYER,
                query,
                QUERY_HEAD_INDEX,
                QUERY_HEADS,
                sequenceLength - 1,
                0,
                sequenceLength,
                true);
    }
}
