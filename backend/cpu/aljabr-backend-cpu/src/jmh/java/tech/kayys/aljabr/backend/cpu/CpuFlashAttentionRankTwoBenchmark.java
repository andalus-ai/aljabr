package tech.kayys.aljabr.backend.cpu;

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

import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

/**
 * End-to-end throughput benchmark for the rank-2 CPU FlashAttention path.
 *
 * <p>Measures the public tensor entry point, including tensor layout access,
 * output allocation, query-block scheduling, worker execution, and cleanup.
 * Inputs are allocated once per benchmark thread and reused across invocations.
 * This complements {@link CpuAttentionBenchmark}, which measures rank-4
 * scaled dot-product attention through {@link CpuBackend#attention}.</p>
 *
 * <p>Run with {@code ./gradlew :backend:cpu:aljabr-backend-cpu:jmh}.</p>
 */
@State(Scope.Thread)
@BenchmarkMode(Mode.Throughput)
@OutputTimeUnit(TimeUnit.SECONDS)
@Warmup(iterations = 5, time = 1)
@Measurement(iterations = 8, time = 1)
@Fork(2)
public class CpuFlashAttentionRankTwoBenchmark {

    @Param({"128", "512", "1024"})
    public int sequenceLength;

    @Param({"64", "128"})
    public int headDimension;

    @Param({"1", "4"})
    public int numThreads;

    private CpuBackend backend;
    private Tensor query;
    private Tensor key;
    private Tensor value;

    @Setup(Level.Trial)
    public void setUp() {
        backend = new CpuBackend();
        query = TensorFactory.randn(backend, sequenceLength, headDimension);
        key = TensorFactory.randn(backend, sequenceLength, headDimension);
        value = TensorFactory.randn(backend, sequenceLength, headDimension);
    }

    @TearDown(Level.Trial)
    public void tearDown() {
        if (value != null) value.release();
        if (key != null) key.release();
        if (query != null) query.release();
        if (backend != null) backend.close();
    }

    /**
     * Measures the complete rank-2 tensor operation, not an isolated
     * dot-product or accumulator helper.
     */
    @Benchmark
    public void rankTwoFlashAttention() {
        Tensor output = FlashAttentionCpu.forward(query, key, value, numThreads);
        output.release();
    }
}
