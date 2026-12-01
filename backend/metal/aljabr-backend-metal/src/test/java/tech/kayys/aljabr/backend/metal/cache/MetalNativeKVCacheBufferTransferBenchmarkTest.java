package tech.kayys.aljabr.backend.metal.cache;

import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.CompletionException;

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.cache.KVCacheBufferReadView;
import tech.kayys.aljabr.cache.KVCacheBufferTransfer;
import tech.kayys.aljabr.cache.KVCacheBufferTransferTarget;
import tech.kayys.aljabr.cache.KVCacheElementType;
import tech.kayys.aljabr.cache.KVCacheLayout;
import tech.kayys.aljabr.cache.KVCacheMemoryDomain;
import tech.kayys.aljabr.cache.KVCacheSession;
import tech.kayys.aljabr.cache.NativeKVCacheStorage;
import tech.kayys.aljabr.metal.binding.MetalBinding;

/**
 * Opt-in hardware benchmark for native CPU to Metal KV transfers.
 *
 * <p>Run on an Apple Silicon host with
 * {@code ALJABR_METAL_BENCH=1 ./gradlew :backend:metal:aljabr-backend-metal:test
 * --tests '*MetalNativeKVCacheBufferTransferBenchmarkTest'}.
 * The benchmark emits CSV-like measurements and a fitted cost-profile
 * constructor. It is skipped during ordinary test runs.</p>
 */
class MetalNativeKVCacheBufferTransferBenchmarkTest {
    private static final int HEAD_DIMENSION = 1024;
    private static final int[] SEQUENCE_LENGTHS = {128, 512, 2048, 4096};

    @Test
    void measuresNativeToMetalTransferAndPrintsCalibration() {
        Assumptions.assumeTrue(enabled(), "Set ALJABR_METAL_BENCH=1 to run hardware calibration");
        Assumptions.assumeTrue(MetalBinding.initialize(), "Metal native bridge is unavailable");

        MetalBinding binding = MetalBinding.getInstance();
        binding.init();
        Assumptions.assumeTrue(binding.isRuntimeActive()
                && binding.supportsKVBufferAllocation(),
                "Metal KV buffer allocation is unavailable");

        int warmups = positiveInt("ALJABR_METAL_BENCH_WARMUP", 3);
        int iterations = positiveInt("ALJABR_METAL_BENCH_ITERATIONS", 9);
        var service = new MetalNativeKVCacheBufferTransferService(binding);
        var target = new KVCacheBufferTransferTarget("metal", KVCacheMemoryDomain.DEVICE,
                binding.deviceName(), KVCacheElementType.FLOAT32);
        List<Measurement> measurements = new ArrayList<>();

        System.out.println("METAL_KV_TRANSFER_BENCHMARK");
        System.out.println("device,sequence_length,bytes,median_ns,p95_ns,median_mib_per_second");

        for (int sequenceLength : SEQUENCE_LENGTHS) {
            Measurement measurement = measure(binding, service, target,
                    sequenceLength, warmups, iterations);
            measurements.add(measurement);
            System.out.printf(java.util.Locale.ROOT,
                    "%s,%d,%d,%d,%d,%.2f%n",
                    csv(binding.deviceName()), sequenceLength, measurement.bytes(),
                    measurement.medianNanos(), measurement.p95Nanos(),
                    measurement.medianMiBPerSecond());
        }

        Calibration calibration = fit(measurements);
        assertTrue(calibration.bytesPerSecond() > 0,
                "Calibration requires a positive fitted transfer throughput");

        System.out.printf(java.util.Locale.ROOT,
                "CALIBRATION device=%s setup_nanos=%d bytes_per_second=%d samples=%d%n",
                csv(binding.deviceName()), calibration.setupNanos(),
                calibration.bytesPerSecond(), measurements.size() * iterations);
        System.out.printf(java.util.Locale.ROOT,
                "JAVA: new MetalKVCacheTransferCostProfile(\"%s\", %dL, %dL, %d)%n",
                binding.deviceName(), calibration.setupNanos(),
                calibration.bytesPerSecond(), measurements.size() * iterations);
        System.out.println("NOTE: fitted setup is an intercept estimate; validate across repeated runs.");
    }

    private static Measurement measure(MetalBinding binding,
            MetalNativeKVCacheBufferTransferService service,
            KVCacheBufferTransferTarget target, int sequenceLength,
            int warmups, int iterations) {
        KVCacheLayout layout = new KVCacheLayout(sequenceLength,
                new int[] {1}, new int[] {HEAD_DIMENSION});
        int elements = Math.multiplyExact(sequenceLength, HEAD_DIMENSION);
        float[] keys = new float[elements];
        float[] values = new float[elements];
        Arrays.fill(keys, 0.25f);
        Arrays.fill(values, -0.5f);

        try (NativeKVCacheStorage storage = new NativeKVCacheStorage(layout)) {
            KVCacheSession session = new KVCacheSession(storage);
            session.writeRange(0, 0, sequenceLength, keys, 0, values, 0);
            session.commit(sequenceLength);

            try (KVCacheBufferReadView source = session.openBufferReadView()) {
                Assumptions.assumeTrue(service.supports(source, 0, target),
                        "Native-to-Metal transfer route is unsupported");
                long bytes = Math.addExact(source.keyRegion(0).byteLength(),
                        source.valueRegion(0).byteLength());
                for (int i = 0; i < warmups; i++) {
                    transferOnce(service, source, target);
                }
                long[] samples = new long[iterations];
                for (int i = 0; i < iterations; i++) {
                    long started = System.nanoTime();
                    transferOnce(service, source, target);
                    samples[i] = System.nanoTime() - started;
                }
                Arrays.sort(samples);
                long median = percentile(samples, 0.50);
                long p95 = percentile(samples, 0.95);
                double mibPerSecond = bytes * 1_000_000_000.0
                        / median / (1024.0 * 1024.0);
                return new Measurement(bytes, median, p95, mibPerSecond);
            }
        }
    }

    private static void transferOnce(MetalNativeKVCacheBufferTransferService service,
            KVCacheBufferReadView source, KVCacheBufferTransferTarget target) {
        try (KVCacheBufferTransfer transfer = service.transfer(source, 0, target)
                .toCompletableFuture().join()) {
            // Completion means the destination is visible; close is deliberately
            // outside the timed interval in the measured loop.
            transfer.destinationView().readiness().toCompletableFuture().join();
        } catch (CompletionException failure) {
            throw failure;
        }
    }

    private static Calibration fit(List<Measurement> measurements) {
        double meanBytes = measurements.stream().mapToDouble(Measurement::bytes).average().orElseThrow();
        double meanNanos = measurements.stream().mapToDouble(Measurement::medianNanos).average().orElseThrow();
        double covariance = 0.0;
        double variance = 0.0;
        for (Measurement measurement : measurements) {
            double dx = measurement.bytes() - meanBytes;
            covariance += dx * (measurement.medianNanos() - meanNanos);
            variance += dx * dx;
        }
        if (variance == 0.0) {
            throw new IllegalStateException("Benchmark sizes must be distinct");
        }
        double nanosPerByte = covariance / variance;
        if (!(nanosPerByte > 0.0) || !Double.isFinite(nanosPerByte)) {
            throw new IllegalStateException("Unable to fit a positive transfer cost slope");
        }
        long setupNanos = Math.max(0L, Math.round(meanNanos - nanosPerByte * meanBytes));
        long bytesPerSecond = Math.max(1L, Math.round(1_000_000_000.0 / nanosPerByte));
        return new Calibration(setupNanos, bytesPerSecond);
    }

    private static long percentile(long[] sorted, double percentile) {
        int index = Math.min(sorted.length - 1,
                Math.max(0, (int) Math.ceil(percentile * sorted.length) - 1));
        return sorted[index];
    }

    private static boolean enabled() {
        String value = System.getenv("ALJABR_METAL_BENCH");
        return value != null && (value.equals("1") || value.equalsIgnoreCase("true"));
    }

    private static int positiveInt(String name, int defaultValue) {
        String value = System.getenv(name);
        if (value == null || value.isBlank()) return defaultValue;
        int parsed = Integer.parseInt(value);
        if (parsed <= 0) throw new IllegalArgumentException(name + " must be positive");
        return parsed;
    }

    private static String csv(String value) {
        return "\"" + value.replace("\"", "\"\"") + "\"";
    }

    private record Measurement(long bytes, long medianNanos,
            long p95Nanos, double medianMiBPerSecond) { }

    private record Calibration(long setupNanos, long bytesPerSecond) { }
}
