package tech.kayys.aljabr.metal.binding;

import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

/**
 * Verifies Metal production batch dispatch against independent single-row
 * references using real quantized {@code Q4_K} and {@code Q6_K} weights read
 * from a local GGUF v3 model file specified via {@code -Daljabr.metal.realGguf}.
 *
 * <p>Skips cleanly when no local GGUF model or native Metal runtime is present.</p>
 */
class MetalRealGgufQuantizedParityTest {
    private static final int TYPE_Q4_K = 12;
    private static final int TYPE_Q6_K = 14;
    private static final int MAX_BATCH = 32;
    private static final int[] BATCH_SIZES = {1, 4, 8, 15, 16, 27, 32};
    private static final float RELATIVE_TOLERANCE = 2.0e-3f;

    private record TensorInfo(String name, int k, int n, int type, long fileOffset, long byteLength) {}

    @Test
    void realGgufQ4KAndQ6KBatchDispatchMatchesSingleRow() throws IOException {
        String ggufProp = System.getProperty("aljabr.metal.realGguf");
        if (ggufProp == null || ggufProp.isBlank()) {
            ggufProp = System.getenv("ALJABR_METAL_REAL_GGUF");
        }
        assumeTrue(ggufProp != null && !ggufProp.isBlank(),
                "Set -Daljabr.metal.realGguf=<path-to-gguf> or ALJABR_METAL_REAL_GGUF to run real-weight parity");
        Path ggufPath = Path.of(ggufProp);
        assumeTrue(Files.isRegularFile(ggufPath), "GGUF file not found: " + ggufPath);

        Path dylib = findBuiltDylib();
        assumeTrue(dylib != null, "Native Metal dylib is not built in this checkout");

        MetalBinding.reset();
        assertTrue(MetalBinding.initialize(dylib), "Could not load native Metal library: " + dylib);
        MetalBinding binding = MetalBinding.getInstance();
        assertEquals(0, binding.init(), "Metal runtime initialization failed");
        assumeTrue(binding.isRuntimeActive(), "Native Metal runtime is not active");

        Map<String, TensorInfo> tensors = parseGgufTensors(ggufPath);
        List<TensorInfo> q4Candidates = tensors.values().stream()
                .filter(t -> t.type == TYPE_Q4_K && t.k % 256 == 0)
                .sorted((a, b) -> Long.compare(a.byteLength, b.byteLength))
                .limit(3)
                .toList();
        List<TensorInfo> q6Candidates = tensors.values().stream()
                .filter(t -> t.type == TYPE_Q6_K && t.k % 256 == 0)
                .sorted((a, b) -> Long.compare(a.byteLength, b.byteLength))
                .limit(2)
                .toList();
        assumeTrue(!q4Candidates.isEmpty() && !q6Candidates.isEmpty(),
                "GGUF model must contain both Q4_K and Q6_K rank-2 tensors");

        try (FileChannel channel = FileChannel.open(ggufPath, StandardOpenOption.READ)) {
            for (TensorInfo info : q4Candidates) {
                verifyTensor(binding, channel, info);
            }
            for (TensorInfo info : q6Candidates) {
                verifyTensor(binding, channel, info);
            }
            verifyTripleIfAvailable(binding, channel, tensors);
        }
    }

    private static void verifyTensor(MetalBinding binding, FileChannel channel, TensorInfo info)
            throws IOException {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment weights = readTensor(channel, arena, info);
            MemorySegment input = arena.allocate((long) MAX_BATCH * info.k * Float.BYTES, 64);
            MemorySegment batched = arena.allocate((long) MAX_BATCH * info.n * Float.BYTES, 64);
            MemorySegment single = arena.allocate((long) info.n * Float.BYTES, 64);

            Random rng = new Random(0x5EEDL + info.name.hashCode());
            for (long i = 0; i < (long) MAX_BATCH * info.k; i++) {
                input.setAtIndex(ValueLayout.JAVA_FLOAT, i, rng.nextFloat() * 2.0f - 1.0f);
            }

            long inputRowBytes = (long) info.k * Float.BYTES;
            for (int batchSize : BATCH_SIZES) {
                int batchRc = binding.matvecTransposedRightBatch(
                        batched, input, weights, info.k, info.n, info.type, batchSize);
                assertEquals(0, batchRc,
                        "Batch dispatch failed for " + info.name + " type=" + info.type
                                + " batch=" + batchSize);

                float maxErr = 0.0f;
                for (int row = 0; row < batchSize; row++) {
                    MemorySegment inputRow = input.asSlice((long) row * inputRowBytes, inputRowBytes);
                    int singleRc = info.type == TYPE_Q4_K
                            ? binding.matvecTransposedRightQ4K(single, inputRow, weights, info.k, info.n)
                            : binding.matvecTransposedRightQ6K(single, inputRow, weights, info.k, info.n);
                    assertEquals(0, singleRc,
                            "Single-row failed for " + info.name + " batch=" + batchSize + " row=" + row);
                    maxErr = Math.max(maxErr, assertRowClose(info.name, batched, (long) row * info.n,
                            single, info.n, batchSize, row));
                }
                System.out.printf("[MetalRealGgufQuantizedParityTest] %s (type=%d K=%d N=%d) batch=%2d maxRelErr=%.6g%n",
                        info.name, info.type, info.k, info.n, batchSize, maxErr);
            }
        }
    }

    private static void verifyTripleIfAvailable(
            MetalBinding binding, FileChannel channel, Map<String, TensorInfo> tensors) throws IOException {
        TensorInfo q = tensors.get("blk.0.attn_q.weight");
        TensorInfo k = tensors.get("blk.0.attn_k.weight");
        TensorInfo v = tensors.get("blk.0.attn_v.weight");
        if (q == null || k == null || v == null || q.k != k.k || q.k != v.k) {
            return;
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment wq = readTensor(channel, arena, q);
            MemorySegment wk = readTensor(channel, arena, k);
            MemorySegment wv = readTensor(channel, arena, v);
            MemorySegment input = arena.allocate((long) MAX_BATCH * q.k * Float.BYTES, 64);
            MemorySegment outQ = arena.allocate((long) MAX_BATCH * q.n * Float.BYTES, 64);
            MemorySegment outK = arena.allocate((long) MAX_BATCH * k.n * Float.BYTES, 64);
            MemorySegment outV = arena.allocate((long) MAX_BATCH * v.n * Float.BYTES, 64);
            MemorySegment refQ = arena.allocate((long) q.n * Float.BYTES, 64);
            MemorySegment refK = arena.allocate((long) k.n * Float.BYTES, 64);
            MemorySegment refV = arena.allocate((long) v.n * Float.BYTES, 64);

            Random rng = new Random(0x7147L);
            for (long i = 0; i < (long) MAX_BATCH * q.k; i++) {
                input.setAtIndex(ValueLayout.JAVA_FLOAT, i, rng.nextFloat() * 2.0f - 1.0f);
            }
            long inputRowBytes = (long) q.k * Float.BYTES;
            for (int batchSize : BATCH_SIZES) {
                int rc = binding.matvecTransposedRightTripleBatch(
                        outQ, outK, outV, input,
                        wq, wk, wv,
                        q.k, q.n, k.n, v.n,
                        q.type, k.type, v.type,
                        batchSize);
                assertEquals(0, rc, "Triple batch dispatch failed for batch=" + batchSize);
                float maxQ = 0.0f, maxK = 0.0f, maxV = 0.0f;
                for (int row = 0; row < batchSize; row++) {
                    MemorySegment inputRow = input.asSlice((long) row * inputRowBytes, inputRowBytes);
                    assertEquals(0, singleRow(binding, refQ, inputRow, wq, q));
                    assertEquals(0, singleRow(binding, refK, inputRow, wk, k));
                    assertEquals(0, singleRow(binding, refV, inputRow, wv, v));
                    maxQ = Math.max(maxQ, assertRowClose("triple.Q", outQ, (long) row * q.n, refQ, q.n, batchSize, row));
                    maxK = Math.max(maxK, assertRowClose("triple.K", outK, (long) row * k.n, refK, k.n, batchSize, row));
                    maxV = Math.max(maxV, assertRowClose("triple.V", outV, (long) row * v.n, refV, v.n, batchSize, row));
                }
                System.out.printf("[MetalRealGgufQuantizedParityTest] triple(Q=%d,K=%d,V=%d) batch=%2d maxRelErr=(%.6g, %.6g, %.6g)%n",
                        q.type, k.type, v.type, batchSize, maxQ, maxK, maxV);
            }
        }
    }

    private static int singleRow(
            MetalBinding binding, MemorySegment out, MemorySegment in, MemorySegment w, TensorInfo info) {
        return info.type == TYPE_Q4_K
                ? binding.matvecTransposedRightQ4K(out, in, w, info.k, info.n)
                : binding.matvecTransposedRightQ6K(out, in, w, info.k, info.n);
    }

    private static float assertRowClose(
            String label, MemorySegment batched, long batchedOffset, MemorySegment single,
            int elements, int batchSize, int row) {
        float maxRelativeError = 0.0f;
        int worstIndex = -1;
        float worstExpected = 0.0f;
        float worstActual = 0.0f;
        for (int i = 0; i < elements; i++) {
            float expected = single.getAtIndex(ValueLayout.JAVA_FLOAT, i);
            float actual = batched.getAtIndex(ValueLayout.JAVA_FLOAT, batchedOffset + i);
            assertTrue(Float.isFinite(expected) && Float.isFinite(actual),
                    "Non-finite output in " + label + " batch=" + batchSize + " row=" + row + " index=" + i);
            float err = Math.abs(actual - expected) / Math.max(1.0f, Math.abs(expected));
            if (err > maxRelativeError) {
                maxRelativeError = err;
                worstIndex = i;
                worstExpected = expected;
                worstActual = actual;
            }
        }
        assertTrue(maxRelativeError <= RELATIVE_TOLERANCE,
                label + " mismatch batch=" + batchSize + " row=" + row + " idx=" + worstIndex
                        + " expected=" + worstExpected + " actual=" + worstActual
                        + " relErr=" + maxRelativeError + " tol=" + RELATIVE_TOLERANCE);
        return maxRelativeError;
    }

    private static MemorySegment readTensor(FileChannel channel, Arena arena, TensorInfo info)
            throws IOException {
        MemorySegment segment = arena.allocate(info.byteLength, 64);
        ByteBuffer buffer = segment.asByteBuffer();
        long pos = info.fileOffset;
        while (buffer.hasRemaining()) {
            int read = channel.read(buffer, pos);
            if (read < 0) {
                throw new IOException("Unexpected EOF reading tensor " + info.name);
            }
            pos += read;
        }
        return segment;
    }

    private static Map<String, TensorInfo> parseGgufTensors(Path path) throws IOException {
        try (FileChannel ch = FileChannel.open(path, StandardOpenOption.READ)) {
            ByteBuffer magic = readFully(ch, 0, 24);
            magic.order(ByteOrder.LITTLE_ENDIAN);
            byte[] id = new byte[4];
            magic.get(id);
            if (!"GGUF".equals(new String(id, StandardCharsets.US_ASCII))) {
                throw new IllegalArgumentException("Not a GGUF file: " + path);
            }
            int version = magic.getInt();
            if (version < 2 || version > 3) {
                throw new IllegalArgumentException("Unsupported GGUF version: " + version);
            }
            long tensorCount = magic.getLong();
            long kvCount = magic.getLong();
            long[] pos = {24L};
            for (long i = 0; i < kvCount; i++) {
                readString(ch, pos);
                int vt = readInt(ch, pos);
                skipValue(ch, pos, vt);
            }
            Map<String, RawTensor> raw = new HashMap<>();
            for (long i = 0; i < tensorCount; i++) {
                String name = readString(ch, pos);
                int nd = readInt(ch, pos);
                long[] dims = new long[nd];
                for (int d = 0; d < nd; d++) {
                    dims[d] = readLong(ch, pos);
                }
                int type = readInt(ch, pos);
                long offset = readLong(ch, pos);
                if (nd == 2 && (type == TYPE_Q4_K || type == TYPE_Q6_K)) {
                    raw.put(name, new RawTensor(name, (int) dims[0], (int) dims[1], type, offset));
                }
            }
            long dataOffset = (pos[0] + 31L) & ~31L;
            Map<String, TensorInfo> out = new HashMap<>();
            for (RawTensor r : raw.values()) {
                long bytes = r.type == TYPE_Q4_K
                        ? (long) r.n * (r.k / 256) * 144L
                        : (long) r.n * (r.k / 256) * 210L;
                out.put(r.name, new TensorInfo(r.name, r.k, r.n, r.type, dataOffset + r.offset, bytes));
            }
            return out;
        }
    }

    private record RawTensor(String name, int k, int n, int type, long offset) {}

    private static ByteBuffer readFully(FileChannel ch, long offset, int len) throws IOException {
        ByteBuffer buf = ByteBuffer.allocate(len).order(ByteOrder.LITTLE_ENDIAN);
        long pos = offset;
        while (buf.hasRemaining()) {
            int n = ch.read(buf, pos);
            if (n < 0) throw new IOException("Unexpected EOF at " + pos);
            pos += n;
        }
        buf.flip();
        return buf;
    }

    private static int readInt(FileChannel ch, long[] pos) throws IOException {
        int v = readFully(ch, pos[0], 4).getInt();
        pos[0] += 4;
        return v;
    }

    private static long readLong(FileChannel ch, long[] pos) throws IOException {
        long v = readFully(ch, pos[0], 8).getLong();
        pos[0] += 8;
        return v;
    }

    private static String readString(FileChannel ch, long[] pos) throws IOException {
        long len = readLong(ch, pos);
        byte[] bytes = new byte[Math.toIntExact(len)];
        readFully(ch, pos[0], bytes.length).get(bytes);
        pos[0] += bytes.length;
        return new String(bytes, StandardCharsets.UTF_8);
    }

    private static void skipValue(FileChannel ch, long[] pos, int type) throws IOException {
        switch (type) {
            case 0, 1, 7 -> pos[0] += 1;
            case 2, 3 -> pos[0] += 2;
            case 4, 5, 6 -> pos[0] += 4;
            case 10, 11, 12 -> pos[0] += 8;
            case 8 -> readString(ch, pos);
            case 9 -> {
                int elemType = readInt(ch, pos);
                long len = readLong(ch, pos);
                for (long i = 0; i < len; i++) {
                    skipValue(ch, pos, elemType);
                }
            }
            default -> throw new IllegalArgumentException("Unknown GGUF metadata type: " + type);
        }
    }

    private static Path findBuiltDylib() {
        List<Path> candidates = List.of(
                Path.of("backend/metal/aljabr-backend-metal/target/native/darwin-aarch64/libaljabr_metal.dylib"),
                Path.of("target/native/darwin-aarch64/libaljabr_metal.dylib"),
                Path.of(System.getProperty("user.home"), ".aljabr", "libs", "libaljabr_metal.dylib"));
        for (Path candidate : candidates) {
            if (Files.isRegularFile(candidate)) {
                return candidate;
            }
        }
        return null;
    }
}
