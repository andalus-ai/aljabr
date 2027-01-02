package tech.kayys.aljabr.core.memory.offheap;

import tech.kayys.aljabr.core.memory.BorrowableMemoryStore;
import tech.kayys.aljabr.core.memory.MemoryStoreLease;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.charset.StandardCharsets;
import java.util.Comparator;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.ConcurrentSkipListMap;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.locks.StampedLock;
import java.util.logging.Logger;

/**
 * In-process off-heap key-value store backed by the JDK FFM API.
 *
 * <p>Values are copied into a shared storage arena on {@link #put(byte[],
 * MemorySegment)}. {@link #borrow(byte[])} then exposes a direct alias without
 * copying. The returned lease pins the current storage generation: compaction,
 * deletion/replacement and shutdown wait until outstanding leases are closed.
 *
 * <p>This implementation is not persistent; values do not survive JVM restarts.
 */
public class OffHeapMemoryStore implements BorrowableMemoryStore {

    private static final Logger LOG = Logger.getLogger(OffHeapMemoryStore.class.getName());
    private record Entry(MemorySegment segment, Arena arena) {}

    private final ConcurrentSkipListMap<String, Entry> index =
            new ConcurrentSkipListMap<>(Comparator.naturalOrder());
    private final StampedLock lifecycleLock = new StampedLock();
    private final AtomicLong storedBytes = new AtomicLong();
    private final AtomicLong deletedBytes = new AtomicLong();
    private final Config config;
    private Arena storageArena;
    private boolean closed;

    public OffHeapMemoryStore() {
        this(Config.defaults());
    }

    public OffHeapMemoryStore(Config config) {
        this.config = java.util.Objects.requireNonNull(config, "config");
        this.storageArena = Arena.ofShared();
        LOG.info("In-process off-heap store initialized [maxStorage=" + config.maxStorageMiB() + " MiB]");
    }

    /** @deprecated this provider is ephemeral and does not use a filesystem path. */
    @Deprecated(forRemoval = true)
    public OffHeapMemoryStore(String ignoredPath) {
        this();
    }

    /** @deprecated this provider is ephemeral and does not use a filesystem path. */
    @Deprecated(forRemoval = true)
    public OffHeapMemoryStore(String ignoredPath, Config config) {
        this(config);
    }

    @Override
    public void put(byte[] key, MemorySegment valueSegment) {
        long stamp = lifecycleLock.writeLock();
        try {
            ensureOpen();
            String keyString = keyString(key);
            long size = valueSegment.byteSize();
            long maxBytes = maxStorageBytes();

            // Enforce the configured limit against the resulting live value set,
            // not the pre-write total. Replacing a key frees its previous logical
            // value and must not be rejected as if it were an additional entry.
            Entry previous = index.get(keyString);
            long replacedBytes = previous == null ? 0L : previous.segment().byteSize();
            long liveBytes = storedBytes.get() - deletedBytes.get();
            long retainedBytes = liveBytes - replacedBytes;
            if (size > maxBytes - retainedBytes) {
                throw new IllegalStateException(
                        "Off-heap storage capacity exceeded: live=" + retainedBytes
                                + " bytes, requested=" + size + " bytes, maximum="
                                + maxBytes + " bytes");
            }

            // Read and copy the caller-owned segment before allocating from the
            // long-lived store arena. A closed, inaccessible, or otherwise invalid
            // source must not consume permanent off-heap capacity or disturb an
            // existing value. The staging arena is always closed on success/failure.
            try (Arena stagingArena = Arena.ofConfined()) {
                MemorySegment staged = stagingArena.allocate(size);
                MemorySegment.copy(valueSegment, 0, staged, 0, size);

                // Do not compact or otherwise mutate provider state until the
                // caller-owned source has been read successfully.
                if (deletedBytes.get() > 0 && storedBytes.get() > maxBytes - size) {
                    compact();
                }

                MemorySegment stored = storageArena.allocate(size);
                MemorySegment.copy(staged, 0, stored, 0, size);

                // Publish only after both copies have completed successfully.
                Entry old = index.put(keyString, new Entry(stored, storageArena));
                if (old != null) deletedBytes.addAndGet(old.segment().byteSize());
                storedBytes.addAndGet(size);
            }
        } finally {
            lifecycleLock.unlockWrite(stamp);
        }
    }

    @Override
    public Optional<MemoryStoreLease> borrow(byte[] key) {
        long stamp = lifecycleLock.readLock();
        boolean transferred = false;
        try {
            ensureOpen();
            Entry entry = index.get(keyString(key));
            if (entry == null) return Optional.empty();
            MemoryStoreLease lease = MemoryStoreLease.create(
                    entry.segment(), () -> lifecycleLock.unlockRead(stamp));
            transferred = true;
            return Optional.of(lease);
        } finally {
            if (!transferred) lifecycleLock.unlockRead(stamp);
        }
    }

    /**
     * Legacy unleased view. Unsafe across concurrent compaction or close.
     * Prefer {@link #borrow(byte[])} and close the lease after the final access.
     */
    @Deprecated(forRemoval = true)
    @Override
    public Optional<MemorySegment> getZeroCopy(byte[] key, long expectedSize, Arena callerArena) {
        long stamp = lifecycleLock.readLock();
        try {
            ensureOpen();
            Entry entry = index.get(keyString(key));
            if (entry == null) return Optional.empty();
            if (expectedSize < 0) throw new IllegalArgumentException("expectedSize must be non-negative");
            long size = expectedSize == 0 ? entry.segment().byteSize()
                    : Math.min(expectedSize, entry.segment().byteSize());
            return Optional.of(entry.segment().asSlice(0, size));
        } finally {
            lifecycleLock.unlockRead(stamp);
        }
    }

    @Override
    public void delete(byte[] key) {
        long stamp = lifecycleLock.writeLock();
        try {
            ensureOpen();
            Entry old = index.remove(keyString(key));
            if (old != null) deletedBytes.addAndGet(old.segment().byteSize());
        } finally {
            lifecycleLock.unlockWrite(stamp);
        }
    }

    @Override
    public void flush() {
        long stamp = lifecycleLock.writeLock();
        try {
            ensureOpen();
            compact();
        } finally {
            lifecycleLock.unlockWrite(stamp);
        }
    }

    @Override
    public void close() {
        long stamp = lifecycleLock.writeLock();
        try {
            if (closed) return;
            closed = true;
            index.clear();
            storageArena.close();
        } finally {
            lifecycleLock.unlockWrite(stamp);
        }
    }

    public long storedBytes() { return storedBytes.get(); }
    public long deletedBytes() { return deletedBytes.get(); }
    public int entryCount() { return index.size(); }

    public String stats() {
        long live = storedBytes.get() - deletedBytes.get();
        long deleted = deletedBytes.get();
        return String.format("OffHeapMemoryStore[entries=%d, live=%s, deleted=%s, fragmentation=%.1f%%]",
                entryCount(), humanBytes(live), humanBytes(deleted),
                storedBytes.get() == 0 ? 0.0 : 100.0 * deleted / storedBytes.get());
    }

    private long maxStorageBytes() {
        // Config validates this conversion at construction time.
        return Math.multiplyExact(config.maxStorageMiB(), 1024L * 1024L);
    }

    private void compact() {
        LOG.info("Off-heap store compaction starting — " + stats());
        Arena newArena = Arena.ofShared();
        try {
            ConcurrentSkipListMap<String, Entry> newIndex =
                    new ConcurrentSkipListMap<>(Comparator.naturalOrder());
            for (Map.Entry<String, Entry> entry : index.entrySet()) {
                MemorySegment oldSegment = entry.getValue().segment();
                MemorySegment newSegment = newArena.allocate(oldSegment.byteSize());
                MemorySegment.copy(oldSegment, 0, newSegment, 0, oldSegment.byteSize());
                newIndex.put(entry.getKey(), new Entry(newSegment, newArena));
            }
            Arena oldArena = storageArena;
            index.clear();
            index.putAll(newIndex);
            storageArena = newArena;
            newArena = null;
            oldArena.close();
            long live = index.values().stream().mapToLong(e -> e.segment().byteSize()).sum();
            storedBytes.set(live);
            deletedBytes.set(0);
        } finally {
            if (newArena != null) newArena.close();
        }
        LOG.info("Off-heap store compaction complete — " + stats());
    }

    private void ensureOpen() {
        if (closed) throw new IllegalStateException("Memory store is closed");
    }

    private static String keyString(byte[] key) {
        return new String(key, StandardCharsets.UTF_8);
    }

    private static String humanBytes(long bytes) {
        if (bytes < 1024) return bytes + " B";
        if (bytes < 1024 * 1024) return String.format("%.1f KiB", bytes / 1024.0);
        if (bytes < 1024L * 1024 * 1024) return String.format("%.1f MiB", bytes / (1024.0 * 1024));
        return String.format("%.2f GiB", bytes / (1024.0 * 1024 * 1024));
    }

    /**
     * Maximum live indexed payload size. Replaced and deleted values count
     * toward fragmentation until compaction reclaims their arena allocations;
     * this is a payload limit, not a hard process-RSS limit.
     */
    public record Config(long maxStorageMiB) {
        public Config {
            if (maxStorageMiB <= 0) {
                throw new IllegalArgumentException("maxStorageMiB must be greater than zero");
            }
            try {
                Math.multiplyExact(maxStorageMiB, 1024L * 1024L);
            } catch (ArithmeticException overflow) {
                throw new IllegalArgumentException("maxStorageMiB is too large", overflow);
            }
        }

        public static Config defaults() { return new Config(512L); }
        public static Config forTest() { return new Config(32L); }
        public static Builder builder() { return new Builder(); }
        public static final class Builder {
            private long maxStorageMiB = 512L;
            public Builder maxStorageMiB(long mib) { this.maxStorageMiB = mib; return this; }
            public Config build() { return new Config(maxStorageMiB); }
        }
    }
}
