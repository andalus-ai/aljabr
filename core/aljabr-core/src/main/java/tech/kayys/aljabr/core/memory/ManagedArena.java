package tech.kayys.aljabr.core.memory;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Reference-counted ownership for a Java foreign-memory arena.
 *
 * <p>Retain the wrapper before handing its memory to another consumer. Each
 * owner must release exactly one reference. The underlying arena is closed
 * when the final reference is released.
 *
 * <p>The wrapper's reference count is thread-safe. The thread-access rules of
 * the underlying arena are unchanged: an arena created by {@link #ofConfined()}
 * remains confined to its creating thread.
 *
 * <p>An arena supplied to {@link #wrap(Arena)} becomes owned by this wrapper
 * and is closed on final release. If its original owner closes it first, the
 * wrapper observes that state and does not attempt a second close.
 */
public final class ManagedArena implements AutoCloseable {

    private final Arena arena;
    private final AtomicInteger refCount = new AtomicInteger(1);

    private ManagedArena(Arena arena) {
        this.arena = Objects.requireNonNull(arena, "arena must not be null");
    }

    /** Creates a managed wrapper around a new shared, thread-safe arena. */
    public static ManagedArena create() {
        return ofShared();
    }

    /** Creates a managed wrapper around a new shared, thread-safe arena. */
    public static ManagedArena ofShared() {
        return new ManagedArena(Arena.ofShared());
    }

    /** Creates a managed wrapper around a new thread-confined arena. */
    public static ManagedArena ofConfined() {
        return new ManagedArena(Arena.ofConfined());
    }

    /**
     * Takes ownership of an existing arena.
     *
     * <p>The supplied arena is closed when the final reference is released.
     * Use this factory rather than constructing a wrapper directly so the
     * ownership transfer is explicit.
     */
    public static ManagedArena wrap(Arena arena) {
        return new ManagedArena(arena);
    }

    /** Allocates {@code bytes} bytes from the managed arena. */
    public MemorySegment allocate(long bytes) {
        return arena.allocate(bytes);
    }

    /** Returns the underlying arena. Its lifetime is governed by this wrapper. */
    public Arena arena() {
        return arena;
    }

    /**
     * Alias for {@link #arena()} retained for compatibility with the original
     * core API.
     */
    public Arena raw() {
        return arena;
    }

    /**
     * Acquires one additional reference for another owner.
     *
     * @return this wrapper
     * @throws IllegalStateException if the wrapper has been fully released or
     *         its reference count cannot be incremented
     */
    public ManagedArena retain() {
        while (true) {
            int current = refCount.get();
            if (current <= 0 || !arena.scope().isAlive()) {
                throw new IllegalStateException("Cannot retain a closed ManagedArena");
            }
            if (current == Integer.MAX_VALUE) {
                throw new IllegalStateException("ManagedArena reference count overflow");
            }
            if (refCount.compareAndSet(current, current + 1)) {
                return this;
            }
        }
    }

    /**
     * Releases one reference. The final release closes the underlying arena.
     *
     * @throws IllegalStateException if this wrapper has already been fully
     *         released
     */
    @Override
    public void close() {
        while (true) {
            int current = refCount.get();
            if (current <= 0) {
                throw new IllegalStateException("Over-release of ManagedArena detected");
            }
            int next = current - 1;
            if (refCount.compareAndSet(current, next)) {
                if (next == 0) {
                    closeArenaIfAlive();
                }
                return;
            }
        }
    }

    /**
     * Closes the arena unless it was already closed by the owner that supplied
     * it to {@link #wrap(Arena)}.
     */
    private void closeArenaIfAlive() {
        if (!arena.scope().isAlive()) {
            return;
        }
        try {
            arena.close();
        } catch (IllegalStateException exception) {
            // An external owner may close the arena between isAlive() and close().
            if (arena.scope().isAlive()) {
                throw exception;
            }
        }
    }

    /** Returns whether the wrapper still has references and its scope is alive. */
    public boolean isOpen() {
        return refCount.get() > 0 && arena.scope().isAlive();
    }

    /** Returns the current reference count for diagnostics. */
    public int refCount() {
        return refCount.get();
    }
}
