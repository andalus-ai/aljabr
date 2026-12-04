package tech.kayys.aljabr.core.memory;

/**
<<<<<<< HEAD
 * Config-driven factory for creating {@link UnifiedMemoryStore} instances.
 *
 * <h2>Backend selection</h2>
 * <p>
 * The backend is resolved in this order:
 * <ol>
 * <li>System property {@value #PROPERTY_KEY} (e.g.
 * {@code -Daljabr.memory.store=helixdb})</li>
 * <li>Environment variable {@value #ENV_KEY}</li>
 * <li>Default: {@value #BACKEND_ROCKSDB}</li>
 * </ol>
 *
 * <h2>ServiceLoader design</h2>
 * <p>
 * The store implementations ({@code aljabr-rocksdb},
 * {@code aljabr-helixdb})
 * are
 * loaded via reflection so that neither needs to be a compile-time dependency
 * of
 * {@code aljabr-core}. Simply include the desired JAR on the runtime
 * classpath.
 *
 * <h2>Usage</h2>
 * 
 * <pre>{@code
 * // Auto-select via system property (-Daljabr.memory.store=helixdb):
 * try (UnifiedMemoryStore store = MemoryStoreFactory.open("/var/aljabr/kv")) {
 *     store.put(key, tensorSegment);
 *     store.getZeroCopy(key, expectedSize, arena).ifPresent(seg -> ...);
 * }
 *
 * // Explicit:
 * try (UnifiedMemoryStore store = MemoryStoreFactory.openHelixDb("/var/aljabr/kv")) {
 *     ...
 * }
 * }</pre>
 * @author bhangun
 */
public final class MemoryStoreFactory {

    /** System property key: {@code -Daljabr.memory.store=rocksdb|helixdb} */
=======
 * Explicit factory for optional {@link UnifiedMemoryStore} providers.
 *
 * <p>No storage provider is selected implicitly. Add the corresponding provider
 * module to the runtime classpath and either call its explicit factory method or
 * configure {@value #PROPERTY_KEY}/{@value #ENV_KEY} before calling {@link #open(String)}.
 *
 * <p>RocksDB is a durable key-value adapter. The off-heap provider is an
 * in-process FFM implementation and does not persist data across JVM restarts.
 * The HelixDB-named provider is a deprecated compatibility adapter.
 */
public final class MemoryStoreFactory {

>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    public static final String PROPERTY_KEY = "aljabr.memory.store";
    public static final String ENV_KEY = "ALJABR_MEMORY_STORE";

    public static final String BACKEND_ROCKSDB = "rocksdb";
<<<<<<< HEAD
    public static final String BACKEND_HELIXDB = "helixdb";

    private static final String ROCKSDB_CLASS = "tech.kayys.aljabr.core.memory.rocksdb.RocksDbMemoryStore";
    private static final String HELIXDB_CLASS = "tech.kayys.aljabr.core.memory.helixdb.HelixDbMemoryStore";
=======
    public static final String BACKEND_OFFHEAP = "offheap";
    /** @deprecated use {@link #BACKEND_OFFHEAP}. */
    @Deprecated(forRemoval = true)
    public static final String BACKEND_HELIXDB = "helixdb";

    private static final String ROCKSDB_CLASS =
            "tech.kayys.aljabr.core.memory.rocksdb.RocksDbMemoryStore";
    private static final String OFFHEAP_CLASS =
            "tech.kayys.aljabr.core.memory.offheap.OffHeapMemoryStore";
    private static final String HELIXDB_CLASS =
            "tech.kayys.aljabr.core.memory.helixdb.HelixDbMemoryStore";
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563

    private MemoryStoreFactory() {
    }

<<<<<<< HEAD
    // ── Auto-select ───────────────────────────────────────────────────────────

    /**
     * Opens a store using the backend selected by system property or environment
     * variable.
     *
     * @param dbPath directory path for the store's data files
     * @return the opened store
     */
    public static UnifiedMemoryStore open(String dbPath) {
        return switch (resolvedBackend()) {
            case BACKEND_HELIXDB -> openHelixDb(dbPath);
            default -> openRocksDb(dbPath);
        };
    }

    // ── Explicit factories ────────────────────────────────────────────────────

    /**
     * Creates a new RocksDB-backed store at {@code dbPath}.
     *
     * @param dbPath path where RocksDB files will be created/opened
     * @return the opened store
     * @throws RuntimeException if {@code aljabr-rocksdb} is not on the
     *                          classpath
     */
=======
    /**
     * Opens the explicitly configured provider.
     *
     * @throws IllegalStateException if no provider is configured
     * @throws IllegalArgumentException if the configured provider is unknown
     */
    public static UnifiedMemoryStore open(String dbPath) {
        return switch (resolvedBackend()) {
            case BACKEND_ROCKSDB -> openRocksDb(dbPath);
            case BACKEND_OFFHEAP -> openOffHeap();
            case BACKEND_HELIXDB -> openHelixDb(dbPath);
            default -> throw new IllegalArgumentException(
                    "Unsupported memory store '" + resolvedBackend()
                            + "'. Supported providers: " + BACKEND_ROCKSDB + ", " + BACKEND_OFFHEAP + ", " + BACKEND_HELIXDB);
        };
    }

    /** Opens the optional RocksDB durable-storage provider. */
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    public static UnifiedMemoryStore openRocksDb(String dbPath) {
        return instantiate(ROCKSDB_CLASS, dbPath, "aljabr-rocksdb");
    }

<<<<<<< HEAD
    /**
     * Creates a new HelixDB-backed store at {@code dbPath}.
     *
     * @param dbPath path where HelixDB files will be created/opened
     * @return the opened store
     * @throws RuntimeException if {@code aljabr-helixdb} is not on the
     *                          classpath
     */
=======
    /** Opens the canonical in-process FFM off-heap provider. */
    public static UnifiedMemoryStore openOffHeap() {
        return instantiateWithoutPath(OFFHEAP_CLASS, "aljabr-offheap");
    }

    /** @deprecated the in-process provider does not use a filesystem path. */
    @Deprecated(forRemoval = true)
    public static UnifiedMemoryStore openOffHeap(String ignoredPath) {
        return openOffHeap();
    }

    /**
     * Opens the deprecated compatibility provider.
     *
     * <p>The historical HelixDB name is retained temporarily for source
     * compatibility; this implementation is not a persistent HelixDB adapter.
     */
    @Deprecated(forRemoval = true)
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    public static UnifiedMemoryStore openHelixDb(String dbPath) {
        return instantiate(HELIXDB_CLASS, dbPath, "aljabr-helixdb");
    }

<<<<<<< HEAD
    // ── Deprecated aliases (keep for backwards compat) ────────────────────────

=======
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    /** @deprecated use {@link #openRocksDb(String)} */
    @Deprecated(forRemoval = true)
    public static UnifiedMemoryStore createRocksDb(String dbPath) {
        return openRocksDb(dbPath);
    }

<<<<<<< HEAD
    /** @deprecated use {@link #openHelixDb(String)} */
=======
    /** @deprecated use {@link #openOffHeap(String)} */
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    @Deprecated(forRemoval = true)
    public static UnifiedMemoryStore createHelixDb(String dbPath) {
        return openHelixDb(dbPath);
    }

<<<<<<< HEAD
    /** @deprecated use {@link #open(String)} */
=======
    /** @deprecated configure a provider explicitly and use {@link #open(String)} */
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
    @Deprecated(forRemoval = true)
    public static UnifiedMemoryStore createDefault(String dbPath) {
        return open(dbPath);
    }

<<<<<<< HEAD
    // ── Diagnostics ───────────────────────────────────────────────────────────

    /**
     * Returns the name of the backend that {@link #open(String)} would select
     * given the current system property / environment variable configuration.
     */
    public static String resolvedBackend() {
        String prop = System.getProperty(PROPERTY_KEY);
        if (prop != null && !prop.isBlank())
            return prop.trim().toLowerCase();
        String env = System.getenv(ENV_KEY);
        if (env != null && !env.isBlank())
            return env.trim().toLowerCase();
        return BACKEND_ROCKSDB;
    }

    /** {@code true} when {@link #open} would use HelixDB. */
    public static boolean isHelixDb() {
        return BACKEND_HELIXDB.equals(resolvedBackend());
    }

    /** {@code true} when {@link #open} would use RocksDB. */
    public static boolean isRocksDb() {
        return BACKEND_ROCKSDB.equals(resolvedBackend());
    }

    // ── Private helpers ───────────────────────────────────────────────────────

    private static UnifiedMemoryStore instantiate(String className, String dbPath, String module) {
        try {
            Class<?> clazz = Class.forName(className);
            return (UnifiedMemoryStore) clazz.getConstructor(String.class).newInstance(dbPath);
        } catch (ClassNotFoundException e) {
            throw new RuntimeException(
                    "Backend class '" + className + "' not found. "
                            + "Add the '" + module + "' module to your runtime classpath.",
                    e);
        } catch (Exception e) {
            throw new RuntimeException("Failed to instantiate " + className + " at " + dbPath, e);
=======
    /**
     * Returns the explicitly configured provider name.
     *
     * @throws IllegalStateException when neither the system property nor
     *         environment variable selects a provider
     */
    public static String resolvedBackend() {
        String property = System.getProperty(PROPERTY_KEY);
        if (property != null && !property.isBlank()) {
            return property.trim().toLowerCase(java.util.Locale.ROOT);
        }
        String environment = System.getenv(ENV_KEY);
        if (environment != null && !environment.isBlank()) {
            return environment.trim().toLowerCase(java.util.Locale.ROOT);
        }
        throw new IllegalStateException(
                "No memory store provider configured. Set -D" + PROPERTY_KEY
                        + "=rocksdb|offheap (or legacy helixdb) or " + ENV_KEY
                        + ", or call an explicit provider factory.");
    }

    public static boolean isOffHeap() {
        return BACKEND_OFFHEAP.equals(configuredBackend());
    }

    /** @deprecated use {@link #isOffHeap()}. */
    @Deprecated(forRemoval = true)
    public static boolean isHelixDb() {
        return BACKEND_HELIXDB.equals(configuredBackend());
    }

    public static boolean isRocksDb() {
        return BACKEND_ROCKSDB.equals(configuredBackend());
    }

    private static String configuredBackend() {
        String property = System.getProperty(PROPERTY_KEY);
        if (property != null && !property.isBlank()) {
            return property.trim().toLowerCase(java.util.Locale.ROOT);
        }
        String environment = System.getenv(ENV_KEY);
        return environment == null || environment.isBlank()
                ? null
                : environment.trim().toLowerCase(java.util.Locale.ROOT);
    }

    private static UnifiedMemoryStore instantiateWithoutPath(String className, String module) {
        try {
            Class<?> providerClass = Class.forName(className);
            return (UnifiedMemoryStore) providerClass.getConstructor().newInstance();
        } catch (ClassNotFoundException exception) {
            throw new IllegalStateException(
                    "Provider class '" + className + "' is unavailable. Add the '"
                            + module + "' module to the runtime classpath.",
                    exception);
        } catch (ReflectiveOperationException exception) {
            throw new IllegalStateException(
                    "Failed to initialize memory store provider '" + module + "'.",
                    exception);
        }
    }

    private static UnifiedMemoryStore instantiate(String className, String dbPath, String module) {
        try {
            Class<?> providerClass = Class.forName(className);
            return (UnifiedMemoryStore) providerClass
                    .getConstructor(String.class)
                    .newInstance(dbPath);
        } catch (ClassNotFoundException exception) {
            throw new IllegalStateException(
                    "Provider class '" + className + "' is unavailable. Add the '"
                            + module + "' module to the runtime classpath.",
                    exception);
        } catch (ReflectiveOperationException exception) {
            throw new IllegalStateException(
                    "Failed to initialize memory store provider '" + module
                            + "' at " + dbPath,
                    exception);
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
        }
    }
}
