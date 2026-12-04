package tech.kayys.aljabr.gguf.javabackend;

import java.lang.foreign.MemorySegment;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.util.logging.Level;
import java.util.logging.Logger;

/**
 * Discovers and initializes the optional Metal binding without making the GGUF
 * bridge depend directly on the Metal backend module.
 *
 * <p>Optional operations are resolved independently so older or partially
 * featured bindings can still expose the operations they support.</p>
 */
final class GgufMetalBindingDiscovery {
    record MatrixOperations(
            MethodHandle q4kHandle,
            MethodHandle q4kSoftcapHandle,
            MethodHandle q6kHandle,
            MethodHandle q6kSoftcapHandle,
            MethodHandle q8_0Handle,
            MethodHandle pairHandle,
            MethodHandle tripleHandle,
            MethodHandle batchHandle,
            MethodHandle tripleBatchHandle
    ) {}

    record FusedOperations(
            MethodHandle ffnFusedHandle,
            MethodHandle ffnFusedBatchHandle,
            MethodHandle woFfnFusedHandle,
            MethodHandle woFfnFusedLayerBatchHandle,
            MethodHandle woFfnNextQkvFusedHandle,
            MethodHandle woFfnLogitsFusedHandle,
            MethodHandle softcapHandle
    ) {}

    record AttentionOperations(MethodHandle fa4Handle) {}

    record DecodeOperations(
            MethodHandle registerModelBufferHandle,
            MethodHandle initKvCacheHandle,
            MethodHandle syncKvCacheHandle,
            MethodHandle registerNormBufferHandle,
            MethodHandle registerRopeFreqsHandle,
            MethodHandle registerDecodeLayerHandle,
            MethodHandle registerOutputHandle,
            MethodHandle registerTokenEmbdHandle,
            MethodHandle decodeStepHandle,
            MethodHandle decodeStepTokenHandle
    ) {}

    record Result(
            boolean enabled,
            Object instance,
            MatrixOperations matrix,
            FusedOperations fused,
            AttentionOperations attention,
            DecodeOperations decode
    ) {}

    private GgufMetalBindingDiscovery() {}

    static Result discover(Logger log) {
        boolean enabled = false;
        Object instance = null;
        MatrixOperations matrix = emptyMatrixOperations();
        FusedOperations fused = emptyFusedOperations();
        AttentionOperations attention = new AttentionOperations(null);
        DecodeOperations decode = emptyDecodeOperations();

        boolean disableMetal = Boolean.getBoolean("aljabr.metal.disable") ||
                "false".equalsIgnoreCase(System.getProperty("aljabr.metal.enabled"));

        if (!disableMetal) {
            try {
                // MetalLibraryDiscovery remains the single source of truth for native library resolution.
                Class<?> mbClass = Class.forName("tech.kayys.aljabr.metal.binding.MetalBinding");
                MethodHandles.Lookup lookup = MethodHandles.publicLookup();
                MethodHandle initMH = lookup.findStatic(mbClass, "initialize", MethodType.methodType(boolean.class));
                boolean initialized = (boolean) initMH.invokeExact();

                if (initialized) {
                    MethodHandle getInstanceMH = lookup.findStatic(mbClass, "getInstance", MethodType.methodType(mbClass));
                    instance = getInstanceMH.invoke();
                    MethodHandle initRuntimeMH = lookup.findVirtual(mbClass, "init", MethodType.methodType(int.class));
                    int rc = (int) initRuntimeMH.invoke(instance);

                    if (rc == 0) {
                        MethodHandle isActiveMH = lookup.findVirtual(mbClass, "isRuntimeActive", MethodType.methodType(boolean.class));
                        boolean active = (boolean) isActiveMH.invoke(instance);
                        if (active) {
                            matrix = bindMatrixOperations(mbClass, instance, lookup, log);
                            fused = bindFusedOperations(mbClass, instance, lookup, log);
                            attention = bindAttentionOperations(mbClass, instance, lookup, log);
                            decode = bindDecodeOperations(mbClass, instance, lookup, log);
                            enabled = true;
                            log.fine("Aljabr Metal GPU acceleration enabled for Java GGUF backend.");
                        }
                    }
                }
            } catch (ClassNotFoundException e) {
                log.fine("MetalBinding not on classpath, continuing with CPU vector execution.");
            } catch (Throwable t) {
                log.log(Level.WARNING, "Failed to initialize Aljabr Metal GPU acceleration: " + t.getMessage(), t);
            }
        }

        return new Result(enabled, instance, matrix, fused, attention, decode);
    }

    private static MatrixOperations emptyMatrixOperations() {
        return new MatrixOperations(null, null, null, null, null, null, null, null, null);
    }

    private static FusedOperations emptyFusedOperations() {
        return new FusedOperations(null, null, null, null, null, null, null);
    }

    private static DecodeOperations emptyDecodeOperations() {
        return new DecodeOperations(null, null, null, null, null, null, null, null, null, null);
    }

    static MatrixOperations bindMatrixOperations(Class<?> mbClass, Object instance, MethodHandles.Lookup lookup, Logger log) throws Throwable {
        return GgufMetalMatrixBindings.bindMatrixOperations(mbClass, instance, lookup, log);
    }

    private static FusedOperations bindFusedOperations(Class<?> mbClass, Object instance, MethodHandles.Lookup lookup, Logger log) throws Throwable {
        return GgufMetalFusedBindings.bindFusedOperations(mbClass, instance, lookup, log);
    }

    private static AttentionOperations bindAttentionOperations(Class<?> mbClass, Object instance, MethodHandles.Lookup lookup, Logger log) throws Throwable {
        try {
            Class<?> faClass = Class.forName("tech.kayys.aljabr.metal.binding.MetalFlashAttentionBinding");
            return bindAttentionOperations(faClass, lookup, log);
        } catch (Throwable t) {
            log.fine("MetalFlashAttentionBinding lookup failed: " + t.getMessage());
            return new AttentionOperations(null);
        }
    }

    static AttentionOperations bindAttentionOperations(Class<?> faClass, MethodHandles.Lookup lookup, Logger log) throws Throwable {
        MethodHandle fa4Handle = null;
        try {
            MethodHandle initialize = lookup.findStatic(faClass, "initialize", MethodType.methodType(boolean.class));
            boolean initialized = (boolean) initialize.invokeExact();
            if (initialized) {
                MethodHandle getInstance = lookup.findStatic(faClass, "getInstance", MethodType.methodType(faClass));
                Object faInstance = getInstance.invoke();
                fa4Handle = lookup.findVirtual(faClass, "fa4Attention",
                        MethodType.methodType(int.class, MemorySegment.class, MemorySegment.class, MemorySegment.class, MemorySegment.class,
                                int.class, int.class, int.class, int.class, int.class, int.class, float.class, boolean.class, boolean.class))
                        .bindTo(faInstance);
                log.fine("MetalFlashAttentionBinding bound successfully.");
            }
        } catch (Throwable t) {
            log.fine("MetalFlashAttentionBinding binding unavailable: " + t.getMessage());
        }
        return new AttentionOperations(fa4Handle);
    }

    static DecodeOperations bindDecodeOperations(Class<?> mbClass, Object instance, MethodHandles.Lookup lookup, Logger log) throws Throwable {
        MethodHandle registerModelBufferHandle = null;
        MethodHandle initKvCacheHandle = null;
        MethodHandle syncKvCacheHandle = null;
        MethodHandle registerNormBufferHandle = null;
        MethodHandle registerRopeFreqsHandle = null;
        MethodHandle registerDecodeLayerHandle = null;
        MethodHandle registerOutputHandle = null;
        MethodHandle registerTokenEmbdHandle = null;
        MethodHandle decodeStepHandle = null;
        MethodHandle decodeStepTokenHandle = null;
// registerModelBuffer(MemorySegment basePtr, long totalBytes)
                            try {
                                registerModelBufferHandle = lookup.findVirtual(mbClass, "registerModelBuffer",
                                        MethodType.methodType(int.class, MemorySegment.class, long.class))
                                        .bindTo(instance);
                            } catch (NoSuchMethodException ignored) {
                            }
// Decode step bindings
                            try {
                                initKvCacheHandle = lookup.findVirtual(mbClass, "initKVCache",
                                        MethodType.methodType(int.class, int.class, int.class, MemorySegment.class))
                                        .bindTo(instance);
                                log.fine("[GgufMetalBridge] initKVCache handle bound.");
                            } catch (Throwable t) { log.warning("[GgufMetalBridge] initKVCache bind FAILED: " + t); }

                            try {
                                syncKvCacheHandle = lookup.findVirtual(mbClass, "syncKVCache",
                                        MethodType.methodType(int.class, int.class, int.class, MemorySegment.class, MemorySegment.class))
                                        .bindTo(instance);
                                log.fine("[GgufMetalBridge] syncKVCache handle bound.");
                            } catch (Throwable t) { log.warning("[GgufMetalBridge] syncKVCache bind FAILED: " + t); }

                            try {
                                registerNormBufferHandle = lookup.findVirtual(mbClass, "registerNormBuffer",
                                        MethodType.methodType(int.class, int.class, MemorySegment.class, long.class))
                                        .bindTo(instance);
                                log.fine("[GgufMetalBridge] registerNormBuffer handle bound.");
                            } catch (Throwable t) { log.warning("[GgufMetalBridge] registerNormBuffer bind FAILED: " + t); }

                            try {
                                registerRopeFreqsHandle = lookup.findVirtual(mbClass, "registerRopeFreqs",
                                        MethodType.methodType(int.class, int.class, MemorySegment.class, int.class))
                                        .bindTo(instance);
                                log.fine("[GgufMetalBridge] registerRopeFreqs handle bound.");
                            } catch (Throwable t) { log.warning("[GgufMetalBridge] registerRopeFreqs bind FAILED: " + t); }

                            try {
                                registerDecodeLayerHandle = lookup.findVirtual(mbClass, "registerDecodeLayer",
                                        MethodType.methodType(int.class,
                                                int.class, int.class,
                                                MemorySegment.class, MemorySegment.class, MemorySegment.class, MemorySegment.class,
                                                MemorySegment.class, MemorySegment.class, MemorySegment.class,
                                                int.class, int.class, int.class, int.class, int.class, int.class, int.class,
                                                int.class, int.class, int.class, int.class, int.class, int.class,
                                                int.class, int.class, int.class, int.class,
                                                float.class, int.class,
                                                float.class, float.class,
                                                int.class, int.class,
                                                int.class, int.class,
                                                int.class))
                                        .bindTo(instance);
                                log.fine("[GgufMetalBridge] registerDecodeLayer handle bound.");
                            } catch (Throwable t) { log.warning("[GgufMetalBridge] registerDecodeLayer bind FAILED: " + t); }

                            try {
                                registerOutputHandle = lookup.findVirtual(mbClass, "registerOutput",
                                        MethodType.methodType(int.class,
                                                MemorySegment.class,
                                                MemorySegment.class, int.class, int.class, int.class,
                                                float.class))
                                        .bindTo(instance);
                                log.fine("[GgufMetalBridge] registerOutput handle bound.");
                            } catch (Throwable t) { log.warning("[GgufMetalBridge] registerOutput bind FAILED: " + t); }

                            try {
                                decodeStepHandle = lookup.findVirtual(mbClass, "decodeStep",
                                        MethodType.methodType(int.class,
                                                int.class, int.class, float.class,
                                                MemorySegment.class, MemorySegment.class))
                                        .bindTo(instance);
                                log.fine("[GgufMetalBridge] decodeStep handle bound.");
                            } catch (Throwable t) { log.warning("[GgufMetalBridge] decodeStep bind FAILED: " + t); }

                            try {
                                registerTokenEmbdHandle = lookup.findVirtual(mbClass, "registerTokenEmbd",
                                        MethodType.methodType(int.class, MemorySegment.class, int.class, int.class, float.class))
                                        .bindTo(instance);
                                log.fine("[GgufMetalBridge] registerTokenEmbd handle bound.");
                            } catch (Throwable t) { log.warning("[GgufMetalBridge] registerTokenEmbd bind FAILED: " + t); }

                            try {
                                decodeStepTokenHandle = lookup.findVirtual(mbClass, "decodeStepToken",
                                        MethodType.methodType(int.class, int.class, int.class, float.class, int.class, MemorySegment.class))
                                        .bindTo(instance);
                                log.fine("[GgufMetalBridge] decodeStepToken handle bound.");
                            } catch (Throwable t) { log.warning("[GgufMetalBridge] decodeStepToken bind FAILED: " + t); }
        return new DecodeOperations(registerModelBufferHandle, initKvCacheHandle, syncKvCacheHandle, registerNormBufferHandle, registerRopeFreqsHandle, registerDecodeLayerHandle, registerOutputHandle, registerTokenEmbdHandle, decodeStepHandle, decodeStepTokenHandle);
    }

}
