package tech.kayys.aljabr.gguf.javabackend;

import java.lang.foreign.MemorySegment;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.util.logging.Logger;

/** Resolves optional fused feed-forward operations exposed by a Metal binding implementation. */
final class GgufMetalFusedBindings {
    private GgufMetalFusedBindings() {}

    static GgufMetalBindingDiscovery.FusedOperations bindFusedOperations(Class<?> mbClass, Object instance, MethodHandles.Lookup lookup, Logger log) throws Throwable {
            MethodHandle ffnFusedHandle = null;
            MethodHandle ffnFusedBatchHandle = null;
            MethodHandle woFfnFusedHandle = null;
            MethodHandle woFfnFusedLayerBatchHandle = null;
            MethodHandle woFfnNextQkvFusedHandle = null;
            MethodHandle woFfnLogitsFusedHandle = null;
            MethodHandle softcapHandle = null;
    // ffnGatedFused(MemorySegment outDown, MemorySegment inA, MemorySegment gateW, MemorySegment upW, MemorySegment downW, int dim, int ffnDim, int typeGate, int typeUp, int typeDown, int activationKind)
                                try {
                                    ffnFusedHandle = lookup.findVirtual(mbClass, "ffnGatedFused",
                                            MethodType.methodType(int.class, MemorySegment.class, MemorySegment.class,
                                                    MemorySegment.class, MemorySegment.class, MemorySegment.class,
                                                    int.class, int.class, int.class, int.class, int.class, int.class))
                                            .bindTo(instance);
                                } catch (NoSuchMethodException ignored) {
                                }

                                // ffnGatedFusedBatch(MemorySegment outDown, MemorySegment inA, MemorySegment gateW, MemorySegment upW, MemorySegment downW, int dim, int ffnDim, int typeGate, int typeUp, int typeDown, int activationKind, int batchSize)
                                try {
                                    ffnFusedBatchHandle = lookup.findVirtual(mbClass, "ffnGatedFusedBatch",
                                            MethodType.methodType(int.class, MemorySegment.class, MemorySegment.class,
                                                    MemorySegment.class, MemorySegment.class, MemorySegment.class,
                                                    int.class, int.class, int.class, int.class, int.class, int.class, int.class))
                                            .bindTo(instance);
                                } catch (NoSuchMethodException ignored) {
                                }

                                

                                // woFfnFused(...)
                                try {
                                    woFfnFusedHandle = lookup.findVirtual(mbClass, "woFfnFused",
                                            MethodType.methodType(int.class,
                                                    MemorySegment.class, MemorySegment.class,
                                                    MemorySegment.class, int.class, int.class, int.class,
                                                    MemorySegment.class, int.class, int.class,
                                                    MemorySegment.class, int.class,
                                                    MemorySegment.class, int.class, int.class,
                                                    float.class,
                                                    MemorySegment.class, MemorySegment.class, MemorySegment.class,
                                                    int.class, int.class, int.class,
                                                    int.class, int.class))
                                            .bindTo(instance);
                                } catch (NoSuchMethodException ignored) {
                                }

                                // woFfnFusedLayerBatch(...)
                                try {
                                    woFfnFusedLayerBatchHandle = lookup.findVirtual(mbClass, "woFfnFusedLayerBatch",
                                            MethodType.methodType(int.class,
                                                    MemorySegment.class, MemorySegment.class,
                                                    int.class, int.class, float.class, int.class))
                                            .bindTo(instance);
                                } catch (NoSuchMethodException ignored) {
                                }

                                // woFfnNextQkvFused(...)
                                try {
                                    woFfnNextQkvFusedHandle = lookup.findVirtual(mbClass, "woFfnNextQkvFused",
                                            MethodType.methodType(int.class,
                                                    MemorySegment.class, MemorySegment.class,
                                                    MemorySegment.class, int.class, int.class, int.class,
                                                    MemorySegment.class, int.class,
                                                    MemorySegment.class,
                                                    MemorySegment.class, int.class,
                                                    float.class,
                                                    float.class,
                                                    MemorySegment.class, MemorySegment.class, MemorySegment.class,
                                                    int.class, int.class, int.class,
                                                    int.class, int.class,
                                                    int.class,
                                                    MemorySegment.class,
                                                    MemorySegment.class, MemorySegment.class, MemorySegment.class,
                                                    MemorySegment.class, MemorySegment.class, MemorySegment.class,
                                                    int.class, int.class, int.class,
                                                    int.class, int.class, int.class))
                                            .bindTo(instance);
                                } catch (NoSuchMethodException ignored) {
                                }

                                // woFfnLogitsFused(...)
                                try {
                                    woFfnLogitsFusedHandle = lookup.findVirtual(mbClass, "woFfnLogitsFused",
                                            MethodType.methodType(int.class,
                                                    MemorySegment.class, MemorySegment.class,
                                                    MemorySegment.class, int.class, int.class, int.class,
                                                    MemorySegment.class, int.class,
                                                    MemorySegment.class,
                                                    MemorySegment.class, int.class,
                                                    float.class,
                                                    float.class,
                                                    MemorySegment.class, MemorySegment.class, MemorySegment.class,
                                                    int.class, int.class, int.class,
                                                    int.class, int.class,
                                                    MemorySegment.class,
                                                    MemorySegment.class, int.class, int.class, int.class,
                                                    MemorySegment.class, float.class))
                                            .bindTo(instance);
                                } catch (NoSuchMethodException ignored) {
                                }

                                 // softcap(MemorySegment logits, int N, float cap)
                                 try {
                                     softcapHandle = lookup.findVirtual(mbClass, "softcap",
                                             MethodType.methodType(int.class,
                                                     MemorySegment.class, int.class, float.class))
                                             .bindTo(instance);
                                 } catch (NoSuchMethodException ignored) {
                                 }
            return new FusedOperations(ffnFusedHandle, ffnFusedBatchHandle, woFfnFusedHandle, woFfnFusedLayerBatchHandle, woFfnNextQkvFusedHandle, woFfnLogitsFusedHandle, softcapHandle);
        }
    }
