package tech.kayys.aljabr.gguf.javabackend;

import java.lang.foreign.MemorySegment;
import java.lang.invoke.MethodHandle;
import java.lang.invoke.MethodHandles;
import java.lang.invoke.MethodType;
import java.util.logging.Logger;

/** Resolves optional matrix operations exposed by a Metal binding implementation. */
final class GgufMetalMatrixBindings {
    private GgufMetalMatrixBindings() {}

    static GgufMetalBindingDiscovery.MatrixOperations bindMatrixOperations(Class<?> mbClass, Object instance, MethodHandles.Lookup lookup, Logger log) throws Throwable {
            MethodHandle q4kHandle = null;
            MethodHandle q4kSoftcapHandle = null;
            MethodHandle q6kHandle = null;
            MethodHandle q6kSoftcapHandle = null;
            MethodHandle q8_0Handle = null;
            MethodHandle pairHandle = null;
            MethodHandle tripleHandle = null;
            MethodHandle batchHandle = null;
            MethodHandle tripleBatchHandle = null;
    // matvecTransposedRightQ4K(MemorySegment C, MemorySegment A, MemorySegment B, int K, int N)
                                q4kHandle = lookup.findVirtual(mbClass, "matvecTransposedRightQ4K",
                                        MethodType.methodType(int.class, MemorySegment.class, MemorySegment.class, MemorySegment.class, int.class, int.class))
                                        .bindTo(instance);

                                // matvecTransposedRightQ4KSoftcap(MemorySegment C, MemorySegment A, MemorySegment B, int K, int N, float cap)
                                try {
                                    q4kSoftcapHandle = lookup.findVirtual(mbClass, "matvecTransposedRightQ4KSoftcap",
                                            MethodType.methodType(int.class, MemorySegment.class, MemorySegment.class, MemorySegment.class, int.class, int.class, float.class))
                                            .bindTo(instance);
                                } catch (Throwable t) {
                                    log.fine("Optional q4k softcap binding unavailable: " + t.getMessage());
                                }

                                // matvecTransposedRightQ6K(MemorySegment C, MemorySegment A, MemorySegment B, int K, int N)
                                try {
                                    q6kHandle = lookup.findVirtual(mbClass, "matvecTransposedRightQ6K",
                                            MethodType.methodType(int.class, MemorySegment.class, MemorySegment.class, MemorySegment.class, int.class, int.class))
                                            .bindTo(instance);
                                } catch (NoSuchMethodException ignored) {
                                }

                                // matvecTransposedRightQ6KSoftcap(MemorySegment C, MemorySegment A, MemorySegment B, int K, int N, float cap)
                                try {
                                    q6kSoftcapHandle = lookup.findVirtual(mbClass, "matvecTransposedRightQ6KSoftcap",
                                            MethodType.methodType(int.class, MemorySegment.class, MemorySegment.class, MemorySegment.class, int.class, int.class, float.class))
                                            .bindTo(instance);
                                } catch (Throwable t) {
                                    log.fine("Optional q6k softcap binding unavailable: " + t.getMessage());
                                }

                                // matvecTransposedRightQ8_0(MemorySegment C, MemorySegment A, MemorySegment B, int K, int N)
                                try {
                                    q8_0Handle = lookup.findVirtual(mbClass, "matvecTransposedRightQ8_0",
                                            MethodType.methodType(int.class, MemorySegment.class, MemorySegment.class, MemorySegment.class, int.class, int.class))
                                            .bindTo(instance);
                                } catch (NoSuchMethodException ignored) {
                                }

                                // matvecTransposedRightPair(MemorySegment C0, MemorySegment C1, MemorySegment A, MemorySegment B0, MemorySegment B1, int K, int N0, int N1, int type0, int type1)
                                try {
                                    pairHandle = lookup.findVirtual(mbClass, "matvecTransposedRightPair",
                                            MethodType.methodType(int.class, MemorySegment.class, MemorySegment.class,
                                                    MemorySegment.class, MemorySegment.class, MemorySegment.class,
                                                    int.class, int.class, int.class, int.class, int.class))
                                            .bindTo(instance);
                                } catch (NoSuchMethodException ignored) {
                                }

                                // matvecTransposedRightTriple(MemorySegment C0, MemorySegment C1, MemorySegment C2, MemorySegment A, MemorySegment B0, MemorySegment B1, MemorySegment B2, int K, int N0, int N1, int N2, int type0, int type1, int type2)
                                try {
                                    tripleHandle = lookup.findVirtual(mbClass, "matvecTransposedRightTriple",
                                            MethodType.methodType(int.class, MemorySegment.class, MemorySegment.class, MemorySegment.class,
                                                    MemorySegment.class, MemorySegment.class, MemorySegment.class, MemorySegment.class,
                                                    int.class, int.class, int.class, int.class, int.class, int.class, int.class))
                                            .bindTo(instance);
                                } catch (NoSuchMethodException ignored) {
                                }

                                // matvecTransposedRightBatch(MemorySegment C, MemorySegment A, MemorySegment B, int K, int N, int type, int batchSize)
                                try {
                                    batchHandle = lookup.findVirtual(mbClass, "matvecTransposedRightBatch",
                                            MethodType.methodType(int.class, MemorySegment.class, MemorySegment.class, MemorySegment.class,
                                                    int.class, int.class, int.class, int.class))
                                            .bindTo(instance);
                                } catch (NoSuchMethodException ignored) {
                                }

                                // matvecTransposedRightTripleBatch(MemorySegment C0, MemorySegment C1, MemorySegment C2, MemorySegment A, MemorySegment B0, MemorySegment B1, MemorySegment B2, int K, int N0, int N1, int N2, int type0, int type1, int type2, int batchSize)
                                try {
                                    tripleBatchHandle = lookup.findVirtual(mbClass, "matvecTransposedRightTripleBatch",
                                            MethodType.methodType(int.class, MemorySegment.class, MemorySegment.class, MemorySegment.class,
                                                    MemorySegment.class, MemorySegment.class, MemorySegment.class, MemorySegment.class,
                                                    int.class, int.class, int.class, int.class, int.class, int.class, int.class, int.class))
                                            .bindTo(instance);
                                } catch (NoSuchMethodException ignored) {
                                }
            return new MatrixOperations(q4kHandle, q4kSoftcapHandle, q6kHandle, q6kSoftcapHandle, q8_0Handle, pairHandle, tripleHandle, batchHandle, tripleBatchHandle);
        }
    }
