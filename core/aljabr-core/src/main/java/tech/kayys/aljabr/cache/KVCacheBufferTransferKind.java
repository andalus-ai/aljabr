package tech.kayys.aljabr.cache;

/** Physical movement class reported by a completed KV buffer transfer. */
public enum KVCacheBufferTransferKind {
    /** Copy between host memory allocations. */
    HOST_COPY,
    /** Copy between host and device memory, in either direction. */
    HOST_DEVICE_COPY,
    /** Copy between distinct device allocations. */
    DEVICE_COPY
}
