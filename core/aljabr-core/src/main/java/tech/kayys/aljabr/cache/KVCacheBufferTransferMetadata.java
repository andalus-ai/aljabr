package tech.kayys.aljabr.cache;

import java.util.Objects;

/**
 * Observable cost and route information for one completed transfer.
 *
 * @param kind physical movement class
 * @param bytesTransferred total bytes copied for K and V
 * @param sourceBackendId backend exporting the source regions
 * @param destinationBackendId backend owning the destination regions
 */
public record KVCacheBufferTransferMetadata(
        KVCacheBufferTransferKind kind,
        long bytesTransferred,
        String sourceBackendId,
        String destinationBackendId) {

    public KVCacheBufferTransferMetadata {
        Objects.requireNonNull(kind, "kind");
        Objects.requireNonNull(sourceBackendId, "sourceBackendId");
        Objects.requireNonNull(destinationBackendId, "destinationBackendId");
        if (bytesTransferred < 0) {
            throw new IllegalArgumentException("bytesTransferred must not be negative");
        }
        if (sourceBackendId.isBlank() || destinationBackendId.isBlank()) {
            throw new IllegalArgumentException("Backend identifiers must not be blank");
        }
    }
}
