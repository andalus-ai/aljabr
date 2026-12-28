package tech.kayys.aljabr.core.backend;

import java.util.Objects;
import java.util.Optional;
import java.util.OptionalLong;

/**
 * Backend-declared requirements for one physical allocation. Logical tensor
 * size alone does not establish capacity, alignment, domain or reuse safety.
 * A missing requirement is unknown, never a default host allocation.
 */
public record StorageAllocationRequirements(
        OptionalLong capacityBytes,
        OptionalLong alignmentBytes,
        Optional<String> memoryDomain,
        Ownership ownership,
        boolean reusePermitted) {

    public enum Ownership {
        UNKNOWN,
        BORROWED,
        EXECUTOR_MANAGED
    }

    public StorageAllocationRequirements {
        Objects.requireNonNull(capacityBytes, "capacityBytes");
        Objects.requireNonNull(alignmentBytes, "alignmentBytes");
        Objects.requireNonNull(memoryDomain, "memoryDomain");
        Objects.requireNonNull(ownership, "ownership");
        if (capacityBytes.isPresent() && capacityBytes.getAsLong() < 0) {
            throw new IllegalArgumentException("Negative capacity");
        }
        if (alignmentBytes.isPresent()) {
            long alignment = alignmentBytes.getAsLong();
            if (alignment <= 0 || (alignment & (alignment - 1)) != 0) {
                throw new IllegalArgumentException("Alignment must be a positive power of two");
            }
        }
        if (memoryDomain.isPresent() && memoryDomain.get().isBlank()) {
            throw new IllegalArgumentException("Memory domain must not be blank");
        }
        if (reusePermitted && (ownership != Ownership.EXECUTOR_MANAGED
                || capacityBytes.isEmpty() || alignmentBytes.isEmpty() || memoryDomain.isEmpty())) {
            throw new IllegalArgumentException("Reuse requires complete executor-owned requirements");
        }
    }

    public static StorageAllocationRequirements unknown() {
        return new StorageAllocationRequirements(OptionalLong.empty(), OptionalLong.empty(),
                Optional.empty(), Ownership.UNKNOWN, false);
    }

    /**
     * Necessary, not sufficient, for sharing a slot: graph lifetimes, backend
     * compatibility and synchronization must also be checked by the planner.
     */
    public boolean eligibleForReuse() {
        return reusePermitted && ownership == Ownership.EXECUTOR_MANAGED
                && capacityBytes.isPresent() && alignmentBytes.isPresent()
                && memoryDomain.isPresent();
    }
}
