package tech.kayys.aljabr.core.backend;

import static org.junit.jupiter.api.Assertions.*;

import java.util.Optional;
import java.util.OptionalLong;
import org.junit.jupiter.api.Test;

class StorageAllocationRequirementsTest {
    @Test
    void unknownNeverPermitsReuse() {
        assertFalse(StorageAllocationRequirements.unknown().eligibleForReuse());
    }

    @Test
    void completeManagedRequirementsCanPermitReuse() {
        var requirements = new StorageAllocationRequirements(OptionalLong.of(4096),
                OptionalLong.of(64), Optional.of("cpu:host"),
                StorageAllocationRequirements.Ownership.EXECUTOR_MANAGED, true);
        assertTrue(requirements.eligibleForReuse());
    }

    @Test
    void rejectsUnsafeOrInvalidRequirements() {
        assertThrows(IllegalArgumentException.class, () -> new StorageAllocationRequirements(
                OptionalLong.of(10), OptionalLong.of(3), Optional.of("cpu:host"),
                StorageAllocationRequirements.Ownership.EXECUTOR_MANAGED, true));
        assertThrows(IllegalArgumentException.class, () -> new StorageAllocationRequirements(
                OptionalLong.of(-1), OptionalLong.empty(), Optional.empty(),
                StorageAllocationRequirements.Ownership.UNKNOWN, false));
        assertThrows(IllegalArgumentException.class, () -> new StorageAllocationRequirements(
                OptionalLong.of(10), OptionalLong.of(8), Optional.of("cpu:host"),
                StorageAllocationRequirements.Ownership.BORROWED, true));
        assertThrows(IllegalArgumentException.class, () -> new StorageAllocationRequirements(
                OptionalLong.empty(), OptionalLong.of(8), Optional.of("cpu:host"),
                StorageAllocationRequirements.Ownership.EXECUTOR_MANAGED, true));
    }
}
