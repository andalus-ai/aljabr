package tech.kayys.aljabr.sdk;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

class AljabrSdkTest {

    @Test
    void registersAndFindsCapabilitiesByTypeAndIdentifier() {
        TestCapability capability = new TestCapability("numerics");

        AljabrSdk sdk = AljabrSdk.builder()
                .register(capability)
                .build();

        assertTrue(sdk.find(TestCapability.class).isPresent());
        assertEquals(capability, sdk.require(TestCapability.class));
        assertEquals(capability, sdk.require("numerics"));
        assertTrue(sdk.find("numerics").isPresent());
        assertEquals(java.util.Set.of("numerics"), sdk.capabilityIds());
        assertEquals(1, sdk.capabilities().size());
    }

    @Test
    void reportsMissingOptionalCapabilityWithoutLoadingIt() {
        AljabrSdk sdk = AljabrSdk.builder().build();

        assertFalse(sdk.find(TestCapability.class).isPresent());
        IllegalStateException error =
                assertThrows(IllegalStateException.class, () -> sdk.require(TestCapability.class));
        assertTrue(error.getMessage().contains("Add its optional SDK integration artifact"));
    }

    @Test
    void rejectsDuplicateCapabilityTypes() {
        AljabrSdk.Builder builder = AljabrSdk.builder()
                .register(new TestCapability("first"));

        assertThrows(IllegalArgumentException.class,
                () -> builder.register(new TestCapability("second")));
    }

    @Test
    void rejectsDuplicateCapabilityIdentifiers() {
        AljabrSdk.Builder builder = AljabrSdk.builder()
                .register(new TestCapability("shared"));

        assertThrows(IllegalArgumentException.class,
                () -> builder.register(new OtherCapability("shared")));
    }

    @Test
    void rejectsBlankCapabilityIdentifiers() {
        assertThrows(IllegalArgumentException.class,
                () -> AljabrSdk.builder().register(new TestCapability("  ")));
    }

    @Test
    void rejectsCapabilityIdentifiersWithSurroundingWhitespace() {
        assertThrows(IllegalArgumentException.class,
                () -> AljabrSdk.builder().register(new TestCapability(" numerics ")));
    }

    private record TestCapability(String id) implements SdkCapability {
    }

    private record OtherCapability(String id) implements SdkCapability {
    }
}
