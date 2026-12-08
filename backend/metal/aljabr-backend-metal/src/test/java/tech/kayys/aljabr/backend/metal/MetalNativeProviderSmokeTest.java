package tech.kayys.aljabr.backend.metal;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.assertEquals;

import java.util.Map;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;

import tech.kayys.aljabr.metal.binding.MetalBinding;
import tech.kayys.aljabr.spi.compute.ComputeProvider;
import tech.kayys.aljabr.spi.compute.ProviderSession;
import tech.kayys.aljabr.spi.provider.ProviderContext;

/**
 * Opt-in native Metal smoke test. Run only on a Mac with the native Metal
 * bridge available using -Daljabr.metal.hardware.tests=true.
 */
class MetalNativeProviderSmokeTest {
    @Test
    @EnabledIfEnvironmentVariable(named = "ALJABR_METAL_ENABLE_ELEMENTWISE_KERNELS", matches = "1|true")
    void nativeSineAndCosineMatchCpuReference() throws Exception {
        MetalComputeProvider provider = new MetalComputeProvider();
        try (provider) {
            provider.initialize(new ProviderContext("metal-trig-parity", Map.of()));
            var devices = provider.devices();
            assertFalse(devices.isEmpty(), "A macOS Metal device should be discoverable");

            // Provider initialization is discovery-only. Opening a session is
            // the lifecycle boundary that initializes the native FFM binding.
            try (ProviderSession session = provider.openSession(devices.get(0))) {
                MetalBinding binding = MetalBinding.getInstance();
                assertTrue(binding.isRuntimeActive(), "Native Metal runtime must be active");
                org.junit.jupiter.api.Assumptions.assumeTrue(
                        binding.nativeElementwiseKernelsAvailable(),
                        "Enable ALJABR_METAL_ENABLE_ELEMENTWISE_KERNELS for native kernel parity");

                float[] values = {-6.2831855f, -1.5707964f, -1.0f, 0.0f, 0.5f, 1.5707964f, 3.1415927f};
                try (Arena arena = Arena.ofShared()) {
                    MemorySegment input = arena.allocate((long) values.length * Float.BYTES);
                    MemorySegment sine = arena.allocate((long) values.length * Float.BYTES);
                    MemorySegment cosine = arena.allocate((long) values.length * Float.BYTES);
                    for (int i = 0; i < values.length; i++) {
                        input.setAtIndex(ValueLayout.JAVA_FLOAT, i, values[i]);
                    }

                    assertEquals(0, binding.sin(sine, input, values.length));
                    assertEquals(0, binding.cos(cosine, input, values.length));
                    for (int i = 0; i < values.length; i++) {
                        assertEquals(Math.sin(values[i]), sine.getAtIndex(ValueLayout.JAVA_FLOAT, i), 1.0e-6);
                        assertEquals(Math.cos(values[i]), cosine.getAtIndex(ValueLayout.JAVA_FLOAT, i), 1.0e-6);
                    }
                }
            }
        }
    }

    @Test
    @EnabledIfSystemProperty(named = "aljabr.metal.hardware.tests", matches = "true")
    void opensRealNativeMetalProviderSession() throws Exception {
        MetalComputeProvider provider = new MetalComputeProvider();
        try (provider) {
            provider.initialize(new ProviderContext("metal-native-smoke", Map.of()));
            var devices = provider.devices();
            assertFalse(devices.isEmpty(), "A macOS Metal device should be discoverable");

            try (ProviderSession session = provider.openSession(devices.get(0))) {
                assertNotNull(session.device());
                assertTrue(MetalBinding.getInstance().isRuntimeActive(),
                        "A Metal provider session must activate the native Metal runtime");
                assertTrue(session.computeBackends().containsKey(MetalComputeProvider.BACKEND_ID),
                        "The native session must expose the Metal compute backend");
            }
        }
    }
}