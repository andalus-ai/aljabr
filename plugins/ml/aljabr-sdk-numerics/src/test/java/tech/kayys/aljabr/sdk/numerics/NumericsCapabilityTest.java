package tech.kayys.aljabr.sdk.numerics;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.numerics.NumericalPrecision;
import tech.kayys.aljabr.sdk.AljabrSdk;

class NumericsCapabilityTest {
    @Test
    void exposesCanonicalNumericalPrimitives() {
        NumericsCapability numerics = new DefaultNumericsCapability();

        assertEquals(NumericalPrecision.FLOAT64.defaultFactorizationTolerance(),
                numerics.factorizationTolerance(NumericalPrecision.FLOAT64));

        var norm = numerics.newStableNorm();
        norm.add(3.0);
        norm.add(4.0);
        assertEquals(5.0, norm.value(), 1.0e-12);

        var first = numerics.random(42L);
        var second = numerics.random(42L);
        assertEquals(first.nextLong(), second.nextLong());
        assertEquals(2.0, numerics.requirePositiveFinite(2.0, "value"), 0.0);
        assertThrows(IllegalArgumentException.class,
                () -> numerics.requireFinite(Double.NaN, "value"));
    }

    @Test
    void discoversCapabilityThroughServiceLoader() {
        AljabrSdk sdk = AljabrSdk.load(getClass().getClassLoader());

        assertEquals("numerics", sdk.require(NumericsCapability.class).id());
    }
}
