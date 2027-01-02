package tech.kayys.aljabr.optim;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.lang.reflect.Proxy;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.core.tensor.Tensor;

class OptimizerStateTest {

    @Test
    void resetParameterDetachesAllStateAndAttemptsEveryRelease() {
        OptimizerState state = new OptimizerState();
        AtomicInteger firstReleases = new AtomicInteger();
        AtomicInteger secondReleases = new AtomicInteger();
        AtomicInteger maximumReleases = new AtomicInteger();
        IllegalStateException firstFailure = new IllegalStateException("first moment release failed");

        state.firstMoment.put("weight", tensor(firstReleases, firstFailure));
        state.secondMoment.put("weight", tensor(secondReleases, null));
        state.maximumSecondMoment.put("weight", tensor(maximumReleases, null));
        state.parameterSnapshots.put("weight", tensor(new AtomicInteger(), null));
        state.parameterSteps.put("weight", 12L);

        IllegalStateException thrown = assertThrows(
                IllegalStateException.class, () -> state.resetParameter("weight"));

        assertSame(firstFailure, thrown);
        assertEquals(1, secondReleases.get(), "second moment cleanup must still run");
        assertEquals(1, maximumReleases.get(), "maximum moment cleanup must still run");
        assertEquals(1, firstReleases.get());
        assertEquals(false, state.firstMoment.containsKey("weight"));
        assertEquals(false, state.secondMoment.containsKey("weight"));
        assertEquals(false, state.maximumSecondMoment.containsKey("weight"));
        assertEquals(false, state.parameterSnapshots.containsKey("weight"));
        assertEquals(false, state.parameterSteps.containsKey("weight"));
    }

    @Test
    void clearContinuesAcrossParametersWhenOneParameterCleanupFails() {
        OptimizerState state = new OptimizerState();
        AtomicInteger failingReleases = new AtomicInteger();
        AtomicInteger laterReleases = new AtomicInteger();
        IllegalStateException firstFailure = new IllegalStateException("parameter A release failed");

        state.firstMoment.put("a", tensor(failingReleases, firstFailure));
        state.secondMoment.put("b", tensor(laterReleases, null));
        state.parameterSteps.put("a", 1L);
        state.parameterSteps.put("b", 2L);

        IllegalStateException thrown = assertThrows(IllegalStateException.class, state::clear);

        assertSame(firstFailure, thrown);
        assertEquals(1, failingReleases.get());
        assertEquals(1, laterReleases.get(), "clear must continue with later parameters");
        assertEquals(true, state.firstMoment.isEmpty());
        assertEquals(true, state.secondMoment.isEmpty());
        assertEquals(true, state.maximumSecondMoment.isEmpty());
        assertEquals(true, state.parameterSnapshots.isEmpty());
        assertEquals(true, state.parameterSteps.isEmpty());
    }

    private static Tensor tensor(AtomicInteger releases, RuntimeException releaseFailure) {
        return (Tensor) Proxy.newProxyInstance(
                Tensor.class.getClassLoader(),
                new Class<?>[] { Tensor.class },
                (proxy, method, args) -> switch (method.getName()) {
                    case "release" -> {
                        releases.incrementAndGet();
                        if (releaseFailure != null) {
                            throw releaseFailure;
                        }
                        yield null;
                    }
                    case "toString" -> "OptimizerStateTrackingTensor";
                    case "hashCode" -> System.identityHashCode(proxy);
                    case "equals" -> proxy == args[0];
                    default -> throw new UnsupportedOperationException(method.getName());
                });
    }
 
    @Test
    void releaseAllAttemptsEveryTensorAndSuppressesCleanupFailuresOnPrimaryFailure() {
        AtomicInteger firstReleases = new AtomicInteger();
        AtomicInteger secondReleases = new AtomicInteger();
        AtomicInteger thirdReleases = new AtomicInteger();
        IllegalStateException primary = new IllegalStateException("optimizer computation failed");
        IllegalStateException firstCleanup = new IllegalStateException("first cleanup failed");
        IllegalArgumentException secondCleanup = new IllegalArgumentException("second cleanup failed");

        java.util.List<Tensor> staged = java.util.List.of(
                tensor(firstReleases, firstCleanup),
                tensor(secondReleases, secondCleanup),
                tensor(thirdReleases, null));

        OptimizerState.releaseAll(staged, primary);

        assertSame(primary, primary);
        assertEquals(1, firstReleases.get());
        assertEquals(1, secondReleases.get());
        assertEquals(1, thirdReleases.get(), "cleanup must continue after release failures");
        assertEquals(2, primary.getSuppressed().length);
        assertSame(firstCleanup, primary.getSuppressed()[0]);
        assertSame(secondCleanup, primary.getSuppressed()[1]);
    }

}
