package tech.kayys.aljabr.core.nn;

import static org.assertj.core.api.Assertions.assertThat;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.lang.reflect.Proxy;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.core.tensor.Tensor;

class NNModuleCloseTest {

    @Test
    void closeAttemptsEveryUniqueResourceAndRetainsFailedOwnershipForRetry() {
        RecordingModule parent = new RecordingModule(false);
        RecordingModule child = new RecordingModule(true);
        AtomicInteger failedReleaseAttempts = new AtomicInteger();
        AtomicInteger successfulReleaseAttempts = new AtomicInteger();
        AtomicInteger childReleaseAttempts = new AtomicInteger();

        Tensor failingParameter = tensor(failedReleaseAttempts, true);
        Tensor successfulBuffer = tensor(successfulReleaseAttempts, false);
        Tensor childParameter = tensor(childReleaseAttempts, false);

        parent.registerForTest("weight", failingParameter);
        // The same identity can appear in more than one state collection.
        parent.buffers.put("weight-alias", failingParameter);
        parent.buffers.put("running-state", successfulBuffer);
        child.registerForTest("child-weight", childParameter);
        parent.submodules.put("child", child);
        parent.submodules.put("child-alias", child);

        IllegalStateException failure = assertThrows(
                IllegalStateException.class, parent::close);

        assertThat(failure).hasMessageContaining("injected tensor release failure");
        assertThat(failure.getSuppressed())
                .singleElement()
                .satisfies(suppressed -> assertThat(suppressed.getMessage())
                        .contains("injected child close failure"));
        assertThat(failedReleaseAttempts).hasValue(1);
        assertThat(successfulReleaseAttempts).hasValue(1);
        assertThat(childReleaseAttempts).hasValue(1);
        assertThat(child.closeAttempts).hasValue(1);

        assertThat(parent.parameters()).isEmpty();
        assertThat(parent.namedParameterObjects()).isEmpty();
        assertThat(parent.buffers).isEmpty();
        assertThat(parent.submodules).containsEntry("child", child);

        // Failed ownership remains reachable and is retried. Successful cleanup
        // is not repeated, and the child is attempted only once per close pass.
        parent.close();
        assertThat(failedReleaseAttempts).hasValue(2);
        assertThat(successfulReleaseAttempts).hasValue(1);
        assertThat(childReleaseAttempts).hasValue(1);
        assertThat(child.closeAttempts).hasValue(2);
        assertThat(parent.submodules).isEmpty();
    }

    private static Tensor tensor(AtomicInteger releaseAttempts, boolean fail) {
        return (Tensor) Proxy.newProxyInstance(
                Tensor.class.getClassLoader(),
                new Class<?>[] { Tensor.class },
                (proxy, method, args) -> {
                    if (method.getName().equals("release")) {
                        releaseAttempts.incrementAndGet();
                        if (fail && releaseAttempts.get() == 1) {
                            throw new IllegalStateException("injected tensor release failure");
                        }
                        return null;
                    }
                    if (method.getName().equals("setRequiresGrad")) {
                        return null;
                    }
                    if (method.getName().equals("toString")) {
                        return "TrackedTensor";
                    }
                    throw new UnsupportedOperationException(method.getName());
                });
    }

    private static final class RecordingModule extends NNModule {
        private final boolean failAfterClose;
        private final AtomicInteger closeAttempts = new AtomicInteger();

        private RecordingModule(boolean failAfterClose) {
            this.failAfterClose = failAfterClose;
        }

        private void registerForTest(String name, Tensor tensor) {
            registerParameter(name, tensor, false);
        }

        @Override
        public Tensor forward(Tensor input) {
            return input;
        }

        @Override
        public void close() {
            closeAttempts.incrementAndGet();
            super.close();
            if (failAfterClose && closeAttempts.get() == 1) {
                throw new IllegalStateException("injected child close failure");
            }
        }
    }
}
