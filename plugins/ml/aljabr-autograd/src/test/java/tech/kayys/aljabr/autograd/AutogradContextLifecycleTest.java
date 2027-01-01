package tech.kayys.aljabr.autograd;

import org.junit.jupiter.api.Test;

import java.util.concurrent.FutureTask;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Resource-lifecycle and leaf-registration contract tests for {@link AutogradContext}. */
class AutogradContextLifecycleTest {

    @Test
    void rejectsConflictingLeafRegistrationAndRestoresOriginalFlag() {
        try (CpuBackend backend = new CpuBackend()) {
            Tensor x = TensorFactory.of(new float[]{ 1.0f, 2.0f }, backend, 2);
            try {
                assertFalse(x.requiresGrad());
                try (AutogradContext ctx = new AutogradContext()) {
                    Variable first = ctx.variable(x, true);
                    assertTrue(first.requiresGrad());
                    // Re-registering with identical flag is permitted.
                    Variable same = ctx.variable(x, true);
                    assertTrue(same.requiresGrad());
                    // Conflicting flag must be rejected without mutating existing flag.
                    assertThrows(IllegalArgumentException.class, () -> ctx.variable(x, false));
                    assertTrue(first.requiresGrad());
                    // Adopting an already-registered leaf as a context-owned constant is rejected.
                    assertThrows(IllegalArgumentException.class, () -> ctx.constant(x));
                }
                assertFalse(x.requiresGrad(), "close() must restore original requiresGrad state");
            } finally {
                x.release();
            }
        }
    }

    @Test
    void closeIsIdempotentAndRejectsSubsequentOperationsAndDoubleBackward() {
        try (CpuBackend backend = new CpuBackend()) {
            Tensor x = TensorFactory.of(new float[]{ 2.0f, 3.0f }, backend, 2);
            try {
                AutogradContext ctx = new AutogradContext();
                Variable xv = ctx.variable(x, true);
                Variable loss = xv.mul(xv).sum();
                loss.backward();
                assertEquals(4.0f, xv.grad().toFloatArray()[0], 1.0e-5f);
                assertThrows(IllegalStateException.class, loss::backward);

                ctx.close();
                ctx.close(); // idempotent
                assertThrows(IllegalStateException.class, xv::value);
                assertThrows(IllegalStateException.class, () -> ctx.variable(x, true));
            } finally {
                x.release();
            }
        }
    }

    @Test
    void rejectsAdoptingTheSameOwnedConstantMoreThanOnce() {
        try (CpuBackend backend = new CpuBackend()) {
            Tensor mask = TensorFactory.of(new float[] { 1.0f, 0.0f }, backend, 2);
            try (AutogradContext ctx = new AutogradContext()) {
                Variable first = ctx.constant(mask);
                assertFalse(first.requiresGrad());
                assertThrows(IllegalArgumentException.class, () -> ctx.constant(mask));
                assertEquals(1.0f, first.value().toFloatArray()[0], 1.0e-5f);
            }
            assertThrows(IllegalStateException.class, mask::toFloatArray);
        }
    }


    @Test
    void rejectsAccessFromANonOwnerThread() throws Exception {
        try (CpuBackend backend = new CpuBackend()) {
            Tensor x = TensorFactory.of(new float[] { 2.0f }, backend, 1);
            try {
                try (AutogradContext ctx = new AutogradContext()) {
                    ctx.variable(x, true);
                    FutureTask<Class<?>> access = new FutureTask<>(() -> {
                        try {
                            ctx.variable(x, true);
                            return null;
                        } catch (IllegalStateException expected) {
                            return expected.getClass();
                        }
                    });
                    Thread worker = new Thread(access, "autograd-context-lifecycle-test");
                    worker.start();
                    assertEquals(IllegalStateException.class, access.get());
                }
            } finally {
                x.release();
            }
        }
    }

}
