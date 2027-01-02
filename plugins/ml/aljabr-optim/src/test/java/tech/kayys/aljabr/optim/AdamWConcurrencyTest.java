package tech.kayys.aljabr.optim;

import static org.assertj.core.api.Assertions.assertThat;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Proxy;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.FutureTask;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicBoolean;
import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.nn.Linear;
import tech.kayys.aljabr.core.nn.Parameter;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

class AdamWConcurrencyTest {

    @Test
    void concurrentStepsOnOneOptimizerAreSerialized() throws Exception {
        CpuBackend backend = new CpuBackend();
        Tensor initial = TensorFactory.ones(backend, 1, 1);
        Tensor referenceInitial = TensorFactory.ones(backend, 1, 1);
        Tensor gradient = TensorFactory.ones(backend, 1, 1);
        CountDownLatch firstStepInsideTensorOperation = new CountDownLatch(1);
        CountDownLatch allowFirstStepToContinue = new CountDownLatch(1);

        try (Linear layer = new Linear(initial, null);
             Linear referenceLayer = new Linear(referenceInitial, null);
             AdamW optimizer = new AdamW(0.1f, 0.5f, 0.5f, 1.0e-8f, 0.0f);
             AdamW referenceOptimizer = new AdamW(0.1f, 0.5f, 0.5f, 1.0e-8f, 0.0f)) {
            Parameter parameter = layer.namedParameterObjects().get("weight");
            Parameter referenceParameter = referenceLayer.namedParameterObjects().get("weight");
            Map<String, Parameter> parameters = Map.of("weight", parameter);
            Map<String, Parameter> referenceParameters = Map.of("weight", referenceParameter);
            Map<String, Tensor> gradients = Map.of("weight", blockingZerosLike(
                    gradient, firstStepInsideTensorOperation, allowFirstStepToContinue));
            Map<String, Tensor> referenceGradients = Map.of("weight", gradient);

            FutureTask<Void> first = new FutureTask<>(() -> {
                optimizer.step(parameters, gradients);
                return null;
            });
            Thread firstThread = new Thread(first, "adamw-first-step");
            firstThread.start();

            assertThat(firstStepInsideTensorOperation.await(5, TimeUnit.SECONDS)).isTrue();

            CountDownLatch secondStepAttempted = new CountDownLatch(1);
            FutureTask<Void> second = new FutureTask<>(() -> {
                secondStepAttempted.countDown();
                optimizer.step(parameters, gradients);
                return null;
            });
            Thread secondThread = new Thread(second, "adamw-second-step");
            secondThread.start();

            try {
                assertThat(secondStepAttempted.await(5, TimeUnit.SECONDS)).isTrue();
                assertThrows(TimeoutException.class, () -> second.get(150, TimeUnit.MILLISECONDS),
                        "the second step must wait while the first owns the optimizer state transition");
            } finally {
                allowFirstStepToContinue.countDown();
            }

            first.get(5, TimeUnit.SECONDS);
            second.get(5, TimeUnit.SECONDS);

            referenceOptimizer.step(referenceParameters, referenceGradients);
            referenceOptimizer.step(referenceParameters, referenceGradients);
            assertThat(parameter.tensor().toFloatArray())
                    .containsExactly(referenceParameter.tensor().toFloatArray());
        } finally {
            allowFirstStepToContinue.countDown();
            gradient.release();
            backend.close();
        }
    }

    @Test
    void rejectsReentrantResetFromTensorCallbackAndRemainsUsable() {
        CpuBackend backend = new CpuBackend();
        Tensor initial = TensorFactory.ones(backend, 1, 1);
        Tensor gradient = TensorFactory.ones(backend, 1, 1);

        try (Linear layer = new Linear(initial, null);
             AdamW optimizer = new AdamW(0.1f, 0.5f, 0.5f, 1.0e-8f, 0.0f)) {
            Parameter parameter = layer.namedParameterObjects().get("weight");
            Tensor reentrantGradient = reentrantResetGradient(gradient, optimizer);
            Map<String, Parameter> parameters = Map.of("weight", parameter);
            assertThat(assertThrows(IllegalStateException.class,
                    () -> optimizer.step(parameters, Map.of("weight", reentrantGradient))))
                    .hasMessageContaining("cannot be re-entered");

            // The failed attempt must release the operation guard and leave the
            // parameter usable for an ordinary subsequent update.
            optimizer.step(parameters, Map.of("weight", gradient));
            assertThat(parameter.tensor()).isSameAs(layer.parameters().get("weight"));
            assertThat(parameter.tensor().toFloatArray()).isNotEqualTo(initial.toFloatArray());
        } finally {
            gradient.release();
            backend.close();
        }
    }

    private static Tensor blockingZerosLike(
            Tensor delegate, CountDownLatch entered, CountDownLatch proceed) {
        AtomicBoolean blockOnce = new AtomicBoolean(true);
        return (Tensor) Proxy.newProxyInstance(
                Tensor.class.getClassLoader(),
                new Class<?>[] { Tensor.class },
                (proxy, method, args) -> {
                    if (method.getName().equals("zerosLike") && blockOnce.compareAndSet(true, false)) {
                        entered.countDown();
                        if (!proceed.await(5, TimeUnit.SECONDS)) {
                            throw new IllegalStateException("timed out waiting to release test tensor operation");
                        }
                    }
                    return invoke(delegate, method, args);
                });
    }

    private static Tensor reentrantResetGradient(Tensor delegate, AdamW optimizer) {
        AtomicBoolean resetOnce = new AtomicBoolean(true);
        return (Tensor) Proxy.newProxyInstance(
                Tensor.class.getClassLoader(),
                new Class<?>[] { Tensor.class },
                (proxy, method, args) -> {
                    if (method.getName().equals("zerosLike") && resetOnce.compareAndSet(true, false)) {
                        optimizer.reset();
                    }
                    return invoke(delegate, method, args);
                });
    }

    private static Object invoke(Tensor delegate, java.lang.reflect.Method method, Object[] args)
            throws Throwable {
        try {
            return method.invoke(delegate, args);
        } catch (InvocationTargetException failure) {
            throw failure.getCause();
        }
    }
}
