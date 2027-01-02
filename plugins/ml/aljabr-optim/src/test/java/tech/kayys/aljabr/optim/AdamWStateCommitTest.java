package tech.kayys.aljabr.optim;

import static org.assertj.core.api.Assertions.assertThat;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.lang.reflect.Field;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Proxy;
import java.util.Map;
import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.nn.Linear;
import tech.kayys.aljabr.core.nn.Parameter;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

class AdamWStateCommitTest {

    @Test
    void releaseFailureAfterPublicationLeavesAllOptimizerStateAtTheCommittedStep() throws Exception {
        CpuBackend backend = new CpuBackend();
        Tensor initial = TensorFactory.ones(backend, 1, 1);
        Tensor referenceInitial = TensorFactory.ones(backend, 1, 1);
        Tensor gradient = TensorFactory.ones(backend, 1, 1);

        try (Linear layer = new Linear(initial, null);
             Linear referenceLayer = new Linear(referenceInitial, null);
             AdamW optimizer = new AdamW(0.1f, 0.5f, 0.5f, 1.0e-8f, 0.0f);
             AdamW referenceOptimizer = new AdamW(0.1f, 0.5f, 0.5f, 1.0e-8f, 0.0f)) {
            Parameter parameter = layer.namedParameterObjects().get("weight");
            Parameter referenceParameter = referenceLayer.namedParameterObjects().get("weight");
            Map<String, Parameter> parameters = Map.of("weight", parameter);
            Map<String, Parameter> referenceParameters = Map.of("weight", referenceParameter);
            Map<String, Tensor> gradients = Map.of("weight", gradient);

            optimizer.step(parameters, gradients);
            referenceOptimizer.step(referenceParameters, gradients);

            OptimizerState state = optimizerState(optimizer);
            Tensor retiredFirstMoment = state.firstMoment.get("weight");
            state.firstMoment.put("weight", failingReleaseView(retiredFirstMoment));

            assertThrows(IllegalStateException.class, () -> optimizer.step(parameters, gradients),
                    "the cleanup failure remains observable to the caller");

            assertThat(parameter.tensor()).isSameAs(layer.parameters().get("weight"));
            assertThat(state.firstMoment.get("weight")).isNotSameAs(retiredFirstMoment);
            assertThat(state.secondMoment.get("weight")).isNotNull();
            assertThat(state.parameterSnapshots.get("weight")).isSameAs(parameter.tensor());
            assertThat(state.parameterSteps.get("weight")).isEqualTo(2L);

            // The failed cleanup happened after step two was committed. Step three
            // must therefore continue from step-two moments, not silently restart.
            optimizer.step(parameters, gradients);
            referenceOptimizer.step(referenceParameters, gradients);
            referenceOptimizer.step(referenceParameters, gradients);

            assertThat(parameter.tensor().toFloatArray())
                    .containsExactly(referenceParameter.tensor().toFloatArray());
            assertThat(state.parameterSteps.get("weight")).isEqualTo(3L);
        } finally {
            gradient.release();
        }
    }

    private static OptimizerState optimizerState(AdamW optimizer) throws Exception {
        Field field = AdamW.class.getDeclaredField("state");
        field.setAccessible(true);
        return (OptimizerState) field.get(optimizer);
    }

    private static Tensor failingReleaseView(Tensor delegate) {
        return (Tensor) Proxy.newProxyInstance(
                Tensor.class.getClassLoader(),
                new Class<?>[] { Tensor.class },
                (proxy, method, args) -> {
                    if (method.getName().equals("release")) {
                        delegate.release();
                        throw new IllegalStateException("injected retired moment release failure");
                    }
                    try {
                        return method.invoke(delegate, args);
                    } catch (InvocationTargetException failure) {
                        throw failure.getCause();
                    }
                });
    }
}
