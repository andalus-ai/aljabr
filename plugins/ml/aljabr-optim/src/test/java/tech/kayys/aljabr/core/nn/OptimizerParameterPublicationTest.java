package tech.kayys.aljabr.core.nn;

import static org.assertj.core.api.Assertions.assertThat;
import static org.junit.jupiter.api.Assertions.assertThrows;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;
import tech.kayys.aljabr.optim.AdamW;
import tech.kayys.aljabr.optim.Optimizer;
import tech.kayys.aljabr.optim.SGD;

class OptimizerParameterPublicationTest {

    @Test
    void sgdRollsBackEarlierParameterWhenLaterOwnerRejectsPublication() {
        assertFailedPublicationRollsBackAllParameters(new SGD(0.1f));
    }

    @Test
    void adamWRollsBackEarlierParameterWhenLaterOwnerRejectsPublication() {
        assertFailedPublicationRollsBackAllParameters(
                new AdamW(0.1f, 0.9f, 0.999f, 1.0e-8f, 0.0f));
    }

    private static void assertFailedPublicationRollsBackAllParameters(Optimizer optimizer) {
        CpuBackend backend = new CpuBackend();
        Tensor firstInitial = TensorFactory.ones(backend, 1, 1);
        Tensor secondInitial = TensorFactory.ones(backend, 1, 1);
        Tensor gradient = TensorFactory.ones(backend, 1, 1);
        firstInitial.setRequiresGrad(true);
        secondInitial.setRequiresGrad(true);

        AtomicReference<Tensor> firstOwnerValue = new AtomicReference<>(firstInitial);
        AtomicReference<Tensor> secondOwnerValue = new AtomicReference<>(secondInitial);
        Parameter first = new Parameter("first", firstInitial, firstOwnerValue::set);
        Parameter second = new Parameter("second", secondInitial, replacement -> {
            if (replacement != secondInitial) {
                throw new IllegalStateException("injected owner publication failure");
            }
            secondOwnerValue.set(replacement);
        });

        Map<String, Parameter> parameters = new LinkedHashMap<>();
        parameters.put("first", first);
        parameters.put("second", second);
        Map<String, Tensor> gradients = Map.of("first", gradient, "second", gradient);

        try {
            assertThrows(IllegalStateException.class, () -> optimizer.step(parameters, gradients));

            assertThat(first.tensor()).isSameAs(firstInitial);
            assertThat(second.tensor()).isSameAs(secondInitial);
            assertThat(firstOwnerValue.get()).isSameAs(firstInitial);
            assertThat(secondOwnerValue.get()).isSameAs(secondInitial);
        } finally {
            optimizer.reset();
            firstInitial.release();
            secondInitial.release();
            gradient.release();
        }
    }
}
