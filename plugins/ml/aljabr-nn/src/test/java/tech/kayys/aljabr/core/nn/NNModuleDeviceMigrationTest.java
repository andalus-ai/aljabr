package tech.kayys.aljabr.core.nn;

import static org.assertj.core.api.Assertions.assertThat;
import static org.assertj.core.api.Assertions.assertThatThrownBy;

import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Proxy;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.DeviceType;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

class NNModuleDeviceMigrationTest {

    @Test
    void childPreparationFailureLeavesEntireModuleTreeUnchangedAndReleasesStagedParentTensor() {
        CpuBackend backend = new CpuBackend();
        TestModule parent = new TestModule();
        TestModule child = new TestModule();
        Tensor originalParent = TensorFactory.of(new float[] { 1f, 2f }, backend, 2);
        Tensor stagedParent = TensorFactory.of(new float[] { 3f, 4f }, backend, 2);
        Tensor originalChild = TensorFactory.of(new float[] { 5f, 6f }, backend, 2);

        Tensor parentHandle = interceptDeviceMove(originalParent, stagedParent, false);
        Tensor childHandle = interceptDeviceMove(originalChild, null, true);
        parent.addParameter("weight", parentHandle);
        child.addParameter("weight", childHandle);
        parent.addChild("child", child);

        try {
            assertThatThrownBy(() -> parent.to(DeviceType.CPU))
                    .isInstanceOf(IllegalStateException.class)
                    .hasMessageContaining("injected child transfer failure");

            assertThat(parent.parameters().get("weight")).isSameAs(parentHandle);
            assertThat(child.parameters().get("weight")).isSameAs(childHandle);
            assertThatThrownBy(stagedParent::toFloatArray)
                    .isInstanceOf(IllegalStateException.class)
                    .hasMessageContaining("released");
        } finally {
            parent.close();
            backend.close();
        }
    }

    @Test
    void gradientMigrationDoesNotMutateLiveParameterBeforeTreePreparationCompletes() {
        CpuBackend backend = new CpuBackend();
        TestModule parent = new TestModule();
        TestModule child = new TestModule();
        Tensor originalParent = TensorFactory.of(new float[] { 1f, 2f }, backend, 2);
        Tensor originalGradient = TensorFactory.of(new float[] { 0.1f, 0.2f }, backend, 2);
        Tensor stagedGradient = TensorFactory.of(new float[] { 0.3f, 0.4f }, backend, 2);
        Tensor gradientHandle = interceptGradientDevice(originalGradient, stagedGradient);
        originalParent.setGrad(gradientHandle);

        Tensor originalChild = TensorFactory.of(new float[] { 5f, 6f }, backend, 2);
        Tensor childHandle = interceptDeviceMove(originalChild, null, true);
        parent.addParameter("weight", originalParent);
        child.addParameter("weight", childHandle);
        parent.addChild("child", child);

        try {
            assertThatThrownBy(() -> parent.to(DeviceType.CPU))
                    .isInstanceOf(IllegalStateException.class)
                    .hasMessageContaining("injected child transfer failure");

            assertThat(parent.parameters().get("weight")).isSameAs(originalParent);
            assertThat(originalParent.grad()).isSameAs(gradientHandle);
            assertThat(originalGradient.toFloatArray()).containsExactly(0.1f, 0.2f);
            assertThatThrownBy(stagedGradient::toFloatArray)
                    .isInstanceOf(IllegalStateException.class)
                    .hasMessageContaining("released");
        } finally {
            parent.close();
            backend.close();
        }
    }

    private static Tensor interceptGradientDevice(Tensor delegate, Tensor movedGradient) {
        return (Tensor) Proxy.newProxyInstance(
                Tensor.class.getClassLoader(),
                new Class<?>[] { Tensor.class },
                (proxy, method, args) -> {
                    if (method.getName().equals("device")) {
                        return DeviceType.CUDA;
                    }
                    if (method.getName().equals("to") && args != null && args.length == 1) {
                        return movedGradient;
                    }
                    try {
                        return method.invoke(delegate, args);
                    } catch (InvocationTargetException failure) {
                        throw failure.getCause();
                    }
                });
    }

    private static Tensor interceptDeviceMove(Tensor delegate, Tensor replacement, boolean fail) {
        return (Tensor) Proxy.newProxyInstance(
                Tensor.class.getClassLoader(),
                new Class<?>[] { Tensor.class },
                (proxy, method, args) -> {
                    if (method.getName().equals("to") && args != null && args.length == 1) {
                        if (fail) {
                            throw new IllegalStateException("injected child transfer failure");
                        }
                        return replacement;
                    }
                    try {
                        return method.invoke(delegate, args);
                    } catch (InvocationTargetException failure) {
                        throw failure.getCause();
                    }
                });
    }

    private static final class TestModule extends NNModule {
        @Override
        public Tensor forward(Tensor input) {
            return input;
        }

        private void addParameter(String name, Tensor tensor) {
            registerParameter(name, tensor);
        }

        private void addChild(String name, TestModule child) {
            registerModule(name, child);
        }
    }
}
