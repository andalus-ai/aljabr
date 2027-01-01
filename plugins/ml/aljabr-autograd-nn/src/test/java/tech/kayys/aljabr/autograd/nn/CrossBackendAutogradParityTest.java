package tech.kayys.aljabr.autograd.nn;

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.parallel.ResourceLock;

import tech.kayys.aljabr.autograd.AutogradContext;
import tech.kayys.aljabr.autograd.Variable;
import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.backend.metal.MetalComputeBackend;
import tech.kayys.aljabr.backend.metal.MetalFallbackPolicy;
import tech.kayys.aljabr.backend.metal.MetalRuntimePolicy;
import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.DeviceType;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

import static org.junit.jupiter.api.Assertions.assertEquals;

/**
 * Verifies equivalent forward values and reverse-mode gradients between
 * {@link CpuBackend} and native {@link MetalComputeBackend} for transformer
 * autograd components. Skips cleanly on hosts without an active Metal device.
 */
class CrossBackendAutogradParityTest {
    private static final float TOLERANCE = 2.0e-3f;

    @Test
    @ResourceLock("system-properties")
    void metalMatchesCpuForRmsNormLayerNormSwiGluAndMhaGradients() {
        String prevKernels = System.getProperty("aljabr.metal.enable_elementwise_kernels");
        String prevCpu = System.getProperty("aljabr.kernel.force.cpu");
        System.clearProperty("aljabr.kernel.force.cpu");
        System.setProperty("aljabr.metal.enable_elementwise_kernels", "true");
        try (CpuBackend cpu = new CpuBackend();
             MetalComputeBackend metal = new MetalComputeBackend(
                     null,
                     MetalRuntimePolicy.ALLOW_CPU_FALLBACK,
                     MetalFallbackPolicy.ALLOW_CPU_FALLBACK,
                     event -> {})) {
            Assumptions.assumeTrue(metal.deviceType() == DeviceType.METAL,
                    "Native Metal device is required for cross-backend autograd parity");

            verifyRmsNormParity(cpu, metal);
            verifyLayerNormParity(cpu, metal);
            verifySwiGluParity(cpu, metal);
            verifyMhaParity(cpu, metal);
            verifyBceLossParity(cpu, metal);
            verifyCrossEntropyLossParity(cpu, metal);
            verifyEmbeddingParity(cpu, metal);
        } finally {
            restore("aljabr.metal.enable_elementwise_kernels", prevKernels);
            restore("aljabr.kernel.force.cpu", prevCpu);
        }
    }

    private static void verifyRmsNormParity(ComputeBackend cpu, ComputeBackend metal) {
        float[] x = { 0.5f, -1.0f, 1.5f, -0.2f, 0.8f, 0.3f };
        float[] w = { 1.2f, 0.7f, 0.9f };
        float[][] cpuRes = runRmsNorm(cpu, x, w);
        float[][] metalRes = runRmsNorm(metal, x, w);
        assertArrayClose("RMSNorm out", cpuRes[0], metalRes[0]);
        assertArrayClose("RMSNorm dx", cpuRes[1], metalRes[1]);
        assertArrayClose("RMSNorm dw", cpuRes[2], metalRes[2]);
    }

    private static float[][] runRmsNorm(ComputeBackend backend, float[] x, float[] w) {
        Tensor xt = TensorFactory.of(x, backend, 2, 3);
        Tensor wt = TensorFactory.of(w, backend, 3);
        try (AutogradContext ctx = new AutogradContext()) {
            Variable xv = ctx.variable(xt, true);
            Variable wv = ctx.variable(wt, true);
            Variable out = new DifferentiableRMSNorm(wv, 1.0e-5f).forward(xv);
            float[] outVals = out.value().toFloatArray();
            out.mul(out).sum().backward();
            return new float[][]{ outVals, xv.grad().toFloatArray(), wv.grad().toFloatArray() };
        } finally {
            wt.release();
            xt.release();
        }
    }

    private static void verifyLayerNormParity(ComputeBackend cpu, ComputeBackend metal) {
        float[] x = { 0.5f, -1.0f, 1.5f, -0.2f, 0.8f, 0.3f };
        float[] w = { 1.2f, 0.7f, 0.9f };
        float[] b = { 0.1f, -0.2f, 0.3f };
        float[][] cpuRes = runLayerNorm(cpu, x, w, b);
        float[][] metalRes = runLayerNorm(metal, x, w, b);
        assertArrayClose("LayerNorm out", cpuRes[0], metalRes[0]);
        assertArrayClose("LayerNorm dx", cpuRes[1], metalRes[1]);
        assertArrayClose("LayerNorm dw", cpuRes[2], metalRes[2]);
        assertArrayClose("LayerNorm db", cpuRes[3], metalRes[3]);
    }

    private static float[][] runLayerNorm(ComputeBackend backend, float[] x, float[] w, float[] b) {
        Tensor xt = TensorFactory.of(x, backend, 2, 3);
        Tensor wt = TensorFactory.of(w, backend, 3);
        Tensor bt = TensorFactory.of(b, backend, 3);
        try (AutogradContext ctx = new AutogradContext()) {
            Variable xv = ctx.variable(xt, true);
            Variable wv = ctx.variable(wt, true);
            Variable bv = ctx.variable(bt, true);
            Variable out = new DifferentiableLayerNorm(wv, bv, 1.0e-5f).forward(xv);
            float[] outVals = out.value().toFloatArray();
            out.mul(out).sum().backward();
            return new float[][]{
                    outVals,
                    xv.grad().toFloatArray(),
                    wv.grad().toFloatArray(),
                    bv.grad().toFloatArray()
            };
        } finally {
            bt.release();
            wt.release();
            xt.release();
        }
    }

    private static void verifySwiGluParity(ComputeBackend cpu, ComputeBackend metal) {
        float[] x = { 0.4f, -0.6f, 0.8f, -0.3f, 0.5f, 0.2f };
        float[] wg = { 0.3f, -0.2f, 0.4f, 0.5f, 0.1f, -0.3f, -0.4f, 0.2f, 0.6f, 0.2f, -0.5f, 0.3f };
        float[] wu = { -0.2f, 0.4f, 0.1f, 0.3f, -0.5f, 0.2f, 0.6f, 0.1f, -0.3f, -0.4f, 0.3f, 0.5f };
        float[] wd = { 0.2f, -0.3f, 0.4f, 0.1f, -0.5f, 0.3f, 0.2f, -0.1f, 0.4f, 0.2f, -0.3f, 0.5f };
        float[][] cpuRes = runSwiGlu(cpu, x, wg, wu, wd);
        float[][] metalRes = runSwiGlu(metal, x, wg, wu, wd);
        assertArrayClose("SwiGLU out", cpuRes[0], metalRes[0]);
        assertArrayClose("SwiGLU dx", cpuRes[1], metalRes[1]);
        assertArrayClose("SwiGLU dwg", cpuRes[2], metalRes[2]);
        assertArrayClose("SwiGLU dwu", cpuRes[3], metalRes[3]);
        assertArrayClose("SwiGLU dwd", cpuRes[4], metalRes[4]);
    }

    private static float[][] runSwiGlu(
            ComputeBackend backend, float[] x, float[] wg, float[] wu, float[] wd) {
        Tensor xt = TensorFactory.of(x, backend, 2, 3);
        Tensor wgt = TensorFactory.of(wg, backend, 4, 3);
        Tensor wut = TensorFactory.of(wu, backend, 4, 3);
        Tensor wdt = TensorFactory.of(wd, backend, 3, 4);
        try (AutogradContext ctx = new AutogradContext()) {
            Variable xv = ctx.variable(xt, true);
            Variable wgv = ctx.variable(wgt, true);
            Variable wuv = ctx.variable(wut, true);
            Variable wdv = ctx.variable(wdt, true);
            Variable out = new DifferentiableSwiGLU(wgv, wuv, wdv).forward(xv);
            float[] outVals = out.value().toFloatArray();
            out.mul(out).sum().backward();
            return new float[][]{
                    outVals,
                    xv.grad().toFloatArray(),
                    wgv.grad().toFloatArray(),
                    wuv.grad().toFloatArray(),
                    wdv.grad().toFloatArray()
            };
        } finally {
            wdt.release();
            wut.release();
            wgt.release();
            xt.release();
        }
    }

    private static void verifyMhaParity(ComputeBackend cpu, ComputeBackend metal) {
        float[] x = { 0.3f, -0.2f, 0.5f, 0.1f, -0.4f, 0.6f, -0.1f, 0.2f };
        float[] w = {
                0.8f, 0.1f, -0.1f, 0.0f,
                0.0f, 0.9f, 0.2f, -0.1f,
                -0.1f, 0.1f, 0.7f, 0.2f,
                0.2f, -0.1f, 0.0f, 0.8f
        };
        float[][] cpuRes = runMha(cpu, x, w);
        float[][] metalRes = runMha(metal, x, w);
        assertArrayClose("MHA out", cpuRes[0], metalRes[0]);
        assertArrayClose("MHA dx", cpuRes[1], metalRes[1]);
        assertArrayClose("MHA dwq", cpuRes[2], metalRes[2]);
        assertArrayClose("MHA dwo", cpuRes[3], metalRes[3]);
    }

    private static float[][] runMha(ComputeBackend backend, float[] x, float[] w) {
        Tensor xt = TensorFactory.of(x, backend, 1, 2, 4);
        Tensor wqt = TensorFactory.of(w, backend, 4, 4);
        Tensor wkt = TensorFactory.of(w, backend, 4, 4);
        Tensor wvt = TensorFactory.of(w, backend, 4, 4);
        Tensor wot = TensorFactory.of(w, backend, 4, 4);
        try (AutogradContext ctx = new AutogradContext()) {
            Variable xv = ctx.variable(xt, true);
            Variable wqv = ctx.variable(wqt, true);
            Variable wkv = ctx.variable(wkt, true);
            Variable wvv = ctx.variable(wvt, true);
            Variable wov = ctx.variable(wot, true);
            Variable mask = DifferentiableAttention.createBatchedKeyPaddingMask(
                    new boolean[][]{{ true, true }}, backend, ctx);
            Variable out = DifferentiableAttention.multiHeadAttention(
                    xv, xv, xv, wqv, wkv, wvv, wov, 2, mask, true);
            float[] outVals = out.value().toFloatArray();
            out.mul(out).sum().backward();
            return new float[][]{
                    outVals,
                    xv.grad().toFloatArray(),
                    wqv.grad().toFloatArray(),
                    wov.grad().toFloatArray()
            };
        } finally {
            wot.release();
            wvt.release();
            wkt.release();
            wqt.release();
            xt.release();
        }
    }

    private static void verifyBceLossParity(ComputeBackend cpu, ComputeBackend metal) {
        float[] logits = { 0.7f, -1.2f, 0.4f, 1.6f };
        float[] targets = { 1.0f, 0.0f, 0.0f, 1.0f };
        float[][] cpuRes = runBce(cpu, logits, targets);
        float[][] metalRes = runBce(metal, logits, targets);
        assertArrayClose("BCE loss", cpuRes[0], metalRes[0]);
        assertArrayClose("BCE dlogits", cpuRes[1], metalRes[1]);
    }

    private static void verifyCrossEntropyLossParity(ComputeBackend cpu, ComputeBackend metal) {
        float[] logits = {
                0.7f, -1.2f, 0.4f, 1.6f,
                -0.3f, 0.9f, -0.5f, 0.2f
        };
        int[] targets = { 3, 1 };
        float[][] cpuRes = runCrossEntropy(cpu, logits, targets);
        float[][] metalRes = runCrossEntropy(metal, logits, targets);
        assertArrayClose("CE loss", cpuRes[0], metalRes[0]);
        assertArrayClose("CE dlogits", cpuRes[1], metalRes[1]);
    }

    private static float[][] runCrossEntropy(ComputeBackend backend, float[] logits, int[] targets) {
        Tensor lt = TensorFactory.of(logits, backend, 2, 4);
        try (AutogradContext ctx = new AutogradContext()) {
            Variable lv = ctx.variable(lt, true);
            Variable loss = AutogradLosses.crossEntropyWithLogits(lv, targets);
            float[] lossVal = { loss.value().item() };
            loss.backward();
            return new float[][]{ lossVal, lv.grad().toFloatArray() };
        } finally {
            lt.release();
        }
    }

    private static float[][] runBce(ComputeBackend backend, float[] logits, float[] targets) {
        Tensor lt = TensorFactory.of(logits, backend, 4);
        Tensor yt = TensorFactory.of(targets, backend, 4);
        try (AutogradContext ctx = new AutogradContext()) {
            Variable lv = ctx.variable(lt, true);
            Variable yv = ctx.variable(yt, false);
            Variable loss = AutogradLosses.binaryCrossEntropyWithLogits(lv, yv);
            float[] lossVal = { loss.value().item() };
            loss.backward();
            return new float[][]{ lossVal, lv.grad().toFloatArray() };
        } finally {
            yt.release();
            lt.release();
        }
    }

    private static void verifyEmbeddingParity(ComputeBackend cpu, ComputeBackend metal) {
        float[] table = {
                0.1f, 0.2f, 0.3f,
                0.4f, 0.5f, 0.6f,
                0.7f, 0.8f, 0.9f
        };
        int[] indices = { 2, 0, 2 };
        float[][] cpuRes = runEmbedding(cpu, table, indices);
        float[][] metalRes = runEmbedding(metal, table, indices);
        assertArrayClose("Embedding out", cpuRes[0], metalRes[0]);
        assertArrayClose("Embedding dTable", cpuRes[1], metalRes[1]);
    }

    private static float[][] runEmbedding(ComputeBackend backend, float[] table, int[] indices) {
        Tensor wt = TensorFactory.of(table, backend, 3, 3);
        Tensor idx = TensorFactory.of(indices, backend, 3);
        try (AutogradContext ctx = new AutogradContext()) {
            Variable wv = ctx.variable(wt, true);
            Variable out = new DifferentiableEmbedding(wv).forward(idx);
            float[] outVals = out.value().toFloatArray();
            out.mul(out).sum().backward();
            return new float[][]{ outVals, wv.grad().toFloatArray() };
        } finally {
            idx.release();
            wt.release();
        }
    }

    private static void assertArrayClose(String label, float[] expected, float[] actual) {
        assertEquals(expected.length, actual.length, label + " length mismatch");
        for (int i = 0; i < expected.length; i++) {
            float tol = Math.max(TOLERANCE, Math.abs(expected[i]) * TOLERANCE);
            assertEquals(expected[i], actual[i], tol, label + " mismatch at index " + i);
        }
    }

    private static void restore(String key, String value) {
        if (value == null) System.clearProperty(key);
        else System.setProperty(key, value);
    }
}
