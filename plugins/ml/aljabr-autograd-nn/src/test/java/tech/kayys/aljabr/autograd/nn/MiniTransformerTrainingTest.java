package tech.kayys.aljabr.autograd.nn;

import java.util.Random;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.autograd.AutogradContext;
import tech.kayys.aljabr.autograd.Variable;
import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * End-to-end training smoke test for a minimal pre-norm causal Transformer block:
 * Embedding &rarr; RMSNorm &rarr; Causal MHA &rarr; Residual &rarr; RMSNorm &rarr;
 * SwiGLU &rarr; Residual &rarr; LM Head &rarr; Cross-Entropy Loss &rarr; Backward &rarr; SGD.
 */
class MiniTransformerTrainingTest {

    @Test
    void causalTransformerBlockReducesCrossEntropyLoss() {
        final int vocab = 6;
        final int embedDim = 4;
        final int heads = 2;
        final int hidden = 6;
        final int seq = 3;
        final float eps = 1.0e-5f;
        final float lr = 0.25f;

        Random rng = new Random(42L);
        float[] emb = init(rng, vocab * embedDim, 0.3f);
        float[] norm1 = ones(embedDim);
        float[] wq = init(rng, embedDim * embedDim, 0.3f);
        float[] wk = init(rng, embedDim * embedDim, 0.3f);
        float[] wv = init(rng, embedDim * embedDim, 0.3f);
        float[] wo = init(rng, embedDim * embedDim, 0.3f);
        float[] norm2 = ones(embedDim);
        float[] wg = init(rng, embedDim * hidden, 0.3f);
        float[] wu = init(rng, embedDim * hidden, 0.3f);
        float[] wd = init(rng, hidden * embedDim, 0.3f);
        float[] lmHead = init(rng, embedDim * vocab, 0.3f);

        int[] inputTokens = { 0, 2, 4 };
        int[] targetTokens = { 2, 4, 1 };

        try (CpuBackend backend = new CpuBackend()) {
            float firstLoss = Float.NaN;
            float lastLoss = Float.NaN;

            for (int step = 0; step < 12; step++) {
                Tensor embT = TensorFactory.of(emb, backend, vocab, embedDim);
                Tensor idxT = TensorFactory.of(inputTokens, backend, seq);
                Tensor norm1T = TensorFactory.of(norm1, backend, embedDim);
                Tensor wqT = TensorFactory.of(wq, backend, embedDim, embedDim);
                Tensor wkT = TensorFactory.of(wk, backend, embedDim, embedDim);
                Tensor wvT = TensorFactory.of(wv, backend, embedDim, embedDim);
                Tensor woT = TensorFactory.of(wo, backend, embedDim, embedDim);
                Tensor norm2T = TensorFactory.of(norm2, backend, embedDim);
                Tensor wgT = TensorFactory.of(wg, backend, hidden, embedDim);
                Tensor wuT = TensorFactory.of(wu, backend, hidden, embedDim);
                Tensor wdT = TensorFactory.of(wd, backend, embedDim, hidden);
                Tensor lmHeadT = TensorFactory.of(lmHead, backend, embedDim, vocab);

                try (AutogradContext ctx = new AutogradContext()) {
                    Variable embV = ctx.variable(embT, true);
                    Variable norm1V = ctx.variable(norm1T, true);
                    Variable wqV = ctx.variable(wqT, true);
                    Variable wkV = ctx.variable(wkT, true);
                    Variable wvV = ctx.variable(wvT, true);
                    Variable woV = ctx.variable(woT, true);
                    Variable norm2V = ctx.variable(norm2T, true);
                    Variable wgV = ctx.variable(wgT, true);
                    Variable wuV = ctx.variable(wuT, true);
                    Variable wdV = ctx.variable(wdT, true);
                    Variable lmHeadV = ctx.variable(lmHeadT, true);

                    Variable x = new DifferentiableEmbedding(embV).forward(idxT); // [seq, embedDim]
                    Variable xNorm1 = new DifferentiableRMSNorm(norm1V, eps).forward(x);
                    Variable x3d = xNorm1.reshape(1, seq, embedDim);
                    Variable attnOut = DifferentiableAttention
                            .multiHeadAttention(x3d, x3d, x3d, wqV, wkV, wvV, woV, heads, null, true)
                            .reshape(seq, embedDim);
                    Variable h1 = x.add(attnOut);

                    Variable h1Norm = new DifferentiableRMSNorm(norm2V, eps).forward(h1);
                    Variable ffnOut = new DifferentiableSwiGLU(wgV, wuV, wdV).forward(h1Norm);
                    Variable h2 = h1.add(ffnOut);

                    Variable logits = h2.matmul(lmHeadV); // [seq, vocab]
                    Variable loss = AutogradLosses.crossEntropyWithLogits(logits, targetTokens);
                    float lossVal = loss.value().item();
                    assertTrue(Float.isFinite(lossVal), "Loss must be finite at step " + step + ", got " + lossVal);
                    if (step == 0) {
                        firstLoss = lossVal;
                    }
                    lastLoss = lossVal;

                    loss.backward();

                    sgdUpdate(emb, embV.grad().toFloatArray(), lr);
                    sgdUpdate(norm1, norm1V.grad().toFloatArray(), lr);
                    sgdUpdate(wq, wqV.grad().toFloatArray(), lr);
                    sgdUpdate(wk, wkV.grad().toFloatArray(), lr);
                    sgdUpdate(wv, wvV.grad().toFloatArray(), lr);
                    sgdUpdate(wo, woV.grad().toFloatArray(), lr);
                    sgdUpdate(norm2, norm2V.grad().toFloatArray(), lr);
                    sgdUpdate(wg, wgV.grad().toFloatArray(), lr);
                    sgdUpdate(wu, wuV.grad().toFloatArray(), lr);
                    sgdUpdate(wd, wdV.grad().toFloatArray(), lr);
                    sgdUpdate(lmHead, lmHeadV.grad().toFloatArray(), lr);
                } finally {
                    lmHeadT.release();
                    wdT.release();
                    wuT.release();
                    wgT.release();
                    norm2T.release();
                    woT.release();
                    wvT.release();
                    wkT.release();
                    wqT.release();
                    norm1T.release();
                    idxT.release();
                    embT.release();
                }
            }

            assertTrue(lastLoss < firstLoss * 0.5f,
                    "Expected substantial loss reduction over 12 SGD steps; first=" + firstLoss + ", last=" + lastLoss);
        }
    }

    private static void sgdUpdate(float[] param, float[] grad, float lr) {
        for (int i = 0; i < param.length; i++) {
            float g = grad[i];
            assertTrue(Float.isFinite(g), "Gradient must be finite at index " + i);
            param[i] -= lr * g;
        }
    }

    private static float[] init(Random rng, int size, float scale) {
        float[] out = new float[size];
        for (int i = 0; i < size; i++) {
            out[i] = (float) (rng.nextGaussian() * scale);
        }
        return out;
    }

    private static float[] ones(int size) {
        float[] out = new float[size];
        for (int i = 0; i < size; i++) {
            out[i] = 1.0f;
        }
        return out;
    }
}
