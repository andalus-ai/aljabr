package tech.kayys.aljabr.autograd.nn;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.autograd.AutogradContext;
import tech.kayys.aljabr.autograd.Variable;
import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Independent finite-difference checks for multi-head attention with batch size two. */
class DifferentiableAttentionBatchedFiniteDifferenceTest {
    private static final int B = 2, S = 2, E = 4;
    private static final float EPS = 1.0e-3f, TOL = 1.0e-2f;

    @Test
    void batchTwoChecksInputsAndAllProjectionGradients() {
        float[] q = values(B*S*E, .17f), k = values(B*S*E, -.11f), v = values(B*S*E, .23f);
        float[] wq = values(E*E, .11f), wk = values(E*E, -.07f);
        float[] wv = values(E*E, .05f), wo = values(E*E, -.03f);
        float[][] p = {q,k,v,wq,wk,wv,wo};
        float[][] dirs = new float[7][];
        for (int i=0;i<7;i++) dirs[i]=direction(p[i].length, (i%2==0?.13f:-.09f));

        try (CpuBackend backend = new CpuBackend()) {
            Tensor[] t = {
                TensorFactory.of(q,backend,B,S,E), TensorFactory.of(k,backend,B,S,E),
                TensorFactory.of(v,backend,B,S,E), TensorFactory.of(wq,backend,E,E),
                TensorFactory.of(wk,backend,E,E), TensorFactory.of(wv,backend,E,E),
                TensorFactory.of(wo,backend,E,E)
            };
            try (AutogradContext context = new AutogradContext()) {
                Variable[] x = new Variable[7];
                for (int i=0;i<7;i++) x[i]=context.variable(t[i],true);
                Variable out = DifferentiableAttention.multiHeadAttention(
                    x[0],x[1],x[2],x[3],x[4],x[5],x[6],2,null,false);
                out.mul(out).sum().backward();

                for (int target=0;target<7;target++) {
                    float analytic=dot(x[target].grad().toFloatArray(),dirs[target]);
                    float[][] plus=p.clone(), minus=p.clone();
                    plus[target]=perturb(p[target],dirs[target],EPS);
                    minus[target]=perturb(p[target],dirs[target],-EPS);
                    float numeric=(loss(backend,plus)-loss(backend,minus))/(2*EPS);
                    assertEquals(numeric,analytic,TOL,"batched gradient "+target);
                    for(float g:x[target].grad().toFloatArray()) assertTrue(Float.isFinite(g));
                }
            } finally {
                for(int i=t.length-1;i>=0;i--) t[i].release();
            }
        }
    }

    private static float loss(CpuBackend backend,float[][] p) {
        Tensor[] t = {
            TensorFactory.of(p[0],backend,B,S,E),TensorFactory.of(p[1],backend,B,S,E),
            TensorFactory.of(p[2],backend,B,S,E),TensorFactory.of(p[3],backend,E,E),
            TensorFactory.of(p[4],backend,E,E),TensorFactory.of(p[5],backend,E,E),
            TensorFactory.of(p[6],backend,E,E)
        };
        try (AutogradContext c=new AutogradContext()) {
            Variable out=DifferentiableAttention.multiHeadAttention(
                c.variable(t[0],false),c.variable(t[1],false),c.variable(t[2],false),
                c.variable(t[3],false),c.variable(t[4],false),c.variable(t[5],false),
                c.variable(t[6],false),2,null,false);
            return out.mul(out).sum().value().toFloatArray()[0];
        } finally {
            for(int i=t.length-1;i>=0;i--) t[i].release();
        }
    }

    private static float[] values(int n,float offset) {
        float[] a=new float[n];
        for(int i=0;i<n;i++) a[i]=offset+(((i*7)%13)-6)*.035f;
        return a;
    }
    private static float[] direction(int n,float scale) {
        float[] a=new float[n];
        for(int i=0;i<n;i++) a[i]=scale*(((i*5)%9-4)*.1f);
        return a;
    }
    private static float[] perturb(float[] a,float[] d,float s) {
        float[] r=new float[a.length];
        for(int i=0;i<a.length;i++) r[i]=a[i]+s*d[i];
        return r;
    }
    private static float dot(float[] a,float[] b) {
        float s=0;
        for(int i=0;i<a.length;i++) s+=a[i]*b[i];
        return s;
    }
}
