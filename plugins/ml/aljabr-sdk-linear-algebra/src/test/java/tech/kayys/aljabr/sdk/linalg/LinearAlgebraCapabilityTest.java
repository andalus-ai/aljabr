package tech.kayys.aljabr.sdk.linalg;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.linalg.Matrix;
import tech.kayys.aljabr.sdk.AljabrSdk;

class LinearAlgebraCapabilityTest {
    @Test
    void delegatesFactorizationsToCanonicalImplementations() {
        LinearAlgebraCapability linearAlgebra = new DefaultLinearAlgebraCapability();
        Matrix matrix = linearAlgebra.matrix(new double[][] {
                {4.0, 1.0},
                {1.0, 3.0}
        });

        var cholesky = linearAlgebra.cholesky(matrix);
        Matrix reconstructed = cholesky.lower().multiply(cholesky.lower().transpose());
        assertEquals(matrix.get(0, 0), reconstructed.get(0, 0), 1.0e-10);
        assertEquals(matrix.get(1, 1), reconstructed.get(1, 1), 1.0e-10);

        var svd = linearAlgebra.svd(matrix);
        assertTrue(svd.isFullRank());
        assertTrue(svd.conditionNumber() >= 1.0);

        var qr = linearAlgebra.qr(matrix);
        assertEquals(2, qr.r().rows());
    }

    @Test
    void discoversCapabilityThroughServiceLoader() {
        AljabrSdk sdk = AljabrSdk.load(getClass().getClassLoader());

        assertEquals("linear-algebra", sdk.require(LinearAlgebraCapability.class).id());
    }
}
