package tech.kayys.aljabr.sdk.linalg;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.linalg.Matrix;
import tech.kayys.aljabr.numerics.Tolerance;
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
    void delegatesLdltAndGeneralEigenToCanonicalImplementations() {
        LinearAlgebraCapability linearAlgebra = new DefaultLinearAlgebraCapability();
        // Symmetric indefinite: eigenvalues of [[0, 1], [1, 0]] are +1 and -1.
        Matrix indefinite = linearAlgebra.matrix(new double[][] {
                {0.0, 1.0},
                {1.0, 0.0}
        });
        var ldlt = linearAlgebra.ldlt(indefinite);
        assertEquals(1, ldlt.inertia().positive());
        assertEquals(1, ldlt.inertia().negative());
        assertEquals(5.0, linearAlgebra.ldlt(indefinite, Tolerance.relativeOnly(1.0e-12))
                .solve(linearAlgebra.vector(3.0, 5.0)).get(0), 1.0e-14);

        // A rotation generator has eigenvalues +/- i.
        Matrix rotation = linearAlgebra.matrix(new double[][] {
                {0.0, -1.0},
                {1.0, 0.0}
        });
        var eigen = linearAlgebra.eigen(rotation);
        assertTrue(eigen.hasComplexEigenvalues());
        assertEquals(1.0, eigen.eigenvalues().get(0).imaginary(), 1.0e-14);
        assertTrue(eigen.maxRelativeResidual(rotation) < 1.0e-14);
    }

    @Test
    void discoversCapabilityThroughServiceLoader() {
        AljabrSdk sdk = AljabrSdk.load(getClass().getClassLoader());

        assertEquals("linear-algebra", sdk.require(LinearAlgebraCapability.class).id());
    }
}
