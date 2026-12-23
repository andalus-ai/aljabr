package tech.kayys.aljabr.linalg;

import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.testing.numerics.ReferenceMatrixOperations;

/**
 * Checks decomposition invariants using residuals rather than comparing
 * implementation-specific factor signs or singular-vector orientations.
 */
class DecompositionInvariantValidationTest {

    @Test
    void svdReconstructsTallAndWideMatricesWithOrthogonalThinFactors() {
        assertSvdInvariants(Matrix.of(new double[][] {
                { 3.0, -1.0 }, { 2.0, 4.0 }, { -2.0, 5.0 }, { 1.0, 0.5 }
        }));
        assertSvdInvariants(Matrix.of(new double[][] {
                { 1.0, 2.0, -1.0, 0.5 }, { 3.0, -2.0, 4.0, 1.0 }
        }));
    }

    @Test
    void svdPreservesRankDeficientStructureAndNonnegativeOrderedSpectrum() {
        Matrix matrix = Matrix.of(new double[][] {
                { 1.0, 2.0, 3.0 },
                { 2.0, 4.0, 6.0 },
                { -1.0, -2.0, -3.0 }
        });
        SingularValueDecomposition svd = SingularValueDecomposition.factor(matrix);
        double[] singular = svd.singularValues();

        assertTrue(svd.rank() == 1, "rank-deficient matrix should have numerical rank one");
        for (int i = 0; i < singular.length; i++) {
            assertTrue(Double.isFinite(singular[i]) && singular[i] >= 0.0,
                    "singular values must be finite and nonnegative");
            if (i > 0) {
                assertTrue(singular[i - 1] >= singular[i],
                        "singular values must be sorted in descending order");
            }
        }
        assertSvdInvariants(matrix);
    }

    @Test
    void choleskyReconstructionAndSolveHaveSmallIndependentResiduals() {
        Matrix matrix = Matrix.of(new double[][] {
                { 6.0, 2.0, 1.0 },
                { 2.0, 5.0, 2.0 },
                { 1.0, 2.0, 4.0 }
        });
        Matrix rhs = Matrix.of(new double[][] {
                { 1.0, -2.0 }, { 3.0, 0.5 }, { -1.0, 4.0 }
        });
        CholeskyDecomposition decomposition = CholeskyDecomposition.factor(matrix);

        assertTrue(ReferenceMatrixOperations.normalizedResidual(
                matrix.toArray(), decomposition.reconstruct().toArray()) < 1.0e-13,
                "Cholesky reconstruction residual");

        Matrix solution = decomposition.solve(rhs);
        Matrix reconstructedRhs = matrix.multiply(solution);
        assertTrue(ReferenceMatrixOperations.normalizedResidual(
                rhs.toArray(), reconstructedRhs.toArray()) < 1.0e-13,
                "Cholesky solve residual");
    }

    private static void assertSvdInvariants(Matrix matrix) {
        SingularValueDecomposition svd = SingularValueDecomposition.factor(matrix);
        double[] singular = svd.singularValues();
        double[][] diagonal = new double[singular.length][singular.length];
        for (int i = 0; i < singular.length; i++) {
            diagonal[i][i] = singular[i];
        }
        Matrix reconstructed = svd.u().multiply(Matrix.of(diagonal)).multiply(svd.v().transpose());
        Matrix leftGram = svd.u().transpose().multiply(svd.u());
        Matrix rightGram = svd.v().transpose().multiply(svd.v());

        assertTrue(ReferenceMatrixOperations.normalizedResidual(
                matrix.toArray(), reconstructed.toArray()) < 1.0e-12,
                "SVD reconstruction residual");
        assertTrue(ReferenceMatrixOperations.normalizedResidual(
                Matrix.identity(singular.length).toArray(), leftGram.toArray()) < 1.0e-12,
                "left singular-vector orthogonality residual");
        assertTrue(ReferenceMatrixOperations.normalizedResidual(
                Matrix.identity(singular.length).toArray(), rightGram.toArray()) < 1.0e-12,
                "right singular-vector orthogonality residual");
    }
}
