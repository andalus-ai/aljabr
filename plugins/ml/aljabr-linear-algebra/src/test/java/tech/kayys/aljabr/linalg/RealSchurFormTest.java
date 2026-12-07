package tech.kayys.aljabr.linalg;

import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class RealSchurFormTest {

    @Test
    void extractsRealEigenvaluesFromOneByOneBlocks() {
        Matrix t = Matrix.of(new double[][]{
                {4.0, 2.0, -1.0},
                {0.0, -3.0, 5.0},
                {0.0, 0.0, 0.5}
        });

        RealSchurForm form = RealSchurForm.of(t, Matrix.identity(3));

        assertEquals(List.of(Eigenvalue.real(4.0), Eigenvalue.real(-3.0),
                Eigenvalue.real(0.5)), form.eigenvalues());
        assertEquals(0.0, form.residualNorm(t));
        assertEquals(0.0, form.orthogonalityError());
    }

    @Test
    void extractsComplexConjugatePairFromTwoByTwoBlock() {
        Matrix t = Matrix.of(new double[][]{
                {2.0, -4.0},
                {1.0, 2.0}
        });

        List<Eigenvalue> values = RealSchurForm.of(t, Matrix.identity(2)).eigenvalues();

        assertEquals(2, values.size());
        assertEquals(2.0, values.get(0).real(), 1.0e-14);
        assertEquals(2.0, values.get(1).real(), 1.0e-14);
        assertEquals(2.0, values.get(0).imaginary(), 1.0e-14);
        assertEquals(-2.0, values.get(1).imaginary(), 1.0e-14);
    }

    @Test
    void extractsDistinctRealRootsWithoutCatastrophicCancellation() {
        Matrix t = Matrix.of(new double[][]{
                {1.0e16, 1.0e16},
                {1.0e-16, 1.0}
        });

        List<Eigenvalue> values = RealSchurForm.of(t, Matrix.identity(2)).eigenvalues();

        assertEquals(1.0e16, values.get(0).real(), 2.0);
        assertEquals(1.0, values.get(1).real(), 1.0e-14);
        assertEquals(0.0, values.get(1).imaginary());
        assertEquals(0.0, values.get(1).imaginary());
    }

    @Test
    void handlesZeroAndLargeFiniteBlocks() {
        Matrix zero = Matrix.of(new double[][]{{0.0, 0.0}, {0.0, 0.0}});
        assertEquals(List.of(Eigenvalue.real(0.0), Eigenvalue.real(0.0)),
                RealSchurForm.of(zero, Matrix.identity(2)).eigenvalues());

        Matrix large = Matrix.of(new double[][]{
                {1.0e308, -1.0e308},
                {1.0e308, 1.0e308}
        });
        List<Eigenvalue> values = RealSchurForm.of(large, Matrix.identity(2)).eigenvalues();
        assertTrue(Double.isFinite(values.get(0).real()));
        assertTrue(Double.isFinite(values.get(0).imaginary()));
        assertEquals(values.get(0).real(), values.get(1).real());
        assertEquals(-values.get(0).imaginary(), values.get(1).imaginary());
    }

    @Test
    void validatesSquareShapeAndQuasiTriangularStructure() {
        assertThrows(IllegalArgumentException.class, () ->
                RealSchurForm.of(Matrix.of(new double[][]{{1.0, 2.0}}), Matrix.identity(1)));
        assertThrows(IllegalArgumentException.class, () ->
                RealSchurForm.of(Matrix.identity(2), Matrix.identity(1)));
        assertThrows(IllegalArgumentException.class, () ->
                RealSchurForm.of(Matrix.of(new double[][]{
                        {1.0, 0.0, 0.0},
                        {0.0, 1.0, 0.0},
                        {1.0, 0.0, 1.0}
                }), Matrix.identity(3)));
        assertThrows(IllegalArgumentException.class, () ->
                RealSchurForm.of(Matrix.of(new double[][]{
                        {1.0, 0.0, 0.0},
                        {1.0, 1.0, 0.0},
                        {0.0, 1.0, 1.0}
                }), Matrix.identity(3)));
    }

    @Test
    void relativeResidualIsScaleIndependent() {
        double cosine = Math.cos(0.37);
        double sine = Math.sin(0.37);
        Matrix q = Matrix.of(new double[][]{
                {cosine, -sine},
                {sine, cosine}
        });
        Matrix baseSchur = Matrix.of(new double[][]{
                {3.0, 2.0},
                {0.0, 1.0}
        });

        for (double scale : new double[]{1.0e-100, 1.0, 1.0e100}) {
            Matrix scaledSchur = baseSchur.scale(scale);
            Matrix original = q.multiply(scaledSchur).multiply(q.transpose());
            RealSchurForm form = RealSchurForm.of(scaledSchur, q);

            assertTrue(form.relativeResidualNorm(original) < 1.0e-14,
                    "relative residual should remain small at scale " + scale);
        }
    }

    @Test
    void relativeResidualHandlesZeroMatrixAndRejectsShapeMismatch() {
        RealSchurForm zeroForm = RealSchurForm.of(
                Matrix.of(new double[][]{{0.0, 0.0}, {0.0, 0.0}}),
                Matrix.identity(2));

        assertEquals(0.0, zeroForm.relativeResidualNorm(
                Matrix.of(new double[][]{{0.0, 0.0}, {0.0, 0.0}})));
        assertThrows(IllegalArgumentException.class,
                () -> zeroForm.relativeResidualNorm(Matrix.identity(1)));
    }

    @Test
    void reconstructsWithOrthogonalSimilarityFactor() {
        Matrix q = Matrix.of(new double[][]{
                {0.0, -1.0, 0.0},
                {1.0, 0.0, 0.0},
                {0.0, 0.0, 1.0}
        });
        Matrix t = Matrix.of(new double[][]{
                {3.0, 2.0, 1.0},
                {0.0, 1.0, -2.0},
                {0.0, 0.0, -4.0}
        });
        Matrix original = q.multiply(t).multiply(q.transpose());

        RealSchurForm form = RealSchurForm.of(t, q);

        assertTrue(form.residualNorm(original) < 1.0e-12);
        assertTrue(form.orthogonalityError() < 1.0e-12);
    }
}
