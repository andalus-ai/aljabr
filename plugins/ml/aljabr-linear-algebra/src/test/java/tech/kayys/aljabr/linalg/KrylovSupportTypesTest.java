package tech.kayys.aljabr.linalg;

import static org.junit.jupiter.api.Assertions.*;

import org.junit.jupiter.api.Test;

class KrylovSupportTypesTest {

    @Test
    void optionsValidateTheirComponentsAndProvideSizeAwareDefaults() {
        assertThrows(IllegalArgumentException.class, () -> new KrylovOptions(0, 1.0e-8, 0.0));
        assertThrows(IllegalArgumentException.class, () -> new KrylovOptions(10, -1.0, 0.0));
        assertThrows(IllegalArgumentException.class, () -> new KrylovOptions(10, 1.0e-8, Double.NaN));
        assertThrows(IllegalArgumentException.class, () -> new KrylovOptions(10, 0.0, 0.0));
        assertThrows(IllegalArgumentException.class, () -> new KrylovOptions(10, Double.POSITIVE_INFINITY, 0.0));
        assertThrows(IllegalArgumentException.class, () -> KrylovOptions.forSize(0));

        assertEquals(100, KrylovOptions.forSize(5).maxIterations());
        assertEquals(1000, KrylovOptions.forSize(100).maxIterations());
        assertEquals(1.0e-10, KrylovOptions.forSize(5).relativeTolerance());
    }

    @Test
    void resultValidatesItsComponentsAndReportsConvergence() {
        KrylovResult converged = new KrylovResult(Vector.of(1.0), 3, KrylovResult.Termination.CONVERGED, 1.0e-12, 1.0e-12);
        KrylovResult stopped = new KrylovResult(Vector.of(1.0), 3, KrylovResult.Termination.MAX_ITERATIONS, 1.0, 1.0);

        assertTrue(converged.converged());
        assertFalse(stopped.converged());
        assertThrows(NullPointerException.class, () -> new KrylovResult(null, 0, KrylovResult.Termination.CONVERGED, 0.0, 0.0));
        assertThrows(IllegalArgumentException.class,
                () -> new KrylovResult(Vector.of(1.0), -1, KrylovResult.Termination.CONVERGED, 0.0, 0.0));
        assertThrows(IllegalArgumentException.class,
                () -> new KrylovResult(Vector.of(1.0), 0, KrylovResult.Termination.CONVERGED, Double.NaN, 0.0));
    }

    @Test
    void linearOperatorFactoriesApplyTheirDefinitionsAndValidateInput() {
        Matrix a = Matrix.of(new double[][]{{2, 0}, {1, 4}});
        Vector x = Vector.of(3.0, 5.0);

        assertArrayEquals(new double[]{6.0, 23.0}, LinearOperator.of(a).apply(x).toArray());
        assertArrayEquals(new double[]{3.0, 5.0}, LinearOperator.identity(2).apply(x).toArray());
        assertArrayEquals(new double[]{1.5, 1.25}, LinearOperator.jacobiPreconditioner(a).apply(x).toArray());
        assertEquals(2, LinearOperator.of(a).rows());
        assertEquals(2, LinearOperator.of(a).columns());

        assertThrows(NullPointerException.class, () -> LinearOperator.of(null));
        assertThrows(IllegalArgumentException.class, () -> LinearOperator.identity(0));
        assertThrows(IllegalArgumentException.class, () -> LinearOperator.identity(3).apply(x));
        assertThrows(IllegalArgumentException.class,
                () -> LinearOperator.jacobiPreconditioner(Matrix.of(new double[][]{{1, 2}, {3, 0}})));
        assertThrows(IllegalArgumentException.class,
                () -> LinearOperator.jacobiPreconditioner(Matrix.of(new double[][]{{1, 2, 3}, {4, 5, 6}})));
    }
}
