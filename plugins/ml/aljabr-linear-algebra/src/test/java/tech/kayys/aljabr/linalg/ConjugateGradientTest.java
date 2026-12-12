package tech.kayys.aljabr.linalg;

import static org.junit.jupiter.api.Assertions.*;

import java.util.Arrays;
import java.util.Random;
import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.linalg.KrylovResult.Termination;

/** Conjugate gradients, checked against Cholesky, a closed-form Poisson solution and failure modes. */
class ConjugateGradientTest {

    private static Matrix randomSpd(int n, Random random) {
        double[][] b = new double[n][n];
        for (double[] row : b) for (int j = 0; j < n; j++) row[j] = random.nextGaussian();
        Matrix m = Matrix.of(b);
        return m.transpose().multiply(m).add(Matrix.identity(n).scale(n));
    }

    private static Vector randomVector(int n, Random random) {
        double[] v = new double[n];
        for (int i = 0; i < n; i++) v[i] = random.nextGaussian();
        return Vector.of(v);
    }

    /** Matrix-free 1-D Poisson operator tridiag(-1, 2, -1) with Dirichlet ends. */
    private static LinearOperator poisson(int n) {
        return new LinearOperator() {
            @Override public int rows() { return n; }
            @Override public int columns() { return n; }
            @Override public Vector apply(Vector v) {
                double[] y = new double[n];
                for (int i = 0; i < n; i++) {
                    double value = 2.0 * v.get(i);
                    if (i > 0) value -= v.get(i - 1);
                    if (i < n - 1) value -= v.get(i + 1);
                    y[i] = value;
                }
                return Vector.of(y);
            }
        };
    }

    @Test
    void randomSpdSystemsMatchTheCholeskySolution() {
        Random random = new Random(41);
        for (int n = 1; n <= 30; n++) {
            Matrix a = randomSpd(n, random);
            Vector b = randomVector(n, random);

            KrylovResult result = ConjugateGradient.solve(LinearOperator.of(a), b);
            Vector reference = CholeskyDecomposition.factor(a).solve(b);

            assertTrue(result.converged(), "n=" + n + " " + result.termination());
            assertEquals(Termination.CONVERGED, result.termination());
            assertTrue(result.solution().subtract(reference).norm2() <= 1.0e-8 * reference.norm2() + 1.0e-12, "n=" + n);
            assertTrue(result.relativeResidualNorm() <= 1.0e-10);
        }
    }

    @Test
    void matrixFreePoissonSolutionMatchesTheClosedForm() {
        int n = 100;
        double[] ones = new double[n];
        Arrays.fill(ones, 1.0);

        KrylovResult result = ConjugateGradient.solve(poisson(n), Vector.of(ones), new KrylovOptions(1000, 1.0e-12, 0.0));

        assertTrue(result.converged());
        // For b = 1 the exact solution of -x[i-1] + 2x[i] - x[i+1] = 1 is x_i = i(n+1-i)/2 (1-based).
        for (int i = 0; i < n; i++)
            assertEquals((i + 1) * (n - i) / 2.0, result.solution().get(i), 1.0e-9, "component " + i);
    }

    @Test
    void jacobiPreconditioningFixesBadScalingAndCutsIterations() {
        Random random = new Random(5);
        int n = 40;
        Matrix s = randomSpd(n, random);
        double[] scaling = new double[n];
        for (int i = 0; i < n; i++) scaling[i] = Math.pow(10.0, 3.0 * i / (n - 1));
        Matrix d = Matrix.diagonal(scaling);
        Matrix a = d.multiply(s).multiply(d);
        a = a.add(a.transpose()).scale(0.5);
        double[] ones = new double[n];
        Arrays.fill(ones, 1.0);
        Vector b = Vector.of(ones);
        KrylovOptions options = new KrylovOptions(2000, 1.0e-10, 0.0);

        KrylovResult plain = ConjugateGradient.solve(LinearOperator.of(a), b, options);
        KrylovResult preconditioned = ConjugateGradient.solve(
                LinearOperator.of(a), b, null, LinearOperator.jacobiPreconditioner(a), options);

        assertTrue(plain.converged());
        assertTrue(preconditioned.converged());
        assertTrue(preconditioned.iterations() * 3 < plain.iterations(),
                "preconditioned " + preconditioned.iterations() + " vs plain " + plain.iterations());
        Vector reference = CholeskyDecomposition.factor(a).solve(b);
        assertTrue(preconditioned.solution().subtract(reference).norm2() <= 1.0e-4 * reference.norm2());
    }

    @Test
    void zeroRightHandSideConvergesImmediatelyToZero() {
        KrylovResult result = ConjugateGradient.solve(LinearOperator.of(Matrix.identity(3)), Vector.of(0.0, 0.0, 0.0));

        assertTrue(result.converged());
        assertEquals(0, result.iterations());
        assertEquals(0.0, result.solution().norm2());
        assertEquals(0.0, result.relativeResidualNorm());
    }

    @Test
    void anExactInitialGuessNeedsNoIterationsAndAWarmStartDoesNotHurt() {
        Random random = new Random(42);
        Matrix a = randomSpd(12, random);
        Vector exact = randomVector(12, random);
        Vector b = a.multiply(exact);
        LinearOperator operator = LinearOperator.of(a);
        KrylovOptions options = new KrylovOptions(500, 1.0e-10, 0.0);

        KrylovResult atSolution = ConjugateGradient.solve(operator, b, exact, null, options);
        KrylovResult cold = ConjugateGradient.solve(operator, b, null, null, options);
        KrylovResult warm = ConjugateGradient.solve(operator, b, exact.scale(0.999), null, options);

        assertEquals(0, atSolution.iterations());
        assertTrue(atSolution.converged());
        assertTrue(warm.converged());
        assertTrue(warm.iterations() <= cold.iterations());
    }

    @Test
    void indefiniteOperatorsReportBreakdownInsteadOfAWrongAnswer() {
        // p = b = (1, 1): curvature 1 - 1 = 0 for diag(1, -1) and 1 - 2 < 0 for diag(1, -2).
        for (Matrix indefinite : new Matrix[]{Matrix.diagonal(1.0, -1.0), Matrix.diagonal(1.0, -2.0)}) {
            KrylovResult result = ConjugateGradient.solve(LinearOperator.of(indefinite), Vector.of(1.0, 1.0));

            assertEquals(Termination.BREAKDOWN, result.termination());
            assertFalse(result.converged());
        }
    }

    @Test
    void negativeDefinitePreconditionersAreRejectedAsBreakdown() {
        LinearOperator negative = LinearOperator.of(Matrix.identity(3).scale(-1.0));

        KrylovResult result = ConjugateGradient.solve(LinearOperator.of(Matrix.identity(3)),
                Vector.of(1.0, 2.0, 3.0), null, negative, KrylovOptions.forSize(3));

        assertEquals(Termination.BREAKDOWN, result.termination());
    }

    @Test
    void theIterationLimitIsReportedWithTheTrueResidual() {
        int n = 100;
        double[] ones = new double[n];
        Arrays.fill(ones, 1.0);
        LinearOperator operator = poisson(n);
        Vector b = Vector.of(ones);

        KrylovResult result = ConjugateGradient.solve(operator, b, new KrylovOptions(3, 1.0e-14, 0.0));

        assertEquals(Termination.MAX_ITERATIONS, result.termination());
        assertEquals(3, result.iterations());
        Vector residual = b.subtract(operator.apply(result.solution()));
        assertEquals(residual.norm2(), result.residualNorm(), 1.0e-12 * b.norm2());
        assertTrue(result.residualNorm() > 1.0e-14 * b.norm2());
    }

    @Test
    void convergedImpliesTheTrueResidualMeetsTheToleranceOnIllConditionedSystems() {
        Random random = new Random(43);
        for (int trial = 0; trial < 12; trial++) {
            int n = 20;
            Matrix s = randomSpd(n, random);
            double[] scaling = new double[n];
            for (int i = 0; i < n; i++) scaling[i] = Math.pow(10.0, 4.0 * random.nextDouble());
            Matrix d = Matrix.diagonal(scaling);
            Matrix a = d.multiply(s).multiply(d);
            a = a.add(a.transpose()).scale(0.5);
            Vector b = randomVector(n, random);
            KrylovOptions options = new KrylovOptions(400, 1.0e-13, 0.0);

            KrylovResult result = ConjugateGradient.solve(LinearOperator.of(a), b, options);

            double trueResidual = b.subtract(a.multiply(result.solution())).norm2();
            assertEquals(trueResidual, result.residualNorm(), 1.0e-9 * b.norm2() + 1.0e-12 * trueResidual);
            if (result.converged()) assertTrue(trueResidual <= 1.0e-13 * b.norm2() * 1.0000001, "trial " + trial);
        }
    }

    @Test
    void absoluteToleranceAloneIsHonoured() {
        Matrix a = Matrix.diagonal(2.0, 4.0);

        KrylovResult result = ConjugateGradient.solve(LinearOperator.of(a), Vector.of(1.0e6, 1.0e6),
                new KrylovOptions(50, 0.0, 1.0e-6));

        assertTrue(result.converged());
        assertTrue(result.residualNorm() <= 1.0e-6);
    }

    @Test
    void theSolveIsDeterministic() {
        Matrix a = randomSpd(15, new Random(44));
        Vector b = randomVector(15, new Random(45));

        KrylovResult first = ConjugateGradient.solve(LinearOperator.of(a), b);
        KrylovResult second = ConjugateGradient.solve(LinearOperator.of(a), b);

        assertArrayEquals(first.solution().toArray(), second.solution().toArray());
        assertEquals(first.iterations(), second.iterations());
    }

    @Test
    void invalidArgumentsAndOperatorContractViolationsAreRejected() {
        LinearOperator identity = LinearOperator.identity(3);
        LinearOperator rectangular = LinearOperator.of(Matrix.of(new double[][]{{1, 2, 3}, {4, 5, 6}}));
        LinearOperator wrongSize = new LinearOperator() {
            @Override public int rows() { return 3; }
            @Override public int columns() { return 3; }
            @Override public Vector apply(Vector x) { return Vector.of(1.0, 2.0); }
        };

        assertThrows(NullPointerException.class, () -> ConjugateGradient.solve(null, Vector.of(1.0)));
        assertThrows(NullPointerException.class, () -> ConjugateGradient.solve(identity, null));
        assertThrows(IllegalArgumentException.class, () -> ConjugateGradient.solve(rectangular, Vector.of(1.0, 2.0)));
        assertThrows(IllegalArgumentException.class, () -> ConjugateGradient.solve(identity, Vector.of(1.0, 2.0)));
        assertThrows(IllegalArgumentException.class, () -> ConjugateGradient.solve(identity, Vector.of(1.0, 2.0, 3.0),
                Vector.of(1.0), null, KrylovOptions.forSize(3)));
        assertThrows(IllegalArgumentException.class, () -> ConjugateGradient.solve(identity, Vector.of(1.0, 2.0, 3.0),
                null, LinearOperator.identity(2), KrylovOptions.forSize(3)));
        assertThrows(IllegalStateException.class, () -> ConjugateGradient.solve(wrongSize, Vector.of(1.0, 2.0, 3.0)));
    }
}
