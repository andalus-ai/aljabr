package tech.kayys.aljabr.linalg;

import static org.junit.jupiter.api.Assertions.*;

import java.util.Random;
import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.linalg.KrylovResult.Termination;

/** Restarted GMRES checked against LU, analytic stagnation/breakdown cases and invariant subspaces. */
class GmresTest {

    /** Non-symmetric, strictly diagonally dominant (hence nonsingular and well conditioned). */
    private static Matrix randomDominant(int n, Random random) {
        double[][] a = new double[n][n];
        for (int i = 0; i < n; i++) {
            double off = 0.0;
            for (int j = 0; j < n; j++) {
                a[i][j] = random.nextGaussian();
                if (i != j) off += Math.abs(a[i][j]);
            }
            a[i][i] = (random.nextBoolean() ? 1.0 : -1.0) * (off + 1.0 + random.nextDouble());
        }
        return Matrix.of(a);
    }

    private static Vector randomVector(int n, Random random) {
        double[] v = new double[n];
        for (int i = 0; i < n; i++) v[i] = random.nextGaussian();
        return Vector.of(v);
    }

    @Test
    void nonSymmetricSystemsMatchLu() {
        Random random = new Random(51);
        for (int n = 1; n <= 30; n++) {
            Matrix a = randomDominant(n, random);
            Vector b = randomVector(n, random);

            KrylovResult result = Gmres.solve(LinearOperator.of(a), b);
            Vector reference = LUDecomposition.factor(a).solve(b);

            assertTrue(result.converged(), "n=" + n + " " + result.termination());
            assertTrue(result.solution().subtract(reference).norm2() <= 1.0e-8 * reference.norm2() + 1.0e-12, "n=" + n);
            assertEquals(b.subtract(a.multiply(result.solution())).norm2(), result.residualNorm(),
                    1.0e-9 * b.norm2() + 1.0e-12);
        }
    }

    @Test
    void fullGmresIsExactWithinAtMostNIterations() {
        Random random = new Random(52);
        int n = 12;
        Matrix a = randomDominant(n, random);
        Vector b = randomVector(n, random);

        KrylovResult result = Gmres.solve(LinearOperator.of(a), b, new KrylovOptions(n, 1.0e-12, 0.0), n);

        assertTrue(result.converged());
        assertTrue(result.iterations() <= n);
    }

    @Test
    void smallRestartStillConvergesOnAWellConditionedSystemAndNeedsMoreWork() {
        Random random = new Random(53);
        int n = 25;
        Matrix a = randomDominant(n, random);
        Vector b = randomVector(n, random);
        KrylovOptions options = new KrylovOptions(2000, 1.0e-10, 0.0);

        KrylovResult restarted = Gmres.solve(LinearOperator.of(a), b, options, 4);
        KrylovResult full = Gmres.solve(LinearOperator.of(a), b, options, n);

        assertTrue(restarted.converged());
        assertTrue(full.converged());
        assertTrue(restarted.solution().subtract(full.solution()).norm2() <= 1.0e-7 * full.solution().norm2());
    }

    @Test
    void gmresOfOneStagnatesExactlyOnASkewMatrixWhileGmresOfTwoSolvesIt() {
        // r0 = (1, 0) and A*r0 = (0, -1) are orthogonal, so a one-dimensional
        // minimal-residual step makes no progress at all.
        LinearOperator skew = LinearOperator.of(Matrix.of(new double[][]{{0, 1}, {-1, 0}}));
        Vector b = Vector.of(1.0, 0.0);
        KrylovOptions options = new KrylovOptions(50, 1.0e-10, 0.0);

        KrylovResult stagnated = Gmres.solve(skew, b, options, 1);
        KrylovResult solved = Gmres.solve(skew, b, options, 2);

        assertEquals(Termination.MAX_ITERATIONS, stagnated.termination());
        assertEquals(0.0, stagnated.solution().norm2());
        assertEquals(1.0, stagnated.residualNorm(), 1.0e-15);
        assertTrue(solved.converged());
        assertEquals(2, solved.iterations());
        assertEquals(0.0, solved.solution().get(0), 1.0e-14);
        assertEquals(1.0, solved.solution().get(1), 1.0e-14);
    }

    @Test
    void anInvariantKrylovSubspaceConvergesInOneIteration() {
        // b is an eigenvector of A, so the Krylov subspace has dimension one ("lucky breakdown").
        KrylovResult result = Gmres.solve(LinearOperator.of(Matrix.diagonal(1.0, 2.0, 3.0, 4.0)),
                Vector.of(0.0, 1.0, 0.0, 0.0));

        assertTrue(result.converged());
        assertEquals(1, result.iterations());
        assertEquals(0.5, result.solution().get(1), 1.0e-15);
    }

    @Test
    void singularConsistentSystemsAreSolvedAndInconsistentOnesReportBreakdown() {
        LinearOperator singular = LinearOperator.of(Matrix.of(new double[][]{{1, 0}, {0, 0}}));

        KrylovResult consistent = Gmres.solve(singular, Vector.of(1.0, 0.0));
        KrylovResult inconsistent = Gmres.solve(singular, Vector.of(1.0, 1.0));

        assertTrue(consistent.converged());
        assertEquals(1.0, consistent.solution().get(0), 1.0e-14);
        assertEquals(Termination.BREAKDOWN, inconsistent.termination());
        assertFalse(inconsistent.converged());
        assertEquals(Math.sqrt(2.0), inconsistent.residualNorm(), 1.0e-14);
    }

    @Test
    void rightPreconditioningHandlesBadRowScalingOnANonSymmetricSystem() {
        Random random = new Random(54);
        int n = 30;
        Matrix base = randomDominant(n, random);
        double[] scaling = new double[n];
        for (int i = 0; i < n; i++) scaling[i] = Math.pow(10.0, 3.0 * i / (n - 1));
        Matrix a = Matrix.diagonal(scaling).multiply(base);
        Vector b = randomVector(n, random);
        KrylovOptions options = new KrylovOptions(3000, 1.0e-10, 0.0);
        LinearOperator operator = LinearOperator.of(a);

        KrylovResult plain = Gmres.solve(operator, b, options, 10);
        KrylovResult preconditioned = Gmres.solve(operator, b, null, LinearOperator.jacobiPreconditioner(a), options, 10);

        assertTrue(preconditioned.converged());
        Vector reference = LUDecomposition.factor(a).solve(b);
        assertTrue(preconditioned.solution().subtract(reference).norm2() <= 1.0e-6 * reference.norm2());
        assertTrue(!plain.converged() || preconditioned.iterations() < plain.iterations());
        // Right preconditioning minimizes the true residual, so the reported value is the true one.
        assertEquals(b.subtract(a.multiply(preconditioned.solution())).norm2(), preconditioned.residualNorm(),
                1.0e-9 * b.norm2());
    }

    @Test
    void zeroRightHandSideExactGuessAndIterationLimitBehaveAsDocumented() {
        Matrix a = randomDominant(8, new Random(55));
        LinearOperator operator = LinearOperator.of(a);
        Vector exact = randomVector(8, new Random(56));
        Vector b = a.multiply(exact);

        KrylovResult zero = Gmres.solve(operator, Vector.of(new double[8]));
        KrylovResult atSolution = Gmres.solve(operator, b, exact, null, KrylovOptions.forSize(8), 8);
        KrylovResult limited = Gmres.solve(operator, b, new KrylovOptions(1, 1.0e-14, 0.0), 8);

        assertTrue(zero.converged());
        assertEquals(0, zero.iterations());
        assertEquals(0, atSolution.iterations());
        assertTrue(atSolution.converged());
        assertEquals(Termination.MAX_ITERATIONS, limited.termination());
        assertEquals(1, limited.iterations());
    }

    @Test
    void aRestartLargerThanTheSystemIsClippedToTheSystemOrder() {
        Matrix a = randomDominant(5, new Random(57));
        Vector b = randomVector(5, new Random(58));

        // Unclipped, this would try to allocate (restart + 1) x restart storage and overflow.
        KrylovResult clipped = Gmres.solve(LinearOperator.of(a), b, new KrylovOptions(100, 1.0e-12, 0.0), Integer.MAX_VALUE);

        assertTrue(clipped.converged());
        assertTrue(clipped.iterations() <= 5);
    }

    @Test
    void theSolveIsDeterministic() {
        Matrix a = randomDominant(15, new Random(59));
        Vector b = randomVector(15, new Random(60));

        KrylovResult first = Gmres.solve(LinearOperator.of(a), b);
        KrylovResult second = Gmres.solve(LinearOperator.of(a), b);

        assertArrayEquals(first.solution().toArray(), second.solution().toArray());
        assertEquals(first.iterations(), second.iterations());
    }

    @Test
    void invalidArgumentsAreRejected() {
        LinearOperator identity = LinearOperator.identity(3);
        LinearOperator wrongSize = new LinearOperator() {
            @Override public int rows() { return 3; }
            @Override public int columns() { return 3; }
            @Override public Vector apply(Vector x) { return Vector.of(1.0); }
        };
        KrylovOptions options = KrylovOptions.forSize(3);

        assertThrows(IllegalArgumentException.class, () -> Gmres.solve(identity, Vector.of(1.0, 2.0, 3.0), options, 0));
        assertThrows(IllegalArgumentException.class, () -> Gmres.solve(identity, Vector.of(1.0, 2.0), options, 2));
        assertThrows(IllegalArgumentException.class, () -> Gmres.solve(
                LinearOperator.of(Matrix.of(new double[][]{{1, 2, 3}, {4, 5, 6}})), Vector.of(1.0, 2.0)));
        assertThrows(NullPointerException.class, () -> Gmres.solve(null, Vector.of(1.0)));
        assertThrows(NullPointerException.class, () -> Gmres.solve(identity, Vector.of(1.0, 2.0, 3.0), null, null, null, 2));
        assertThrows(IllegalStateException.class, () -> Gmres.solve(wrongSize, Vector.of(1.0, 2.0, 3.0)));
    }
}
