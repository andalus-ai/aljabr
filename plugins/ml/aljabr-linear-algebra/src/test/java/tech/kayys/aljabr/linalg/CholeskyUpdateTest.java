package tech.kayys.aljabr.linalg;

import static org.junit.jupiter.api.Assertions.*;

import java.util.Random;
import org.junit.jupiter.api.Test;

/**
 * Rank-one update/downdate and inverse are verified against an independent
 * reference: a fresh factorization of the explicitly modified matrix, and LU.
 */
class CholeskyUpdateTest {

    private static Matrix randomSpd(int n, Random random, double scale) {
        double[][] b = new double[n][n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) b[i][j] = random.nextGaussian();
        Matrix bm = Matrix.of(b);
        return bm.transpose().multiply(bm).add(Matrix.identity(n).scale(n)).scale(scale);
    }

    private static Vector randomVector(int n, Random random, double scale) {
        double[] v = new double[n];
        for (int i = 0; i < n; i++) v[i] = random.nextGaussian() * scale;
        return Vector.of(v);
    }

    private static double maxRelativeDifference(Matrix expected, Matrix actual) {
        double scale = Math.max(expected.normFrobenius(), Double.MIN_NORMAL);
        return expected.subtract(actual).normFrobenius() / scale;
    }

    @Test
    void reconstructReturnsTheFactoredMatrix() {
        Matrix a = randomSpd(6, new Random(1), 1.0);

        assertTrue(maxRelativeDifference(a, CholeskyDecomposition.factor(a).reconstruct()) < 1.0e-14);
        assertEquals(6, CholeskyDecomposition.factor(a).size());
    }

    @Test
    void inverseIsATwoSidedInverseAndAgreesWithLu() {
        Random random = new Random(2);
        for (int n = 1; n <= 12; n++) {
            Matrix a = randomSpd(n, random, 1.0);
            Matrix inverse = CholeskyDecomposition.factor(a).inverse();

            assertTrue(maxRelativeDifference(Matrix.identity(n), a.multiply(inverse)) < 1.0e-12, "A*inv, n=" + n);
            assertTrue(maxRelativeDifference(Matrix.identity(n), inverse.multiply(a)) < 1.0e-12, "inv*A, n=" + n);

            Matrix viaLu = LUDecomposition.factor(a).solve(Matrix.identity(n));
            assertTrue(maxRelativeDifference(viaLu, inverse) < 1.0e-12, "vs LU, n=" + n);
        }
    }

    @Test
    void rankOneUpdateMatchesRefactoringTheModifiedMatrix() {
        Random random = new Random(3);
        for (int n = 1; n <= 15; n++) {
            Matrix a = randomSpd(n, random, 1.0);
            Vector x = randomVector(n, random, 1.0);
            Matrix modified = a.add(Matrix.outer(x, x));

            Matrix updated = CholeskyDecomposition.factor(a).rankOneUpdate(x).lower();
            Matrix reference = CholeskyDecomposition.factor(modified).lower();

            assertTrue(maxRelativeDifference(reference, updated) < 1.0e-12, "update, n=" + n);
        }
    }

    @Test
    void rankOneDowndateMatchesRefactoringTheModifiedMatrix() {
        Random random = new Random(4);
        for (int n = 1; n <= 15; n++) {
            Matrix a = randomSpd(n, random, 1.0);
            Vector x = randomVector(n, random, 0.5);
            // A is the sum of a well-conditioned SPD matrix and x*x^T, so the
            // downdate by x is guaranteed to stay positive definite.
            Matrix big = a.add(Matrix.outer(x, x));

            Matrix downdated = CholeskyDecomposition.factor(big).rankOneDowndate(x).lower();
            Matrix reference = CholeskyDecomposition.factor(a).lower();

            assertTrue(maxRelativeDifference(reference, downdated) < 1.0e-11, "downdate, n=" + n);
        }
    }

    @Test
    void updateThenDowndateRoundTripsAndChainsMatchRefactoring() {
        Random random = new Random(5);
        int n = 8;
        Matrix a = randomSpd(n, random, 1.0);
        CholeskyDecomposition running = CholeskyDecomposition.factor(a);
        Matrix explicit = a;

        for (int step = 0; step < 25; step++) {
            Vector x = randomVector(n, random, 0.7);
            running = running.rankOneUpdate(x);
            explicit = explicit.add(Matrix.outer(x, x));
        }
        assertTrue(maxRelativeDifference(explicit, running.reconstruct()) < 1.0e-12, "after 25 updates");

        Random replay = new Random(5);
        randomSpd(n, replay, 1.0);
        for (int step = 0; step < 25; step++) {
            running = running.rankOneDowndate(randomVector(n, replay, 0.7));
        }
        assertTrue(maxRelativeDifference(a, running.reconstruct()) < 1.0e-11, "round trip back to A");
    }

    @Test
    void oneByOneCaseMatchesClosedForm() {
        // A = [16], so L = [4]. A + 3*3 = 25 -> L = 5; A - 3*3 = 7 -> L = sqrt(7).
        CholeskyDecomposition base = CholeskyDecomposition.factor(Matrix.of(new double[][]{{16.0}}));

        assertEquals(5.0, base.rankOneUpdate(Vector.of(3.0)).lower().get(0, 0), 1.0e-15);
        assertEquals(Math.sqrt(7.0), base.rankOneDowndate(Vector.of(3.0)).lower().get(0, 0), 1.0e-15);
    }

    @Test
    void downdateToAnIndefiniteOrSingularMatrixFailsExplicitly() {
        CholeskyDecomposition identity = CholeskyDecomposition.factor(Matrix.identity(2));

        // I - [2,0][2,0]^T = diag(-3, 1): indefinite.
        assertThrows(SingularMatrixException.class, () -> identity.rankOneDowndate(Vector.of(2.0, 0.0)));
        // I - [1,0][1,0]^T = diag(0, 1): singular, not positive definite.
        assertThrows(SingularMatrixException.class, () -> identity.rankOneDowndate(Vector.of(1.0, 0.0)));
        // The failure must not have corrupted the original factorization.
        assertEquals(1.0, identity.lower().get(0, 0));
    }

    @Test
    void modificationsDoNotMutateTheOriginalFactorization() {
        Matrix a = randomSpd(5, new Random(6), 1.0);
        CholeskyDecomposition original = CholeskyDecomposition.factor(a);
        Matrix before = original.lower();
        Vector x = randomVector(5, new Random(7), 1.0);

        original.rankOneUpdate(x);
        original.rankOneDowndate(x.scale(0.1));

        assertEquals(0.0, before.subtract(original.lower()).normFrobenius());
    }

    @Test
    void updateIsAccurateAtExtremeScales() {
        Random random = new Random(8);
        for (double scale : new double[]{1.0e-100, 1.0e100}) {
            Matrix a = randomSpd(5, random, scale);
            Vector x = randomVector(5, random, Math.sqrt(scale));
            Matrix reference = CholeskyDecomposition.factor(a.add(Matrix.outer(x, x))).lower();

            Matrix updated = CholeskyDecomposition.factor(a).rankOneUpdate(x).lower();

            assertTrue(maxRelativeDifference(reference, updated) < 1.0e-12, "scale " + scale);
        }
    }

    @Test
    void invalidArgumentsAreRejected() {
        CholeskyDecomposition decomposition = CholeskyDecomposition.factor(Matrix.identity(3));

        assertThrows(NullPointerException.class, () -> decomposition.rankOneUpdate(null));
        assertThrows(NullPointerException.class, () -> decomposition.rankOneDowndate(null));
        assertThrows(IllegalArgumentException.class, () -> decomposition.rankOneUpdate(Vector.of(1.0, 2.0)));
        assertThrows(IllegalArgumentException.class, () -> decomposition.rankOneDowndate(Vector.of(1.0)));
    }
}
