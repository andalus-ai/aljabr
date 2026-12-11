package tech.kayys.aljabr.linalg;

import static org.junit.jupiter.api.Assertions.*;

import java.util.Arrays;
import java.util.Random;
import org.junit.jupiter.api.Test;

/**
 * Bunch-Kaufman LDL^T is checked against independent oracles: matrices built
 * with a known spectrum (known inertia and determinant), KKT saddle-point
 * matrices with analytically known inertia, and LU for solves.
 */
class LDLTDecompositionTest {

    private static Matrix randomSymmetric(int n, Random random, double scale, boolean zeroDiagonal) {
        double[][] a = new double[n][n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j <= i; j++) {
                double value = (i == j && zeroDiagonal) ? 0.0 : random.nextGaussian() * scale;
                a[i][j] = value;
                a[j][i] = value;
            }
        return Matrix.of(a);
    }

    /** Orthogonal matrix from the QR factorization of a Gaussian matrix. */
    private static Matrix randomOrthogonal(int n, Random random) {
        double[][] g = new double[n][n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) g[i][j] = random.nextGaussian();
        return QRDecomposition.factor(Matrix.of(g)).q();
    }

    private static Matrix withSpectrum(double[] eigenvalues, Random random) {
        Matrix q = randomOrthogonal(eigenvalues.length, random);
        Matrix a = q.multiply(Matrix.diagonal(eigenvalues)).multiply(q.transpose());
        // Symmetrize away the last bits of round-off so the symmetry check is exact.
        return a.add(a.transpose()).scale(0.5);
    }

    private static double relativeDifference(Matrix expected, Matrix actual) {
        return expected.subtract(actual).normFrobenius() / Math.max(expected.normFrobenius(), Double.MIN_NORMAL);
    }

    /** Applies the factorization's own permutation to A, independently of reconstruct(). */
    private static Matrix permute(Matrix a, int[] p) {
        int n = a.rows();
        double[][] result = new double[n][n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++) result[i][j] = a.get(p[i], p[j]);
        return Matrix.of(result);
    }

    @Test
    void factorizationSatisfiesPAPtEqualsLDLtForRandomIndefiniteMatrices() {
        Random random = new Random(11);
        for (int n = 1; n <= 40; n++) {
            Matrix a = randomSymmetric(n, random, 1.0, false);
            LDLTDecomposition ldlt = LDLTDecomposition.factor(a);

            Matrix lhs = permute(a, ldlt.permutation());
            Matrix rhs = ldlt.lower().multiply(ldlt.blockDiagonal()).multiply(ldlt.lower().transpose());
            assertTrue(relativeDifference(lhs, rhs) < 1.0e-12, "P*A*P^T = L*D*L^T, n=" + n);
            assertTrue(relativeDifference(a, ldlt.reconstruct()) < 1.0e-12, "reconstruct, n=" + n);
        }
    }

    @Test
    void permutationIsAPermutationAndLIsUnitLowerWithBoundedMultipliers() {
        Random random = new Random(12);
        for (int n : new int[]{1, 2, 3, 7, 20, 33}) {
            LDLTDecomposition ldlt = LDLTDecomposition.factor(randomSymmetric(n, random, 1.0, false));

            int[] sorted = ldlt.permutation();
            Arrays.sort(sorted);
            for (int i = 0; i < n; i++) assertEquals(i, sorted[i]);

            Matrix l = ldlt.lower();
            for (int i = 0; i < n; i++) {
                assertEquals(1.0, l.get(i, i));
                for (int j = i + 1; j < n; j++) assertEquals(0.0, l.get(i, j));
                for (int j = 0; j < i; j++)
                    assertTrue(Math.abs(l.get(i, j)) < 8.0, "Bunch-Kaufman keeps multipliers modest");
            }
        }
    }

    @Test
    void solveAgreesWithLuAndHasSmallBackwardError() {
        Random random = new Random(13);
        for (int n = 1; n <= 30; n++) {
            Matrix a = randomSymmetric(n, random, 1.0, false);
            double[] rhs = new double[n];
            for (int i = 0; i < n; i++) rhs[i] = random.nextGaussian();
            Vector b = Vector.of(rhs);

            Vector x = LDLTDecomposition.factor(a).solve(b);
            Vector viaLu = LUDecomposition.factor(a).solve(b);

            double residual = a.multiply(x).subtract(b).norm2();
            assertTrue(residual <= 1.0e-12 * (a.normFrobenius() * x.norm2() + b.norm2()), "residual, n=" + n);
            // Random Gaussian matrices can be ill-conditioned, so compare in a
            // condition-aware way: both solutions must agree to within eps*cond.
            double cond = ConditionNumber.of(a).twoNorm();
            assertTrue(x.subtract(viaLu).norm2() <= 1.0e-13 * cond * x.norm2() + 1.0e-14, "vs LU, n=" + n);
        }
    }

    @Test
    void multipleRightHandSidesMatchColumnWiseSolves() {
        Random random = new Random(14);
        Matrix a = randomSymmetric(9, random, 1.0, false);
        double[][] rhs = new double[9][4];
        for (double[] row : rhs) for (int j = 0; j < 4; j++) row[j] = random.nextGaussian();
        Matrix b = Matrix.of(rhs);
        LDLTDecomposition ldlt = LDLTDecomposition.factor(a);

        Matrix x = ldlt.solve(b);

        for (int column = 0; column < 4; column++) {
            Vector single = ldlt.solve(b.column(column));
            for (int row = 0; row < 9; row++) assertEquals(single.get(row), x.get(row, column), 0.0);
        }
        assertTrue(relativeDifference(b, a.multiply(x)) < 1.0e-10);
    }

    @Test
    void inertiaMatchesTheConstructedSpectrum() {
        Random random = new Random(15);
        for (int trial = 0; trial < 60; trial++) {
            int n = 1 + random.nextInt(25);
            double[] spectrum = new double[n];
            int positive = 0;
            int negative = 0;
            for (int i = 0; i < n; i++) {
                double magnitude = 0.1 + 9.9 * random.nextDouble();
                boolean isPositive = random.nextBoolean();
                spectrum[i] = isPositive ? magnitude : -magnitude;
                if (isPositive) positive++; else negative++;
            }
            LDLTDecomposition.Inertia inertia = LDLTDecomposition.factor(withSpectrum(spectrum, random)).inertia();

            assertEquals(positive, inertia.positive(), "positive, trial " + trial);
            assertEquals(negative, inertia.negative(), "negative, trial " + trial);
            assertEquals(0, inertia.zero(), "zero, trial " + trial);
        }
    }

    @Test
    void determinantMatchesTheProductOfTheConstructedEigenvaluesAndLu() {
        Random random = new Random(16);
        for (int trial = 0; trial < 30; trial++) {
            int n = 1 + random.nextInt(15);
            double[] spectrum = new double[n];
            double product = 1.0;
            for (int i = 0; i < n; i++) {
                spectrum[i] = (0.5 + random.nextDouble()) * (random.nextBoolean() ? 1.0 : -1.0);
                product *= spectrum[i];
            }
            Matrix a = withSpectrum(spectrum, random);
            LDLTDecomposition ldlt = LDLTDecomposition.factor(a);

            assertEquals(Math.signum(product), ldlt.determinantSign());
            assertEquals(Math.log(Math.abs(product)), ldlt.logAbsDeterminant(), 1.0e-11, "log|det|");
            assertEquals(product, ldlt.determinant(), 1.0e-10 * Math.abs(product), "det");
            assertEquals(LUDecomposition.factor(a).determinant(), ldlt.determinant(),
                    1.0e-10 * Math.abs(product) + 1.0e-14, "vs LU");
        }
    }

    @Test
    void kktSaddlePointMatricesHaveAnalyticallyKnownInertia() {
        Random random = new Random(17);
        for (int trial = 0; trial < 20; trial++) {
            int primal = 2 + random.nextInt(10);
            int constraints = 1 + random.nextInt(primal - 1);
            // H is SPD, the constraint block has full row rank (almost surely),
            // so inertia(KKT) = (primal, constraints, 0).
            double[][] g = new double[primal][primal];
            for (double[] row : g) for (int j = 0; j < primal; j++) row[j] = random.nextGaussian();
            Matrix gm = Matrix.of(g);
            Matrix h = gm.transpose().multiply(gm).add(Matrix.identity(primal));
            double[][] c = new double[constraints][primal];
            for (double[] row : c) for (int j = 0; j < primal; j++) row[j] = random.nextGaussian();

            int size = primal + constraints;
            double[][] kkt = new double[size][size];
            for (int i = 0; i < primal; i++) {
                for (int j = 0; j < primal; j++) kkt[i][j] = h.get(i, j);
                for (int j = 0; j < constraints; j++) {
                    kkt[i][primal + j] = c[j][i];
                    kkt[primal + j][i] = c[j][i];
                }
            }
            LDLTDecomposition ldlt = LDLTDecomposition.factor(Matrix.of(kkt));

            LDLTDecomposition.Inertia inertia = ldlt.inertia();
            assertEquals(primal, inertia.positive(), "positive, trial " + trial);
            assertEquals(constraints, inertia.negative(), "negative, trial " + trial);
            assertEquals(0, inertia.zero());
            assertFalse(ldlt.isSingular());
        }
    }

    @Test
    void zeroDiagonalMatricesForceTwoByTwoPivotsAndStillFactorAccurately() {
        Random random = new Random(18);
        for (int n : new int[]{2, 4, 6, 10, 21}) {
            Matrix a = randomSymmetric(n, random, 1.0, true);
            LDLTDecomposition ldlt = LDLTDecomposition.factor(a);

            assertTrue(ldlt.twoByTwoBlockCount() > 0, "a zero diagonal cannot use only 1x1 pivots, n=" + n);
            assertTrue(relativeDifference(a, ldlt.reconstruct()) < 1.0e-11, "reconstruct, n=" + n);
            double[] rhs = new double[n];
            for (int i = 0; i < n; i++) rhs[i] = random.nextGaussian();
            Vector b = Vector.of(rhs);
            Vector x = ldlt.solve(b);
            assertTrue(a.multiply(x).subtract(b).norm2() <= 1.0e-10 * (1.0 + b.norm2() + x.norm2()), "n=" + n);
        }
    }

    @Test
    void exchangeMatrixUsesASingleTwoByTwoBlock() {
        Matrix exchange = Matrix.of(new double[][]{{0, 1}, {1, 0}});
        LDLTDecomposition ldlt = LDLTDecomposition.factor(exchange);

        assertEquals(1, ldlt.twoByTwoBlockCount());
        assertTrue(ldlt.isTwoByTwoBlockStart(0));
        assertFalse(ldlt.isTwoByTwoBlockStart(1));
        assertEquals(new LDLTDecomposition.Inertia(1, 1, 0), ldlt.inertia());
        assertEquals(-1.0, ldlt.determinant(), 1.0e-15);
        Vector x = ldlt.solve(Vector.of(3.0, 5.0));
        assertEquals(5.0, x.get(0), 1.0e-15);
        assertEquals(3.0, x.get(1), 1.0e-15);
    }

    @Test
    void positiveDefiniteMatricesReportPositiveDefiniteInertiaAndCholeskyDeterminant() {
        Random random = new Random(19);
        for (int n : new int[]{1, 3, 8, 15}) {
            double[][] g = new double[n][n];
            for (double[] row : g) for (int j = 0; j < n; j++) row[j] = random.nextGaussian();
            Matrix gm = Matrix.of(g);
            Matrix spd = gm.transpose().multiply(gm).add(Matrix.identity(n).scale(0.5));
            LDLTDecomposition ldlt = LDLTDecomposition.factor(spd);
            CholeskyDecomposition cholesky = CholeskyDecomposition.factor(spd);

            assertTrue(ldlt.inertia().isPositiveDefinite(), "n=" + n);
            assertEquals(1, ldlt.determinantSign());
            assertEquals(cholesky.logDeterminant(), ldlt.logAbsDeterminant(), 1.0e-10 * (1.0 + n));
        }
    }

    @Test
    void exactlySingularMatricesAreDetectedAndCannotBeSolved() {
        LDLTDecomposition rankOne = LDLTDecomposition.factor(Matrix.of(new double[][]{{1, 1}, {1, 1}}));
        LDLTDecomposition zero = LDLTDecomposition.factor(Matrix.of(new double[3][3]));

        assertTrue(rankOne.isSingular());
        assertEquals(0, rankOne.determinantSign());
        assertEquals(0.0, rankOne.determinant());
        assertEquals(Double.NEGATIVE_INFINITY, rankOne.logAbsDeterminant());
        assertEquals(new LDLTDecomposition.Inertia(1, 0, 1), rankOne.inertia());
        assertThrows(SingularMatrixException.class, () -> rankOne.solve(Vector.of(1.0, 2.0)));

        assertTrue(zero.isSingular());
        assertEquals(new LDLTDecomposition.Inertia(0, 0, 3), zero.inertia());
        assertThrows(SingularMatrixException.class, () -> zero.solve(Matrix.identity(3)));
    }

    @Test
    void oneByOneMatricesAreHandled() {
        LDLTDecomposition negative = LDLTDecomposition.factor(Matrix.of(new double[][]{{-4.0}}));

        assertEquals(new LDLTDecomposition.Inertia(0, 1, 0), negative.inertia());
        assertEquals(-4.0, negative.determinant(), 1.0e-15);
        assertEquals(-0.5, negative.solve(Vector.of(2.0)).get(0), 1.0e-15);
    }

    @Test
    void scalingTheMatrixDoesNotChangeInertiaOrLogDeterminantStructure() {
        Random random = new Random(20);
        Matrix a = withSpectrum(new double[]{3.0, -2.0, 1.5, -0.5, 4.0}, random);
        LDLTDecomposition.Inertia reference = LDLTDecomposition.factor(a).inertia();
        double referenceLog = LDLTDecomposition.factor(a).logAbsDeterminant();

        for (double scale : new double[]{1.0e-120, 1.0e120}) {
            LDLTDecomposition scaled = LDLTDecomposition.factor(a.scale(scale));

            assertEquals(reference, scaled.inertia(), "scale " + scale);
            assertEquals(referenceLog + 5 * Math.log(scale), scaled.logAbsDeterminant(), 1.0e-8, "scale " + scale);
            assertTrue(relativeDifference(a.scale(scale), scaled.reconstruct()) < 1.0e-12, "scale " + scale);
        }
    }

    @Test
    void inverseIsATwoSidedInverseForIndefiniteMatricesAndRejectsSingularOnes() {
        Random random = new Random(21);
        for (int n = 1; n <= 15; n++) {
            Matrix a = withSpectrum(spectrumWithMixedSigns(n, random), random);
            Matrix inverse = LDLTDecomposition.factor(a).inverse();

            assertTrue(relativeDifference(Matrix.identity(n), a.multiply(inverse)) < 1.0e-11, "A*inv, n=" + n);
            assertTrue(relativeDifference(Matrix.identity(n), inverse.multiply(a)) < 1.0e-11, "inv*A, n=" + n);
            assertTrue(relativeDifference(LUDecomposition.factor(a).inverse(), inverse) < 1.0e-10, "vs LU, n=" + n);
        }
        assertThrows(SingularMatrixException.class,
                () -> LDLTDecomposition.factor(Matrix.of(new double[][]{{1, 1}, {1, 1}})).inverse());
    }

    private static double[] spectrumWithMixedSigns(int n, Random random) {
        double[] spectrum = new double[n];
        for (int i = 0; i < n; i++) spectrum[i] = (0.5 + random.nextDouble()) * (i % 2 == 0 ? 1.0 : -1.0);
        return spectrum;
    }

    @Test
    void invalidInputsAreRejected() {
        Matrix asymmetric = Matrix.of(new double[][]{{1, 2}, {3, 4}});
        Matrix rectangular = Matrix.of(new double[][]{{1, 2, 3}, {4, 5, 6}});
        LDLTDecomposition ldlt = LDLTDecomposition.factor(Matrix.identity(3));

        assertThrows(NullPointerException.class, () -> LDLTDecomposition.factor(null));
        assertThrows(IllegalArgumentException.class, () -> LDLTDecomposition.factor(asymmetric));
        assertThrows(IllegalArgumentException.class, () -> LDLTDecomposition.factor(rectangular));
        assertThrows(IllegalArgumentException.class, () -> ldlt.solve(Vector.of(1.0, 2.0)));
        assertThrows(IllegalArgumentException.class, () -> ldlt.solve(Matrix.identity(2)));
        assertThrows(IndexOutOfBoundsException.class, () -> ldlt.isTwoByTwoBlockStart(3));
        assertThrows(IllegalArgumentException.class, () -> new LDLTDecomposition.Inertia(-1, 0, 0));
    }
}
