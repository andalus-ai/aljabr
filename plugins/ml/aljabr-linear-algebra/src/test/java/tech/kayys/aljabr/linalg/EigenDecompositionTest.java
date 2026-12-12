package tech.kayys.aljabr.linalg;

import static org.junit.jupiter.api.Assertions.*;

import java.util.Arrays;
import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Test;

/**
 * Eigenpairs are verified against independent oracles rather than only a
 * residual: companion matrices (eigenvectors are exactly Vandermonde
 * vectors), similarity-constructed non-normal matrices with known
 * eigenvectors, hand-solved block-triangular systems, and the Jacobi
 * symmetric solver, an independent implementation.
 */
class EigenDecompositionTest {

    private static Matrix randomMatrix(int n, Random random, double scale) {
        double[][] a = new double[n][n];
        for (double[] row : a)
            for (int j = 0; j < n; j++) row[j] = random.nextGaussian() * scale;
        return Matrix.of(a);
    }

    /** |<u, v>| / (||u|| ||v||) with the Hermitian inner product; 1 means parallel, 0 orthogonal. */
    private static double cosine(ComplexVector u, ComplexVector v) {
        double re = 0.0;
        double im = 0.0;
        for (int i = 0; i < u.size(); i++) {
            double ur = u.real().get(i);
            double ui = u.imaginary().get(i);
            double vr = v.real().get(i);
            double vi = v.imaginary().get(i);
            re += ur * vr + ui * vi;
            im += ur * vi - ui * vr;
        }
        return Math.hypot(re, im) / (u.norm2() * v.norm2());
    }

    private static ComplexVector vector(double[] re, double[] im) {
        return new ComplexVector(Vector.of(re), Vector.of(im));
    }

    /** Index of the eigenvalue closest to the target. */
    private static int closest(EigenDecomposition decomposition, double real, double imaginary) {
        int best = -1;
        double bestDistance = Double.POSITIVE_INFINITY;
        for (int i = 0; i < decomposition.size(); i++) {
            Eigenvalue value = decomposition.eigenvalues().get(i);
            double distance = Math.hypot(value.real() - real, value.imaginary() - imaginary);
            if (distance < bestDistance) {
                bestDistance = distance;
                best = i;
            }
        }
        return best;
    }

    private static void assertEigenvalueSetEquals(EigenDecomposition decomposition, double[][] expected, double tolerance) {
        boolean[] used = new boolean[decomposition.size()];
        assertEquals(expected.length, decomposition.size());
        for (double[] target : expected) {
            int best = -1;
            double bestDistance = Double.POSITIVE_INFINITY;
            for (int i = 0; i < used.length; i++) {
                if (used[i]) continue;
                Eigenvalue value = decomposition.eigenvalues().get(i);
                double distance = Math.hypot(value.real() - target[0], value.imaginary() - target[1]);
                if (distance < bestDistance) {
                    bestDistance = distance;
                    best = i;
                }
            }
            assertTrue(bestDistance <= tolerance,
                    "no eigenvalue within " + tolerance + " of " + Arrays.toString(target) + ", best " + bestDistance);
            used[best] = true;
        }
    }

    @Test
    void randomMatricesHaveBackwardStableUnitNormEigenpairs() {
        Random random = new Random(21);
        for (int n : new int[]{1, 2, 3, 4, 5, 8, 13, 20, 30, 45}) {
            for (int trial = 0; trial < 8; trial++) {
                Matrix a = randomMatrix(n, random, 1.0);
                EigenDecomposition decomposition = EigenDecomposition.factor(a);

                assertEquals(n, decomposition.size());
                assertTrue(decomposition.maxRelativeResidual(a) < 1.0e-13, "residual, n=" + n);
                for (int j = 0; j < n; j++)
                    assertEquals(1.0, decomposition.eigenvector(j).norm2(), 1.0e-14, "norm, n=" + n);
            }
        }
    }

    @Test
    void complexPairsAreAdjacentConjugatesWithPositiveImaginaryPartFirst() {
        Random random = new Random(22);
        int pairsSeen = 0;
        for (int trial = 0; trial < 40; trial++) {
            int n = 3 + random.nextInt(12);
            Matrix a = randomMatrix(n, random, 1.0);
            EigenDecomposition decomposition = EigenDecomposition.factor(a);
            List<Eigenvalue> values = decomposition.eigenvalues();

            for (int j = 0; j < n; j++) {
                Eigenvalue value = values.get(j);
                ComplexVector vector = decomposition.eigenvector(j);
                if (value.isReal()) {
                    assertEquals(0.0, vector.imaginary().normInfinity(), "real eigenvalue must give a real vector");
                    continue;
                }
                assertTrue(value.imaginary() > 0.0, "positive imaginary part first");
                assertEquals(value.conjugate(), values.get(j + 1), "adjacent conjugate");
                ComplexVector next = decomposition.eigenvector(j + 1);
                for (int i = 0; i < n; i++) {
                    assertEquals(vector.real().get(i), next.real().get(i), 0.0);
                    assertEquals(-vector.imaginary().get(i), next.imaginary().get(i), 0.0);
                }
                // Largest component is real and positive for complex eigenvectors.
                int largest = 0;
                for (int i = 1; i < n; i++)
                    if (Math.hypot(vector.real().get(i), vector.imaginary().get(i))
                            > Math.hypot(vector.real().get(largest), vector.imaginary().get(largest))) largest = i;
                assertEquals(0.0, vector.imaginary().get(largest));
                assertTrue(vector.real().get(largest) > 0.0);
                pairsSeen++;
                j++;
            }
        }
        assertTrue(pairsSeen > 20, "the random sample must actually exercise complex pairs");
    }

    @Test
    void eigenvalueSumAndProductMatchTraceAndLuDeterminant() {
        Random random = new Random(23);
        for (int n = 2; n <= 8; n++) {
            Matrix a = randomMatrix(n, random, 1.0);
            EigenDecomposition decomposition = EigenDecomposition.factor(a);

            double sum = 0.0;
            double productReal = 1.0;
            double productImaginary = 0.0;
            for (Eigenvalue value : decomposition.eigenvalues()) {
                sum += value.real();
                double nextReal = productReal * value.real() - productImaginary * value.imaginary();
                productImaginary = productReal * value.imaginary() + productImaginary * value.real();
                productReal = nextReal;
            }
            double determinant = LUDecomposition.factor(a).determinant();

            assertEquals(a.trace(), sum, 1.0e-12 * (1.0 + a.normFrobenius()), "trace, n=" + n);
            assertEquals(determinant, productReal, 1.0e-10 * (1.0 + Math.abs(determinant)), "det, n=" + n);
            assertEquals(0.0, productImaginary, 1.0e-10 * (1.0 + Math.abs(determinant)), "imaginary part of det");
        }
    }

    @Test
    void symmetricMatricesAgreeWithTheIndependentJacobiSolver() {
        Random random = new Random(24);
        for (int n = 2; n <= 12; n++) {
            double[][] s = new double[n][n];
            for (int i = 0; i < n; i++)
                for (int j = 0; j <= i; j++) {
                    s[i][j] = random.nextGaussian();
                    s[j][i] = s[i][j];
                }
            Matrix a = Matrix.of(s);
            EigenDecomposition general = EigenDecomposition.factor(a);
            SymmetricEigenDecomposition jacobi = SymmetricEigenDecomposition.factor(a);
            double[] reference = jacobi.eigenvalues();

            assertFalse(general.hasComplexEigenvalues(), "symmetric spectra are real");
            double[] values = general.eigenvalues().stream().mapToDouble(Eigenvalue::real).sorted().toArray();
            double[] sortedReference = reference.clone();
            Arrays.sort(sortedReference);
            for (int i = 0; i < n; i++)
                assertEquals(sortedReference[i], values[i], 1.0e-10 * (1.0 + a.normFrobenius()), "eigenvalue, n=" + n);

            for (int j = 0; j < n; j++) {
                int match = -1;
                for (int i = 0; i < n; i++)
                    if (Math.abs(reference[i] - general.eigenvalues().get(j).real()) < 1.0e-9) match = i;
                assertTrue(match >= 0);
                ComplexVector expected = new ComplexVector(jacobi.eigenvectors().column(match),
                        Vector.of(new double[n]));
                assertEquals(1.0, cosine(expected, general.eigenvector(j)), 1.0e-8, "direction, n=" + n);
            }
        }
    }

    @Test
    void companionMatrixEigenvectorsAreVandermondeVectors() {
        // Roots include real values and two complex-conjugate pairs.
        double[][] roots = {{2, 0}, {-1, 0}, {1, 2}, {1, -2}, {-0.5, 0.75}, {-0.5, -0.75}};
        int n = roots.length;
        // p(x) = prod (x - r), coefficients stored low-to-high as complex numbers.
        double[] pr = new double[n + 1];
        double[] pi = new double[n + 1];
        pr[0] = 1.0;
        for (int m = 0; m < n; m++) {
            double[] nr = new double[n + 1];
            double[] ni = new double[n + 1];
            for (int j = 0; j <= m; j++) {
                nr[j + 1] += pr[j];
                ni[j + 1] += pi[j];
                nr[j] -= roots[m][0] * pr[j] - roots[m][1] * pi[j];
                ni[j] -= roots[m][0] * pi[j] + roots[m][1] * pr[j];
            }
            pr = nr;
            pi = ni;
        }
        for (double imaginary : pi) assertEquals(0.0, imaginary, 1.0e-12, "conjugate roots give real coefficients");

        double[][] companion = new double[n][n];
        for (int i = 0; i < n - 1; i++) companion[i][i + 1] = 1.0;
        for (int j = 0; j < n; j++) companion[n - 1][j] = -pr[j];
        Matrix a = Matrix.of(companion);
        EigenDecomposition decomposition = EigenDecomposition.factor(a);

        assertEigenvalueSetEquals(decomposition, roots, 1.0e-9);
        for (double[] root : roots) {
            // v = (1, r, r^2, ..., r^(n-1)) exactly, by A*v = r*v.
            double[] re = new double[n];
            double[] im = new double[n];
            double powerRe = 1.0;
            double powerIm = 0.0;
            for (int i = 0; i < n; i++) {
                re[i] = powerRe;
                im[i] = powerIm;
                double nextRe = powerRe * root[0] - powerIm * root[1];
                powerIm = powerRe * root[1] + powerIm * root[0];
                powerRe = nextRe;
            }
            int index = closest(decomposition, root[0], root[1]);
            assertEquals(1.0, cosine(vector(re, im), decomposition.eigenvector(index)), 1.0e-9,
                    "root " + Arrays.toString(root));
        }
    }

    @Test
    void similarityConstructedNonNormalMatrixHasTheKnownEigenvectors() {
        // Lambda = diag(3, -2) (+) [[1, 2], [-2, 1]] (+) [[-1, 0.5], [-0.5, -1]]  ->  3, -2, 1 +/- 2i, -1 +/- 0.5i
        double[][] lambda = {
                {3, 0, 0, 0, 0, 0},
                {0, -2, 0, 0, 0, 0},
                {0, 0, 1, 2, 0, 0},
                {0, 0, -2, 1, 0, 0},
                {0, 0, 0, 0, -1, 0.5},
                {0, 0, 0, 0, -0.5, -1}
        };
        int n = 6;
        Random random = new Random(25);
        double[][] g = new double[n][n];
        for (double[] row : g) for (int j = 0; j < n; j++) row[j] = random.nextGaussian();
        Matrix q = QRDecomposition.factor(Matrix.of(g)).q();
        double[][] u = new double[n][n];
        for (int i = 0; i < n; i++) {
            u[i][i] = 1.0;
            for (int j = i + 1; j < n; j++) u[i][j] = 0.8 * (random.nextDouble() * 2 - 1);
        }
        Matrix s = q.multiply(Matrix.of(u));   // well-conditioned, far from orthogonal => non-normal A
        Matrix a = s.multiply(Matrix.of(lambda)).multiply(LUDecomposition.factor(s).solve(Matrix.identity(n)));
        EigenDecomposition decomposition = EigenDecomposition.factor(a);

        assertEigenvalueSetEquals(decomposition,
                new double[][]{{3, 0}, {-2, 0}, {1, 2}, {1, -2}, {-1, 0.5}, {-1, -0.5}}, 1.0e-9);

        // Real eigenvalues: v = S e_j.
        for (int j = 0; j < 2; j++) {
            int index = closest(decomposition, lambda[j][j], 0.0);
            ComplexVector expected = new ComplexVector(s.column(j), Vector.of(new double[n]));
            assertEquals(1.0, cosine(expected, decomposition.eigenvector(index)), 1.0e-8, "real pair " + j);
        }
        // Block [[alpha, beta], [-beta, alpha]] has eigenvalue alpha + i*beta with eigenvector (1, i).
        for (int p : new int[]{2, 4}) {
            double alpha = lambda[p][p];
            double beta = lambda[p][p + 1];
            ComplexVector expected = new ComplexVector(s.column(p), s.column(p + 1));
            int index = closest(decomposition, alpha, beta);
            assertEquals(1.0, cosine(expected, decomposition.eigenvector(index)), 1.0e-8, "complex pair at " + p);
        }
    }

    @Test
    void realEigenvalueBehindAComplexBlockUsesTheTwoByTwoBackSubstitution() {
        // Hand solved: eigenvector for 5 is (0.5, 0.5, 1) (rows: -5a - b + 3 = 0, a - 5b + 2 = 0).
        Matrix a = Matrix.of(new double[][]{{0, -1, 3}, {1, 0, 2}, {0, 0, 5}});
        EigenDecomposition decomposition = EigenDecomposition.factor(a);

        int index = closest(decomposition, 5.0, 0.0);
        ComplexVector expected = vector(new double[]{0.5, 0.5, 1.0}, new double[3]);
        assertEquals(1.0, cosine(expected, decomposition.eigenvector(index)), 1.0e-14);
        assertEigenvalueSetEquals(decomposition, new double[][]{{5, 0}, {0, 1}, {0, -1}}, 1.0e-13);
    }

    @Test
    void complexEigenvalueBehindARealEigenvalueUsesComplexBackSubstitution() {
        // For lambda = i with block eigenvector z = (1, -i): x0 = -(1 - 2i)/(5 - i) = -(7 - 9i)/26.
        Matrix a = Matrix.of(new double[][]{{5, 1, 2}, {0, 0, -1}, {0, 1, 0}});
        EigenDecomposition decomposition = EigenDecomposition.factor(a);

        int index = closest(decomposition, 0.0, 1.0);
        ComplexVector expected = vector(new double[]{-7.0 / 26.0, 1.0, 0.0}, new double[]{9.0 / 26.0, 0.0, -1.0});
        assertEquals(1.0, cosine(expected, decomposition.eigenvector(index)), 1.0e-14);
        assertTrue(decomposition.maxRelativeResidual(a) < 1.0e-14);
    }

    @Test
    void complexEigenvalueBehindAComplexBlockUsesTwoByTwoComplexBackSubstitution() {
        // For lambda = 2i the hand-solved eigenvector is proportional to (-i, -1, 1, -i).
        Matrix a = Matrix.of(new double[][]{
                {0, -1, 1, 0},
                {1, 0, 0, 1},
                {0, 0, 0, -2},
                {0, 0, 2, 0}});
        EigenDecomposition decomposition = EigenDecomposition.factor(a);

        int index = closest(decomposition, 0.0, 2.0);
        ComplexVector expected = vector(new double[]{0, -1, 1, 0}, new double[]{-1, 0, 0, -1});
        assertEquals(1.0, cosine(expected, decomposition.eigenvector(index)), 1.0e-14);
        assertTrue(decomposition.maxRelativeResidual(a) < 1.0e-14);
    }

    @Test
    void rotationMatrixHasUnitCircleEigenvaluesAndEqualMagnitudeComponents() {
        double theta = 0.7;
        Matrix rotation = Matrix.of(new double[][]{
                {Math.cos(theta), -Math.sin(theta)}, {Math.sin(theta), Math.cos(theta)}});
        EigenDecomposition decomposition = EigenDecomposition.factor(rotation);

        assertEigenvalueSetEquals(decomposition,
                new double[][]{{Math.cos(theta), Math.sin(theta)}, {Math.cos(theta), -Math.sin(theta)}}, 1.0e-14);
        ComplexVector v = decomposition.eigenvector(0);
        assertEquals(Math.sqrt(0.5), Math.hypot(v.real().get(0), v.imaginary().get(0)), 1.0e-14);
        assertEquals(Math.sqrt(0.5), Math.hypot(v.real().get(1), v.imaginary().get(1)), 1.0e-14);
        assertEquals(1.0, decomposition.spectralRadius(), 1.0e-14);
        assertTrue(decomposition.maxRelativeResidual(rotation) < 1.0e-15);
    }

    @Test
    void cyclicPermutationHasTheSeventhRootsOfUnity() {
        int n = 7;
        double[][] p = new double[n][n];
        for (int i = 0; i < n; i++) p[(i + 1) % n][i] = 1.0;
        EigenDecomposition decomposition = EigenDecomposition.factor(Matrix.of(p));

        double[][] roots = new double[n][2];
        for (int k = 0; k < n; k++) {
            roots[k][0] = Math.cos(2.0 * Math.PI * k / n);
            roots[k][1] = Math.sin(2.0 * Math.PI * k / n);
        }
        assertEigenvalueSetEquals(decomposition, roots, 1.0e-13);
        assertTrue(decomposition.maxRelativeResidual(Matrix.of(p)) < 1.0e-14);
    }

    @Test
    void skewSymmetricMatricesHaveImaginaryEigenvaluesAndOrthonormalEigenvectors() {
        Random random = new Random(26);
        int n = 6;
        double[][] s = new double[n][n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < i; j++) {
                double value = random.nextGaussian();
                s[i][j] = value;
                s[j][i] = -value;
            }
        Matrix a = Matrix.of(s);
        EigenDecomposition decomposition = EigenDecomposition.factor(a);

        for (Eigenvalue value : decomposition.eigenvalues())
            assertEquals(0.0, value.real(), 1.0e-13 * a.normFrobenius());
        // A normal matrix with distinct eigenvalues has mutually orthogonal eigenvectors.
        for (int i = 0; i < n; i++)
            for (int j = i + 1; j < n; j++)
                assertEquals(0.0, cosine(decomposition.eigenvector(i), decomposition.eigenvector(j)), 1.0e-10,
                        "eigenvectors " + i + " and " + j);
    }

    @Test
    void diagonalMatrixHasCoordinateEigenvectors() {
        EigenDecomposition decomposition = EigenDecomposition.factor(Matrix.diagonal(3.0, -1.0, 2.0));

        for (int j = 0; j < 3; j++) {
            double value = decomposition.eigenvalues().get(j).real();
            int axis = value == 3.0 ? 0 : value == -1.0 ? 1 : 2;
            ComplexVector vector = decomposition.eigenvector(j);
            for (int i = 0; i < 3; i++)
                assertEquals(i == axis ? 1.0 : 0.0, Math.abs(vector.real().get(i)), 1.0e-15);
        }
    }

    @Test
    void defectiveMatricesGiveFiniteUnitNormVectorsWithRoundOffResiduals() {
        for (Matrix jordan : new Matrix[]{jordanBlock(2, 2.0), jordanBlock(6, 2.0), jordanBlock(10, 0.0)}) {
            EigenDecomposition decomposition = EigenDecomposition.factor(jordan);

            assertTrue(decomposition.maxRelativeResidual(jordan) < 1.0e-14, "n=" + jordan.rows());
            for (int j = 0; j < jordan.rows(); j++) {
                assertEquals(jordan.get(0, 0), decomposition.eigenvalues().get(j).real());
                assertEquals(1.0, decomposition.eigenvector(j).norm2(), 1.0e-14);
            }
        }
    }

    @Test
    void clusteredEigenvaluesOfANonNormalMatrixRemainFiniteWithSmallResiduals() {
        double[][] a = new double[6][6];
        for (int i = 0; i < 6; i++) {
            a[i][i] = 1.0 + i * 1.0e-9;
            if (i + 1 < 6) a[i][i + 1] = 1.0;
        }
        Matrix matrix = Matrix.of(a);

        assertTrue(EigenDecomposition.factor(matrix).maxRelativeResidual(matrix) < 1.0e-14);
    }

    @Test
    void quotientsThatWouldOverflowAreRescaledInsteadOfProducingInfinities() {
        // The mathematical eigenvector for the second eigenvalue has a component of about 4.5e315.
        Matrix a = Matrix.of(new double[][]{{1.0, 1.0e300}, {0.0, 1.0 + 2.2e-16}});
        EigenDecomposition decomposition = EigenDecomposition.factor(a);

        for (int j = 0; j < 2; j++) {
            ComplexVector vector = decomposition.eigenvector(j);
            assertEquals(1.0, vector.norm2(), 1.0e-14);
            assertTrue(Double.isFinite(vector.real().norm2()));
        }
        assertTrue(decomposition.maxRelativeResidual(a) < 1.0e-14);
    }

    @Test
    void extremeScalesScaleTheSpectrumAndKeepSmallResiduals() {
        Random random = new Random(27);
        Matrix base = randomMatrix(7, random, 1.0);
        EigenDecomposition reference = EigenDecomposition.factor(base);
        double[][] expected = new double[7][2];
        for (int i = 0; i < 7; i++) {
            expected[i][0] = reference.eigenvalues().get(i).real();
            expected[i][1] = reference.eigenvalues().get(i).imaginary();
        }

        for (double scale : new double[]{1.0e-150, 1.0e150}) {
            Matrix scaled = base.scale(scale);
            EigenDecomposition decomposition = EigenDecomposition.factor(scaled);
            double[][] target = new double[7][2];
            for (int i = 0; i < 7; i++) {
                target[i][0] = expected[i][0] * scale;
                target[i][1] = expected[i][1] * scale;
            }

            assertEigenvalueSetEquals(decomposition, target, 1.0e-9 * scale * base.normFrobenius());
            assertTrue(decomposition.maxRelativeResidual(scaled) < 1.0e-13, "scale " + scale);
        }
    }

    @Test
    void zeroOneByOneAndIdentityMatricesAreExact() {
        EigenDecomposition zero = EigenDecomposition.factor(Matrix.of(new double[4][4]));
        EigenDecomposition one = EigenDecomposition.factor(Matrix.of(new double[][]{{-3.5}}));
        EigenDecomposition identity = EigenDecomposition.factor(Matrix.identity(5));

        assertEquals(0.0, zero.maxRelativeResidual(Matrix.of(new double[4][4])));
        assertEquals(1.0, zero.eigenvector(2).norm2(), 1.0e-15);
        assertEquals(-3.5, one.eigenvalues().get(0).real());
        assertEquals(1.0, Math.abs(one.eigenvector(0).real().get(0)));
        assertEquals(0.0, identity.maxRelativeResidual(Matrix.identity(5)));
        for (Eigenvalue value : identity.eigenvalues()) assertEquals(1.0, value.real());
    }

    @Test
    void largerRandomMatrixStaysBackwardStable() {
        Matrix a = randomMatrix(60, new Random(28), 1.0);
        EigenDecomposition decomposition = EigenDecomposition.factor(a);

        assertTrue(decomposition.maxRelativeResidual(a) < 1.0e-13);
        assertTrue(decomposition.schurIterations() > 0);
    }

    @Test
    void accessorsAreConsistentAndValidateTheirArguments() {
        Matrix a = Matrix.of(new double[][]{{0, -1, 3}, {1, 0, 2}, {0, 0, 5}});
        EigenDecomposition decomposition = EigenDecomposition.factor(a);

        assertTrue(decomposition.hasComplexEigenvalues());
        assertEquals(5.0, decomposition.spectralRadius(), 1.0e-13);
        assertEquals(3, decomposition.eigenvectorRealParts().rows());
        assertEquals(3, decomposition.eigenvectorImaginaryParts().columns());
        for (int j = 0; j < 3; j++) {
            assertEquals(decomposition.eigenvectorRealParts().column(j).get(0),
                    decomposition.eigenvector(j).real().get(0));
        }
        assertThrows(IndexOutOfBoundsException.class, () -> decomposition.eigenvector(3));
        assertThrows(IndexOutOfBoundsException.class, () -> decomposition.eigenvector(-1));
        assertThrows(IllegalArgumentException.class, () -> decomposition.relativeResiduals(Matrix.identity(2)));
        assertThrows(NullPointerException.class, () -> decomposition.relativeResiduals(null));
        assertThrows(NullPointerException.class, () -> EigenDecomposition.factor(null));
        assertThrows(IllegalArgumentException.class,
                () -> EigenDecomposition.factor(Matrix.of(new double[][]{{1, 2, 3}, {4, 5, 6}})));
        assertFalse(EigenDecomposition.factor(Matrix.diagonal(1.0, 2.0)).hasComplexEigenvalues());
    }

    private static Matrix jordanBlock(int n, double lambda) {
        double[][] a = new double[n][n];
        for (int i = 0; i < n; i++) {
            a[i][i] = lambda;
            if (i + 1 < n) a[i][i + 1] = 1.0;
        }
        return Matrix.of(a);
    }
}
