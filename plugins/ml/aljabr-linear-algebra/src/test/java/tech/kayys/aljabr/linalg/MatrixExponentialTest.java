package tech.kayys.aljabr.linalg;

import static org.junit.jupiter.api.Assertions.*;

import java.util.Random;
import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.numerics.Tolerance;

/**
 * exp(A) is checked against independent oracles: a long Taylor series,
 * closed forms (diagonal, nilpotent, Jordan, rotation), the symmetric
 * eigendecomposition, and exact identities (det exp(A) = exp(trace A),
 * exp(A)*exp(-A) = I, semigroup and commuting-sum laws).
 */
class MatrixExponentialTest {

    private static Matrix randomMatrix(int n, Random random, double scale) {
        double[][] a = new double[n][n];
        for (double[] row : a) for (int j = 0; j < n; j++) row[j] = random.nextGaussian() * scale;
        return Matrix.of(a);
    }

    private static double relativeDifference(Matrix expected, Matrix actual) {
        return expected.subtract(actual).normFrobenius() / Math.max(expected.normFrobenius(), Double.MIN_NORMAL);
    }

    /** Independent reference: truncated Taylor series, accurate for small norms. */
    private static Matrix taylor(Matrix a, int terms) {
        Matrix sum = Matrix.identity(a.rows());
        Matrix term = Matrix.identity(a.rows());
        for (int k = 1; k <= terms; k++) {
            term = term.multiply(a).scale(1.0 / k);
            sum = sum.add(term);
        }
        return sum;
    }

    @Test
    void exponentialOfTheZeroMatrixIsTheIdentity() {
        Matrix result = MatrixExponential.of(Matrix.of(new double[4][4]));

        assertEquals(0.0, relativeDifference(Matrix.identity(4), result));
    }

    @Test
    void diagonalMatricesExponentiateEntryWise() {
        double[] d = {-3.0, 0.0, 0.5, 2.0, 7.0};
        Matrix result = MatrixExponential.of(Matrix.diagonal(d));

        for (int i = 0; i < d.length; i++)
            assertEquals(Math.exp(d[i]), result.get(i, i), 1.0e-13 * Math.exp(d[i]), "entry " + i);
        assertEquals(0.0, result.get(0, 1));
    }

    @Test
    void nilpotentAndJordanMatricesMatchTheirFiniteClosedForms() {
        Matrix nilpotent = Matrix.of(new double[][]{{0, 1, 0}, {0, 0, 1}, {0, 0, 0}});
        Matrix expected = Matrix.of(new double[][]{{1, 1, 0.5}, {0, 1, 1}, {0, 0, 1}});
        assertTrue(relativeDifference(expected, MatrixExponential.of(nilpotent)) < 1.0e-15);

        double lambda = 1.7;
        Matrix jordan = Matrix.of(new double[][]{{lambda, 1}, {0, lambda}});
        Matrix jordanExpected = Matrix.of(new double[][]{
                {Math.exp(lambda), Math.exp(lambda)}, {0, Math.exp(lambda)}});
        assertTrue(relativeDifference(jordanExpected, MatrixExponential.of(jordan)) < 1.0e-14);
    }

    @Test
    void rotationGeneratorsGiveRotationMatricesIncludingLargeAngles() {
        // Large angles force several squarings (norm 100 -> s = 5).
        for (double theta : new double[]{0.3, 3.0, 10.0, 100.0}) {
            Matrix generator = Matrix.of(new double[][]{{0, -theta}, {theta, 0}});
            Matrix rotation = Matrix.of(new double[][]{
                    {Math.cos(theta), -Math.sin(theta)}, {Math.sin(theta), Math.cos(theta)}});

            double tolerance = 1.0e-14 * Math.max(1.0, theta);
            assertTrue(relativeDifference(rotation, MatrixExponential.of(generator)) < tolerance, "theta " + theta);
        }
    }

    @Test
    void smallNormMatricesAgreeWithALongTaylorSeries() {
        Random random = new Random(61);
        for (int n = 1; n <= 8; n++) {
            Matrix a = randomMatrix(n, random, 0.3 / Math.sqrt(n));

            assertTrue(relativeDifference(taylor(a, 40), MatrixExponential.of(a)) < 1.0e-14, "n=" + n);
        }
    }

    @Test
    void matricesOfModerateNormAgreeWithTaylorAfterScaling() {
        Random random = new Random(62);
        for (int n = 2; n <= 6; n++) {
            Matrix a = randomMatrix(n, random, 1.0 / Math.sqrt(n)); // ||A|| of order 1..3
            // Taylor of A/4 squared twice is an independent route to exp(A).
            Matrix quarter = a.scale(0.25);
            Matrix t = taylor(quarter, 40);
            Matrix viaSquaring = t.multiply(t);
            viaSquaring = viaSquaring.multiply(viaSquaring);

            assertTrue(relativeDifference(viaSquaring, MatrixExponential.of(a)) < 1.0e-12, "n=" + n);
        }
    }

    @Test
    void symmetricMatricesAgreeWithTheEigendecompositionRoute() {
        Random random = new Random(63);
        for (int n = 2; n <= 10; n++) {
            double[][] s = new double[n][n];
            for (int i = 0; i < n; i++)
                for (int j = 0; j <= i; j++) {
                    s[i][j] = random.nextGaussian();
                    s[j][i] = s[i][j];
                }
            Matrix a = Matrix.of(s);
            // The default Jacobi convergence tolerance only reconstructs A to ~1e-10, so ask for
            // near machine precision to make this a sharp independent oracle (A is exactly symmetric).
            SymmetricEigenDecomposition eigen =
                    SymmetricEigenDecomposition.factor(a, Tolerance.relativeOnly(1.0e-15));
            double[] values = eigen.eigenvalues();
            double[] exponentials = new double[n];
            for (int i = 0; i < n; i++) exponentials[i] = Math.exp(values[i]);
            Matrix expected = eigen.eigenvectors().multiply(Matrix.diagonal(exponentials))
                    .multiply(eigen.eigenvectors().transpose());

            assertTrue(relativeDifference(expected, MatrixExponential.of(a)) < 1.0e-13, "n=" + n);
        }
    }

    @Test
    void determinantOfTheExponentialIsTheExponentialOfTheTrace() {
        Random random = new Random(64);
        for (int n = 2; n <= 6; n++) {
            Matrix a = randomMatrix(n, random, 0.8);
            double expected = Math.exp(a.trace());
            double actual = LUDecomposition.factor(MatrixExponential.of(a)).determinant();

            assertEquals(expected, actual, 1.0e-9 * expected, "n=" + n);
        }
    }

    @Test
    void exponentialsOfOppositeMatricesAreInversesAndTheSemigroupLawHolds() {
        Random random = new Random(65);
        for (int n = 2; n <= 6; n++) {
            Matrix a = randomMatrix(n, random, 0.9);
            Matrix product = MatrixExponential.of(a).multiply(MatrixExponential.of(a.scale(-1.0)));
            Matrix doubled = MatrixExponential.of(a.scale(2.0));
            Matrix squared = MatrixExponential.of(a).multiply(MatrixExponential.of(a));

            assertTrue(relativeDifference(Matrix.identity(n), product) < 1.0e-11, "exp(A)exp(-A), n=" + n);
            assertTrue(relativeDifference(doubled, squared) < 1.0e-11, "exp(2A) = exp(A)^2, n=" + n);
        }
    }

    @Test
    void commutingMatricesSatisfyExpOfSumEqualsProductOfExps() {
        Random random = new Random(66);
        Matrix a = randomMatrix(4, random, 0.7);
        // B is a polynomial in A, so A and B commute.
        Matrix b = a.multiply(a).scale(0.3).add(a.scale(-0.8)).add(Matrix.identity(4).scale(0.5));

        Matrix lhs = MatrixExponential.of(a.add(b));
        Matrix rhs = MatrixExponential.of(a).multiply(MatrixExponential.of(b));

        assertTrue(relativeDifference(lhs, rhs) < 1.0e-11);
    }

    @Test
    void skewSymmetricMatricesGiveOrthogonalExponentials() {
        Random random = new Random(67);
        int n = 5;
        double[][] s = new double[n][n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < i; j++) {
                double value = random.nextGaussian() * 2.0;
                s[i][j] = value;
                s[j][i] = -value;
            }
        Matrix e = MatrixExponential.of(Matrix.of(s));

        assertTrue(relativeDifference(Matrix.identity(n), e.multiply(e.transpose())) < 1.0e-12);
    }

    @Test
    void blockStrictlyUpperTriangularMatrixExponentiatesToAnIdentityPlusBlockForm() {
        // exp([[0, B], [0, 0]]) = [[I, B], [0, I]] because the square of the generator is zero.
        Matrix generator = Matrix.of(new double[][]{
                {0, 0, 1, 2}, {0, 0, 3, 4}, {0, 0, 0, 0}, {0, 0, 0, 0}});
        Matrix expected = Matrix.of(new double[][]{
                {1, 0, 1, 2}, {0, 1, 3, 4}, {0, 0, 1, 0}, {0, 0, 0, 1}});

        assertTrue(relativeDifference(expected, MatrixExponential.of(generator)) < 1.0e-15);
    }

    @Test
    void overflowAndInvalidInputsAreReportedExplicitly() {
        assertThrows(ArithmeticException.class, () -> MatrixExponential.of(Matrix.diagonal(1000.0)));
        assertThrows(IllegalArgumentException.class,
                () -> MatrixExponential.of(Matrix.of(new double[][]{{1, 2, 3}, {4, 5, 6}})));
        assertThrows(NullPointerException.class, () -> MatrixExponential.of(null));
    }
}
