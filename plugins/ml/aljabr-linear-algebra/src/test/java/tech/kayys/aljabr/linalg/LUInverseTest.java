package tech.kayys.aljabr.linalg;

import static org.junit.jupiter.api.Assertions.*;

import java.util.Random;
import org.junit.jupiter.api.Test;

class LUInverseTest {

    @Test
    void inverseOfATwoByTwoMatchesTheClosedForm() {
        // inv([[a, b], [c, d]]) = 1/(ad - bc) * [[d, -b], [-c, a]]
        Matrix inverse = LUDecomposition.factor(Matrix.of(new double[][]{{4, 7}, {2, 6}})).inverse();

        assertEquals(0.6, inverse.get(0, 0), 1.0e-15);
        assertEquals(-0.7, inverse.get(0, 1), 1.0e-15);
        assertEquals(-0.2, inverse.get(1, 0), 1.0e-15);
        assertEquals(0.4, inverse.get(1, 1), 1.0e-15);
    }

    @Test
    void inverseIsATwoSidedInverseOfRandomMatrices() {
        Random random = new Random(71);
        for (int n = 1; n <= 20; n++) {
            double[][] values = new double[n][n];
            for (double[] row : values) for (int j = 0; j < n; j++) row[j] = random.nextGaussian();
            Matrix a = Matrix.of(values).add(Matrix.identity(n).scale(n));
            Matrix inverse = LUDecomposition.factor(a).inverse();

            assertTrue(Matrix.identity(n).subtract(a.multiply(inverse)).normFrobenius() < 1.0e-12, "A*inv, n=" + n);
            assertTrue(Matrix.identity(n).subtract(inverse.multiply(a)).normFrobenius() < 1.0e-12, "inv*A, n=" + n);
        }
    }

    @Test
    void singularMatricesCannotBeInverted() {
        assertThrows(SingularMatrixException.class, () -> LUDecomposition.factor(Matrix.of(new double[][]{{1, 2}, {2, 4}})).inverse());
    }
}
