package tech.kayys.aljabr.ml.statistics;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.linalg.Matrix;

class MultivariateStatisticsTest {
    @Test
    void computesSampleCovarianceAndCorrelation() {
        Matrix observations = Matrix.of(new double[][] {
                {2.0, 1.0}, {4.0, 2.0}, {6.0, 3.0}
        });

        Matrix covariance = MultivariateStatistics.covariance(observations);
        double[][] correlation = MultivariateStatistics.correlation(observations);

        assertEquals(4.0, covariance.get(0, 0), 1e-14);
        assertEquals(2.0, covariance.get(0, 1), 1e-14);
        assertEquals(1.0, covariance.get(1, 1), 1e-14);
        assertEquals(1.0, correlation[0][1], 1e-14);
        assertEquals(1.0, correlation[0][0], 1e-14);
    }

    @Test
    void constantColumnsHaveUndefinedCorrelation() {
        Matrix observations = Matrix.of(new double[][] {
                {1.0, 4.0}, {1.0, 5.0}, {1.0, 6.0}
        });
        double[][] correlation = MultivariateStatistics.correlation(observations);

        assertTrue(Double.isNaN(correlation[0][0]));
        assertTrue(Double.isNaN(correlation[0][1]));
        assertEquals(1.0, correlation[1][1], 1e-14);
    }

    @Test
    void scalesColumnsBeforeAccumulation() {
        Matrix observations = Matrix.of(new double[][] {
                {1e150, 1e-150}, {2e150, 2e-150}, {3e150, 3e-150}
        });
        double[][] correlation = MultivariateStatistics.correlation(observations);
        assertEquals(1.0, correlation[0][1], 1e-14);
    }

    @Test
    void rejectsSingleObservation() {
        assertThrows(IllegalArgumentException.class,
                () -> MultivariateStatistics.covariance(Matrix.of(new double[][] {{1.0, 2.0}})));
        assertThrows(IllegalArgumentException.class,
                () -> MultivariateStatistics.correlation(Matrix.of(new double[][] {{1.0, 2.0}})));
    }
}
