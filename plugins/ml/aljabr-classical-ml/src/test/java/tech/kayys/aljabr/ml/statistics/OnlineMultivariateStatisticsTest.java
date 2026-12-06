package tech.kayys.aljabr.ml.statistics;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.linalg.Matrix;

class OnlineMultivariateStatisticsTest {
    @Test
    void matchesBatchCovarianceAndCorrelation() {
        Matrix observations = Matrix.of(new double[][] {
                {2.0, 1.0, 4.0}, {4.0, 2.0, 5.0},
                {6.0, 3.0, 8.0}, {8.0, 4.0, 9.0}
        });
        OnlineMultivariateStatistics online = new OnlineMultivariateStatistics(3)
                .addAll(observations.toArray());

        Matrix expectedCovariance = MultivariateStatistics.covariance(observations);
        double[][] expectedCorrelation = MultivariateStatistics.correlation(observations);
        Matrix actualCovariance = online.covariance();
        double[][] actualCorrelation = online.correlation();
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                assertEquals(expectedCovariance.get(i, j), actualCovariance.get(i, j), 1e-12);
                assertEquals(expectedCorrelation[i][j], actualCorrelation[i][j], 1e-12);
            }
        }
    }

    @Test
    void mergingPartitionsMatchesSinglePassAndPreservesSource() {
        double[][] values = {
                {1.0, 5.0}, {2.0, 4.0}, {3.0, 3.0},
                {4.0, 2.0}, {5.0, 1.0}, {6.0, 0.0}
        };
        OnlineMultivariateStatistics left = new OnlineMultivariateStatistics(2)
                .addAll(new double[][] {values[0], values[1], values[2]});
        OnlineMultivariateStatistics right = new OnlineMultivariateStatistics(2)
                .addAll(new double[][] {values[3], values[4], values[5]});
        double sourceMean = right.mean()[0];

        OnlineMultivariateStatistics merged = new OnlineMultivariateStatistics(2)
                .merge(left).merge(right);
        OnlineMultivariateStatistics singlePass = new OnlineMultivariateStatistics(2)
                .addAll(values);
        assertEquals(6, merged.count());
        assertEquals(sourceMean, right.mean()[0], 0.0);
        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 2; j++) {
                assertEquals(singlePass.covariance().get(i, j),
                        merged.covariance().get(i, j), 1e-12);
            }
        }
    }

    @Test
    void rescalesVariablesIndependentlyAsMagnitudesGrow() {
        OnlineMultivariateStatistics online = new OnlineMultivariateStatistics(2)
                .add(new double[] {1e-200, 1e-150})
                .add(new double[] {2e-200, 2e-150})
                .add(new double[] {3e150, 3e-150})
                .add(new double[] {4e150, 4e-150});
        assertTrue(Double.isFinite(online.mean()[0]));
        assertTrue(Double.isFinite(online.covariance().get(0, 0)));
        assertTrue(Double.isFinite(online.covariance().get(0, 1)));
        assertTrue(Double.isFinite(online.covariance().get(1, 1)));
        Matrix batch = Matrix.of(new double[][] {
                {1e-200, 1e-150}, {2e-200, 2e-150},
                {3e150, 3e-150}, {4e150, 4e-150}
        });
        assertEquals(MultivariateStatistics.correlation(batch)[0][1],
                online.correlation()[0][1], 1e-12);
    }

    @Test
    void constantVariablesHaveUndefinedCorrelations() {
        OnlineMultivariateStatistics online = new OnlineMultivariateStatistics(2)
                .add(new double[] {7.0, 1.0})
                .add(new double[] {7.0, 2.0})
                .add(new double[] {7.0, 3.0});
        assertTrue(Double.isNaN(online.correlation()[0][0]));
        assertTrue(Double.isNaN(online.correlation()[0][1]));
        assertEquals(1.0, online.correlation()[1][1], 1e-12);
    }

    @Test
    void handlesZeroOnlyPartitionsAndAllZeroVariables() {
        OnlineMultivariateStatistics merged = new OnlineMultivariateStatistics(2)
                .merge(new OnlineMultivariateStatistics(2).add(new double[] {0.0, 0.0}))
                .merge(new OnlineMultivariateStatistics(2).add(new double[] {0.0, 0.0}));
        assertEquals(2, merged.count());
        assertEquals(0.0, merged.covariance().get(0, 0));
        assertTrue(Double.isNaN(merged.correlation()[0][0]));
    }

    @Test
    void validatesDimensionFiniteValuesAndSampleCount() {
        OnlineMultivariateStatistics online = new OnlineMultivariateStatistics(2);
        assertThrows(IllegalStateException.class, online::covariance);
        assertThrows(IllegalStateException.class, online::correlation);
        assertThrows(IllegalStateException.class, online::mean);
        assertThrows(IllegalArgumentException.class, () -> online.add(new double[] {1.0}));
        assertThrows(IllegalArgumentException.class,
                () -> online.add(new double[] {1.0, Double.NaN}));
        assertThrows(IllegalArgumentException.class,
                () -> online.merge(new OnlineMultivariateStatistics(3)));
    }

    @Test
    void doesNotRetainObservationArraysOrExposeMutableState() {
        double[] observation = {1.0, 2.0};
        OnlineMultivariateStatistics online = new OnlineMultivariateStatistics(2)
                .add(observation).add(new double[] {3.0, 4.0});
        observation[0] = 1000.0;
        double[] mean = online.mean();
        mean[0] = -1000.0;
        assertNotEquals(-1000.0, online.mean()[0]);
        assertEquals(2.0, online.mean()[0], 1e-12);
    }

    @Test
    void unevenPartitionsAndMergeOrdersMatchBatchAndRemainSymmetric() {
        double[][] values = {
                {1.0, 8.0, 2.0},
                {2.0, 6.0, 3.0},
                {4.0, 7.0, 5.0},
                {5.0, 3.0, 7.0},
                {7.0, 4.0, 8.0},
                {8.0, 1.0, 6.0},
                {9.0, 2.0, 10.0}
        };
        Matrix observations = Matrix.of(values);
        Matrix expectedCovariance = MultivariateStatistics.covariance(observations);
        double[][] expectedCorrelation = MultivariateStatistics.correlation(observations);

        OnlineMultivariateStatistics first = new OnlineMultivariateStatistics(3)
                .addAll(new double[][] {values[0]});
        OnlineMultivariateStatistics middle = new OnlineMultivariateStatistics(3)
                .addAll(new double[][] {values[1], values[2], values[3]});
        OnlineMultivariateStatistics last = new OnlineMultivariateStatistics(3)
                .addAll(new double[][] {values[4], values[5], values[6]});

        OnlineMultivariateStatistics forward = new OnlineMultivariateStatistics(3)
                .merge(first).merge(middle).merge(last);
        OnlineMultivariateStatistics reverse = new OnlineMultivariateStatistics(3)
                .merge(last).merge(middle).merge(first);

        assertEquals(values.length, forward.count());
        assertEquals(values.length, reverse.count());
        Matrix forwardCovariance = forward.covariance();
        Matrix reverseCovariance = reverse.covariance();
        double[][] forwardCorrelation = forward.correlation();
        double[][] reverseCorrelation = reverse.correlation();

        for (int row = 0; row < 3; row++) {
            for (int column = 0; column < 3; column++) {
                assertEquals(expectedCovariance.get(row, column),
                        forwardCovariance.get(row, column), 1.0e-12);
                assertEquals(expectedCovariance.get(row, column),
                        reverseCovariance.get(row, column), 1.0e-12);
                assertEquals(expectedCorrelation[row][column],
                        forwardCorrelation[row][column], 1.0e-12);
                assertEquals(expectedCorrelation[row][column],
                        reverseCorrelation[row][column], 1.0e-12);
                assertEquals(forwardCovariance.get(row, column),
                        forwardCovariance.get(column, row), 0.0);
                assertEquals(forwardCorrelation[row][column],
                        forwardCorrelation[column][row], 0.0);
            }
        }
    }

    @Test
    void selfMergeDuplicatesObservationsAndPreservesSymmetricMoments() {
        OnlineMultivariateStatistics accumulator = new OnlineMultivariateStatistics(2)
                .addAll(new double[][] {
                        {1.0, 4.0}, {2.0, 3.0}, {5.0, 1.0}
                });
        double[] meanBefore = accumulator.mean();
        Matrix covarianceBefore = accumulator.covariance();
        long originalCount = accumulator.count();

        accumulator.merge(accumulator);

        assertEquals(2 * originalCount, accumulator.count());
        Matrix covarianceAfter = accumulator.covariance();
        // Duplicating each observation doubles the centered sum of products,
        // while the unbiased sample denominator changes from n - 1 to 2n - 1.
        double sampleCovarianceScale = 2.0 * (originalCount - 1.0)
                / (2.0 * originalCount - 1.0);
        for (int row = 0; row < 2; row++) {
            assertEquals(meanBefore[row], accumulator.mean()[row], 0.0);
            for (int column = 0; column < 2; column++) {
                assertEquals(covarianceBefore.get(row, column) * sampleCovarianceScale,
                        covarianceAfter.get(row, column), 1.0e-12);
                assertEquals(covarianceAfter.get(row, column),
                        covarianceAfter.get(column, row), 0.0);
            }
        }
    }
}
