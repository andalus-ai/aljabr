package tech.kayys.aljabr.ml.decomposition;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.linalg.Matrix;
import tech.kayys.aljabr.linalg.SingularValueDecomposition;

class FrequentDirectionsPCATest {
    @Test
    void preservesExactLowRankCenteredStructureAndFittedModelContract() {
        double[][] observations = {
                {1.0, 2.0, -1.0}, {2.0, 4.0, -2.0}, {3.0, 6.0, -3.0},
                {4.0, 8.0, -4.0}, {5.0, 10.0, -5.0}
        };
        FrequentDirectionsPCA trainer = new FrequentDirectionsPCA(3, 2, 1).addAll(observations);
        PrincipalComponentAnalysis actual = trainer.fit();
        PrincipalComponentAnalysis expected = PrincipalComponentAnalysis.fit(Matrix.of(observations), 1);

        assertEquals(observations.length, trainer.count());
        assertEquals(1.0, actual.totalExplainedVarianceRatio(), 1e-10);
        assertEquals(expected.mean().get(0), actual.mean().get(0), 1e-12);
        assertEquals(expected.singularValues()[0], actual.singularValues()[0], 1e-10);
        assertEquals(1, actual.components().columns());
        assertMatrixClose(Matrix.of(observations),
                actual.inverseTransform(actual.transform(Matrix.of(observations))), 1e-9);
    }

    @Test
    void compressesRepeatedlyWhileKeepingBoundedBuffer() {
        FrequentDirectionsPCA trainer = new FrequentDirectionsPCA(4, 2, 1);
        for (int i = 0; i < 100; i++) {
            trainer.add(new double[] {i, 2.0 * i, -i, 0.5 * i});
            assertTrue(trainer.bufferedRowCount() <= 4);
        }
        assertTrue(trainer.compressionCount() > 1);
        assertEquals(100, trainer.count());
        assertEquals(2, trainer.sketchSize());
    }

    @Test
    void mergesCenteredWorkerSketchesIncludingBetweenPartitionCorrection() {
        double[][] observations = {
                {1.0, 2.0, 0.0}, {2.0, 4.0, 0.0}, {3.0, 6.0, 0.0},
                {10.0, 20.0, 0.0}, {11.0, 22.0, 0.0}, {12.0, 24.0, 0.0}
        };
        FrequentDirectionsPCA left = new FrequentDirectionsPCA(3, 2, 1)
                .addAll(new double[][] {observations[0], observations[1], observations[2]});
        FrequentDirectionsPCA right = new FrequentDirectionsPCA(3, 2, 1)
                .addAll(new double[][] {observations[3], observations[4], observations[5]});
        PrincipalComponentAnalysis merged = new FrequentDirectionsPCA(3, 2, 1)
                .merge(left).merge(right).fit();
        PrincipalComponentAnalysis batch = PrincipalComponentAnalysis.fit(Matrix.of(observations), 1);

        assertEquals(3, left.count());
        assertEquals(2.0, left.fit().mean().get(0), 1e-12);
        assertEquals(3, right.count());
        assertEquals(batch.mean().get(0), merged.mean().get(0), 1e-12);
        assertEquals(1.0, merged.totalExplainedVarianceRatio(), 1e-10);
        assertEquals(batch.singularValues()[0], merged.singularValues()[0], 1e-9);
    }

    @Test
    void handlesEmptyAndSingletonStreamsAndRejectsInvalidInputs() {
        FrequentDirectionsPCA empty = new FrequentDirectionsPCA(3, 2, 1);
        assertThrows(IllegalStateException.class, empty::fit);
        empty.add(new double[] {1.0, 2.0, 3.0});
        assertThrows(IllegalStateException.class, empty::fit);
        assertThrows(IllegalArgumentException.class, () -> empty.add(new double[] {1.0}));
        assertThrows(IllegalArgumentException.class,
                () -> empty.add(new double[] {1.0, Double.NaN, 3.0}));
        assertThrows(IllegalArgumentException.class, () -> new FrequentDirectionsPCA(2, 2, 1));
        assertThrows(IllegalArgumentException.class, () -> new FrequentDirectionsPCA(3, 1, 1));
        assertThrows(IllegalArgumentException.class, () -> new FrequentDirectionsPCA(3, 2, 2));
        assertThrows(IllegalArgumentException.class,
                () -> empty.merge(new FrequentDirectionsPCA(4, 2, 1)));
    }

    @Test
    void rejectsUnrepresentableCenteredResidualWithoutAdvancingCount() {
        FrequentDirectionsPCA trainer = new FrequentDirectionsPCA(2, 2, 1)
                .add(new double[] {Double.MAX_VALUE, 0.0});
        assertThrows(ArithmeticException.class,
                () -> trainer.add(new double[] {-Double.MAX_VALUE, 1.0}));
        assertEquals(1, trainer.count());
    }

    @Test
    void mergeDoesNotMutateSourceTrainers() {
        FrequentDirectionsPCA left = new FrequentDirectionsPCA(3, 2, 1)
                .addAll(new double[][] {{1.0, 0.0, 0.0}, {2.0, 0.0, 0.0}});
        FrequentDirectionsPCA right = new FrequentDirectionsPCA(3, 2, 1)
                .addAll(new double[][] {{5.0, 0.0, 0.0}, {6.0, 0.0, 0.0}});
        long leftCount = left.count();
        long rightCount = right.count();
        double leftMean = left.fit().mean().get(0);
        double rightMean = right.fit().mean().get(0);

        new FrequentDirectionsPCA(3, 2, 1).merge(left).merge(right);

        assertEquals(leftCount, left.count());
        assertEquals(rightCount, right.count());
        assertEquals(leftMean, left.fit().mean().get(0), 0.0);
        assertEquals(rightMean, right.fit().mean().get(0), 0.0);
        assertNotEquals(leftMean, rightMean);
    }

    @Test
    void satisfiesFrequentDirectionsProjectionErrorBound() {
        int rows = 80;
        int features = 5;
        double[][] observations = new double[rows][features];
        for (int i = 0; i < rows; i++) {
            double t = i / 7.0;
            observations[i][0] = Math.sin(t) + 0.03 * i;
            observations[i][1] = Math.cos(0.7 * t) - 0.01 * i;
            observations[i][2] = Math.sin(1.3 * t) * 0.7;
            observations[i][3] = Math.cos(1.7 * t) * 0.4 + 0.002 * i * i;
            observations[i][4] = Math.sin(0.2 * t) * Math.cos(t);
        }
        Matrix input = Matrix.of(observations);
        FrequentDirectionsPCA trainer = new FrequentDirectionsPCA(features, 3, 1).addAll(observations);
        PrincipalComponentAnalysis approximate = trainer.fit();
        PrincipalComponentAnalysis exact = PrincipalComponentAnalysis.fit(input, features);

        double[][] centered = new double[rows][features];
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < features; j++) {
                centered[i][j] = observations[i][j] - exact.mean().get(j);
            }
        }
        double[] exactSpectrum = SingularValueDecomposition.factor(Matrix.of(centered)).singularValues();
        double optimalRankOneTail = 0.0;
        for (int i = 1; i < exactSpectrum.length; i++) {
            optimalRankOneTail += exactSpectrum[i] * exactSpectrum[i];
        }

        Matrix reconstructed = approximate.inverseTransform(approximate.transform(input));
        double projectionError = 0.0;
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < features; j++) {
                double difference = observations[i][j] - reconstructed.get(i, j);
                projectionError += difference * difference;
            }
        }

        // FD projection theorem: 1 + k/(ell-k), here k=1 and ell=3.
        assertTrue(projectionError <= 1.5 * optimalRankOneTail + 1e-8,
                "projection error " + projectionError + " exceeds FD bound from tail " + optimalRankOneTail);
    }

    @Test
    void supportsMultiLevelMergeTreesWithoutMutatingLeafTrainers() {
        FrequentDirectionsPCA[] leaves = new FrequentDirectionsPCA[4];
        for (int worker = 0; worker < leaves.length; worker++) {
            leaves[worker] = new FrequentDirectionsPCA(3, 2, 1);
            for (int i = 0; i < 5; i++) {
                double value = worker * 10.0 + i;
                leaves[worker].add(new double[] {value, 2.0 * value, -value});
            }
        }
        FrequentDirectionsPCA left = new FrequentDirectionsPCA(3, 2, 1)
                .merge(leaves[0]).merge(leaves[1]);
        FrequentDirectionsPCA right = new FrequentDirectionsPCA(3, 2, 1)
                .merge(leaves[2]).merge(leaves[3]);
        FrequentDirectionsPCA mergedTrainer = new FrequentDirectionsPCA(3, 2, 1)
                .merge(left).merge(right);
        PrincipalComponentAnalysis merged = mergedTrainer.fit();

        assertEquals(20, mergedTrainer.count());
        assertEquals(2.0 * merged.mean().get(0), merged.mean().get(1), 1e-10);
        assertEquals(-merged.mean().get(0), merged.mean().get(2), 1e-10);
        for (FrequentDirectionsPCA leaf : leaves) assertEquals(5, leaf.count());
    }

    private static void assertMatrixClose(Matrix expected, Matrix actual, double tolerance) {
        assertEquals(expected.rows(), actual.rows());
        assertEquals(expected.columns(), actual.columns());
        for (int row = 0; row < expected.rows(); row++) {
            for (int column = 0; column < expected.columns(); column++) {
                assertEquals(expected.get(row, column), actual.get(row, column), tolerance,
                        "mismatch at (" + row + ", " + column + ")");
            }
        }
    }
}
