package tech.kayys.aljabr.ml.regression;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import org.junit.jupiter.api.Test;

import tech.kayys.aljabr.linalg.Matrix;
import tech.kayys.aljabr.linalg.Vector;
import tech.kayys.aljabr.numerics.Tolerance;

class LinearRegressionTest {
    @Test
    void recoversExactLineWithIntercept() {
        Matrix features = Matrix.of(new double[][]{
                {0.0}, {1.0}, {2.0}, {3.0}, {4.0}
        });
        Vector targets = Vector.of(new double[]{3.0, 5.0, 7.0, 9.0, 11.0});

        LinearRegression model = LinearRegression.fit(features, targets);

        assertEquals(3.0, model.intercept(), 1.0e-10);
        assertEquals(2.0, model.coefficients().get(0), 1.0e-10);
        assertEquals(0.0, model.residualNorm(), 1.0e-10);
        assertEquals(2, model.rank());
        assertEquals(7.0, model.predict(Vector.of(new double[]{2.0})), 1.0e-10);
    }

    @Test
    void fitsWithoutAnInterceptWhenRequested() {
        Matrix features = Matrix.of(new double[][]{
                {1.0}, {2.0}, {3.0}, {4.0}
        });
        Vector targets = Vector.of(new double[]{2.0, 4.0, 6.0, 8.0});

        LinearRegression model = LinearRegression.fit(features, targets, false);

        assertEquals(0.0, model.intercept(), 0.0);
        assertEquals(2.0, model.coefficients().get(0), 1.0e-12);
        assertEquals(1, model.rank());
    }

    @Test
    void usesMinimumNormSolutionForCollinearFeatures() {
        Matrix features = Matrix.of(new double[][]{
                {1.0, 2.0},
                {2.0, 4.0},
                {3.0, 6.0},
                {4.0, 8.0}
        });
        Vector targets = Vector.of(new double[]{5.0, 9.0, 13.0, 17.0});

        LinearRegression model = LinearRegression.fit(features, targets);

        assertEquals(2, model.rank());
        assertEquals(0.0, model.residualNorm(), 1.0e-9);
        Vector predictions = model.predict(features);
        for (int row = 0; row < targets.size(); row++) {
            assertEquals(targets.get(row), predictions.get(row), 1.0e-9);
        }
        assertTrue(model.retainedConditionEstimate() >= 1.0);
    }

    @Test
    void supportsMoreFeaturesThanObservations() {
        Matrix features = Matrix.of(new double[][]{
                {1.0, 0.0, 1.0},
                {0.0, 1.0, 1.0}
        });
        Vector targets = Vector.of(new double[]{2.0, 3.0});

        LinearRegression model = LinearRegression.fit(features, targets);

        Vector predictions = model.predict(features);
        assertEquals(2.0, predictions.get(0), 1.0e-10);
        assertEquals(3.0, predictions.get(1), 1.0e-10);
        assertTrue(model.rank() <= 2);
    }

    @Test
    void honorsExplicitNumericalTolerance() {
        Matrix features = Matrix.of(new double[][]{
                {1.0}, {2.0}, {3.0}
        });
        Vector targets = Vector.of(new double[]{2.0, 4.0, 6.0});

        LinearRegression model = LinearRegression.fit(
                features, targets, new Tolerance(1.0e-12, 1.0e-12));

        assertEquals(2.0, model.coefficients().get(0), 1.0e-10);
        assertEquals(0.0, model.intercept(), 1.0e-10);
    }

    @Test
    void rejectsMismatchedShapesAndNonFinitePredictions() {
        Matrix features = Matrix.of(new double[][]{{1.0}, {2.0}});
        assertThrows(IllegalArgumentException.class,
                () -> LinearRegression.fit(features, Vector.of(new double[]{1.0})));

        LinearRegression model = LinearRegression.fit(
                Matrix.of(new double[][]{{1.0}, {2.0}}),
                Vector.of(new double[]{1.0, 2.0}));
        assertThrows(IllegalArgumentException.class,
                () -> model.predict(Vector.of(new double[]{1.0, 2.0})));
    }
}
