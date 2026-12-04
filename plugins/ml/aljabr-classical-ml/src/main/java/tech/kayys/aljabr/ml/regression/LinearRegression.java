package tech.kayys.aljabr.ml.regression;

import java.util.Objects;

import tech.kayys.aljabr.linalg.Matrix;
import tech.kayys.aljabr.linalg.MinimumNormLeastSquares;
import tech.kayys.aljabr.linalg.MinimumNormLeastSquaresResult;
import tech.kayys.aljabr.linalg.Vector;
import tech.kayys.aljabr.numerics.Tolerance;

/**
 * Ordinary least-squares linear regression backed by Aljabr's SVD solver.
 *
 * <p>Rows of the feature matrix are observations. By default an intercept is
 * fitted. The solver uses a Moore-Penrose minimum-norm solution, so
 * underdetermined and rank-deficient feature sets are handled without forming
 * normal equations or explicitly inverting a matrix.</p>
 *
 * <p>Features are not standardized. Coefficients are expressed in the
 * original feature units.</p>
 */
public final class LinearRegression {
    private final Vector coefficients;
    private final double intercept;
    private final boolean fitIntercept;
    private final int featureCount;
    private final double residualNorm;
    private final int rank;
    private final double retainedConditionEstimate;

    private LinearRegression(
            Vector coefficients,
            double intercept,
            boolean fitIntercept,
            int featureCount,
            MinimumNormLeastSquaresResult diagnostics) {
        this.coefficients = coefficients;
        this.intercept = intercept;
        this.fitIntercept = fitIntercept;
        this.featureCount = featureCount;
        this.residualNorm = diagnostics.residualNorm();
        this.rank = diagnostics.rank();
        this.retainedConditionEstimate = diagnostics.retainedConditionEstimate();
    }

    /** Fits a model with an intercept using the default SVD tolerance. */
    public static LinearRegression fit(Matrix features, Vector targets) {
        return fit(features, targets, true);
    }

    /** Fits a model with the requested intercept policy. */
    public static LinearRegression fit(Matrix features, Vector targets, boolean fitIntercept) {
        return fitInternal(features, targets, fitIntercept, null);
    }

    /** Fits a model with an intercept and an explicit SVD tolerance. */
    public static LinearRegression fit(
            Matrix features, Vector targets, Tolerance tolerance) {
        Objects.requireNonNull(tolerance, "tolerance");
        return fitInternal(features, targets, true, tolerance);
    }

    /** Fits a model with an explicit intercept policy and SVD tolerance. */
    public static LinearRegression fit(
            Matrix features, Vector targets, boolean fitIntercept, Tolerance tolerance) {
        Objects.requireNonNull(tolerance, "tolerance");
        return fitInternal(features, targets, fitIntercept, tolerance);
    }

    private static LinearRegression fitInternal(
            Matrix features, Vector targets, boolean fitIntercept, Tolerance tolerance) {
        Objects.requireNonNull(features, "features");
        Objects.requireNonNull(targets, "targets");
        if (features.rows() != targets.size()) {
            throw new IllegalArgumentException("target count must equal feature row count");
        }
        if (features.rows() == 0 || features.columns() == 0) {
            throw new IllegalArgumentException("features must contain observations and columns");
        }

        int featureCount = features.columns();
        int parameterCount = featureCount + (fitIntercept ? 1 : 0);
        double[][] design = new double[features.rows()][parameterCount];
        for (int row = 0; row < features.rows(); row++) {
            int offset = 0;
            if (fitIntercept) design[row][offset++] = 1.0;
            for (int column = 0; column < featureCount; column++) {
                design[row][offset + column] = features.get(row, column);
            }
        }

        Matrix designMatrix = Matrix.of(design);
        MinimumNormLeastSquaresResult solved = tolerance == null
                ? MinimumNormLeastSquares.solve(designMatrix, targets)
                : MinimumNormLeastSquares.solve(designMatrix, targets, tolerance);

        double intercept = fitIntercept ? solved.solution().get(0) : 0.0;
        double[] coefficientValues = new double[featureCount];
        for (int column = 0; column < featureCount; column++) {
            coefficientValues[column] = solved.solution().get(column + (fitIntercept ? 1 : 0));
        }
        return new LinearRegression(
                Vector.of(coefficientValues), intercept, fitIntercept, featureCount, solved);
    }

    /** Predicts a target for one observation. */
    public double predict(Vector observation) {
        Objects.requireNonNull(observation, "observation");
        if (observation.size() != featureCount) {
            throw new IllegalArgumentException("observation size must equal feature count " + featureCount);
        }
        double prediction = intercept;
        for (int column = 0; column < featureCount; column++) {
            prediction = Math.fma(coefficients.get(column), observation.get(column), prediction);
        }
        if (!Double.isFinite(prediction)) {
            throw new ArithmeticException("prediction is outside the finite double range");
        }
        return prediction;
    }

    /** Predicts targets for rows of observations. */
    public Vector predict(Matrix observations) {
        Objects.requireNonNull(observations, "observations");
        if (observations.columns() != featureCount) {
            throw new IllegalArgumentException("observation feature count must equal " + featureCount);
        }
        double[] predictions = new double[observations.rows()];
        for (int row = 0; row < observations.rows(); row++) {
            double prediction = intercept;
            for (int column = 0; column < featureCount; column++) {
                prediction = Math.fma(
                        coefficients.get(column), observations.get(row, column), prediction);
            }
            if (!Double.isFinite(prediction)) {
                throw new ArithmeticException("prediction is outside the finite double range at row " + row);
            }
            predictions[row] = prediction;
        }
        return Vector.of(predictions);
    }

    /** Coefficients in the original feature order and units. */
    public Vector coefficients() {
        return coefficients;
    }

    /** Fitted intercept, or zero when intercept fitting was disabled. */
    public double intercept() {
        return intercept;
    }

    public boolean fitIntercept() {
        return fitIntercept;
    }

    /** Euclidean norm of the training residual. */
    public double residualNorm() {
        return residualNorm;
    }

    /** Numerical rank of the fitted design matrix under the selected tolerance. */
    public int rank() {
        return rank;
    }

    /** Ratio of largest to smallest retained singular value; diagnostic only. */
    public double retainedConditionEstimate() {
        return retainedConditionEstimate;
    }
}
