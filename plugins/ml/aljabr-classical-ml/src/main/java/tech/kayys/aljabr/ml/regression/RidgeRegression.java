package tech.kayys.aljabr.ml.regression;

import java.util.Objects;

import tech.kayys.aljabr.linalg.Matrix;
import tech.kayys.aljabr.linalg.SingularValueDecomposition;
import tech.kayys.aljabr.linalg.Vector;
import tech.kayys.aljabr.ml.metrics.RegressionMetrics;
import tech.kayys.aljabr.numerics.CompensatedSum;
import tech.kayys.aljabr.numerics.NumericalPrecision;
import tech.kayys.aljabr.numerics.Tolerance;

/**
 * L2-regularized linear regression (Ridge) solved directly via SVD.
 *
 * <p>Solves {@code min_w ||Xw + b - y||_2^2 + alpha * ||w||_2^2} without
 * forming normal equations. When {@code fitIntercept} is {@code true}, both
 * {@code X} and {@code y} are centered prior to factorization so the intercept
 * is never penalized (matching scikit-learn's {@code Ridge}).</p>
 */
public final class RidgeRegression {
    private final Vector coefficients;
    private final double intercept;
    private final double alpha;
    private final int featureCount;

    private RidgeRegression(Vector coefficients, double intercept, double alpha) {
        this.coefficients = coefficients;
        this.intercept = intercept;
        this.alpha = alpha;
        this.featureCount = coefficients.size();
    }

    public static RidgeRegression fit(Matrix features, Vector targets, double alpha) {
        return fit(features, targets, alpha, true,
                NumericalPrecision.FLOAT64.defaultFactorizationTolerance());
    }

    public static RidgeRegression fit(
            Matrix features, Vector targets, double alpha, boolean fitIntercept) {
        return fit(features, targets, alpha, fitIntercept,
                NumericalPrecision.FLOAT64.defaultFactorizationTolerance());
    }

    public static RidgeRegression fit(
            Matrix features, Vector targets, double alpha,
            boolean fitIntercept, Tolerance tolerance) {
        Objects.requireNonNull(features, "features");
        Objects.requireNonNull(targets, "targets");
        Objects.requireNonNull(tolerance, "tolerance");
        int rows = features.rows();
        int cols = features.columns();
        if (rows == 0 || cols == 0) {
            throw new IllegalArgumentException("features must contain observations and columns");
        }
        if (rows != targets.size()) {
            throw new IllegalArgumentException("target count must equal feature row count");
        }
        if (!Double.isFinite(alpha) || alpha < 0.0) {
            throw new IllegalArgumentException("alpha must be finite and non-negative");
        }

        double[] xMeans = new double[cols];
        double yMean = 0.0;
        double[][] xData = features.toArray();
        double[] yData = targets.toArray();
        if (fitIntercept) {
            for (int col = 0; col < cols; col++) {
                CompensatedSum sum = new CompensatedSum();
                for (int row = 0; row < rows; row++) sum.add(xData[row][col]);
                xMeans[col] = sum.value() / rows;
                for (int row = 0; row < rows; row++) xData[row][col] -= xMeans[col];
            }
            CompensatedSum ySum = new CompensatedSum();
            for (int row = 0; row < rows; row++) ySum.add(yData[row]);
            yMean = ySum.value() / rows;
            for (int row = 0; row < rows; row++) yData[row] -= yMean;
        }

        SingularValueDecomposition svd = SingularValueDecomposition.factor(
                Matrix.of(xData), tolerance);
        Matrix u = svd.u();
        Matrix v = svd.v();
        double[] singularValues = svd.singularValues();

        double[] w = new double[cols];
        for (int k = 0; k < singularValues.length; k++) {
            double s = singularValues[k];
            if (s == 0.0) continue;
            CompensatedSum projection = new CompensatedSum();
            for (int row = 0; row < rows; row++) {
                projection.addProduct(u.get(row, k), yData[row]);
            }
            double filter = s / Math.fma(s, s, alpha);
            double coeff = filter * projection.value();
            for (int col = 0; col < cols; col++) {
                w[col] = Math.fma(v.get(col, k), coeff, w[col]);
            }
        }

        double intercept = 0.0;
        if (fitIntercept) {
            CompensatedSum shift = new CompensatedSum();
            for (int col = 0; col < cols; col++) {
                shift.addProduct(xMeans[col], w[col]);
            }
            intercept = yMean - shift.value();
        }
        return new RidgeRegression(Vector.of(w), intercept, alpha);
    }

    public double predict(Vector featureRow) {
        Objects.requireNonNull(featureRow, "featureRow");
        if (featureRow.size() != featureCount) {
            throw new IllegalArgumentException(
                    "expected " + featureCount + " features, got " + featureRow.size());
        }
        double value = intercept;
        for (int col = 0; col < featureCount; col++) {
            value = Math.fma(coefficients.get(col), featureRow.get(col), value);
        }
        return value;
    }

    public Vector predict(Matrix features) {
        Objects.requireNonNull(features, "features");
        if (features.columns() != featureCount) {
            throw new IllegalArgumentException(
                    "expected " + featureCount + " feature columns, got " + features.columns());
        }
        int rows = features.rows();
        double[] predictions = new double[rows];
        for (int row = 0; row < rows; row++) {
            double value = intercept;
            for (int col = 0; col < featureCount; col++) {
                value = Math.fma(coefficients.get(col), features.get(row, col), value);
            }
            predictions[row] = value;
        }
        return Vector.of(predictions);
    }

    /** Returns the coefficient of determination ({@code R^2}) on the supplied data. */
    public double score(Matrix features, Vector targets) {
        return RegressionMetrics.r2(targets, predict(features));
    }

    public Vector coefficients() {
        return coefficients;
    }

    public double intercept() {
        return intercept;
    }

    public double alpha() {
        return alpha;
    }
}
