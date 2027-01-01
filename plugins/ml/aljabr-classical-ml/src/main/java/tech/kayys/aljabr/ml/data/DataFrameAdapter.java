package tech.kayys.aljabr.ml.data;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

import tech.kayys.aljabr.dataframe.DataFrame;
import tech.kayys.aljabr.dataframe.DataType;
import tech.kayys.aljabr.dataframe.Series;
import tech.kayys.aljabr.linalg.Matrix;
import tech.kayys.aljabr.linalg.Vector;

/**
 * Bridges tabular {@link DataFrame} / {@link Series} data into Aljabr linear
 * algebra types ({@link Matrix}, {@link Vector}) for direct use with
 * {@code StandardScaler}, {@code RidgeRegression}, {@code LogisticRegression},
 * and {@code PrincipalComponentAnalysis}.
 *
 * <p>Null and non-finite entries are rejected with row/column diagnostics so
 * silent corruption never enters downstream estimators.</p>
 */
public final class DataFrameAdapter {
    private DataFrameAdapter() {}

    /**
     * Extracts the selected numeric columns ({@code INT64}, {@code FLOAT64},
     * {@code DECIMAL}) into a row-major {@link Matrix}. When no column names
     * are supplied, all numeric columns are selected in DataFrame order.
     */
    public static Matrix toMatrix(DataFrame frame, String... columnNames) {
        Objects.requireNonNull(frame, "frame");
        Objects.requireNonNull(columnNames, "columnNames");
        int rows = frame.rowCount();
        if (rows == 0) {
            throw new IllegalArgumentException("DataFrame must contain at least one row");
        }

        List<Series> selected = new ArrayList<>();
        if (columnNames.length == 0) {
            for (String name : frame.columnNames()) {
                Series series = frame.column(name);
                if (isNumeric(series.dataType())) {
                    selected.add(series);
                }
            }
        } else {
            for (String name : columnNames) {
                Series series = frame.column(name);
                if (!isNumeric(series.dataType())) {
                    throw new IllegalArgumentException(
                            "Column '" + name + "' must be numeric (INT64, FLOAT64, DECIMAL), got "
                                    + series.dataType());
                }
                selected.add(series);
            }
        }

        if (selected.isEmpty()) {
            throw new IllegalArgumentException("DataFrame contains no numeric columns to convert");
        }

        int cols = selected.size();
        double[][] data = new double[rows][cols];
        for (int col = 0; col < cols; col++) {
            Series series = selected.get(col);
            for (int row = 0; row < rows; row++) {
                if (series.isNull(row)) {
                    throw new IllegalArgumentException(
                            "Null value in column '" + series.name() + "' at row " + row);
                }
                double value = ((Number) series.get(row)).doubleValue();
                if (!Double.isFinite(value)) {
                    throw new IllegalArgumentException(
                            "Non-finite value in column '" + series.name() + "' at row " + row + ": " + value);
                }
                data[row][col] = value;
            }
        }
        return Matrix.of(data);
    }

    /** Extracts a single numeric column into a {@link Vector}. */
    public static Vector toVector(DataFrame frame, String columnName) {
        Objects.requireNonNull(frame, "frame");
        Objects.requireNonNull(columnName, "columnName");
        return toVector(frame.column(columnName));
    }

    /** Extracts a numeric {@link Series} into a {@link Vector}. */
    public static Vector toVector(Series series) {
        Objects.requireNonNull(series, "series");
        if (!isNumeric(series.dataType())) {
            throw new IllegalArgumentException(
                    "Series '" + series.name() + "' must be numeric, got " + series.dataType());
        }
        int rows = series.size();
        if (rows == 0) {
            throw new IllegalArgumentException("Series '" + series.name() + "' must not be empty");
        }
        double[] values = new double[rows];
        for (int row = 0; row < rows; row++) {
            if (series.isNull(row)) {
                throw new IllegalArgumentException(
                        "Null value in series '" + series.name() + "' at row " + row);
            }
            double value = ((Number) series.get(row)).doubleValue();
            if (!Double.isFinite(value)) {
                throw new IllegalArgumentException(
                        "Non-finite value in series '" + series.name() + "' at row " + row + ": " + value);
            }
            values[row] = value;
        }
        return Vector.of(values);
    }

    /** Converts a {@code BOOLEAN} or {@code 0/1 INT64} column into binary labels. */
    public static int[] toBinaryLabels(Series series) {
        Objects.requireNonNull(series, "series");
        DataType type = series.dataType();
        if (type != DataType.BOOLEAN && type != DataType.INT64) {
            throw new IllegalArgumentException(
                    "Binary label series '" + series.name() + "' must be BOOLEAN or INT64, got " + type);
        }
        int[] labels = new int[series.size()];
        for (int row = 0; row < series.size(); row++) {
            if (series.isNull(row)) {
                throw new IllegalArgumentException(
                        "Null label in series '" + series.name() + "' at row " + row);
            }
            if (type == DataType.BOOLEAN) {
                labels[row] = ((Boolean) series.get(row)) ? 1 : 0;
            } else {
                long value = ((Number) series.get(row)).longValue();
                if (value != 0L && value != 1L) {
                    throw new IllegalArgumentException(
                            "INT64 binary label must be 0 or 1 in '" + series.name()
                                    + "' at row " + row + ": " + value);
                }
                labels[row] = (int) value;
            }
        }
        return labels;
    }

    /** Converts a {@link Matrix} into a {@link DataFrame} with the given column names. */
    public static DataFrame toDataFrame(Matrix matrix, String... columnNames) {
        Objects.requireNonNull(matrix, "matrix");
        Objects.requireNonNull(columnNames, "columnNames");
        int rows = matrix.rows();
        int cols = matrix.columns();
        if (columnNames.length != cols) {
            throw new IllegalArgumentException(
                    "Expected " + cols + " column names for matrix, got " + columnNames.length);
        }
        Series[] series = new Series[cols];
        for (int col = 0; col < cols; col++) {
            double[] values = new double[rows];
            for (int row = 0; row < rows; row++) {
                values[row] = matrix.get(row, col);
            }
            series[col] = Series.of(columnNames[col], values);
        }
        return DataFrame.of(series);
    }

    private static boolean isNumeric(DataType type) {
        return type == DataType.INT64 || type == DataType.FLOAT64 || type == DataType.DECIMAL;
    }
}
