package tech.kayys.aljabr.ml.data;

import java.util.Objects;

import tech.kayys.aljabr.core.backend.ComputeBackend;
import tech.kayys.aljabr.core.tensor.DType;
import tech.kayys.aljabr.core.tensor.Shape;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;
import tech.kayys.aljabr.dataframe.DataFrame;
import tech.kayys.aljabr.linalg.Matrix;
import tech.kayys.aljabr.linalg.Vector;

/**
 * Bridges double-precision linear-algebra types ({@link Matrix}, {@link Vector})
 * and tabular {@link DataFrame} values with backend-managed {@link Tensor}
 * instances.
 *
 * <p>Conversions make the {@code double -> float} ({@link DType#F32}) narrowing
 * explicit and reject non-finite or out-of-range values rather than silently
 * producing {@code NaN} or {@code ±Infinity}.</p>
 */
public final class MatrixTensorAdapter {
    private MatrixTensorAdapter() {}

    /** Copies a {@link Matrix} into a rank-2 {@link DType#F32} tensor on {@code backend}. */
    public static Tensor toTensor(Matrix matrix, ComputeBackend backend) {
        Objects.requireNonNull(matrix, "matrix");
        Objects.requireNonNull(backend, "backend");
        int rows = matrix.rows();
        int cols = matrix.columns();
        int elements = Math.multiplyExact(rows, cols);
        float[] data = new float[elements];
        for (int r = 0; r < rows; r++) {
            int rowOffset = r * cols;
            for (int c = 0; c < cols; c++) {
                data[rowOffset + c] = toFiniteFloat(matrix.get(r, c), r, c);
            }
        }
        return TensorFactory.of(data, backend, rows, cols);
    }

    /** Copies a {@link Vector} into a rank-1 {@link DType#F32} tensor on {@code backend}. */
    public static Tensor toTensor(Vector vector, ComputeBackend backend) {
        Objects.requireNonNull(vector, "vector");
        Objects.requireNonNull(backend, "backend");
        int length = vector.size();
        float[] data = new float[length];
        for (int i = 0; i < length; i++) {
            data[i] = toFiniteFloat(vector.get(i), i, 0);
        }
        return TensorFactory.of(data, backend, length);
    }

    /** Copies selected numeric {@link DataFrame} columns directly into a rank-2 {@link DType#F32} tensor. */
    public static Tensor toTensor(DataFrame frame, ComputeBackend backend, String... columnNames) {
        return toTensor(DataFrameAdapter.toMatrix(frame, columnNames), backend);
    }

    /** Copies a rank-2 {@link DType#F32} tensor into a double-precision {@link Matrix}. */
    public static Matrix toMatrix(Tensor tensor) {
        Objects.requireNonNull(tensor, "tensor");
        requireF32(tensor);
        Shape shape = tensor.shape();
        if (shape.rank() != 2) {
            throw new IllegalArgumentException(
                    "Expected rank-2 tensor for Matrix conversion, got rank " + shape.rank()
                            + " with shape " + shape);
        }
        int rows = Math.toIntExact(shape.dim(0));
        int cols = Math.toIntExact(shape.dim(1));
        float[] values = tensor.toFloatArray();
        double[][] matrix = new double[rows][cols];
        for (int r = 0; r < rows; r++) {
            int rowOffset = r * cols;
            for (int c = 0; c < cols; c++) {
                float v = values[rowOffset + c];
                if (!Float.isFinite(v)) {
                    throw new IllegalArgumentException(
                            "Non-finite tensor entry at (" + r + ", " + c + "): " + v);
                }
                matrix[r][c] = v;
            }
        }
        return Matrix.of(matrix);
    }

    /** Copies a rank-1 {@link DType#F32} tensor into a double-precision {@link Vector}. */
    public static Vector toVector(Tensor tensor) {
        Objects.requireNonNull(tensor, "tensor");
        requireF32(tensor);
        Shape shape = tensor.shape();
        if (shape.rank() != 1) {
            throw new IllegalArgumentException(
                    "Expected rank-1 tensor for Vector conversion, got rank " + shape.rank()
                            + " with shape " + shape);
        }
        int length = Math.toIntExact(shape.dim(0));
        float[] values = tensor.toFloatArray();
        double[] vector = new double[length];
        for (int i = 0; i < length; i++) {
            float v = values[i];
            if (!Float.isFinite(v)) {
                throw new IllegalArgumentException(
                        "Non-finite tensor entry at index " + i + ": " + v);
            }
            vector[i] = v;
        }
        return Vector.of(vector);
    }

    private static void requireF32(Tensor tensor) {
        if (tensor.dtype() != DType.F32) {
            throw new IllegalArgumentException(
                    "MatrixTensorAdapter currently supports F32 tensors only, got " + tensor.dtype());
        }
    }

    private static float toFiniteFloat(double value, int row, int col) {
        if (!Double.isFinite(value)) {
            throw new IllegalArgumentException(
                    "Cannot convert non-finite value at (" + row + ", " + col + "): " + value);
        }
        float narrowed = (float) value;
        if (!Float.isFinite(narrowed)) {
            throw new IllegalArgumentException(
                    "Value overflows F32 range at (" + row + ", " + col + "): " + value);
        }
        return narrowed;
    }
}
