package tech.kayys.aljabr.ml.data;

import org.junit.jupiter.api.Test;
import tech.kayys.aljabr.backend.cpu.CpuBackend;
import tech.kayys.aljabr.core.tensor.Tensor;
import tech.kayys.aljabr.core.tensor.TensorFactory;
import tech.kayys.aljabr.dataframe.DataFrame;
import tech.kayys.aljabr.dataframe.Series;
import tech.kayys.aljabr.linalg.Matrix;
import tech.kayys.aljabr.linalg.Vector;

import static org.junit.jupiter.api.Assertions.*;

class MatrixTensorAdapterTest {

    @Test
    void roundTripsMatrixVectorAndDataFrameThroughF32Tensors() {
        try (CpuBackend backend = new CpuBackend()) {
            Matrix matrix = Matrix.of(new double[][]{
                    {1.5, -2.25, 3.0},
                    {4.25, 5.5, -6.75}
            });
            Tensor matTensor = MatrixTensorAdapter.toTensor(matrix, backend);
            try {
                assertEquals(2, matTensor.shape().rank());
                assertEquals(2L, matTensor.shape().dim(0));
                assertEquals(3L, matTensor.shape().dim(1));
                Matrix back = MatrixTensorAdapter.toMatrix(matTensor);
                for (int r = 0; r < matrix.rows(); r++) {
                    for (int c = 0; c < matrix.columns(); c++) {
                        assertEquals(matrix.get(r, c), back.get(r, c), 1.0e-6);
                    }
                }
            } finally {
                matTensor.release();
            }

            Vector vector = Vector.of(0.5, -1.5, 2.5);
            Tensor vecTensor = MatrixTensorAdapter.toTensor(vector, backend);
            try {
                Vector backVec = MatrixTensorAdapter.toVector(vecTensor);
                assertEquals(vector.size(), backVec.size());
                for (int i = 0; i < vector.size(); i++) {
                    assertEquals(vector.get(i), backVec.get(i), 1.0e-6);
                }
            } finally {
                vecTensor.release();
            }

            DataFrame df = DataFrame.of(
                    Series.of("a", 1.0, 2.0),
                    Series.of("b", 3.0, 4.0));
            Tensor dfTensor = MatrixTensorAdapter.toTensor(df, backend, "a", "b");
            try {
                assertArrayEquals(new float[]{1.0f, 3.0f, 2.0f, 4.0f}, dfTensor.toFloatArray(), 1.0e-6f);
            } finally {
                dfTensor.release();
            }
        }
    }

    @Test
    void rejectsRankMismatchAndFloatOverflow() {
        try (CpuBackend backend = new CpuBackend()) {
            Tensor vec = TensorFactory.of(new float[]{1.0f, 2.0f}, backend, 2);
            try {
                assertThrows(IllegalArgumentException.class, () -> MatrixTensorAdapter.toMatrix(vec));
            } finally {
                vec.release();
            }
            Matrix overflow = Matrix.of(new double[][]{{1.0e300}});
            assertThrows(IllegalArgumentException.class, () -> MatrixTensorAdapter.toTensor(overflow, backend));
        }
    }
}
