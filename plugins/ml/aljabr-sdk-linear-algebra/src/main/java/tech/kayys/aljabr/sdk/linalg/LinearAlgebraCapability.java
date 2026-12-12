package tech.kayys.aljabr.sdk.linalg;

import tech.kayys.aljabr.linalg.CholeskyDecomposition;
import tech.kayys.aljabr.linalg.EigenDecomposition;
import tech.kayys.aljabr.linalg.LDLTDecomposition;
import tech.kayys.aljabr.linalg.LUDecomposition;
import tech.kayys.aljabr.linalg.Matrix;
import tech.kayys.aljabr.linalg.PivotedQRDecomposition;
import tech.kayys.aljabr.linalg.QRDecomposition;
import tech.kayys.aljabr.linalg.SingularValueDecomposition;
import tech.kayys.aljabr.linalg.SymmetricEigenDecomposition;
import tech.kayys.aljabr.linalg.Vector;
import tech.kayys.aljabr.numerics.Tolerance;
import tech.kayys.aljabr.sdk.SdkCapability;

/**
 * Optional SDK entry point for canonical dense double-precision linear algebra.
 *
 * <p>All decompositions are implemented by {@code aljabr-linear-algebra};
 * this capability only provides discoverable, consistent construction and
 * dispatch methods.</p>
 */
public interface LinearAlgebraCapability extends SdkCapability {
    @Override
    default String id() {
        return "linear-algebra";
    }

    Matrix matrix(double[][] values);

    Matrix identity(int size);

    Vector vector(double... values);

    QRDecomposition qr(Matrix matrix);

    QRDecomposition qr(Matrix matrix, Tolerance tolerance);

    PivotedQRDecomposition pivotedQr(Matrix matrix);

    PivotedQRDecomposition pivotedQr(Matrix matrix, Tolerance tolerance);

    LUDecomposition lu(Matrix matrix);

    LUDecomposition lu(Matrix matrix, Tolerance tolerance);

    CholeskyDecomposition cholesky(Matrix matrix);

    CholeskyDecomposition cholesky(Matrix matrix, Tolerance tolerance);

    LDLTDecomposition ldlt(Matrix matrix);

    LDLTDecomposition ldlt(Matrix matrix, Tolerance tolerance);

    SingularValueDecomposition svd(Matrix matrix);

    SingularValueDecomposition svd(Matrix matrix, Tolerance tolerance);

    SymmetricEigenDecomposition symmetricEigen(Matrix matrix);

    SymmetricEigenDecomposition symmetricEigen(Matrix matrix, Tolerance tolerance);

    /** Eigenvalues and right eigenvectors of a general (non-symmetric) real square matrix. */
    EigenDecomposition eigen(Matrix matrix);
}
