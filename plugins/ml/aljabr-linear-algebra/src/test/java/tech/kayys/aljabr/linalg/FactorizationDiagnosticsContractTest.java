package tech.kayys.aljabr.linalg;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class FactorizationDiagnosticsContractTest {

    @Test
    void qrSnapshotComposesExistingRankAndConditioningDiagnostics() {
        Matrix a = Matrix.of(new double[][]{{1.0, 0.0}, {1.0, 1.0}, {1.0, 2.0}});
        QRDecomposition decomposition = QRDecomposition.factor(a);

        assertSnapshotMatches(decomposition.diagnostics(),
                decomposition.rankDiagnostics(), decomposition.conditioning());
        assertTrue(decomposition.diagnostics().isFullColumnRank());
    }

    @Test
    void pivotedQrSnapshotPreservesRankDeficiency() {
        Matrix a = Matrix.of(new double[][]{{1.0, 2.0}, {2.0, 4.0}, {3.0, 6.0}});
        PivotedQRDecomposition decomposition = PivotedQRDecomposition.factor(a);
        FactorizationDiagnostics diagnostics = decomposition.diagnostics();

        assertSnapshotMatches(diagnostics, decomposition.rankDiagnostics(), decomposition.conditioning());
        assertEquals(1, diagnostics.rank());
        assertEquals(1, diagnostics.nullity());
        assertFalse(diagnostics.isFullColumnRank());
    }

    @Test
    void svdSnapshotRetainsSpectralConditioningClassification() {
        Matrix a = Matrix.of(new double[][]{{1.0, 2.0}, {2.0, 4.0}, {3.0, 6.0}});
        SingularValueDecomposition decomposition = SingularValueDecomposition.factor(a);
        FactorizationDiagnostics diagnostics = decomposition.diagnostics();

        assertSnapshotMatches(diagnostics, decomposition.rankDiagnostics(), decomposition.conditioning());
        assertEquals(ConditioningEstimate.Kind.RETAINED_SINGULAR_SPECTRUM,
                diagnostics.conditioning().kind());
    }

    @Test
    void snapshotRejectsMissingComponents() {
        NumericalRankDiagnostics rank = new NumericalRankDiagnostics(1, 1, 1.0);
        assertThrows(NullPointerException.class,
                () -> new FactorizationDiagnostics(null, ConditioningEstimate.unspecified(1.0)));
        assertThrows(NullPointerException.class,
                () -> new FactorizationDiagnostics(rank, null));
    }

    private static void assertSnapshotMatches(FactorizationDiagnostics snapshot,
            NumericalRankDiagnostics rank, ConditioningEstimate conditioning) {
        assertEquals(rank, snapshot.numericalRank());
        assertEquals(conditioning, snapshot.conditioning());
        assertEquals(rank.rank(), snapshot.rank());
        assertEquals(rank.dimension(), snapshot.dimension());
        assertEquals(rank.rankThreshold(), snapshot.rankThreshold());
        assertEquals(rank.nullity(), snapshot.nullity());
        assertEquals(rank.isFullColumnRank(), snapshot.isFullColumnRank());
    }
}
