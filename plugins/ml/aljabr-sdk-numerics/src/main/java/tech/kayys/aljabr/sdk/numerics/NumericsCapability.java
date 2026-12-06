package tech.kayys.aljabr.sdk.numerics;

import tech.kayys.aljabr.numerics.NumericalPrecision;
import tech.kayys.aljabr.numerics.RandomSource;
import tech.kayys.aljabr.numerics.StableNorm;
import tech.kayys.aljabr.numerics.Tolerance;
import tech.kayys.aljabr.sdk.SdkCapability;

/**
 * Optional SDK access to Aljabr's canonical numerical primitives.
 *
 * <p>Returned types and numerical semantics are owned by
 * {@code aljabr-numerics}; this capability is only a discoverable entry point.</p>
 */
public interface NumericsCapability extends SdkCapability {
    @Override
    default String id() {
        return "numerics";
    }

    Tolerance tolerance(double absolute, double relative);

    Tolerance defaultTolerance(NumericalPrecision precision);

    Tolerance factorizationTolerance(NumericalPrecision precision);

    StableNorm newStableNorm();

    RandomSource random(long seed);

    double requireFinite(double value, String name);

    double requirePositiveFinite(double value, String name);
}
