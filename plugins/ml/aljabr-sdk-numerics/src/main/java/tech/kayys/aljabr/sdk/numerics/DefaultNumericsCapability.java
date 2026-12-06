package tech.kayys.aljabr.sdk.numerics;

import java.util.Objects;
import tech.kayys.aljabr.numerics.NumericalChecks;
import tech.kayys.aljabr.numerics.NumericalPrecision;
import tech.kayys.aljabr.numerics.RandomSource;
import tech.kayys.aljabr.numerics.SplitMix64;
import tech.kayys.aljabr.numerics.StableNorm;
import tech.kayys.aljabr.numerics.Tolerance;

/** Default adapter delegating directly to the canonical numerical module. */
public final class DefaultNumericsCapability implements NumericsCapability {
    @Override
    public Tolerance tolerance(double absolute, double relative) {
        return new Tolerance(absolute, relative);
    }

    @Override
    public Tolerance defaultTolerance(NumericalPrecision precision) {
        return Objects.requireNonNull(precision, "precision").defaultTolerance();
    }

    @Override
    public Tolerance factorizationTolerance(NumericalPrecision precision) {
        return Objects.requireNonNull(precision, "precision").defaultFactorizationTolerance();
    }

    @Override
    public StableNorm newStableNorm() {
        return new StableNorm();
    }

    @Override
    public RandomSource random(long seed) {
        return new SplitMix64(seed);
    }

    @Override
    public double requireFinite(double value, String name) {
        return NumericalChecks.requireFinite(value, name);
    }

    @Override
    public double requirePositiveFinite(double value, String name) {
        return NumericalChecks.requirePositiveFinite(value, name);
    }
}
