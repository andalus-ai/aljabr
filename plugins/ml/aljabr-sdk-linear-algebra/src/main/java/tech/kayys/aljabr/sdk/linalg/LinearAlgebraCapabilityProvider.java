package tech.kayys.aljabr.sdk.linalg;

import tech.kayys.aljabr.sdk.SdkCapabilityProvider;

/** ServiceLoader provider for the optional Linear Algebra SDK adapter. */
public final class LinearAlgebraCapabilityProvider
        implements SdkCapabilityProvider<LinearAlgebraCapability> {
    @Override
    public Class<LinearAlgebraCapability> capabilityType() {
        return LinearAlgebraCapability.class;
    }

    @Override
    public LinearAlgebraCapability create() {
        return new DefaultLinearAlgebraCapability();
    }
}
