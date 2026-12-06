package tech.kayys.aljabr.sdk.numerics;

import tech.kayys.aljabr.sdk.SdkCapabilityProvider;

/** ServiceLoader provider for the optional Numerics SDK adapter. */
public final class NumericsCapabilityProvider implements SdkCapabilityProvider<NumericsCapability> {
    @Override
    public Class<NumericsCapability> capabilityType() {
        return NumericsCapability.class;
    }

    @Override
    public NumericsCapability create() {
        return new DefaultNumericsCapability();
    }
}
