package tech.kayys.aljabr.sdk;

/**
 * A typed capability exposed by an optional Aljabr SDK extension.
 *
 * <p>Capability implementations belong to their owning modules. The SDK
 * facade only provides discovery and access; it does not duplicate algorithms
 * or pull optional computation modules onto the classpath.</p>
 */
public interface SdkCapability {

    /**
     * Returns the stable, human-readable identifier of this capability.
     *
     * @return a non-blank capability identifier
     */
    String id();
}
