package tech.kayys.aljabr.sdk;

/**
 * Service-provider contract implemented by optional SDK integration modules.
 *
 * <p>Providers are discovered only through the standard
 * {@link java.util.ServiceLoader} boundary. The base SDK has no dependency on
 * the modules that implement individual capabilities.</p>
 *
 * @param <C> provided capability type
 */
public interface SdkCapabilityProvider<C extends SdkCapability> {

    /**
     * Returns the concrete capability type provided by this provider.
     *
     * @return provided capability type
     */
    Class<C> capabilityType();

    /**
     * Creates the capability instance.
     *
     * @return a non-null capability instance
     */
    C create();
}
