package tech.kayys.aljabr.sdk;

import java.util.Collection;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.ServiceLoader;
import java.util.Set;

/**
 * Dependency-light entry point for optional Aljabr capabilities.
 *
 * <p>The facade deliberately has no compile-time dependency on Tensor,
 * neural-network, model-format, or hardware-provider modules. Optional
 * integration artifacts contribute typed capabilities through
 * {@link SdkCapabilityProvider} and Java's explicit ServiceLoader mechanism.
 * Existing algorithm APIs remain the source of truth.</p>
 */
public final class AljabrSdk {

    private final Map<Class<? extends SdkCapability>, SdkCapability> byType;
    private final Map<String, SdkCapability> byId;

    private AljabrSdk(Map<Class<? extends SdkCapability>, SdkCapability> capabilities) {
        this.byType = Collections.unmodifiableMap(new LinkedHashMap<>(capabilities));
        Map<String, SdkCapability> identifiers = new LinkedHashMap<>();
        capabilities.values().forEach(capability -> identifiers.put(capability.id(), capability));
        this.byId = Collections.unmodifiableMap(identifiers);
    }

    /**
     * Discovers optional capabilities using the thread context class loader.
     *
     * @return facade containing all discovered capabilities
     */
    public static AljabrSdk load() {
        ClassLoader context = Thread.currentThread().getContextClassLoader();
        return load(context == null ? AljabrSdk.class.getClassLoader() : context);
    }

    /**
     * Discovers optional capabilities visible to the supplied class loader.
     *
     * @param classLoader class loader used for ServiceLoader discovery
     * @return facade containing all discovered capabilities
     */
    public static AljabrSdk load(ClassLoader classLoader) {
        Objects.requireNonNull(classLoader, "classLoader");
        Builder builder = builder();
        ServiceLoader.load(SdkCapabilityProvider.class, classLoader)
                .forEach(provider -> registerProvider(builder, provider));
        return builder.build();
    }

    @SuppressWarnings({"rawtypes", "unchecked"})
    private static void registerProvider(Builder builder, SdkCapabilityProvider provider) {
        Objects.requireNonNull(provider, "service provider");
        Class<? extends SdkCapability> declaredType =
                Objects.requireNonNull(provider.capabilityType(), "provider capabilityType");
        SdkCapability capability =
                Objects.requireNonNull(provider.create(), "provider capability instance");
        if (!declaredType.isInstance(capability)) {
            throw new IllegalStateException("SDK provider " + provider.getClass().getName()
                    + " declared " + declaredType.getName() + " but created "
                    + capability.getClass().getName());
        }
        builder.register((Class) declaredType, capability);
    }

    /**
     * Creates a builder for explicit, deterministic capability registration.
     *
     * @return new builder
     */
    public static Builder builder() {
        return new Builder();
    }

    /**
     * Finds a capability without failing when its optional artifact is absent.
     *
     * @param capabilityType capability class
     * @param <C> capability type
     * @return capability when registered
     */
    public <C extends SdkCapability> Optional<C> find(Class<C> capabilityType) {
        Objects.requireNonNull(capabilityType, "capabilityType");
        return Optional.ofNullable(byType.get(capabilityType)).map(capabilityType::cast);
    }

    /**
     * Requires a capability and reports a useful error when its optional
     * integration artifact has not been installed or registered.
     *
     * @param capabilityType capability class
     * @param <C> capability type
     * @return registered capability
     * @throws IllegalStateException when the capability is unavailable
     */
    public <C extends SdkCapability> C require(Class<C> capabilityType) {
        Objects.requireNonNull(capabilityType, "capabilityType");
        return find(capabilityType).orElseThrow(() -> new IllegalStateException(
                "Aljabr capability '" + capabilityType.getName()
                        + "' is not available. Add its optional SDK integration artifact."));
    }

    /**
     * Finds a capability by its stable identifier.
     *
     * @param capabilityId stable capability identifier
     * @return capability when registered
     */
    public Optional<SdkCapability> find(String capabilityId) {
        Objects.requireNonNull(capabilityId, "capabilityId");
        return Optional.ofNullable(byId.get(capabilityId.trim()));
    }

    /**
     * Requires a capability by its stable identifier.
     *
     * @param capabilityId stable capability identifier
     * @return registered capability
     * @throws IllegalStateException when the capability is unavailable
     */
    public SdkCapability require(String capabilityId) {
        Objects.requireNonNull(capabilityId, "capabilityId");
        String id = capabilityId.trim();
        return find(id).orElseThrow(() -> new IllegalStateException(
                "Aljabr capability '" + id
                        + "' is not available. Add its optional SDK integration artifact."));
    }

    /**
     * Returns the registered capabilities in deterministic registration order.
     *
     * @return immutable capability collection
     */
    public Collection<SdkCapability> capabilities() {
        return byType.values();
    }

    /**
     * Returns stable identifiers for all registered capabilities.
     *
     * @return immutable identifier set
     */
    public Set<String> capabilityIds() {
        return byId.keySet();
    }

    /**
     * Builder for explicit capability registration, useful for applications
     * that prefer manual wiring over ServiceLoader discovery.
     */
    public static final class Builder {
        private final Map<Class<? extends SdkCapability>, SdkCapability> capabilities =
                new LinkedHashMap<>();
        private final Map<String, Class<? extends SdkCapability>> identifiers =
                new LinkedHashMap<>();

        private Builder() {
        }

        /**
         * Registers a capability instance under its runtime class.
         *
         * @param capability capability instance
         * @return this builder
         * @throws IllegalArgumentException when its type or identifier is already registered
         */
        @SuppressWarnings("unchecked")
        public Builder register(SdkCapability capability) {
            Objects.requireNonNull(capability, "capability");
            return register((Class<SdkCapability>) capability.getClass(), capability);
        }

        /**
         * Registers a capability instance under an explicit capability contract type.
         *
         * @param capabilityType capability interface or class
         * @param capability capability instance
         * @param <C> capability type
         * @return this builder
         * @throws IllegalArgumentException when its type or identifier is already registered
         */
        public <C extends SdkCapability> Builder register(Class<C> capabilityType, C capability) {
            Objects.requireNonNull(capabilityType, "capabilityType");
            Objects.requireNonNull(capability, "capability");
            if (!capabilityType.isInstance(capability)) {
                throw new IllegalArgumentException("Capability " + capability.getClass().getName()
                        + " is not an instance of " + capabilityType.getName());
            }
            String id = Objects.requireNonNull(capability.id(), "capability id").trim();
            if (id.isEmpty()) {
                throw new IllegalArgumentException("SDK capability id must not be blank");
            }
            if (!id.equals(capability.id())) {
                throw new IllegalArgumentException(
                        "SDK capability id must not contain leading or trailing whitespace");
            }

            if (capabilities.containsKey(capabilityType)) {
                throw new IllegalArgumentException("SDK capability type already registered: "
                        + capabilityType.getName());
            }
            Class<? extends SdkCapability> previous = identifiers.putIfAbsent(id, capabilityType);
            if (previous != null) {
                throw new IllegalArgumentException("SDK capability id '" + id
                        + "' is already used by " + previous.getName());
            }
            capabilities.put(capabilityType, capability);
            return this;
        }

        /**
         * Builds an immutable facade snapshot.
         *
         * @return SDK facade
         */
        public AljabrSdk build() {
            return new AljabrSdk(capabilities);
        }
    }
}
