# Aljabr SDK

The dependency-light developer entry point for optional Aljabr capabilities.

This module intentionally has no dependency on Tensor, NN, model formats, or hardware providers. It provides typed capability lookup and explicit registration while leaving numerical and ML implementations in their owning modules.

## Explicit wiring

```java
import tech.kayys.aljabr.sdk.AljabrSdk;

AljabrSdk sdk = AljabrSdk.builder()
        .register(new MyNumericsCapability())
        .build();

MyNumericsCapability numerics = sdk.require(MyNumericsCapability.class);
```

## Optional provider modules

An optional integration module can implement `SdkCapabilityProvider<C>` and register its provider in:

```
META-INF/services/tech.kayys.aljabr.sdk.SdkCapabilityProvider
```

Applications then use:

```java
AljabrSdk sdk = AljabrSdk.load();
MyCapability capability = sdk.require(MyCapability.class);
```

Only provider artifacts present on the application's runtime classpath are discovered. The SDK does not scan arbitrary packages or load model/backend implementations implicitly.

## API styles

Traditional Java, fluent construction, and facade access all converge on the same registered capability object. This module does not introduce alternate numerical semantics or algorithm implementations. Optional adapters will expose existing canonical APIs rather than reimplementing them.

## Dependency behavior

The SDK artifact depends only on the JDK. Add an optional integration artifact only when its capability is needed. A future BOM may align versions, but will not add runtime dependencies.
