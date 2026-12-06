# Aljabr SDK — Numerics adapter

Optional adapter exposing the canonical `:plugins:ml:aljabr-numerics` primitives through the dependency-light SDK capability registry.

Add `:plugins:ml:aljabr-sdk-numerics` when numerical helpers are needed. The adapter delegates to existing `Tolerance`, `NumericalPrecision`, `StableNorm`, `RandomSource`, and `NumericalChecks` APIs; it does not reimplement them.

```java
var sdk = AljabrSdk.load();
var numerics = sdk.require(NumericsCapability.class);

var norm = numerics.newStableNorm();
norm.add(3.0);
norm.add(4.0);
double length = norm.value();
```

The adapter is discovered through Java `ServiceLoader`. Applications may also register `DefaultNumericsCapability` explicitly with `AljabrSdk.builder()`.
