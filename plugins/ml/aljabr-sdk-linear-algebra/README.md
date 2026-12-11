# Aljabr SDK — Linear Algebra adapter

Optional adapter exposing the canonical `:plugins:ml:aljabr-linear-algebra` API through the dependency-light SDK capability registry.

Add `:plugins:ml:aljabr-sdk-linear-algebra` only when dense linear algebra is needed. It exports the existing `Matrix`, `Vector`, and decomposition types and delegates to the owning module for QR, pivoted QR, LU, Cholesky, LDL^T (symmetric indefinite), SVD, symmetric eigen and general eigen decomposition.

```java
var sdk = AljabrSdk.load();
var la = sdk.require(LinearAlgebraCapability.class);

var a = la.matrix(new double[][] {{4.0, 1.0}, {1.0, 3.0}});
var factor = la.cholesky(a);
var solution = factor.solve(la.vector(1.0, 2.0));
```

The adapter is discovered through Java `ServiceLoader`. Applications may also register `DefaultLinearAlgebraCapability` explicitly. The linear-algebra artifact already exports its Numerics dependency because public decomposition signatures use `Tolerance`; this adapter does not add a second Numerics dependency path.

For choosing a decomposition and interpreting rank/conditioning diagnostics, see the [factorization guide](../aljabr-linear-algebra/docs/factorization-guide.md) in the owning module.
