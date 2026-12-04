# Aljabr Autograd

This optional module provides a convenient, context-scoped API over the
canonical eager reverse-mode differentiation engine in `aljabr-tensor`.

## API

Create an `AutogradContext`, wrap caller-owned leaf tensors as `Variable`
instances, compose supported Tensor operations, and call `backward()` on a
scalar result or supply an upstream gradient for a non-scalar result:

```java
try (AutogradContext context = new AutogradContext()) {
    Variable x = context.variable(input);
    Variable loss = x.mul(x).mean();
    loss.backward();
    Tensor gradient = x.grad(); // borrowed from the input tensor
}
```

## Ownership and execution

- `aljabr-tensor` is the single source of truth for graph recording, operation
  semantics, vector-Jacobian products, and gradient accumulation.
- `Variable` is a lightweight wrapper. It does not maintain a second graph or
  duplicate backward rules.
- Leaf tensors are borrowed. Their original `requiresGrad` setting is restored
  when the context closes.
- Intermediate tensors created through `Variable` operations are owned by the
  context and released in reverse creation order on close.
- Gradients are owned by their leaf tensors. `Variable.grad()` returns a
  borrowed reference and must not be released independently.
- A context is single-use for successful backward execution and is intended to
  be confined to one thread.
- The facade retains its initial F32 restriction. Backend and operation support
  is determined by the canonical Tensor implementation.
- Broadcasting, reductions, matrix multiplication, and other differentiable
  operations use the Tensor engine's registered VJP rules.

## Architecture

Do not add derivative formulas or graph traversal to this module. New
operations and their VJPs belong in `aljabr-tensor` and must be covered by its
eager/lazy tensor autograd conformance tests. This module may add ergonomic
wrappers and lifecycle helpers, but must not become a competing implementation.

The optional `aljabr-autograd-nn` adapter may continue to expose NN-specific
convenience APIs while delegating differentiation to this shared Tensor engine.

## Validation

The module tests exercise the facade against the CPU Tensor autograd engine.
A successful build/test run is required before claiming runtime validation.
