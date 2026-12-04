# Aljabr Autograd NN Adapter

This optional module provides NN-specific convenience APIs over the canonical
Tensor reverse-mode engine. It does not implement or own a separate
differentiation graph.

## Differentiable Linear

`DifferentiableLinear` wraps an existing `Linear` module and records
`input × weightᵀ + bias` through the `Variable` facade. Forward operations and
all vector-Jacobian products are delegated to `aljabr-tensor`. It exposes
differentiable weight and bias handles, their registered `Parameter` handles,
and borrowed gradients after backward. The adapter does not apply updates or
own optimizer state.

The adapter currently supports eager F32, rank-two batched input, rank-two
weights, and optional rank-one bias. The context and its borrowed parameter
tensors must remain alive through backward. The adapter checks parameter
identity on each forward/gradient access and fails if a parameter has been
replaced. Create a new adapter and context after replacing or moving
parameters. Returned gradients are borrowed from their leaf tensors and must
not be released independently.

Ordinary `Linear.forward(Tensor)` remains unchanged and has no autograd
dependency. This adapter is opt-in and does not claim general NNModule coverage.
