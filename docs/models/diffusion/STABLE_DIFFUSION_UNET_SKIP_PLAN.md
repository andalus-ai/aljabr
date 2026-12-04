# Stable Diffusion UNet skip topology

`StableDiffusionUNetSkipPlan` derives a deterministic skip ledger from
`StableDiffusionUNetConfig`. It is an execution-independent architecture
contract; it does not allocate tensors or instantiate the UNet.

The down path contributes:
- the `conv_in` output;
- every ResNet output in each down block;
- each downsampler output (except after the final down block).

The up path consumes the ledger in reverse order. Each up-block ResNet is
paired with exactly one skip tensor, and the plan records the source path,
consumer path, skip width, and concatenated input width. An unbalanced
configuration is rejected rather than silently dropping or reusing skips.

For the standard four-stage SD 1.x/2.x profile, the plan contains 12 produced
and 12 consumed skip tensors: one initial feature, eight down-block ResNet
features, and three downsampler features.

This plan does not claim that the current generic `UNet2DConditional`
implements the Diffusers execution graph. In particular, its current
encoder/decoder stages do not expose all intermediate ResNet outputs and
its decoder sampling ownership is different. A dedicated family model must
consume this plan and establish exact registration and forward semantics
before whole-checkpoint compatibility is claimed.
