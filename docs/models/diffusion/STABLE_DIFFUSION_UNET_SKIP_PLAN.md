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

This plan does not claim that the generic `UNet2DConditional` implements the
Diffusers execution graph. The dedicated
`StableDiffusionUNet2DConditionModel` now consumes the plan to coordinate the
family down/mid/up blocks, validate skip counts and widths, and require every
produced residual to be consumed exactly once. It accepts the reusable input,
time-embedding, and output modules from its caller; model construction,
complete checkpoint parameter coverage, and numerical parity remain separate
validation milestones.
