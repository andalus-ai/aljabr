# Stable Diffusion ResNet checkpoint mapping

Aljabr's Stable Diffusion model-family adapters translate Diffusers parameter
names into Aljabr module state names. They do not decode checkpoint files.
Safetensors and other storage adapters remain responsible for decoding and
providing tensor names, shapes, and values.

## ResNet block mapping

`StableDiffusionResnetBlockCheckpointMapper` maps one additive-timestep
Diffusers `ResnetBlock2D` namespace to Aljabr's `ResnetBlock2D`:

| Diffusers source | Aljabr destination |
| --- | --- |
| `norm1.weight/bias` | `norm1.weight/bias` |
| `conv1.weight/bias` | `conv1.weight/bias` |
| `time_emb_proj.weight/bias` | `time_emb_proj.weight/bias` |
| `norm2.weight/bias` | `norm2.weight/bias` |
| `conv2.weight/bias` | `conv2.weight/bias` |
| `conv_shortcut.weight/bias` | `conv_shortcut.weight/bias` (when configured) |

Convolution tensors use OIHW shapes. Linear tensors use [output, input]
shapes. Normalization tensors use [channels]. Required names and shapes are
validated; unrelated keys from the containing UNet are allowed.

The mapper currently covers the additive timestep embedding variant and
Aljabr's 3x3 convolutions, GroupNorm affine parameters, and optional 1x1
shortcut. It does not claim support for scale/shift (AdaGN) ResNets, alternate
kernel/padding policies, or every Diffusers version.

## Full UNet compatibility status

The current `UNet2DConditional` remains a general topology scaffold. Its
encoder/decoder module registration and sampling topology are not yet a
one-to-one representation of Diffusers' `DownBlock2D`, `CrossAttnDownBlock2D`,
`UpBlock2D`, and `CrossAttnUpBlock2D` hierarchies. A complete mapper must
wait for an explicit family-compatible architecture/configuration and must
validate every module and parameter against official checkpoint metadata.
Transformer-block and ResNet-block mapping are necessary building blocks,
not proof of end-to-end checkpoint compatibility.

Flux joint-attention mapping remains a separate model-family concern.
