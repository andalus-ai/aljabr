# Qwen3-ASR Conv2D acoustic frontend

## Scope

`Qwen3AsrConv2dFrontend` is a scalar Java correctness reference for the three-stage acoustic convolution stem and final channel/frequency projection. It consumes one already-computed log-Mel chunk; it does not decode media or calculate the log-Mel representation.

## Upstream geometry

The checkpoint uses three Conv2D layers, each with a 3x3 kernel, stride 2 and padding 1, with GELU after each stage. For the 1.7B-hf configuration, the input has 128 Mel bins and each convolution has 480 output channels. The frequency axis becomes 128 -> 64 -> 32 -> 16. A channel-major/frequency-minor flatten per time step feeds a bias-free linear projection from 7680 to 1024.

A 100-frame chunk produces 50 -> 25 -> 13 time positions. The caller adds the fixed sinusoidal position embedding separately, resetting positions for each independent convolution chunk.

Reference: [Hugging Face Transformers Qwen3-ASR implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_asr/modeling_qwen3_asr.py).

## Ownership and performance

Checkpoint kernels use OIHW layout and are retained by reference to avoid duplicating model-sized allocations. Callers must treat all supplied arrays as immutable while inference is active. Input is not mutated; output is newly allocated.

This implementation is intentionally a scalar correctness oracle for small deterministic fixtures. A full 480-channel checkpoint is computationally expensive on this path. Do not use it as the production execution path. The next integration must lower the same operations to Aljabr tensor/NN primitives and backend Conv2D/GELU/linear kernels, with intermediate activation comparisons against upstream. The erf approximation used by this reference GELU is not a substitute for checkpoint-level numerical parity.

## Boundary

Input is decoded PCM transformed into model log-Mel features by the existing Aljabr audio frontend. Suling remains responsible for encoded media and codec/container handling. This class adds no codec, file, or Suling dependency.
