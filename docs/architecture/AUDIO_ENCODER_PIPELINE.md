# Reusable Audio Encoder Pipeline

## Purpose

`aljabr-audio-encoder` provides a small tensor-stage composition contract for
model-owned audio encoders. It standardizes stage ordering, diagnostic names,
and intermediate tensor ownership without imposing one architecture on every
audio model.

## Module boundaries

- `aljabr-spi-audio` remains the low-level audio capability contract.
- `aljabr-audio-core` owns PCM buffers, channel mixing, and resampling.
- `aljabr-audio-encoder` composes model-supplied tensor stages.
- Model modules own feature extraction, chunk planning, padding, positional
  policies, attention semantics, checkpoint mapping, and output interpretation.
- AQLI owns request/session scheduling, streaming, cancellation, and serving.

The encoder module depends on the tensor API only. It does not depend on a model
family, audio codec, backend implementation, or AQLI runtime.

## Stage contract

Each `AudioEncoderStage<C>` borrows its input tensor and returns a distinct,
owned tensor. The pipeline releases intermediate outputs after the next stage
has completed and transfers ownership of the final tensor to the caller.
Closing the pipeline closes its stages in reverse construction order.

The context type `C` is selected by the model adapter. For example, a model may
use a typed immutable record containing chunk boundaries and valid-token
counts, while another model may use a different context type. This avoids a
universal context object with model-specific flags.

## Deliberate non-goals

The pipeline does not standardize:
- waveform decoding or log-Mel extraction;
- chunk size, padding, or overlap;
- packed-sequence boundary semantics;
- causal/non-causal attention, masks, RoPE, or KV caching;
- model checkpoint keys or weight loading;
- streaming/full-duplex scheduling.

These remain explicit model-level policies. The pipeline is a composition and
resource-lifetime utility, not a claim that all audio encoders share the same
numerical architecture.

## Current integration

Qwen3-Omni's tensor transformer stack uses this pipeline with a typed
`int[]` attention-window context. Qwen3-ASR now uses the same contract for
its convolutional subsampler, chunk-reset positions, valid-token packing,
window-bounded transformer layers, and output projection. Its typed context
retains the model-specific chunk count, valid frame count, and attention
boundaries.

These are two concrete consumers with different stage graphs and context
shapes. The shared abstraction standardizes composition and tensor lifetime;
it does not merge their checkpoint formats, numerical attention behavior,
or chunking rules. Additional encoder families can adopt the contract when
their stage boundaries align; no forced migration is required.
