# Local Qwen audio model support

## Scope

This work targets local inference only. It does not integrate QwenCloud,
DashScope, Alibaba Cloud Model Studio, hosted WebSocket endpoints, API keys,
or remote session billing.

## Model identity and feasibility

The referenced Qwen-Audio-3.1-Live product is documented as a hosted service.
Its service identifier is not evidence of a downloadable checkpoint or a
locally executable architecture. Do not register it as a local model or claim
compatibility with its proprietary full-duplex behavior without official
weights, architecture/configuration, tokenizer/codec assets, and a reproducible
local inference reference.

Official product references:
- https://docs.qwencloud.com/models/qwen-audio-3-1-live
- https://docs.qwencloud.com/developer-guides/speech/qwen-audio-live

The open-weight Qwen3-Omni family is a separate local model family and is the
preferred implementation target:
- Checkpoint: `Qwen/Qwen3-Omni-30B-A3B-Instruct`
- Model card: https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct
- Checkpoint configuration: https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct/resolve/main/config.json
- License: Apache-2.0

The Instruct checkpoint contains both Thinker and Talker components, accepts
text/audio/video input, and generates text/audio output. Its published
architecture includes a 128-bin audio encoder, a MoE Thinker text backbone, a
Talker, a code predictor, and a Code2Wav decoder. The model card demonstrates
local inference and audio generation. It also describes low-latency streaming
responses and natural turn-taking. These capabilities make it a substantially
better local starting point, but they do not establish drop-in equivalence with
the separate Qwen-Audio-3.1-Live service. Validate simultaneous input/output
and interruption behavior independently before advertising full duplex.

Do not conflate Qwen-Audio-3.1-Live with Qwen3-Omni.

## Ownership

- **Aljabr** owns local model architecture, tensor graph, model configuration,
  weight loading/mapping, audio perception/generation components, tokenizer and
  codec integration, and backend execution.
- **AQLI** owns local inference orchestration, session lifecycle, streaming
  input/output, scheduling, cancellation, buffering/backpressure, and serving.
- **Tafkir** may later own fine-tuning, adaptation, datasets, and evaluation.
- Aljabr must not depend on AQLI. AQLI consumes Aljabr's public model and audio
  contracts.

## Existing Aljabr components to audit and reuse

- `spi/aljabr-spi-audio`: `AudioBuffer`, `AudioFormat`, `AudioSource`.
- `spi/aljabr-spi-speech`: speech recognition/synthesis contracts.
- `models/aljabr-model-qwen2-audio`: Qwen2-Audio model-family work.
- `models/aljabr-model-qwen3-asr`: Qwen3-ASR architecture and audio encoder work.
- `models/aljabr-model-qwen3-omni-moe`: model-family metadata plugin plus
  the initial typed checkpoint architecture contract
  (`Qwen3OmniMoeConfig`); executable multimodal/MoE runtime is still pending.

Do not create a second PCM format, audio buffer, speech request, or generic
streaming abstraction before auditing these existing contracts and their
consumers.

## Local implementation phases

1. Establish the exact checkpoint/configuration and supported inference tasks.
   Pin the model revision and retain source config fixtures for reproducibility.
2. Map the checkpoint config into cohesive Java records for audio encoder,
   Thinker, Talker, code predictor, and Code2Wav. The first typed contract is
   `Qwen3OmniMoeConfig`; it accepts a decoded config map so the model module
   does not own or introduce a JSON library. The initial contract includes
   Thinker/Talker attention dimensions, audio encoder window geometry
   (`n_window`, `n_window_infer`, `max_source_positions`), code predictor,
   Code2Wav, and key token IDs. Keep this mapping pinned to the upstream config
   revision and validate dimensions, token IDs, nested config invariants, and
   checkpoint compatibility. Vision configuration remains a
   separate follow-on component rather than being hidden in the audio path.
3. Audit shared Aljabr tensor/model primitives for the required MoE routing,
   audio encoder, multimodal position encoding, Talker/code predictor, and
   codec operations. Extend reusable primitives rather than creating a
   Qwen-only tensor stack.
4. Implement local model components and weight mapping using Aljabr APIs and
   existing backend SPI.
5. Add checkpoint loading and conversion coverage without requiring
   Python/PyTorch in the runtime.
6. Add deterministic component tests and golden end-to-end fixtures against
   trusted reference outputs.
7. Add incremental/chunked speech output and session streaming only where
   checkpoint behavior and causal dependencies support them. Validate live
   microphone input, overlapping speech generation, interruption, and timing
   separately before claiming full duplex.

## Qwen3-Omni audio chunk planning

The first executable audio-path increment is a pure-Java
`Qwen3OmniMoeAudioChunkPlanner`. It implements the checkpoint's model-side
sequence geometry independently of DSP and tensor execution:

- The upstream processor uses the Whisper feature-extractor contract for
  producing audio features; the existing Aljabr Whisper frontend is therefore
  a candidate for reuse at the PCM-to-log-Mel boundary.
- The Omni encoder then splits the feature sequence into fixed
  `2 * n_window` frame chunks (100 frames for the published checkpoint),
  pads chunks to the longest chunk in the planned sample, and retains each
  chunk's valid frame extent. A short sample with no full chunk is not padded
  out to 100 frames.
- Three stride-2, padding-1 convolution stages produce 13 tokens from a full
  100-frame chunk. A partial final chunk is evaluated independently, so
  sequence lengths are chunk-aware (for example, 101 frames produce 14 tokens,
  not 13).
- Flattened valid-token indices remove padded CNN positions. Cumulative
  attention boundaries are emitted at `n_window_infer` intervals (800 frames,
  or eight full chunks for the published checkpoint).

The planner intentionally does not claim to implement the audio encoder,
convolution kernels, streaming microphone ingestion, or Talker. The Qwen3-ASR
encoder itself is not reused: its architecture dimensions, chunk contract, and
attention-window behavior are model-specific even though both families use a
Whisper-compatible feature-extraction boundary. Keep DSP reuse separate from
encoder reuse.

## Reusable audio contract requirements

Audit before extending:
- Explicit sample encoding, sample rate, channel count, and frame alignment.
- Clear buffer ownership/lifetime and zero-copy semantics where genuinely
  supported.
- Frame/chunk boundaries and optional sequence/timestamp metadata.
- Streaming interfaces that do not impose AQLI session semantics on Aljabr.
- Conformance tests for PCM sizing, invalid alignment, ownership, ordering,
  and bounded memory behavior.

No cloud/provider/session/delegation concepts belong in Aljabr SPI.

## Acceptance criteria

- All inference executes locally with model weights on supported Aljabr
  backends.
- No Python, PyTorch, cloud API, or hosted provider is required at runtime.
- Model identity and supported tasks match the actual checkpoint.
- No claim of Qwen-Audio-3.1-Live equivalence without its local weights and
  verified architecture.
- Existing Qwen audio/Omni implementations are reused rather than duplicated.
- CPU is the correctness baseline; Metal/CUDA acceleration is capability-
  detected and tested independently.


## Backend-native acoustic convolution stem

`Qwen3OmniMoeAudioConv2dFrontend` now provides the model-specific, tensor-backed
Conv2D stem. It consumes equally padded `[chunks, 1, melBins, frames]` tensors
and performs three 3x3, stride-2, padding-1 convolutions, GELU after each
convolution, channel/frequency flattening, and the bias-free `conv_out`
projection. It returns `[chunks, encodedFrames, modelDimension]`.

The implementation delegates convolution, GELU, transpose, contiguous layout,
reshape, and projection to Aljabr tensors and NN modules. Checkpoint parameters
are passed in native Conv2D OIHW and Linear [out,in] layouts. This is the
backend-native path; it does not copy the scalar Qwen3-ASR correctness oracle
or add a dependency from Qwen3-Omni to the Qwen3-ASR model module.

The planner was also aligned to the upstream single-sample padding contract:
chunks are padded to the longest chunk in the sample. Thus a sample shorter
than 100 frames is not artificially padded to 100 before the convolution
shape calculation. Valid-token indices use that actual padded CNN width.
Batch-wide padding remains a batching concern and should be handled by a
future batch planner rather than hidden in this single-sample planner.

This convolution increment is now followed by the tensor-backed transformer path:
`Qwen3OmniMoeAudioSinusoidalPositions` is a thin model adapter over the shared
`aljabr-nn` `SinusoidalPositionEncoding`; positions are broadcast to each
chunk independently. `Qwen3OmniMoeAudioTransformerLayer` composes model-specific
pre-normalization and GELU feed-forward behavior around the shared
`aljabr-nn` `MultiHeadSelfAttention`; and
`Qwen3OmniMoeAudioTransformerStack` executes all configured layers followed
by `ln_post`, `proj1`, GELU, and `proj2`. The stack accepts packed,
position-enriched valid tokens and explicit cumulative attention-window
boundaries. It deliberately leaves chunk planning, padded-token selection,
and the PCM/log-Mel frontend as separate stages.


### Conv2D checkpoint mapping

`Qwen3OmniMoeAudioConv2dCheckpointMapper` describes the seven audio-stem
tensors under `thinker.audio_tower`: the three Conv2D weight/bias pairs and
the bias-free `conv_out.weight`. It validates OIHW convolution shapes and the
flattened channel/frequency projection shape, while leaving the 32 transformer
layers and `ln_post/proj1/proj2` to their own components.

`Qwen3OmniMoeAudioConv2dFrontendFactory` retains the named Aljabr parameter
handles without copying checkpoint payloads. The factory keeps source-map
ownership with the caller and gives the frontend independent retained handles.

`Qwen3OmniMoeAudioTransformerCheckpointMapper` validates the 32 encoder
layers plus `ln_post`, `proj1`, and `proj2` tensor names, shapes, and supported
checkpoint dtypes. Its canonical bindings feed the layer/output-head factories.
Each layer factory retains its own parameter handles, and the stack factory
assembles the configured layer count without changing the caller's ownership.

Reference implementation: [Hugging Face Qwen3-Omni audio encoder](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_omni_moe/modular_qwen3_omni_moe.py).


## Qwen3-Omni residual code prediction

The code-predictor path is split into three independently testable pieces:

- `Qwen3OmniMoeCodePredictorLayer` implements one Qwen decoder block.
- `Qwen3OmniMoeCodePredictor` owns the residual-code embedding tables, Talker-to-predictor projection, decoder stack, final normalization, and per-codebook logits heads.
- `Qwen3OmniMoeCodePredictorGenerator` owns the frame-local autoregressive loop. It accepts the already-generated first code, its embedding from the Talker's codec embedding table, and the final Talker hidden state.

The generator follows the short-sequence re-prefill strategy. It projects the Talker hidden state and first-code embedding into predictor width, runs the predictor, samples residual group 1, embeds that code using residual embedding table 0, projects and appends it, then repeats for the remaining groups. Each step recomputes the full short prefix; no KV cache or persistent cross-request state is introduced.

Sampling is an injected `CodePredictorSampler`. `GreedyCodePredictorSampler` is the portable baseline and currently materializes a one-row logits tensor on the host. Backend-native stochastic/top-k/top-p implementations can be added behind the same contract without coupling sampling policy to the model stack.

The residual-code embedding tables use Talker hidden width, while decoder layers and vocabulary heads use predictor hidden width; `small_to_mtp_projection` bridges those dimensions. Keep the Talker layer-0 codec embedding outside the predictor checkpoint module because it belongs to the main Talker model.

The current generator supports one frame at a time. It does not implement batched frame scheduling, Talker token generation, Code2Wav, streaming sessions, cancellation, or full-duplex behavior. AQLI may later orchestrate frame scheduling and stream lifecycle after Aljabr exposes a validated model-level generation contract.

Reference generation structure: [vLLM-Omni Qwen3 code predictor](https://github.com/vllm-project/vllm-omni/blob/main/vllm_omni/model_executor/models/common/qwen3_code_predictor.py).



### Talker frame handoff

`Qwen3OmniMoeTalkerFrameOutput` is the model-level, single-frame boundary
between Talker decoding and residual code prediction. It groups the Talker's
layer-0 codec code, its embedding from the main Talker codec table, and the
final Talker hidden state. Construction validates the shared backend and
single-frame tensor geometry. Its tensors are borrowed: the Talker (or its
caller) owns their lifetime, and the code-predictor generator does not close
them. `Qwen3OmniMoeCodePredictorGenerator.generate(frame, sampler)` consumes
this handoff and returns all code groups for that frame.

This is an integration contract, not a Talker implementation. It does not
produce layer-0 tokens, schedule multiple frames, or implement streaming,
Code2Wav, or full-duplex behavior.

### Talker codec output head

`Qwen3OmniMoeTalkerCodecHead` implements the tied Talker codec projection
and lookup table. The upstream checkpoint ties `codec_head.weight` to
`model.codec_embedding.weight`; the Aljabr component therefore owns one
weight tensor and uses it for both hidden-state projection and token embedding.
This avoids registering the same tensor with two independently closing NN
modules.

The head accepts the mapped codec weight, exposes `logits(hiddenStates)`,
and creates a `Qwen3OmniMoeTalkerFrameOutput` after the caller selects the
layer-0 code. The frame embedding is newly allocated and caller-owned; the
Talker hidden state is borrowed. This is the output-head boundary only: the
Talker decoder, token-generation loop, cache, and sampling policy are not
implemented by this component.

### Talker checkpoint schema

`Qwen3OmniMoeTalkerCheckpointMapper` validates the main Talker decoder
namespace independently of the residual code predictor. It covers the
Talker codec embedding, final norm, attention projections and per-head Q/K
norms, sparse expert router and expert matrices, and the shared expert path.
It binds already-decoded tensors without copying them and leaves the
`talker.code_predictor.*` namespace untouched.

The Talker codec output projection is tied to
`talker.model.codec_embedding.weight`; the schema does not require a second
`codec_head.weight` allocation. This increment establishes checkpoint
shape/name validation only. It does not yet execute Talker attention or MoE
layers, or implement autoregressive generation.



### Talker top-k router

`Qwen3OmniMoeTalkerTopKRouter` computes the Talker router's linear scores,
applies softmax across experts, selects the configured top-k experts per token,
and optionally renormalizes the selected probabilities. Equal probabilities
are resolved by ascending expert index for deterministic routing.

The router owns its mapped `[experts, hidden]` weight. Its current selector
materializes probabilities on the host because the Tensor API does not yet
provide backend-native top-k/gather operations. Consequently this is an
inference routing boundary with detached route decisions, not a differentiable
training implementation or an optimized sparse-expert kernel. The expert
feed-forward execution and shared-expert contribution remain separate follow-up
work.


### Talker sparse MoE feed-forward block

`Qwen3OmniMoeTalkerSparseMoeBlock` composes the top-k router with the
checkpoint's packed expert matrices and shared expert projections. For each
selected expert it gathers the routed token rows, applies the expert's
gated-SiLU MLP, scales each row by its selected router probability, and
accumulates the result at the original token indices. The shared expert runs
for every token; its gated-SiLU output is multiplied by the sigmoid of the
shared-expert gate projection and added to the routed result.

The block accepts flattened `[tokens, hidden]` states, matching the current
Talker decoder-layer convention. It owns the mapped router, expert, and shared
expert tensors. Packed expert matrices are expanded into per-expert linear
modules at construction, so this implementation is a correctness-first
portable path rather than a fused sparse kernel. The router's top-k decision
still materializes probabilities on the host; backend-native top-k and fused
expert dispatch remain future optimization work.

This component implements the feed-forward sub-block only. It does not yet
compose Talker attention, residual/norm placement, token sampling, or
autoregressive Talker generation.


### Talker decoder layer

`Qwen3OmniMoeTalkerDecoderLayer` now composes the mapped Talker attention
and sparse feed-forward parameters into one pre-normalized decoder block.
Its attention path applies input RMSNorm, Q/K/V projections, per-head Q/K
RMSNorm, split-half RoPE, causal GQA, and the output projection. The block
then applies the attention residual, post-attention RMSNorm, sparse MoE
(including the gated shared expert), and the feed-forward residual.

The layer accepts flattened `[tokens, hidden]` states and optional explicit
position IDs. The default position sequence begins at zero. It deliberately
does not provide a KV cache, incremental decoding, a Talker stack, or token
sampling yet. The upstream Talker config default `norm_topk_prob=false` is
used for routing; callers needing a non-default checkpoint setting should
supply an explicit router configuration in a later config/API increment.


### Talker decoder stack

`Qwen3OmniMoeTalkerDecoder` now composes the configured Talker decoder
layers in checkpoint order and applies the checkpoint's final
`model.norm.weight` RMSNorm. It accepts flattened `[tokens, hiddenSize]`
states, supports sequential positions or caller-supplied one-dimensional
position IDs, and validates the final norm backend and shape.

The tied codec embedding/output projection remains in
`Qwen3OmniMoeTalkerCodecHead`; the decoder does not duplicate or take
ownership of that shared tensor. The decoder owns the per-layer parameters
and final norm passed to it. It does not yet implement KV-cache state,
incremental token generation, sampling, Code2Wav, or streaming.
