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

The open-weight Qwen3-Omni family is a separate model family and is the
preferred local starting point:
- https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct

Do not conflate Qwen-Audio-3.1-Live with Qwen3-Omni or imply that the latter
reproduces the former's full-duplex/live delegation behavior.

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
- `models/aljabr-model-qwen2-audio`: Qwen2-Audio implementation.
- `models/aljabr-model-qwen3-asr`: Qwen3 ASR implementation.
- `models/aljabr-model-qwen3-omni-moe`: Qwen3-Omni multimodal implementation.

Inspect the actual model implementation, configs, tensor operators, weight
mapping, tokenizer, audio encoder/decoder, and generation path before adding
classes. Extend existing cohesive components; do not create duplicate model
families or god classes.

## Local implementation phases

1. Establish the exact Qwen3-Omni checkpoint/configuration and supported
   inference tasks. Record the model card, license, weight format, tensor
   shapes, tokenizer, audio codec, and upstream reference implementation.
2. Audit the existing Qwen3-Omni module and identify missing architecture
   components versus missing runtime/streaming support.
3. Implement or complete model-side audio perception and speech generation
   using Aljabr tensor/model APIs and existing backend SPI.
4. Add weight loading and conversion coverage for the published checkpoint
   formats without requiring Python/PyTorch in the runtime.
5. Add deterministic component tests and golden end-to-end fixtures against
   trusted reference outputs.
6. Add chunked/streaming inference only where the published model architecture
   and causal behavior support it. Do not label offline chunking as full duplex.
7. Keep full-duplex conversational behavior as a separate capability requiring
   a genuinely local model trained for simultaneous perception and generation.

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
