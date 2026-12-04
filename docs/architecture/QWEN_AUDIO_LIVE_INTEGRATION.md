# Qwen-Audio-3.1-Live integration boundary

## Status

Architecture and implementation plan. This document does not claim that the hosted
Qwen-Audio-3.1-Live service is executable locally through Aljabr.

## Product facts

Qwen-Audio-3.1-Live (service model ID: `qwen-audio-3.1-live`) is a hosted
Alibaba Cloud Model Studio / QwenCloud real-time speech service. The published
integration is WebSocket-first, with optional WebRTC or AOQ media transport.
The service currently exposes no downloadable weights for local execution.

The connection URL selects the hosted service with
`model=qwen-audio-3.1-live`; the session configuration separately selects the
foreground speech model (the current quickstart uses
`qwen-audio-4.0-realtime-preview`). Do not conflate these two model identities.

Official references:
- https://docs.modelstudio.console.alibabacloud.com/en/model-studio/qwen-audio-3-1-live
- https://docs.qwencloud.com/developer-guides/speech/qwen-audio-live

## Ownership

- **Aljabr** owns reusable audio data and compute contracts: PCM format/sample
  metadata, bounded audio buffers, frame/chunk representations, and reusable
  audio/model primitives.
- **AQLI** owns hosted-service connectivity, WebSocket lifecycle, session
  orchestration, turn-taking, cancellation, admission, streaming delivery,
  deployment configuration, and operational telemetry.
- **Tafkir** may later own fine-tuning and dataset workflows if a compatible
  trainable model/weights become available. The hosted Live service itself does
  not expose model tuning.
- AQLI may depend on published Aljabr audio contracts. Aljabr must never depend
  on AQLI or embed QwenCloud credentials, endpoints, session policy, or serving
  lifecycle.

## Existing Aljabr building blocks to reuse

The repository already has:
- `spi/aljabr-spi-audio`: `AudioBuffer`, `AudioFormat`, and `AudioSource`.
- `spi/aljabr-spi-speech`: speech recognition/synthesis request, result,
  segment, and output contracts.
- `models/aljabr-model-qwen2-audio`: local Qwen2-Audio model-family work.
- `models/aljabr-model-qwen3-asr`: Qwen3 ASR model-family work.
- `models/aljabr-model-qwen3-omni-moe`: multimodal model-family work.

Do not create a second PCM format, audio buffer, speech request, or generic
streaming abstraction before auditing these existing contracts and their
consumers.

## Required Aljabr increment

Audit the existing audio contracts against the requirements of a live duplex
consumer. Extend them only where a reusable data/compute semantic is missing:

1. Explicit sample encoding, sample rate, channel count, and frame alignment.
2. Immutable or clearly-owned audio frame/chunk views with deterministic
   lifetime and no implicit copy claims.
3. Sequence/timestamp metadata when it is a property of the audio stream data,
   not of a provider session.
4. Bounded-buffer/backpressure primitives only if they are reusable beyond
   AQLI and fit the existing SPI ownership.
5. Conformance tests for PCM frame sizing, odd-byte rejection for 16-bit PCM,
   ownership, ordering metadata, and buffer boundaries.

Do not add WebSocket, WebRTC, QwenCloud, API-key, turn-detection, conversation
session, or task-delegation types to Aljabr.

## Local model support is a separate track

The hosted Live service must not be represented as a locally loadable model.
Continue to treat Qwen2-Audio, Qwen3-ASR, Qwen3-Omni, and future downloadable
Qwen audio checkpoints as independent model-family implementations. A future
local full-duplex model implementation may reuse the audio contracts, but it
must be based on published architecture/configuration/weights and have
independent correctness tests.

## Acceptance criteria

- No dependency from Aljabr to AQLI, QwenCloud SDKs, or serving frameworks.
- Existing audio/speech contracts are reused or deliberately evolved; no
  duplicate parallel API.
- No hosted model is advertised as local inference.
- Audio format and buffer semantics are tested independently of any provider.
- Public API additions remain usable by third-party Java applications.
