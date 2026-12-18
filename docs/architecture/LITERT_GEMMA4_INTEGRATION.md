# LiteRT and Gemma 4 Integration

## Status

Implementation design and compatibility contract. This document does not claim that desktop LiteRT accelerators are executable from Java yet.

## Goals

- Make pre-converted LiteRT / LiteRT-LM Gemma 4 artifacts usable from Aljabr through an optional integration.
- Preserve Aljabr's model-family implementation as the source of model semantics.
- Keep LiteRT and LiteRT-LM distinct: LiteRT provides tensor/runtime execution; LiteRT-LM provides LLM session, token-generation and multimodal orchestration.
- Discover accelerator availability at runtime and expose the selected provider honestly.
- Keep Python, LibTorch and vendor SDKs out of the mandatory Java dependency graph.

## Current repository baseline

- Gemma 4 has a model-family module at `models/aljabr-model-gemma4`.
- Its descriptor already records the LiteRT-LM Gemma 4 checkpoint as metadata-only pending a runner.
- The repository currently has no LiteRT runtime integration module.
- The documented build baseline is JDK 25. JDK 28-specific APIs must not be introduced until the project baseline and CI matrix are deliberately migrated.

## Integration boundary

The planned optional integration belongs under `integration/litert`, not in the Gemma 4 model module and not in AQLI.

Responsibilities:

- Artifact inspection and compatibility validation.
- Runtime adapter and session lifecycle.
- Backend/provider discovery and diagnostics.
- Translation between Aljabr model/session contracts and the supported LiteRT Java/native API.

Non-responsibilities:

- Reimplementing Gemma 4 layers, MoE routing, attention, recurrent state or multimodal preprocessing already owned by model implementations or LiteRT-LM.
- Request scheduling, serving policy, HTTP/gRPC, CLI or deployment; those remain AQLI responsibilities.
- Downloading arbitrary model artifacts implicitly.

## Runtime and accelerator policy

The portable LiteRT API is the preferred integration surface. Provider implementations are optional and independently packaged:

| Provider | Initial target | Requirements |
|---|---|---|
| XNNPACK | CPU baseline | Supported LiteRT desktop runtime |
| ML Drift | GPU baseline | Supported desktop GPU runtime |
| TensorRT RTX | NVIDIA RTX | Supported native/runtime distribution; Windows/Linux |
| Core AI | Apple Neural Engine | Supported Apple platform/runtime distribution |
| OpenVINO | Intel NPU | Supported OpenVINO and device/runtime combination |

Provider selection must be capability-based. A provider is usable only when the runtime, OS, architecture, device, model artifact and required operators are compatible. Do not infer availability from the presence of a GPU/NPU alone.

Fallback is explicit and observable. If a requested provider is unavailable, fail with a diagnostic unless the caller explicitly permits fallback. Never silently label CPU/GPU execution as NPU acceleration.

## Artifact compatibility

Treat the following as separate concerns:

1. Model-family identity and semantic traits (Gemma 4 module).
2. LiteRT model artifact and operator compatibility.
3. LiteRT-LM model/session metadata and generation features.
4. Accelerator-specific compilation/cache artifacts.

Do not assume that a GGUF or Safetensors checkpoint can be loaded directly by LiteRT. Use official pre-converted artifacts or a separately validated conversion pipeline. Validate tokenizer, chat template, special tokens, quantization scheme, tensor layout, modality coverage and model variant.

Initial Gemma 4 validation matrix:

- E2B / E4B: dense text path; image/audio/video only when the selected artifact and runtime explicitly support them.
- 12B: unified/dense model path and supported multimodal inputs.
- 26B-A4B: MoE execution, expert routing and quantized-weight compatibility.
- MTP: separate optional drafter capability; do not imply it is active merely because the base model loads.

Google's December 17, 2026 desktop announcement reports distinct provider-specific paths: TensorRT RTX for RTX long-context Gemma 4 26B-A4B, Core AI for Gemma 4 E2B on Apple Neural Engine, and OpenVINO for Gemma 4 12B on Intel NPU. It also describes JIT compilation/cache behavior, shared weight storage and CUDA MoE/attention kernels, blocked attention on Core AI, and context-length graph selection for OpenVINO. These are validation targets, not assumptions about a generic Java API.

## Long-context and memory requirements

- Model context limit, runtime-supported context, accelerator-supported context and available-memory limit are separate values.
- Make context-length graph selection an artifact/runtime capability, not a Gemma 4 hard-coded branch.
- Account for KV-cache memory, recurrent/hybrid state, model weights, compilation workspace and host-memory requirements.
- Define cache ownership, eviction, invalidation and cleanup. A compiled-engine cache must not outlive the runtime/device resources it references.
- Benchmark cold compilation separately from warm execution.

## Java/native policy

- First verify whether the official desktop LiteRT and LiteRT-LM surfaces expose a supported Java API for each platform.
- Prefer an official Java API when available; otherwise isolate a documented native ABI behind FFM in an optional provider.
- Do not invent JNI bindings, vendor ABI calls, symbols or native library names.
- Do not invoke Python packages, subprocesses or Python-based conversion as a runtime bridge.
- Keep native access opt-in and preserve the repository's current JDK 25 baseline until an explicit JDK migration is completed.

## Delivery sequence

1. Audit official LiteRT and LiteRT-LM Java/native APIs, release versions, artifact formats and platform support.
2. Add the dependency-free Aljabr integration contracts and artifact compatibility tests.
3. Add a CPU reference provider and prove end-to-end Gemma 4 text inference with an official pre-converted artifact.
4. Add GPU/NPU providers independently, each behind optional dependencies and hardware-gated tests.
5. Validate multimodal paths, MoE, long context and MTP separately.
6. Expose the resulting capability metadata to AQLI without moving serving policy into Aljabr.

## Acceptance criteria

- No mandatory Python, LibTorch or vendor SDK dependency.
- A missing accelerator fails or falls back only according to explicit policy.
- The reported provider is the provider actually executing the model.
- Model artifact, tokenizer/template and modality compatibility are checked before execution.
- CPU baseline tests run without accelerator hardware.
- Native resource lifetime and close/failure behavior are tested.
- Performance claims include hardware, OS, runtime/provider version, artifact/quantization, context, warm-up, prefill/decode split, memory and power methodology.
- No model is marked executable based only on a descriptor, tokenizer, converter or artifact metadata.
