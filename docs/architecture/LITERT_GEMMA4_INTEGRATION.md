# LiteRT and Gemma 4 Integration

## Status

Implementation design and compatibility contract. This document does not claim that Aljabr has an executable LiteRT provider yet.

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
- Translation between Aljabr model/session contracts and the supported LiteRT-LM JVM API.

Non-responsibilities:

- Reimplementing Gemma 4 layers, MoE routing, attention, recurrent state or multimodal preprocessing already owned by model implementations or LiteRT-LM.
- Request scheduling, serving policy, HTTP/gRPC, CLI or deployment; those remain AQLI responsibilities.
- Downloading arbitrary model artifacts implicitly.

## Confirmed upstream API surface

Google documents the Maven artifact `com.google.ai.edge.litertlm:litertlm-jvm` for JVM desktop applications on Linux, macOS and Windows. The SDK is Kotlin-first but runs on the JVM and exposes Engine, Conversation and lower-level Session APIs. The documented lifecycle is initialize engine, create/close conversation or session, then close engine.

The JVM API documents:

- CPU, GPU and NPU backend selections.
- Separate vision and audio backend selections.
- Synchronous message generation and callback-based streaming.
- Lower-level prefill/decode session operations and stream cancellation.
- Multimodal content types including image and audio where the model supports them.
- Optional MTP/speculative decoding controls.

Aljabr should first validate Java source interoperability against the published JVM artifact. Do not add a Kotlin source-set merely because the upstream SDK is implemented in Kotlin. If a small Kotlin coroutine bridge proves unavoidable for a required API, isolate it in an optional adapter and keep the public Aljabr API Java-first.

## Runtime and accelerator policy

The portable LiteRT-LM JVM API is the first runtime integration candidate. Provider implementations remain optional and independently packaged:

| Provider | Initial target | Requirements / caveats |
|---|---|---|
| CPU / XNNPACK | Desktop baseline | Supported LiteRT-LM JVM distribution and model |
| GPU / ML Drift | Desktop GPU | Supported GPU runtime and model artifact |
| NVIDIA TensorRT RTX | NVIDIA RTX | Upstream currently documents a vendor SDK package distributed through Python packaging; a Python-free Java distribution path must be proven before claiming support |
| Apple Core AI | Apple Neural Engine | Verify native provider distribution and macOS compatibility |
| OpenVINO | Intel NPU | Verify native provider distribution and device/runtime compatibility |

Important: upstream uses the generic `NPU` backend selector for some vendor accelerators. In particular, NVIDIA TensorRT-RTX is selected through `Backend.NPU` despite targeting an RTX GPU. Therefore, never equate the SDK enum name with the physical device class. Expose both the requested runtime backend and the resolved provider/device identity.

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

Google's December 17, 2026 desktop announcement reports distinct provider-specific paths: TensorRT RTX for RTX long-context Gemma 4 26B-A4B, Core AI for Gemma 4 E2B on Apple Neural Engine, and OpenVINO for Gemma 4 12B on Intel NPU. It also describes JIT compilation/cache behavior, shared weight storage and CUDA MoE/attention kernels, blocked attention on Core AI, and context-length graph selection for OpenVINO. These are validation targets, not assumptions about a generic Java API. The announced NVIDIA performance comparison explicitly excludes MTP; MTP must be benchmarked separately.

## Long-context and memory requirements

- Model context limit, runtime-supported context, accelerator-supported context and available-memory limit are separate values.
- Make context-length graph selection an artifact/runtime capability, not a Gemma 4 hard-coded branch.
- Account for KV-cache memory, recurrent/hybrid state, model weights, compilation workspace and host-memory requirements.
- Define cache ownership, eviction, invalidation and cleanup. A compiled-engine cache must not outlive the runtime/device resources it references.
- Benchmark cold compilation separately from warm execution.

## Java/native policy

- Use the official JVM artifact as the first candidate; validate direct Java interoperability and exact published versions before wiring it into a module.
- Prefer official supported provider libraries. If a provider is only distributed through a Python environment, do not treat it as satisfying the Python-free runtime requirement.
- Use FFM only for a documented stable native ABI where the official JVM API does not cover the needed capability.
- Do not invent JNI bindings, vendor ABI calls, symbols or native library names.
- Do not invoke Python packages, subprocesses or Python-based conversion as a runtime bridge.
- Keep native access opt-in and preserve the repository's current JDK 25 baseline until an explicit JDK migration is completed.

## Delivery sequence

1. Validate the official JVM artifact from Java: dependency resolution, public API access, lifecycle, synchronous inference, callback streaming and native cleanup.
2. Add the smallest optional integration module and Aljabr adapter contracts; keep the upstream SDK behind the adapter.
3. Prove end-to-end Gemma 4 text inference on CPU using an official pre-converted artifact.
4. Add GPU and NPU providers independently, each with a proven Python-free native distribution and hardware-gated tests.
5. Validate multimodal paths, MoE, long context and MTP separately.
6. Expose the resulting capability metadata to AQLI without moving serving policy into Aljabr.

## Acceptance criteria

- No mandatory Python, LibTorch or vendor SDK dependency.
- A missing accelerator fails or falls back only according to explicit policy.
- The reported provider is the provider actually executing the model.
- Model artifact, tokenizer/template and modality compatibility are checked before execution.
- CPU tests run without accelerator hardware.
- Native resource lifetime and close/failure behavior are tested.
- Performance claims include hardware, OS, runtime/provider version, artifact/quantization, context, warm-up, prefill/decode split, memory and power methodology.
- No model is marked executable based only on a descriptor, tokenizer, converter or artifact metadata.
