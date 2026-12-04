# EmbeddingGemma 2 runner readiness

**Status: reference components available; registered inference runner pending.**

This note distinguishes implemented model operations from a model that applications can actually load and execute through Aljabr's inference APIs.

## Implemented reference components

The `aljabr-model-embedding-gemma2` module contains:

- Text configuration validation and task formatting.
- Checkpoint tensor mappers for text, vision and multimodal projection weights.
- Float32 reference operations for the bidirectional text backbone.
- A Gemma4-compatible image processor, vision tower, spatial pooling and image-to-text soft-token projection.
- `EmbeddingGemma2VisionImagePipeline`, which accepts decoded image samples and returns text-hidden soft-token sequences.
<<<<<<< HEAD
=======
- A Gemma4-compatible audio feature extractor, shared-PCM adapter, Conformer audio tower, audio checkpoint mapper and Safetensors loader.
- `EmbeddingGemma2AudioSafetensorLoader.loadComponents(...)`, which loads the audio tower and audio-to-text bridge from the same checkpoint session, while keeping session ownership explicit for caller-managed mapping.
- `EmbeddingGemma2AudioProcessor`, which composes decoded PCM preparation, model-specific log-Mel extraction, validity masks and audio-placeholder budgeting.
- `EmbeddingGemma2AudioMultimodalEncoder`, which inserts projected audio soft tokens into an expanded text prompt and exposes token-level plus mean-pooled embedding outputs.
- A synthetic multimodal-forward integration test covering PCM preprocessing, placeholder expansion, audio tower execution, modality projection, text-backbone execution and pooling.
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
- `EmbeddingGemma2MultimodalEncoder`, which combines projected image tokens with an expanded text prompt and executes the reference text backbone.

These components are useful foundations for parity work and runner integration. They do not, by themselves, constitute a loadable inference model.

<<<<<<< HEAD
=======
## Audio validation evidence and limits

The current test coverage is deliberately split into distinct evidence levels:

1. **Component and geometry tests:** deterministic frontend, mask, frame/token geometry, checkpoint-mapping and tower-shape tests exercise the Java implementation. The published token-count fixtures cover representative waveform lengths; they do not establish numerical parity of the complete audio tower.
2. **Synthetic multimodal composition:** the integration test uses small deterministic weights to exercise the complete in-process composition from PCM through audio soft tokens and the text backbone. It proves the components connect and preserve expected shapes; it is not a checkpoint-backed quality or parity result.
3. **Official-checkpoint forward validation:** the opt-in waveform-to-audio-tower test is enabled with `ALJABR_EMBEDDING_GEMMA2_RUN_AUDIO_FORWARD=true` and a real checkpoint path. It checks finite tower outputs and mask/shape behavior for a deterministic waveform. It does not, by itself, prove text/audio embedding-space alignment.
4. **Numerical reference parity:** the optional Hugging Face reference exporter and parity test use `ALJABR_EMBEDDING_GEMMA2_AUDIO_REFERENCE` to compare the Java frontend/tower against pinned reference outputs. This must be run with the selected official checkpoint and recorded fixtures before audio is described as parity-validated.

Do not conflate these levels. In particular, a passing synthetic integration test or a successful checkpoint load is not evidence that the model's audio vectors match the published implementation or are retrieval-compatible with text vectors.

>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
## Explicit integration gaps

The model-family plugin currently reports:

- `supported_modalities=text`
- `deferred_modalities=image,audio,video`
- `runner_status=not_registered_until_forward_path_is_complete`

The module README also states that no `EmbeddingModelRunner` is registered. This conservative declaration must remain until the registered runtime path has been tested. Do not change the modality descriptor simply because a reference image pipeline exists.

Remaining work includes:

<<<<<<< HEAD
1. Complete tokenizer execution and prompt/image-placeholder expansion from the selected checkpoint's processor contract.
2. Complete checkpoint deserialization and connect decoded weights to the text and vision reference components.
3. Complete the model's embedding task path, including pooling, Matryoshka dimension selection and normalization, with exact model-defined behavior.
4. Implement and register an `EmbeddingModelRunner` through Aljabr's public inference SPI.
5. Validate the complete forward pass against a published reference implementation and real checkpoint tensors.
6. Verify text-query and image-document vectors inhabit the same trained embedding space. Matching dimensions are not sufficient.
7. Validate CPU and any claimed accelerator backend, memory ownership, cancellation and deterministic cleanup.
8. Only then advertise image support in the model-family descriptor.
=======
1. Complete tokenizer execution and prompt/audio/image-placeholder expansion from the selected checkpoint's processor contract.
2. Complete checkpoint deserialization and connect decoded weights to the text, vision and audio reference components.
3. Run the official-checkpoint waveform-to-tower validation and numerical Hugging Face parity test. Compare feature values, masks, soft-token counts, tower outputs and audio-to-text projection using real checkpoint tensors; synthetic mapper/integration tests alone are insufficient.
4. Complete the model's embedding task path, including modality-aware pooling, Matryoshka dimension selection and normalization, with exact model-defined behavior.
5. Implement and register an `EmbeddingModelRunner` through Aljabr's public inference SPI.
6. Validate complete text, image and audio forward passes against a published reference implementation and real checkpoint tensors.
7. Verify text-query, image-document and audio-document vectors inhabit the same trained embedding space. Matching dimensions are not sufficient.
8. Validate CPU and any claimed accelerator backend, memory ownership, cancellation and deterministic cleanup.
9. Only then advertise image or audio support in the model-family descriptor.
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563

## Java baseline

The model module currently configures a Java 25 toolchain. Downstream projects targeting Java 21 cannot consume a Java 25-compiled artifact. Before publishing this module as a reusable integration dependency, either maintain a compatible Java 21 API/artifact where feasible or document and coordinate an intentional ecosystem baseline change. Do not silently raise downstream requirements.

## Acceptance checklist

- [ ] Model family discovered by Aljabr's normal model registry.
- [ ] A real checkpoint can be loaded by the supported format loader.
- [ ] Registered runner is selected through public inference APIs.
- [ ] Text-only embeddings match reference outputs within a documented tolerance.
- [ ] Image embeddings match reference outputs within a documented tolerance.
<<<<<<< HEAD
- [ ] Text-to-image retrieval is validated using paired examples from one checkpoint.
=======
- [ ] Official-checkpoint audio forward validation has been run and its checkpoint/revision recorded.
- [ ] Audio features, masks and audio soft-token counts match the official processor.
- [ ] Audio tower and audio-to-text projected states match reference outputs within a documented tolerance, with the pinned reference fixture and tolerance recorded.
- [ ] Text-to-image and text-to-audio retrieval are validated using paired examples from one checkpoint.
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
- [ ] Unsupported modalities and missing runtime capabilities fail explicitly.
- [ ] Model metadata reports only validated modality support.
- [ ] Java baseline and published dependency coordinates are documented.
- [ ] Tests run in CI on the supported JDK and backend matrix.

## Consumer guidance

AQLI should consume the registered Aljabr runner through public inference APIs; it should not reimplement EmbeddingGemma 2 tensor operations. Pinisi should consume an optional AQLI provider or a deliberately supported embedded Aljabr adapter, and should not depend on Aljabr's internal model implementation packages.

Related:
- [EmbeddingGemma 2 module README](../../models/aljabr-model-embedding-gemma2/README.md)
- [AQLI multimodal embedding integration contract](https://github.com/andalus-ai/aqli/blob/main/docs/architecture/MULTIMODAL_EMBEDDING_INTEGRATION.md)
- [Pinisi integration gate](https://github.com/andalus-ai/pinisi/blob/main/docs/implementation/ALJABR_AQLI_INTEGRATION.md)
