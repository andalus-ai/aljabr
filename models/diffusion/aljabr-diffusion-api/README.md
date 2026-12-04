# Aljabr Diffusion API

Family-neutral public contracts for optional diffusion model implementations.

<<<<<<< HEAD
This module intentionally has no dependency on a concrete model family, scheduler
implementation, tensor backend, AQLI or Tafkir. It currently defines a stable
model descriptor and the provider-discovery contract. Model construction and
pipeline execution contracts will be added after model loading, tensor lifetime
and execution-state requirements are established.

A family module can publish a `DiffusionFamilyProvider` implementation through
Java `ServiceLoader` metadata, or an application can inject providers directly.
=======
This module intentionally has no dependency on a concrete model family, scheduler implementation, tensor backend, AQLI or Tafkir. It defines model descriptors, provider discovery, component manifests and requirements, plus the format-neutral DiffusionComponentLoader SPI.

A family module declares semantic component roles and requirements. A format integration implements DiffusionComponentLoader<T> to open artifacts of its format and returns an explicitly owned, closeable handle. The caller owns that handle and must close it; tensor views must not outlive its backing resource. The API does not resolve locations, download files, parse checkpoints, or choose compute backends.

A component's role is a stable semantic identifier, not a filename or concrete loader class. Its location is opaque to the API so local, repository and object-store resolution can be supplied by separate storage adapters.

A family module can publish a `DiffusionFamilyProvider` implementation through Java `ServiceLoader`, or an application can inject providers directly. This API deliberately does not load files, parse Safetensors, allocate tensors, select devices or execute pipelines.

## Artifact loading and resolution

- `DiffusionComponentLoader` is the format adapter SPI (for example SafeTensors).
- `DiffusionArtifactResolver` is the storage/repository materialization SPI.
- `ResolvedDiffusionArtifact` records the local file, immutable repository
  revision when available, checksum, and cache-hit status.
- `DiffusionArtifactResolutionContext` carries cache and timeout policy.

Keep repository access separate from format parsing and model-family semantics.
Resolvers must verify declared checksums before returning a materialized file.


## Request conditioning inputs

- `DiffusionConditioningInput` describes one caller-supplied input by stable ID,
  modality, opaque source reference, optional frame sequence index, and
  application metadata.
- `DiffusionConditioningSet` preserves input order, rejects duplicate IDs and
  duplicate video-frame indices, and supports modality filtering.

The source reference is intentionally opaque. The API does not fetch, decode,
preprocess, embed, or transfer the input. Video-frame indices describe caller
ordering; temporal sampling and preprocessing remain execution-layer concerns.
A family module can publish a DiffusionFamilyProvider implementation through Java ServiceLoader metadata, or an application can inject providers directly.


## Conditioning preparation SPI

`DiffusionConditioningPreprocessor` is the optional extension point for
turning one opaque request input into a representation usable by a later
conditioning or execution stage.

- Implementations declare the modalities they can prepare and may further
  inspect source schemes or input metadata in `supports(...)`.
- `prepare(...)` receives immutable, caller-supplied options through
  `DiffusionConditioningPreparationContext`.
- The returned `DiffusionConditioningData` carries input provenance and an
  explicit close lifecycle. Integration modules can implement typed
  subinterfaces for decoded images, sampled frames, tokenized prompts, or
  embeddings without adding those dependencies to this API.
- The caller owns each prepared result and must close it. A preprocessor must
  not return borrowed data whose backing resource can be closed independently
  while the result is in use.

## Conditioning preparation orchestration

`DiffusionConditioningPreprocessorRegistry` resolves an input against the
registered adapters. Resolution requires exactly one match: unsupported and
ambiguous inputs fail with input ID and modality diagnostics. Duplicate
preprocessor identifiers are rejected when the registry is built.

`DiffusionConditioningPreparationOrchestrator` validates the complete input
set against task-declared modality cardinalities before invoking any adapter.
It then prepares inputs in their declared order and returns a
`PreparedDiffusionConditioningSet` that owns the resulting resources.

Close the prepared set when conditioning is no longer needed. Resources are
closed in reverse preparation order; cleanup failures are aggregated as
suppressed exceptions. If preparation fails partway through, already prepared
resources are also closed in reverse order and cleanup failures are suppressed
on the original failure.

The orchestration layer remains family-neutral. It does not impose image/video
codecs, select a tokenizer, allocate backend tensors, or choose a device.
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
