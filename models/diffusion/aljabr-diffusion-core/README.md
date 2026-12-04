<<<<<<< HEAD
# Aljabr Diffusion Core

Family-neutral diffusion orchestration primitives.

The initial core provides an immutable, explicitly supplied family-provider
registry. It does not perform global registration, load model weights, select
hardware backends or implement a serving lifecycle. Applications may construct
the registry from providers discovered through `ServiceLoader` or explicit
dependency injection.

Future additions must remain family-neutral and reuse Aljabr tensor, model and
backend APIs rather than introducing a parallel compute stack.
=======
# Diffusion Core

Family-neutral orchestration for diffusion model components.

## Component pipeline

`DiffusionPipelineLoader` coordinates the existing capability-selection and format-loading contracts:

1. `DiffusionComponentResolver` selects artifacts for the requested component roles and validates all required roles before I/O.
2. `DiffusionArtifactResolverRegistry` materializes each selected artifact using a URI-scheme resolver (for example, the local-file resolver or optional Hugging Face adapter).
3. `DiffusionComponentLoaderRegistry` selects a format adapter (for example, the SafeTensors loader).
4. `LoadedDiffusionPipeline` owns the loaded component handles and closes them in reverse load order.

The core module does not know about MiniMax-H3, other model families, Hugging Face APIs, tensor formats, or compute backends. Those remain independent providers.

## Ownership

The caller owns the returned `LoadedDiffusionPipeline` and must close it. Closing the pipeline closes every loaded component handle. If a later component fails to resolve or load, handles already opened by the pipeline are closed before the failure is propagated.

Artifact files remain owned by their resolver/cache. Closing a loaded pipeline does not delete cached files.
>>>>>>> a9b7b7f42a20efdc2ccd5419efa7bbe551ec1563
