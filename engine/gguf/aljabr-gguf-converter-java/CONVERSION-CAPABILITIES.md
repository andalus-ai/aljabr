# AMIR conversion capabilities

This document describes the end-to-end routes currently backed by a built-in
AMIR descriptor reader and a registered conversion executor in this module.
It deliberately distinguishes a target fidelity profile from an executable
conversion route.

## Built-in route matrix

| Source format | Target format | Built-in path | Notes |
| --- | --- | --- | --- |
| Safetensors | GGUF | `AmirModelDescriptorReader` → `AmirGgufConversionExecutor` | Streams tensor payloads; writes GGUF metadata envelopes. |
| GGUF | GGUF | `AmirModelDescriptorReader` → `AmirGgufConversionExecutor` | Rewrites/re-serializes the container; not a byte-for-byte copy. |
| GGUF | Safetensors | `AmirModelDescriptorReader` → `AmirGgufToSafetensorsConversionExecutor` | Writes Safetensors payloads and AMIR metadata envelopes. |
| Safetensors | Safetensors | `AmirModelDescriptorReader` → `AmirSafetensorsConversionExecutor` | Rewrites the container; not a byte-for-byte copy. |

The matrix is verified against the runtime `ServiceLoader` registrations by
`BuiltInCapabilityDiscoveryTest`. Additional plugins can add readers and
executors; their routes are not implied by this built-in matrix.

## Important distinctions

- `AmirFormatCapabilities` and the central conversion planner describe target
  fidelity and transformation policy. A target profile by itself does not
  mean a source reader or an executable route exists.
- The built-in descriptor reader currently recognizes local `.gguf` and
  `.safetensors` files. It does not provide ONNX, PyTorch, LiteRT, or native
  Java-weight readers.
- The GGUF writer accepts AMIR descriptors from extensible source providers,
  but that does not make those source formats available end-to-end without a
  corresponding reader/provider and payload references compatible with the
  writer.
- No built-in ONNX, LiteRT, or native Java-weight target writer is registered.
  Those formats must not be described as supported conversion destinations.
- Same-format routes are normalized rewrites, not promises of identical file
  bytes or preservation of unsupported container-specific details.
- GGUF quantized-to-Safetensors conversion can require dequantization and is
  reported as partial fidelity; callers must acknowledge that transformation.

## Current scope

The built-in any-to-any claim is intentionally limited: the current
implementation provides direct Safetensors ↔ GGUF conversion plus same-format
rewrites. A future format integration should contribute a metadata-only
`ModelDescriptorReader`, a target capability profile, an executor, service
registration, and round-trip/fidelity tests before its route is advertised.
