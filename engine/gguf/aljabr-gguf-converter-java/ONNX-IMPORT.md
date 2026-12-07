# ONNX import through AMIR

## Status

Design contract for the first Java-native ONNX import increment. This document does not claim that ONNX is currently a built-in AMIR source format or that ONNX-to-GGUF/Safetensors conversion is available.

## Current implementation status

The initial metadata-first reader is implemented in `OnnxModelDescriptorReader` and registered through the AMIR reader service. It currently captures model metadata, opset imports, graph node input/output topology, value-info tensor shapes/types, initializer metadata, and embedded `raw_data` file ranges.

The current reader is deliberately partial:
- Node attributes are not decoded into AMIR configuration values.
- Typed repeated tensor fields are identified but not materialized into payload references.
- Sparse initializers are not imported.
- External tensor data metadata is retained, but external files are not resolved or loaded.
- Unknown protobuf groups are not supported by the initial wire reader.
- The reader does not claim lossless ONNX preservation or provide an ONNX conversion executor.

Consequently, ONNX descriptor discovery is available, but ONNX-to-GGUF and ONNX-to-Safetensors remain unavailable until compatible payload materialization, fidelity evaluation, and executor tests are implemented.

## Existing boundary

AMIR already separates source inspection (`ModelDescriptorReader`), format-neutral descriptors, payload references, target capabilities, and conversion executors. The current built-in reader is limited to GGUF and Safetensors. There is no ONNX module or ONNX protobuf implementation in the repository today.

The ONNX reader belongs in a dedicated, independently installable format module. It must not be folded into the GGUF converter implementation or make ONNX Runtime a dependency of model interchange.

## First supported import contract

The first increment should parse the ONNX protobuf wire format directly in Java and produce an AMIR descriptor. It should preserve, rather than reinterpret:

- model producer/domain/version and model metadata properties;
- graph name, graph inputs/outputs, node names, operation types, domains, and opset imports;
- initializer names, element types, dimensions, and raw tensor payload ranges;
- unknown protobuf fields and source-version information as opaque source extensions where possible.

The reader must not silently present an initializer-only projection as a complete graph-preserving import. If any graph feature cannot be represented by AMIR, record a fidelity diagnostic and retain the original source reference for a future lossless path.

## Protobuf parsing requirements

Use ONNX's published protobuf field numbers and wire types. The parser should be a small internal wire reader, not generated code copied from a third-party implementation. It must:

- support varint, fixed32, fixed64, and length-delimited wire types;
- validate field numbers, wire types, varint overflow, length overflow, and nested-message bounds;
- skip unknown fields safely, including groups if encountered;
- use long file offsets and bounded buffers; never read an entire multi-gigabyte model into a byte array;
- retain the exact byte range of `TensorProto.raw_data` as a container-relative `PayloadReference`;
- distinguish embedded `raw_data`, typed repeated tensor fields, and external tensor data;
- resolve ONNX external-data locations only under an explicit safe policy (relative to the model directory, normalized, and prevented from escaping that directory).

A raw-data payload reference is not sufficient for typed repeated fields: those values are encoded as protobuf fields and require a materialization/encoding step before a target writer can consume them.

## Type and shape rules

Map ONNX element type identifiers to canonical AMIR scalar identifiers only when the mapping is exact. Preserve the original ONNX element type id in a namespaced extension. Unknown or unsupported types remain opaque; they must not be coerced to a nearby scalar type.

Preserve ONNX dimension values and symbolic dimension parameters. Do not turn symbolic dimensions into zero or invent static values. Scalar tensors have an empty dimension list.

## Conversion route policy

Adding an ONNX descriptor reader alone does not create an ONNX-to-GGUF or ONNX-to-Safetensors route. A route is advertised only after all of these exist and are registered:

1. an ONNX reader that returns valid descriptors and payload references;
2. an executor that can materialize/transform the relevant ONNX tensor encodings;
3. an explicit target capability for the destination format;
4. fidelity evaluation and tests covering graph, metadata, tensors, external data, and unsupported features.

The initial target should be Safetensors for supported dense scalar initializer tensors. GGUF should follow only after architecture/graph mapping and target constraints are explicit. Neither route should claim general ONNX graph execution support.

## Required test coverage

- protobuf varints at boundary values, fixed-width values, nested messages, unknown fields, and malformed/truncated messages;
- large-file offsets beyond 2 GiB without loading the file into heap memory;
- scalar, vector, multidimensional, and symbolic tensor shapes;
- supported scalar types and unknown type preservation;
- raw-data offsets and lengths checked against the original file bytes;
- typed repeated fields and external tensor data classified distinctly;
- graph nodes, inputs, outputs, opsets, and metadata properties retained;
- path traversal and absolute-path rejection for external tensor locations;
- route discovery remains negative until a compatible executor is registered.

## Non-goals for the first increment

- ONNX inference or execution;
- importing arbitrary custom operator implementations;
- invoking ONNX Runtime, Python, libtorch, or an external conversion process;
- silently flattening graph topology into a list of tensors;
- claiming lossless round-trip when source fields are not represented by AMIR.
