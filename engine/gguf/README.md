# GGUF architecture and reader ownership

This directory contains the GGUF format API, parser/runtime integration, and more than one converter implementation. The classes named `GgufReader` are not automatically interchangeable: they produce different representations and have different memory and conversion responsibilities.

## Current architecture

```mermaid
flowchart TD
    File[GGUF file] --> Parser[aljabr-gguf-core<br/>GGUFReader + GGUFParser]
    Parser --> Parsed[Parser-owned GGUFModel<br/>typed metadata + tensor layout]
    Parsed --> Adapter[GgufModelDescriptorAdapter]
    Adapter --> Public[aljabr-gguf-api<br/>GgufModelDescriptor + GgufTensorDescriptor]
    Parsed --> Runtime[Runtime tensor / loader adapters]
    File --> LegacyReader[Legacy converter GgufReader]
    File --> JavaReader[Java converter GgufReader]
    LegacyReader --> LegacyModel[Core GgufModel]
    JavaReader --> JavaModel[Core GgufModel]
    File --> DequantReader[SDK-oriented ml.gguf.GgufReader]
    DequantReader --> Floats[Dequantized tensor arrays]
```

### Reader responsibilities

| Implementation | Responsibility | Output / ownership |
|---|---|---|
| `gguf.loader.GGUFReader` + `GGUFParser` in `aljabr-gguf-core` | Canonical structural parsing, typed metadata, tensor layout and bounded FFM cursor reads | Parser-owned `GGUFModel`; mapped `MemorySegment` is tied to its arena |
| `gguf.loader.GgufModelDescriptorAdapter` | Translate parser metadata into the stable public inspection contract | Public structural descriptors; deliberately excludes physical payload offsets/sizes and memory handles |
| `ml.gguf.GgufReader` in the core source tree | SDK-oriented tensor loading and Q4/Q8 dequantization | `Map<String, float[]>`; this is materialization, not structural inspection |
| `converter.gguf.GgufReader` in `aljabr-gguf-converter` | Legacy converter file reader | Converter `GgufModel` with optional copied tensor-data blob |
| `converter.java.gguf.GgufReader` in `aljabr-gguf-converter-java` | Java converter file reader | Same converter model family; separate module and lifecycle |

The two converter readers currently have substantially overlapping implementations, but they belong to distinct modules. The Java converter intentionally does not depend on the legacy native converter. The SDK-oriented reader also performs dequantization and is not a substitute for the structural parser.

## Representation boundaries

There are three separate contracts:

1. **Serialized layout** — names, dimensions, GGML type IDs, data-section-relative offsets, and computed payload sizes. This belongs to the parser.
2. **Runtime tensor representation** — resolved element types, tensor views, optional mapped memory, and explicit lifetime/ownership. This belongs to runtime loading and execution.
3. **Public structural inspection** — stable model and tensor facts for clients that need to inspect or route a model without depending on FFM or parser internals. This belongs to `aljabr-gguf-api`.

Use adapters between these contracts. Do not add physical offsets, raw segments, arena handles, or converter implementation types to the public descriptor merely to avoid an adapter.

## Safe consolidation sequence

The current state is intentionally a migration boundary, not a claim that all readers have already been unified.

1. Keep `GGUFParser` / `GGUFReader` as the structural parser source of truth.
2. Inventory consumers of each legacy and converter reader, including CLI inspect/validate paths and tests.
3. Compare version support, metadata representation, tensor shape/type handling, offsets, payload copying, dequantization and resource-close behavior.
4. Introduce narrow adapters or migrate one consumer at a time where semantics match.
5. Add parity tests using representative GGUF fixtures and malformed/truncated files.
6. Remove an old reader only after its production consumers have migrated and its distinct behavior is covered elsewhere.

Do not consolidate by renaming classes or by merging files with similar code. Preserve converter independence and avoid pulling the legacy native module into the Java converter.

## File and memory safety

- Parse numeric fields as little-endian and strings as UTF-8.
- Validate all file-derived counts and lengths against remaining bytes and Java allocation limits before allocating.
- Validate dimensions, alignment, offsets and arithmetic before using them to calculate tensor ranges.
- Make mapped-memory ownership explicit. A model or tensor view must not outlive the arena that owns its segment.
- Distinguish mapped access from heap materialization. Copying a tensor-data section into `byte[]` or dequantizing it into `float[]` is not zero-copy.

See [GGUF contributor guidance](AGENTS.md) for mandatory rules when changing code in this directory.
