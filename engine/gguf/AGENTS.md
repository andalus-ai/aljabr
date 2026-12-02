# GGUF contributor guidance

These rules apply to all work under `engine/gguf/` and supplement the repository-level `AGENTS.md`.

## Ownership and source of truth

- Treat `aljabr-gguf-core`'s `tech.kayys.aljabr.gguf.loader.GGUFParser` and `GGUFReader` as the canonical pure-Java path for parsing GGUF file structure, typed metadata, tensor descriptors and bounded file-cursor access.
- Keep the public structural inspection contract in `aljabr-gguf-api` (`GgufModelDescriptor` / `GgufTensorDescriptor`). Adapt parser-owned values at the boundary; do not expose parser offsets, payload sizes, FFM segments or implementation-specific tensor objects as public descriptor fields.
- Keep runtime tensor representations distinct from serialized file descriptors. A parser offset is relative to the GGUF tensor-data section; a runtime tensor view may additionally carry resolved type information and a memory owner. Do not collapse these concepts into one class.
- Keep dequantization and tensor materialization separate from structural parsing. A reader that expands Q4/Q8 or other quantized values has a different responsibility from a reader that inspects metadata and tensor layout.
- Keep converter-specific model documents and writers in their converter modules until consumers are migrated. Similar class names or copied implementations are not sufficient evidence that APIs, ownership, or lifecycle semantics are interchangeable.

## FFM and file-safety requirements

- Use explicit little-endian layouts for GGUF numeric fields and UTF-8 for GGUF strings.
- Validate untrusted lengths, counts, dimensions, alignment, offsets and arithmetic before allocation, iteration or memory access. Prefer bounds derived from remaining bytes over arbitrary large fixed limits where the format permits.
- Never allocate an array or collection directly from an untrusted file count without validating the count against remaining file size and Java allocation limits.
- Keep mapped-memory lifetime explicit. A returned segment or tensor view must not outlive the arena that owns it; document whether the reader, model, lease or caller closes that arena.
- Preserve zero-copy claims precisely. Memory mapping avoids a full-file heap copy; materializing tensor payloads into arrays is a copy and must be documented as such.

## Migration and change discipline

- Do not introduce another independent GGUF parser or cursor for convenience. Extend the canonical parser or add a narrow adapter when the semantics match.
- Before consolidating a reader, enumerate all production and test consumers, compare supported GGUF versions and metadata types, tensor offset semantics, payload access, dequantization behavior, allocation/copy behavior, and close/lifetime contracts.
- Migrate consumers incrementally behind compatibility adapters. Keep the old implementation until parity tests cover its real use cases; do not delete a converter reader solely because another class has the same name.
- Add malformed/truncated-file regression tests for every new parsing boundary. Add numerical reference tests before moving or replacing dequantization code.
- Keep the Java converter independent of the legacy native converter. Do not reintroduce a dependency from `aljabr-gguf-converter-java` to `aljabr-gguf-converter`.
- Do not add Python, PyTorch or LibTorch as a required GGUF runtime/converter dependency. Optional upstream interoperability tooling must remain outside the Java runtime path.
