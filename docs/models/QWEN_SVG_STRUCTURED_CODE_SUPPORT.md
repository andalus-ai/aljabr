# Qwen-SVG and Structured Multimodal Code Support

**Status:** Architecture proposal / implementation gate  
**Reviewed:** 2026-12-12  
**Upstream:** https://github.com/QwenLM/Qwen-SVG  
**Research report:** https://arxiv.org/abs/2612.15631

## 1. Executive decision

Aljabr should support the structured multimodal code representation demonstrated by Qwen-SVG, while keeping the model adapter and document-processing capabilities independently installable.

Qwen-SVG describes one generated SVG document as a shared representation for:

- **CodeImage:** vector shapes, paths, groups, fills, gradients and opacity.
- **CodeVideo:** timed transforms and CSS/SVG keyframe animation.
- **CodeLanguage:** editable multilingual text and glyph/calligraphy paths.
- **CodeAudio:** cosine coefficients and band-energy envelopes embedded in the document and decoded into audio.

This is a useful capability beyond one Qwen checkpoint. It gives Aljabr a reusable way to carry, inspect and validate model-generated structured documents, while audio synthesis remains in Suling.

### Important upstream limitation

At this review, the public Qwen-SVG repository exposes its README, examples/assets and technical report, but no model checkpoint, model configuration, tokenizer package, inference implementation or published parameter/architecture specification. Therefore:

- Do **not** add a QwenSvgModelFamilyPlugin or advertise native Qwen-SVG inference yet.
- Do **not** infer that the existing Qwen2/2.5/3 causal-LM adapters can execute Qwen-SVG.
- Do build format-level and signal-level primitives that are independently useful and can later be connected to a verified model adapter.
- Revisit model-family integration only after upstream publishes inspectable architecture/configuration, tokenizer details, weights and a reference inference path.

## 2. Ownership and module boundaries

| Concern | Owner | Scope |
|---|---|---|
| Tensor operations, transforms and numerical kernels | Existing Aljabr tensor / numerics / signal modules | Reuse existing primitives; no SVG-specific tensor core |
| Model architecture, checkpoint mapping and tokenizer | A future model-family adapter, only when evidence exists | Qwen-SVG-specific model implementation |
| Structured generated document contract | Aljabr model/format API | Preserve source, MIME type, format metadata and output ownership |
| SVG structure parsing and validation | Optional structured-media / SVG engine | Parse and validate; do not render or execute |
| CodeAudio parsing and immutable format data | Optional Aljabr SVG/structured-document capability | Parse and validate the embedded q9 structure; no audio DSP dependency |
| CodeAudio signal synthesis | Suling (`andalus-ai/suling`) | Codec-owned pure Java decoder and PCM output; Aljabr-independent |
| Browser rendering, UI, playback controls and presentation | Consumer application / presentation product | Outside Aljabr |
| Serving, request scheduling, streaming and deployment | AQLI | Consume Aljabr output contracts |
| Dataset and training workflows | Tafkir | Consume Aljabr computation/training primitives |

Do not make a browser, JavaScript runtime, Python, native media stack, AQLI or Tafkir a dependency of the foundational implementation.

## 3. Capability design

### 3.1 Structured document output

Use the existing multimodal document/content contracts as the initial integration seam. SVG output should be represented as a document payload with:

- MIME type `image/svg+xml`;
- UTF-8 source bytes or a bounded stream;
- optional declared format/version metadata;
- explicit ownership and close semantics for streamed/buffered content;
- optional validation results and structured diagnostics.

Do not add an SVG-only modality enum merely to carry an SVG document. Keep the document format extensible so other structured outputs (for example HTML, JSON, or future scene formats) do not require another modality enum.

The model-output layer must preserve the exact generated source when requested. Parsing, normalization and validation must not silently rewrite the original model output.

### 3.2 SVG inspection and validation

An optional SVG engine should expose format-level operations, not a rendering API:

- parse well-formed XML/SVG with bounded input size, nesting depth, element count and attribute lengths;
- use the dependency-free JDK StAX inspector in `engine/svg/aljabr-svg`;
- keep the original generated source bytes untouched; inspection returns metadata and security findings, not a rewritten document;
- inspect viewBox, dimensions, element/group hierarchy, paths, text, gradients and animation declarations;
- expose SVG animation elements (including animateTransform, animateMotion and set), target element IDs, and raw timing/keyframe attributes as immutable non-executable metadata;
- retain embedded CSS keyframe stylesheets and inline animation declarations as source text; expose a bounded, non-evaluating view of complete `@keyframes` rules, selectors and declarations without performing CSS cascade evaluation or playback;
- provide explicit, non-evaluating SVG/SMIL and CSS time-token parsers; preserve event/syncbase expressions and unsupported CSS expressions verbatim;
- expose typed begin/end lists and duration tokens on SVG animation declarations while retaining the complete raw attribute map;
- distinguish standard SVG elements/attributes from Qwen-SVG-specific CodeAudio elements;
- report unsupported constructs without silently discarding them;
- preserve unknown safe extension elements for forward compatibility;
- offer an explicit safe-profile validator for untrusted model output.

Security is a first-class requirement. The safe profile must reject or disable script execution, event-handler attributes, external resource loading, dangerous URL references, entity expansion and other active-content/XXE vectors. Parsing an SVG must never execute it. A permissive archival parser and a strict untrusted-output validator are separate policies.

The core inspector must not depend on Batik, a browser, WebView, JavaFX or another renderer. The optional `engine/svg/aljabr-svg-jsvg` adapter uses JSVG 2.2.0 (MIT) for static Java2D rendering after Aljabr restricted-profile inspection. JSVG does not execute scripts and its default resource policy disables external resources. It is a renderer, not the source of truth for parsing or CodeAudio; its loader is instantiated per call because it is not guaranteed thread-safe. Rendering does not evaluate CodeVideo animation or decode CodeAudio. Keep this adapter opt-in so core consumers do not acquire AWT/renderer dependencies.

### 3.3 CodeVideo and CodeLanguage

Keep animation and text as structured document content:

- retain timing, keyframes, transforms and CSS/SVG animation declarations;
- expose enough parsed metadata for consumers to inspect timelines and edit individual elements;
- provide a source-preserving typed parser for SVG transform lists (`matrix`, `translate`, `scale`, `rotate`, `skewX`, `skewY`), retaining unsupported or malformed functions as unresolved values without composing or applying matrices;
- expose typed `animateTransform` metadata for its declared transform type and `from` / `to` / `by` / `values` argument lists, while retaining raw attributes and leaving interpolation and timeline evaluation downstream;\n- expose `animateMotion` path, rotate policy/angle, keyPoints, keyTimes and origin declarations as source-preserving metadata; do not parse or evaluate path geometry or motion timing;
- preserve multilingual text and glyph outlines;
- do not implement a second animation engine or typography/rendering stack in Aljabr.

Timeline evaluation and visual presentation belong to downstream renderers. Aljabr may provide pure data/time parsing helpers when those are independently reusable.

### 3.4 CodeAudio

The upstream README and report describe CodeAudio using sparse windowed cosine coefficients, per-window gain offsets and band-energy envelopes. Aljabr now parses the documented q9 subset into immutable Java records. The report specifies the main cosine basis and q9 coefficient mapping, but leaves the legacy background-noise PRNG/seed and some band synthesis details unspecified; the parser preserves band knots without pretending to decode them.

Proposed separation:

1. **Parser:** parse CodeAudio elements and validate timestamps, bins, quantized coefficients, gains and band envelopes.
2. **Signal contract:** represent sample rate, window/hop sizes, transform parameters and output format explicitly.
3. **Reference decoder:** implement the specified inverse transform and overlap-add in pure Java, using existing signal/numerics primitives where they fit.
4. **Conformance:** compare against upstream/reference vectors for exact frame alignment, gain handling, windowing, overlap-add, clipping and output length.
5. **Optimization:** add vectorized/backend kernels only after the scalar reference is correct and benchmarked.

The report's examples include 16 kHz audio, a 64 ms window and a 32 ms hop (`N=512`), but the profile carries the transform size and other profiles may differ. The documented q9 mapping is `sign(q) * 10^(gainDb/20) * (abs(q)/9)^2`; the main basis is the report's sine-windowed cosine over `2N` samples with hop `N`. Do not assume undocumented background-noise generation, band interpolation edge behavior or peak-limiter threshold.

Do not embed or run the upstream JavaScript renderer in Aljabr. Do not claim audio decoding support until a Java implementation passes reference parity tests.

## 4. Model integration gate

When upstream publishes model artifacts, perform a separate model-readiness audit:

1. Identify the actual base architecture and model type from configuration and checkpoint metadata.
2. Confirm tokenizer vocabulary, special tokens, prompt/task templates and stop conditions.
3. Map every checkpoint tensor and verify shapes, dtypes and weight naming.
4. Determine whether the model is a standard Qwen decoder with output-format fine-tuning or a materially different multimodal architecture.
5. Implement or extend the appropriate model-family adapter without duplicating Qwen decoder blocks.
6. Validate text-to-SVG and any image/video/audio-conditioned tasks independently.
7. Compare generated documents and decoded audio with the official reference implementation.
8. Advertise only the tasks and formats that passed those checks.

The model plugin should declare structured SVG generation as an output capability only after an executable path is validated. A model descriptor, example SVG or parser test alone is not proof of inference support.

## 5. Delivery sequence

### Phase A — contracts and safe document handling

- [x] Audit the existing document and multimodal response contracts: `DOCUMENT` plus `MultimodalContent.ofDocument(...)` already carries MIME type, format and byte payload. Streaming/resource-lifetime enhancements remain a separate API-wide concern, not an SVG-specific extension.
- [x] Reuse the existing `DOCUMENT` modality and `MultimodalContent.ofDocument(...)`; do not add another modality or duplicate document contract.
- [x] Add optional `engine/svg/aljabr-svg` with bounded JDK StAX inspection, SVG structure summaries and restricted-profile security findings.
- [x] Add optional `engine/svg/aljabr-svg-jsvg` for static Java2D rendering using JSVG 2.2.0; it depends on the core inspector and is not pulled into core.
- [x] Add tests for representative CodeImage/CodeLanguage/CodeVideo/CodeAudio elements, active content, external references, DTD/entity payloads and input limits.
- [x] Expose SVG animation elements and CSS animation declarations as immutable, non-executable inspection metadata; preserve original timing/value syntax.
- [ ] Run the module tests and verify behavior against the repository's actual Gradle/JDK toolchain before merging.

### Phase A.1 — CodeVideo timeline inspection

- [x] Capture SVG animation element attributes, including target element ID and raw begin/duration/end/repeat/keyframe values.
- [x] Capture inline CSS animation declarations and embedded stylesheets containing keyframes without evaluating CSS. Complete `@keyframes` rules expose immutable selectors and raw property/value declarations; each selector list also has typed `from`, `to`, and percentage tokens, while unsupported/out-of-range selectors remain unresolved. Incomplete rules remain available in the original stylesheet source.
- [x] Preserve source syntax and keep animation evaluation/playback in downstream renderers.
- [x] Expose typed CSS keyframe selectors (`from`, `to`, percentages in the inclusive 0–100 range) without evaluating declarations or interpolating frames.
- [x] Expose source-preserving typed CSS animation longhands from inline styles: name, non-negative duration, delay, iteration count, direction, fill mode and raw timing-function tokens. Shorthand, cascade, variable substitution and timing-function evaluation remain unsupported.
- [x] Add small typed time-value parsers with separate SVG/SMIL and CSS grammars; unresolved event/syncbase and CSS expressions remain verbatim.
- [x] Preserve raw repeat attributes and expose typed, non-evaluating `repeatCount` / `repeatDur` accessors; do not expand repeats or evaluate the timeline.
- [x] Add typed `beginTimes()`, `endTimes()` and `duration()` accessors for SVG animation elements; CSS declarations remain raw source.
- [x] Add an independent typed SVG transform-list parser for the six standard transform functions; preserve source text and leave matrix composition/evaluation to downstream renderers.
- [x] Expose typed, non-evaluating `animateTransform` metadata for `type`, `from`, `to`, `by` and semicolon-separated `values`; malformed and unknown transform values remain unresolved and raw attributes are retained.\n- [x] Expose source-preserving `animateMotion` path, keyPoints, keyTimes and origin declarations plus typed `rotate` (`auto`, `auto-reverse`, numeric angle, unresolved); path parsing, sampling and timeline evaluation remain downstream.

### Phase A.2 — typed animation time tokens

- [x] Parse SVG/SMIL unit values (`s`, `ms`), clock values (`mm:ss`, `hh:mm:ss`) and `indefinite`.
- [x] Parse CSS time dimensions (`s`, `ms`) and unitless zero using a separate grammar.
- [x] Preserve unsupported eventbase/syncbase, `calc()`, and other expressions as unresolved source text.
- [x] Parse non-negative numeric and `indefinite` `repeatCount` values; parse `repeatDur` with the SVG time-token grammar and retain unsupported values as unresolved source.
- [ ] Do not expand repeats, resolve event timing, evaluate keyframes/CSS cascade or implement animation playback in Aljabr.

### Phase B — CodeAudio reference support

- [x] Extract the documented q9 profile, sparse coefficient-run grammar, group/frame gain inheritance, hop/window dimensions and main-component basis from the technical report.
- [x] Add `CodeAudioParser` and immutable `CodeAudioDocument` frame/run/band-envelope records in `engine/svg/aljabr-svg`.
- [x] Validate q9 profile, frame hop alignment, coefficient range, run length, MDCT bin range, band ranges, knot ordering and bounded document/frame/band sizes.
- [x] Implement the scalar q9 main-component reference synthesizer in Suling using the report's sine-windowed cosine basis, q9 amplitude mapping, group/frame gain and overlap-add into the declared output sample count. The Suling API explicitly rejects documents with `<band>` data rather than silently dropping background noise.
- [ ] Resolve and verify the legacy background-noise generator (the report does not specify its PRNG/seed and full band synthesis details).
- [x] Add scalar basis, gain and PCM-contract tests in Suling; official waveform golden-vector parity remains pending because the upstream JavaScript decoder is not published as a reusable implementation.
- [ ] Add vectorized optimization only after reference parity is established.

### Phase C — Qwen-SVG model adapter

- Wait for upstream model artifacts and architecture details.
- Add model-family/checkpoint/tokenizer support based on evidence.
- Reuse the existing Qwen architecture implementation if compatible; otherwise isolate the actual architecture differences.
- Validate all supported task paths and document unsupported tasks explicitly.

### Phase D — downstream integration

- AQLI may transport and stream the generated document as an output payload; it must not own SVG parsing or CodeAudio math.
- Presentation products may render SVG and provide playback/editing interfaces.
- Tafkir may later train or fine-tune compatible structured-code models using Aljabr's reusable training primitives.

## 6. Acceptance criteria

The capability is not complete merely because a module or model descriptor exists.

**Structured document support**
- SVG output can be transported without loss or forced rasterization.
- Parser and validator enforce documented resource limits.
- Parsing never executes scripts or fetches external resources.
- Unknown safe extension elements are preserved or explicitly reported.
- Ownership, streaming and error behavior are tested.

**CodeAudio support**
- Grammar and numerical semantics are traceable to upstream documentation/reference behavior.
- Pure Java decoding has deterministic tests and reference comparisons.
- Sample rate, duration, frame count and output sample count are correct.
- No JavaScript or Python runtime is required.

**Qwen-SVG model support**
- Real upstream checkpoint/configuration/tokenizer artifacts are available.
- Weight mapping and architecture compatibility are verified.
- At least one end-to-end task has reference-backed output parity.
- Capability metadata reflects only validated tasks and supported backends.

## 7. Current support status

| Capability | Status |
|---|---|
| Existing Qwen2/2.5/3 family support | Existing adapters; validate per architecture/backend |
| Generic multimodal document transport | Existing `DOCUMENT` + `MultimodalContent.ofDocument(...)` is sufficient for current source payloads; no duplicate contract added |
| SVG structure inspection and restricted-profile checks | Implemented in optional `aljabr-svg`; tests added, execution pending |
| Static Java2D SVG rendering | Optional JSVG 2.2.0 adapter added; tests added, execution pending |
| CodeVideo animation declaration inspection | Implemented in optional `aljabr-svg`; typed SVG timing/repeat accessors, CSS keyframe selectors/longhands and source-preserving SVG transform values, typed `animateTransform` values and `animateMotion` declaration metadata added; shorthand/cascade/path evaluation/interpolation/timeline evaluation/playback remains downstream |
| CodeLanguage text/glyph inspection | Basic SVG text/path structure inspection only; no language-specific parser |
| CodeAudio parser and immutable q9 data model | Implemented in optional Aljabr SVG module for documented q9 profile, sparse runs, group gains and band knots |
| CodeAudio main-component synthesis | Scalar Java reference decoder implemented in Suling; tests added, execution and official golden-vector parity pending |
| CodeAudio background-band synthesis | Not implemented; PRNG/seed and full band synthesis details are not specified sufficiently for compatible output |
| Qwen-SVG model checkpoint/inference | Blocked by unavailable upstream model artifacts |

## 8. References

- Qwen-SVG repository: https://github.com/QwenLM/Qwen-SVG
- Qwen-SVG technical report, arXiv:2612.15631: https://arxiv.org/abs/2612.15631
- Existing Aljabr model SPI: spi/aljabr-spi-model
- Existing Qwen family adapter: models/aljabr-model-qwen
- Existing signal capability: plugins/ml/aljabr-signal
