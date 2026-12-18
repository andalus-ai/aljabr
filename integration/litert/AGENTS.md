# LiteRT Integration Contributor Guidance

- Keep this integration optional; foundational Aljabr and non-LiteRT consumers must not depend on it.
- Keep model-family semantics in `models/aljabr-model-gemma4`; keep request serving and scheduling in AQLI.
- Distinguish LiteRT tensor execution from LiteRT-LM LLM session/generation orchestration.
- Verify official supported Java/native APIs and exact versions before adding dependencies or FFM bindings.
- Never use Python or a subprocess as a runtime bridge. Do not invent native ABI symbols or JNI layers.
- Keep each accelerator provider independently selectable and packaged. Report the actual selected provider.
- Make fallback explicit, observable and testable; do not silently downgrade an explicitly requested accelerator.
- Keep CPU tests hardware-independent. Gate hardware tests by OS, architecture, device and runtime availability.
- Treat cold compilation, warm execution, prefill, decode, memory and power as separate measurements.
- Do not mark a model executable from metadata or artifact inspection alone.
- Preserve the repository's current JDK 25 baseline unless a separate approved migration changes it.
