# Qwen3-Omni Talker sequence assembly

The assembler builds a single flattened Talker prefill sequence from already-conditioned Thinker rows and caller-supplied assistant/TTS embeddings. Chat-role parsing and Thinker embedding/projection execution remain upstream responsibilities.

The assistant prefix contains three projected assistant header rows, four projected TTS-pad rows, one projected TTS-BOS row, and the first projected assistant text row. The tied codec embedding table contributes six rows: codec no-think, codec think-BOS, codec think-EOS, speaker, codec pad, and codec BOS. The first three codec contribution rows are zero. All nine assistant prefix token IDs use the TTS-pad ID. Remaining assistant text rows are returned separately as trailing text conditioning, followed by projected TTS-EOS.

The assembler borrows its input tensors and codec head. The returned sequence owns its embeddings, token IDs, attention mask, and trailing text tensor. This increment does not parse chat templates, create Thinker embeddings, execute projection MLPs, invoke the Talker decoder, manage KV cache, or generate codec frames.
