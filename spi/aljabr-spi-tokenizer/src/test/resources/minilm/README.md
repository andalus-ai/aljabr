# MiniLM WordPiece conformance fixture

This compact fixture exercises the Hugging Face WordPiece loader with real token
IDs from the official `sentence-transformers/all-MiniLM-L6-v2` vocabulary.

- Repository: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2
- Pinned revision: `94ea1512acaefbfe2e255b2d2ea4bf0d9d7b3dc3`
- Source vocabulary: `vocab.txt`
- Vocabulary URL: https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/blob/94ea1512acaefbfe2e255b2d2ea4bf0d9d7b3dc3/vocab.txt

The fixture intentionally stores only the entries needed by the test, not the
full 30,522-token vocabulary. The IDs are the zero-based line positions in the
pinned upstream `vocab.txt`:

| Token | ID |
|---|---:|
| `[PAD]` | 0 |
| `[UNK]` | 100 |
| `[CLS]` | 101 |
| `[SEP]` | 102 |
| `!` | 999 |
| `happy` | 3406 |
| `dog` | 3898 |
| `cafe` | 7667 |

The small JSON document supplies the BERT normalizer and pre-tokenizer settings
needed to exercise the loader's supported pipeline. It is a focused vocabulary
conformance fixture, not a byte-for-byte copy of the upstream `tokenizer.json`
and not a substitute for full-checkpoint numerical parity testing.

The test checks:
- lowercasing and punctuation splitting (`HAPPY dog!`);
- accent stripping when `strip_accents` is null and lowercasing is enabled
  (`Café`);
- special-token IDs from the model vocabulary.

No Python or external tokenizer runtime is required.
