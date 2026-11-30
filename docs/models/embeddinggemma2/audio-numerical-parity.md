# EmbeddingGemma 2 audio numerical parity

The official-checkpoint audio smoke test verifies checkpoint mapping and finite
waveform-to-tower output. It does not establish numerical parity. This optional
workflow compares Aljabr's audio encoder output against Hugging Face
Transformers' `AutoModel.get_audio_features()`, including the post-subsampling
valid-token mask.

## Generate the reference fixture

The exporter is isolated developer tooling. Python, PyTorch, NumPy, and
Transformers are **not** Aljabr runtime or Gradle dependencies.

```bash
python -m pip install torch transformers numpy
python tools/reference/embeddinggemma2/export_audio_reference.py \
  --output .cache/embeddinggemma2/audio-reference.json
```

The script pins `google/embeddinggemma-2` to the same immutable checkpoint
revision used by the official-checkpoint test. It creates the same deterministic
one-second, 440 Hz, amplitude-0.2 sine waveform at the processor's sample rate,
runs the official audio processor, and invokes
`AutoModel.get_audio_features(input_features, input_features_mask)`. It exports
the complete float32 projected audio-token matrix, the encoder's
post-subsampling attention mask, and the Python, PyTorch, NumPy, and
Transformers versions used to generate the reference.

## Compare with Aljabr

```bash
ALJABR_EMBEDDING_GEMMA2_AUDIO_REFERENCE=.cache/embeddinggemma2/audio-reference.json \
  bash scripts/test-embeddinggemma2-official-checkpoint.sh --audio-parity
```

The Java test loads the same official checkpoint through Aljabr's Safetensors
loader, processes the same waveform, and compares token count, hidden width,
every output element, and every mask position.

The initial tolerance is 2e-3 absolute plus 2e-3 relative. Do not loosen it to
hide a mismatch. Investigate preprocessing, subsampling, attention, Conformer,
and projection behavior in that order.

## Scope and dependency policy

This fixture generator is an optional reference tool only. It does not add
Python, PyTorch, Transformers, codecs, or Suling to Aljabr's runtime/build
dependency graph. It does not duplicate Suling's encoded-media or codec
responsibilities; it starts from a generated PCM waveform.

## Run through GitHub Actions

The `EmbeddingGemma 2 Official Checkpoint` workflow exposes two audio-specific
manual inputs:

- `run_audio_forward`: download and verify the pinned official checkpoint,
  then run the Java waveform-to-audio-tower smoke test without installing
  Python or PyTorch.
- `run_audio_parity`: install the optional Python reference dependencies,
  export the Hugging Face audio fixture, and compare the Java output against
  the complete reference tensor and mask.

Run only one validation mode per dispatch. The audio parity mode is
CPU-intensive and downloads the full checkpoint; use it when a suitable
runner has enough memory and time. The generated reference and Gradle test
reports are uploaded as workflow artifacts. A successful component CI run
does not substitute for either official-checkpoint mode.
