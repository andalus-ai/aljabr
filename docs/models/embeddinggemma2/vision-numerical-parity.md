# EmbeddingGemma 2 vision numerical parity

Aljabr's official-checkpoint smoke test verifies that the published checkpoint
maps and produces finite, non-zero image features. That is not numerical
parity. This workflow adds an optional comparison against the Hugging Face
reference implementation's `EmbeddingGemma2Model.get_image_features()`.

## Generate the reference fixture

The exporter is deliberately isolated developer tooling. Python, PyTorch,
Transformers, and Pillow are **not** Aljabr runtime or build dependencies.

```bash
python -m pip install torch transformers pillow numpy
python tools/reference/embeddinggemma2/export_vision_reference.py \
  --output .cache/embeddinggemma2/vision-reference.json
```

The script pins the same immutable Hugging Face snapshot as the official
checkpoint download script. It evaluates two deterministic RGB gradient
images (16x16 and 31x19) through the official processor and
`AutoModel.get_image_features`, then writes each image's projected text-space
soft-token matrix to JSON. The fixture also records the exact PyTorch,
Transformers, NumPy, and Pillow versions used to produce the reference.

## Compare with Aljabr

Download/verify the official checkpoint and run the opt-in Java parity test:

```bash
ALJABR_EMBEDDING_GEMMA2_REFERENCE=.cache/embeddinggemma2/vision-reference.json \
  bash scripts/test-embeddinggemma2-official-checkpoint.sh --parity
```

The test loads the same official checkpoint through Aljabr's Safetensors
loader, runs the same deterministic images through the Java image pipeline,
and compares every output element. The initial tolerance is 2e-3 absolute and
relative; tighten it only after observing CPU/backend behavior and confirming
the reference and checkpoint dtypes.


## Run on GitHub Actions

The official-checkpoint workflow can perform both steps on a clean runner.
Open **Actions → EmbeddingGemma 2 Official Checkpoint → Run workflow** and
enable **run_parity**. This installs the optional Python reference dependencies,
exports the pinned Hugging Face feature fixture, downloads and verifies the
official Safetensors checkpoint, and runs the Java element-by-element
comparison. The workflow uploads the generated reference JSON and JUnit
reports as artifacts. The ordinary workflow-dispatch path remains Python-free
when **run_parity** is disabled.

Do not treat a successful checkpoint load, finite-output smoke test, or
shape-only comparison as parity. Keep reference generation opt-in so ordinary
Java builds remain Python-free and do not download model weights.
