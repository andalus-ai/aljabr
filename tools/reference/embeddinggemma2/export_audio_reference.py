#!/usr/bin/env python3
"""Export a Hugging Face EmbeddingGemma 2 audio-tower reference for Aljabr.

Optional developer tooling only. Python, PyTorch, NumPy, and Transformers are
not Aljabr runtime or Gradle dependencies.

Install:
    python -m pip install torch transformers numpy

Run:
    python tools/reference/embeddinggemma2/export_audio_reference.py \
      --output .cache/embeddinggemma2/audio-reference.json
"""
from __future__ import annotations

import argparse
import json
import math
import platform
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModel, AutoProcessor

MODEL_ID = "google/embeddinggemma-2"
MODEL_REVISION = "914f7f89142e33e77833254d9c9b90c3cef7303b"
FREQUENCY_HZ = 440.0
AMPLITUDE = 0.2


def make_waveform(sample_rate: int) -> np.ndarray:
    """Match the deterministic Java fixture: one second of a 440 Hz sine."""
    sample_count = sample_rate
    sample_indices = np.arange(sample_count, dtype=np.float64)
    waveform = AMPLITUDE * np.sin(
        2.0 * math.pi * FREQUENCY_HZ * sample_indices / sample_rate
    )
    return waveform.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--revision", default=MODEL_REVISION)
    args = parser.parse_args()

    torch.manual_seed(0)
    processor = AutoProcessor.from_pretrained(args.model, revision=args.revision)
    model = AutoModel.from_pretrained(
        args.model,
        revision=args.revision,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    ).cpu().eval()

    feature_extractor = getattr(processor, "feature_extractor", None)
    sample_rate = int(getattr(feature_extractor, "sampling_rate", 16_000))
    waveform = make_waveform(sample_rate)
    encoded = processor(
        audio=waveform,
        sampling_rate=sample_rate,
        return_tensors="pt",
    )
    if "input_features" not in encoded or "input_features_mask" not in encoded:
        raise RuntimeError(
            "The pinned processor must return input_features and input_features_mask; "
            f"received keys: {sorted(encoded.keys())}"
        )

    with torch.inference_mode():
        output = model.get_audio_features(
            input_features=encoded["input_features"].to(dtype=torch.float32),
            input_features_mask=encoded["input_features_mask"],
            return_dict=True,
        )

    features = output.pooler_output.detach().cpu().float()
    attention_mask = output.attention_mask.detach().cpu().bool()
    if features.ndim != 3 or features.shape[0] != 1:
        raise RuntimeError(f"Expected [1, tokens, hidden] audio features, got {tuple(features.shape)}")
    if attention_mask.shape != features.shape[:2]:
        raise RuntimeError(
            f"Audio mask shape {tuple(attention_mask.shape)} does not match features {tuple(features.shape)}"
        )
    if not torch.isfinite(features).all():
        raise RuntimeError("Hugging Face audio tower returned non-finite values")

    payload = {
        "model": args.model,
        "revision": args.revision,
        "reference": "Hugging Face Transformers AutoModel.get_audio_features",
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": np.__version__,
            "transformers": transformers.__version__,
        },
        "dtype": "float32",
        "input": {
            "sample_rate": sample_rate,
            "sample_count": int(waveform.size),
            "frequency_hz": FREQUENCY_HZ,
            "amplitude": AMPLITUDE,
        },
        "attention_mask": attention_mask[0].tolist(),
        "features": features[0].tolist(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    print(
        f"Wrote {features.shape[1]} audio tokens x {features.shape[2]} dimensions "
        f"to {args.output}"
    )


if __name__ == "__main__":
    main()
