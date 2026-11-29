#!/usr/bin/env python3
"""Export Hugging Face EmbeddingGemma 2 image features for Aljabr parity tests.

This is optional developer tooling only. It does not participate in Aljabr's
runtime or Gradle build. Install: pip install torch transformers pillow.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import PIL
import torch
from PIL import Image
import transformers
from transformers import AutoModel, AutoProcessor

MODEL_ID = "google/embeddinggemma-2"
MODEL_REVISION = "914f7f89142e33e77833254d9c9b90c3cef7303b"


def gradient_image(width: int, height: int) -> Image.Image:
    pixels = np.empty((height, width, 3), dtype=np.uint8)
    for y in range(height):
        for x in range(width):
            pixels[y, x, 0] = (x * 17 + y * 3) & 0xFF
            pixels[y, x, 1] = (x * 5 + y * 19) & 0xFF
            pixels[y, x, 2] = (x * 11 + y * 7) & 0xFF
    return Image.fromarray(pixels, mode="RGB")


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

    images = [gradient_image(16, 16), gradient_image(31, 19)]
    encoded = processor(images=images, return_tensors="pt")
    with torch.inference_mode():
        output = model.get_image_features(
            pixel_values=encoded["pixel_values"],
            image_position_ids=encoded["image_position_ids"],
            return_dict=True,
        )

    image_features = output.pooler_output
    if len(image_features) != len(images):
        raise RuntimeError(
            f"Expected {len(images)} image feature groups, got {len(image_features)}"
        )

    payload = {
        "model": args.model,
        "revision": args.revision,
        "reference": "Hugging Face Transformers AutoModel.get_image_features",
        "dtype": "float32",
        "software": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "numpy": np.__version__,
            "pillow": PIL.__version__,
        },
        "images": [
            {
                "width": image.width,
                "height": image.height,
                "features": features.detach().cpu().float().tolist(),
            }
            for image, features in zip(images, image_features, strict=True)
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    print(f"Wrote Hugging Face image features to {args.output}")


if __name__ == "__main__":
    main()
