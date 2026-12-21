"""
Step 2: create calibration data (calib.npy) from a local image folder.

Corresponds to image_prep.py in the official example (which downloads tiny-imagenet from
Hugging Face; this version reads a local folder so it also works on an internal network).
Preprocessing is identical to evaluate.py - both use common.get_eval_transform().

Usage:
    uv run python prep_calib.py --model resnet50 --images /path/to/images --size 500 --out calib.npy
    # your own model: describe its preprocessing in a JSON file (see preprocess_example.json)
    uv run python prep_calib.py --preprocess my_preprocess.json --images /path/to/images --size 512 --out calib.npy

Notes:
  - TensorRT recommends at least 500 calibration images for CNN and ViT models.
  - The images used are listed in <out>.files.txt. If calibration and evaluation must use the
    same dataset (e.g. only ImageNetV2 is available), pass --exclude calib.files.txt to
    evaluate.py so that no image is used for both.
  - For your own model, sample from real production images, including good parts and
    every defect type.
"""

import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image

from common import check_dir, get_transform, list_images, report_no_images


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="resnet50", help="timm model name (for its preprocessing)")
    parser.add_argument("--preprocess", type=Path, default=None,
                        help="JSON file describing the preprocessing of your own model (replaces --model)")
    parser.add_argument("--images", type=Path, required=True, help="image folder (searched recursively)")
    parser.add_argument("--size", type=int, default=500, help="number of calibration images")
    parser.add_argument("--out", type=Path, default=Path("calib.npy"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    check_dir(args.images)
    files = list_images(args.images)
    if not files:
        report_no_images(args.images)
        raise SystemExit(1)
    if len(files) > args.size:
        files = random.Random(args.seed).sample(files, args.size)
    print(f"Creating calibration data from {len(files)} images")

    transform = get_transform(args.model, args.preprocess)
    batch = np.stack([transform(Image.open(f)) for f in files]).astype(np.float32)

    np.save(args.out, batch)
    print(f"Saved {args.out}: shape={batch.shape}, dtype={batch.dtype}, "
          f"about {batch.nbytes / 2**20:.0f} MB")

    # Record which images were used, so evaluate.py can skip them with --exclude
    list_file = args.out.with_suffix(".files.txt")
    list_file.write_text("\n".join(str(f.resolve()) for f in files), encoding="utf-8")
    print(f"List of calibration images: {list_file}")


if __name__ == "__main__":
    main()
