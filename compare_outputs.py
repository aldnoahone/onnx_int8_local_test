"""
Compare the raw outputs of two models image by image (.preds.npz files saved by evaluate.py).

Works for ANY model, not only classification: detection, segmentation, anomaly detection ...
Typical use: how far do the FP16 / INT8 outputs drift from the FP32 outputs?

For each output it reports, per image:
  - cosine similarity between A and B (1.0 = same direction)
  - relative error   ||A - B|| / ||A||   (0.0 = identical)
  - mean and max absolute difference
For outputs with one value per image (e.g. an anomaly score) it also reports the correlation
and how often a threshold decision would change.

Usage:
    uv run python compare_outputs.py models/mymodel_bs1.preds.npz models/mymodel_bs1.int8.preds.npz
    # check how many OK/NG decisions change for a score output at a given threshold:
    uv run python compare_outputs.py A.preds.npz B.preds.npz --threshold 0.5
"""

import argparse
from pathlib import Path

import numpy as np


def describe(values: np.ndarray, fmt: str) -> str:
    return f"mean {values.mean():{fmt}}  min {values.min():{fmt}}  max {values.max():{fmt}}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("a", type=Path, help="reference .preds.npz (e.g. FP32)")
    parser.add_argument("b", type=Path, help=".preds.npz to compare (e.g. INT8)")
    parser.add_argument("--threshold", type=float, default=None,
                        help="for outputs with one value per image: count decisions that flip at this threshold")
    parser.add_argument("--worst", type=int, default=5, help="list the images with the largest relative error")
    args = parser.parse_args()

    A, B = np.load(args.a), np.load(args.b)
    if not np.array_equal(A["files"], B["files"]):
        raise SystemExit("The two files were evaluated on different images. Re-run evaluate.py with the same "
                         "image folder, --exclude, --max_images and --seed.")
    if "output_names" not in A or "output_names" not in B:
        raise SystemExit("These .preds.npz files were created by an older evaluate.py - re-run the evaluation.")
    names_a, names_b = [str(x) for x in A["output_names"]], [str(x) for x in B["output_names"]]
    files = A["files"]

    print("=" * 72)
    print(f"A = {args.a.name.replace('.preds.npz', '')}\nB = {args.b.name.replace('.preds.npz', '')}")
    print(f"Images: {len(files)}")
    for i, name in enumerate(names_a):
        if name not in names_b:
            print(f"\nOutput {name!r}: not present in B, skipped")
            continue
        a = A[f"out_{i}"].astype(np.float64)
        b = B[f"out_{names_b.index(name)}"].astype(np.float64)
        if a.shape != b.shape:
            print(f"\nOutput {name!r}: shapes differ {a.shape} vs {b.shape}, skipped")
            continue
        n = a.shape[0]
        fa, fb = a.reshape(n, -1), b.reshape(n, -1)
        diff = np.abs(fa - fb)
        norm_a = np.linalg.norm(fa, axis=1)
        rel = np.linalg.norm(fa - fb, axis=1) / np.maximum(norm_a, 1e-12)
        cos = (fa * fb).sum(1) / np.maximum(norm_a * np.linalg.norm(fb, axis=1), 1e-12)

        print("-" * 72)
        print(f"Output {name!r}   shape per image {a.shape[1:]}   value range in A [{a.min():.4g}, {a.max():.4g}]")
        if fa.shape[1] > 1:   # cosine similarity of single numbers is always +-1 and says nothing
            print(f"  cosine similarity   {describe(cos, '.6f')}")
        print(f"  relative error      {describe(rel, '.2e')}")
        print(f"  mean |A-B|          {describe(diff.mean(1), '.3e')}")
        print(f"  max  |A-B|          {diff.max():.3e}")

        if fa.shape[1] == 1:                       # one value per image, e.g. an anomaly score
            sa, sb = fa[:, 0], fb[:, 0]
            if sa.std() > 0 and sb.std() > 0:
                print(f"  correlation         {np.corrcoef(sa, sb)[0, 1]:.6f}")
            if args.threshold is not None:
                flips = int(((sa >= args.threshold) != (sb >= args.threshold)).sum())
                print(f"  decisions flipped at threshold {args.threshold}: {flips} of {n}")
                max_shift = np.abs(sa - sb).max()
                at_risk = int((np.abs(sa - args.threshold) <= max_shift).sum())
                print(f"  images whose score in A is within the largest shift ({max_shift:.3g}) of the "
                      f"threshold, i.e. could flip: {at_risk}")

        if args.worst:
            worst = np.argsort(-rel)[: args.worst]
            print(f"  largest relative error: " + ", ".join(f"{files[k]} ({rel[k]:.2e})" for k in worst))
    print("=" * 72)
    print("Rough guide: cosine > 0.999 and relative error < 1e-2 means the outputs are practically the same;")
    print("what matters in the end is whether your task's decisions (class, OK/NG, boxes) change.")


if __name__ == "__main__":
    main()
