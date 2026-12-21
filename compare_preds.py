"""
Compare the predictions of two models image by image (.preds.npz files saved by evaluate.py).

Why: from overall accuracy alone (e.g. FP16 75.2% vs INT8 74.8%) it is hard to tell whether
the 0.4% gap comes from quantization or from sampling noise. Comparing image by image shows:
  - on how many images both models give the same top-1 prediction (agreement rate)
  - how many images are "A right, B wrong" and how many are "A wrong, B right"
  - a McNemar test: is the accuracy difference significant? (smaller p = less likely to be chance)
  - how close the two models' logits are (cosine similarity)

Usage:
    uv run python compare_preds.py models/resnet50.fp16.preds.npz models/resnet50.int8.preds.npz
"""

import argparse
from math import comb
from pathlib import Path

import numpy as np


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def mcnemar_p(b: int, c: int) -> float:
    """Exact two-sided McNemar test. b and c are the counts of the two "one right, one wrong" cases."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("a", type=Path, help=".preds.npz of the reference model (e.g. FP16)")
    parser.add_argument("b", type=Path, help=".preds.npz of the model to compare (e.g. INT8)")
    parser.add_argument("--show", type=int, default=10, help="number of disagreeing images to list")
    args = parser.parse_args()

    A, B = np.load(args.a), np.load(args.b)
    if "labels" not in A or "labels" not in B:
        raise SystemExit("No labels in these files (evaluated with --images). Use compare_outputs.py instead.")
    if not np.array_equal(A["files"], B["files"]):
        raise SystemExit("The two files were evaluated on different images. Re-run evaluate.py with the same "
                         "--imagenet, --exclude, --max_images and --seed.")

    labels = A["labels"]
    la, lb = A["logits"], B["logits"]
    pa, pb = la.argmax(1), lb.argmax(1)
    ca, cb = pa == labels, pb == labels
    n = len(labels)

    both_right = int((ca & cb).sum())
    a_only = int((ca & ~cb).sum())
    b_only = int((~ca & cb).sum())
    both_wrong = int((~ca & ~cb).sum())

    cos = (la * lb).sum(1) / (np.linalg.norm(la, axis=1) * np.linalg.norm(lb, axis=1))
    prob_a, prob_b = softmax(la), softmax(lb)
    conf_diff = np.abs(prob_a[np.arange(n), pa] - prob_b[np.arange(n), pa])

    name_a, name_b = args.a.name.replace(".preds.npz", ""), args.b.name.replace(".preds.npz", "")
    print("=" * 64)
    print(f"A = {name_a}\nB = {name_b}\nImages: {n}")
    print("-" * 64)
    print(f"Top-1 accuracy      A {ca.mean() * 100:6.2f}%    B {cb.mean() * 100:6.2f}%    "
          f"diff {(cb.mean() - ca.mean()) * 100:+.2f}%")
    print(f"Top-1 agreement     {(pa == pb).mean() * 100:.2f}% ({int((pa != pb).sum())} images differ)")
    print("-" * 64)
    print("                 B right   B wrong")
    print(f"  A right     {both_right:8d}  {a_only:8d}")
    print(f"  A wrong     {b_only:8d}  {both_wrong:8d}")
    p = mcnemar_p(a_only, b_only)
    print(f"\nMcNemar test p-value: {p:.3f}")
    if p >= 0.05:
        print("  -> p >= 0.05: the accuracy difference is not statistically significant;")
        print("     the two models can be considered equally accurate (the gap may be chance).")
    else:
        print("  -> p < 0.05: the accuracy difference is significant; quantization most likely changed accuracy.")
    print("-" * 64)
    print(f"Logit cosine similarity          mean {cos.mean():.5f}, min {cos.min():.5f}")
    print(f"Confidence diff on A's top class mean {conf_diff.mean():.4f}, max {conf_diff.max():.4f}")

    diff = np.where(pa != pb)[0]
    if len(diff) and args.show:
        print(f"\nImages where the predictions differ (first {min(args.show, len(diff))}):")
        print(f"  {'image':<48} {'label':>5} {'A':>5} {'B':>5}")
        for i in diff[: args.show]:
            print(f"  {A['files'][i]:<48} {labels[i]:>5} {pa[i]:>5} {pb[i]:>5}")
    print("=" * 64)


if __name__ == "__main__":
    main()
