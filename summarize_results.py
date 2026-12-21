"""
Summarize results.csv: one table per model / batch size, one row per precision
(latest run of each), with accuracy change and speed-up relative to a reference precision.

The accuracy columns depend on how the model was evaluated:
  classification (--imagenet): top-1, top-5
  OK/NG          (--okng):     accuracy at the threshold, AUROC
  unlabeled      (--images):   latency only

Usage:
    uv run python summarize_results.py                          # all models in results.csv
    uv run python summarize_results.py --filter resnet50_bs32.  # only names containing this text
    uv run python summarize_results.py --reference fp16         # compare against FP16 instead of FP32
"""

import argparse
import csv
import math
from pathlib import Path

PRECISIONS = ["fp32-noTF32", "fp32", "fp16", "bf16", "int8", "fp8", "int4"]


def split_name(name: str) -> tuple[str, str]:
    """'resnet50_bs32.int8.onnx' -> ('resnet50_bs32', 'int8'); 'resnet50_bs32.onnx' -> (..., 'fp32')."""
    no_tf32 = name.endswith("+noTF32")
    name = name.removesuffix("+noTF32").removesuffix(".onnx")
    base, _, last = name.rpartition(".")
    if base and last in PRECISIONS:
        return base, last
    return name, "fp32-noTF32" if no_tf32 else "fp32"


def num(row: dict, key: str) -> float:
    try:
        return float(row.get(key) or "nan")
    except ValueError:
        return float("nan")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results.csv"))
    parser.add_argument("--filter", default="", help="only show models whose name contains this text")
    parser.add_argument("--reference", default="fp32", help="precision used as the reference (default fp32)")
    args = parser.parse_args()

    if not args.results.exists():
        raise SystemExit(f"{args.results} not found - run evaluate.py first")

    groups: dict[str, dict[str, dict]] = {}
    with args.results.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if args.filter not in row["model"]:
                continue
            base, prec = split_name(row["model"])
            groups.setdefault(base, {})[prec] = row      # later rows overwrite earlier ones

    if not groups:
        raise SystemExit("No matching results.")

    for base, rows in groups.items():
        ref = rows.get(args.reference)
        if ref is None and args.reference == "fp32":       # FP32 evaluated with --no_tf32
            ref = rows.get("fp32-noTF32")
        first = next(iter(rows.values()))
        bs = int(first["batch"])

        # which accuracy columns does this model have?
        if any(not math.isnan(num(r, "top1")) for r in rows.values()):
            cols = [("top-1", "top1", "%"), ("top-5", "top5", "%")]
        elif any(not math.isnan(num(r, "auroc")) for r in rows.values()):
            cols = [("OK/NG acc", "okng_acc", "%"), ("AUROC", "auroc", "")]
        else:
            cols = []

        print("=" * 100)
        print(f"{base}   (batch {bs}, {first['images']} images"
              + (f", reference = {args.reference})" if ref else f", no {args.reference} result to compare with)"))
        print("=" * 100)
        head = f"  {'precision':<12}"
        for title, _, _ in cols:
            head += f"{title:>10}{'diff':>9}"
        head += f"{'ms/batch':>10}{'ms/image':>10}{'P99 ms':>9}{'images/s':>10}{'speed-up':>10}"
        print(head)
        for prec in sorted(rows, key=lambda p: PRECISIONS.index(p) if p in PRECISIONS else 99):
            r = rows[prec]
            line = f"  {prec:<12}"
            for _, key, unit in cols:
                v, rv = num(r, key), num(ref, key) if ref else float("nan")
                shown = "-" if math.isnan(v) else (f"{v:.2f}%" if unit == "%" else f"{v:.4f}")
                diff = "-" if math.isnan(v) or math.isnan(rv) else (
                    f"{v - rv:+.2f}" if unit == "%" else f"{v - rv:+.4f}")
                line += f"{shown:>10}{diff:>9}"
            ms = num(r, "gpu_ms_mean")
            speedup = f"{num(ref, 'gpu_ms_mean') / ms:.2f}x" if ref else "-"
            line += f"{ms:>10.3f}{ms / bs:>10.4f}{num(r, 'gpu_ms_p99'):>9.3f}{bs / ms * 1000:>10.0f}{speedup:>10}"
            print(line)
        print()
    print("Latency = GPU compute only (see evaluate.py). diff and speed-up are relative to the reference.")
    print("With a few hundred images, small accuracy differences are often noise - check the image-by-image")
    print("comparison (compare_preds.py / compare_outputs.py) before drawing conclusions.")


if __name__ == "__main__":
    main()
