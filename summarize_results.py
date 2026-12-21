"""
Summarize results.csv: one table per model / batch size, one row per precision
(latest run of each), with accuracy change and speed-up relative to a reference precision.

Usage:
    uv run python summarize_results.py                          # all models in results.csv
    uv run python summarize_results.py --filter resnet50_bs32   # only names containing this text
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
        bs = int(next(iter(rows.values()))["batch"])
        print("=" * 92)
        print(f"{base}   (batch {bs}, {next(iter(rows.values()))['images']} images"
              + (f", reference = {args.reference})" if ref else f", no {args.reference} result to compare with)"))
        print("=" * 92)
        print(f"  {'precision':<12}{'top-1':>8}{'top-5':>8}{'d top-1':>9}"
              f"{'ms/batch':>10}{'ms/image':>10}{'P99 ms':>9}{'images/s':>10}{'speed-up':>10}")
        for prec in sorted(rows, key=lambda p: PRECISIONS.index(p) if p in PRECISIONS else 99):
            r = rows[prec]
            top1, top5 = float(r["top1"]), float(r["top5"])   # nan when evaluated without labels
            ms = float(r["gpu_ms_mean"])
            has_acc = ref is not None and not math.isnan(top1) and not math.isnan(float(ref["top1"]))
            d_top1 = f"{top1 - float(ref['top1']):+.2f}" if has_acc else "-"
            speedup = f"{float(ref['gpu_ms_mean']) / ms:.2f}x" if ref else "-"
            acc1 = "-" if math.isnan(top1) else f"{top1:.2f}%"
            acc5 = "-" if math.isnan(top5) else f"{top5:.2f}%"
            print(f"  {prec:<12}{acc1:>8}{acc5:>8}{d_top1:>9}"
                  f"{ms:>10.3f}{ms / bs:>10.4f}{float(r['gpu_ms_p99']):>9.3f}{bs / ms * 1000:>10.0f}{speedup:>10}")
        print()
    print("Latency = GPU compute only (see evaluate.py). d top-1 and speed-up are relative to the reference.")
    print("With a few hundred images, accuracy differences below ~0.5% are usually noise - use compare_preds.py.")


if __name__ == "__main__":
    main()
