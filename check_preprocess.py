"""Check that a preprocessing JSON reproduces your training preprocessing exactly.

1. In your training code, preprocess ONE image exactly as in training (or validation) and save
   the array that goes into the model:
       np.save("ref.npy", x)          # x: (C,H,W), (H,W,C) or with a batch dim of 1
2. Compare:
       uv run python check_preprocess.py --preprocess my_pre.json --image that_image.png --reference ref.npy

The script reports the difference and, if it is large, tests common mistakes
(RGB/BGR swapped, layout, mean/std in the wrong units) to point at the cause.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from common import get_transform


def stats(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    d = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return float(d.max()), float(d.mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preprocess", type=Path, required=True, help="Preprocessing JSON to check")
    p.add_argument("--image", type=Path, required=True, help="The image used to make the reference")
    p.add_argument("--reference", type=Path, required=True, help=".npy saved from the training code")
    args = p.parse_args()

    ours = get_transform(preprocess=args.preprocess)(Image.open(args.image))
    ref = np.load(args.reference).astype(np.float32)
    if ref.ndim == 4 and ref.shape[0] == 1:
        ref = ref[0]
    print(f"Ours:      shape {ours.shape}, range [{ours.min():.4f}, {ours.max():.4f}], mean {ours.mean():.4f}")
    print(f"Reference: shape {ref.shape}, range [{ref.min():.4f}, {ref.max():.4f}], mean {ref.mean():.4f}")

    if ours.shape != ref.shape:
        if ours.ndim == 3 and ours.transpose(1, 2, 0).shape == ref.shape:
            print('\nShape differs only in layout: the reference is HWC. Set "layout": "HWC" '
                  "(or check what your model really takes).")
        elif ours.ndim == 3 and ours.transpose(2, 0, 1).shape == ref.shape:
            print('\nShape differs only in layout: the reference is CHW. Set "layout": "CHW".')
        else:
            print("\nShapes differ: check input_size ([height, width]), resize mode and color (RGB/BGR vs L).")
        return

    mx, mn = stats(ours, ref)
    span = float(ref.max() - ref.min()) or 1.0
    print(f"\nDifference: max {mx:.6f}, mean {mn:.6f}  (reference value range {span:.3f})")
    if mx <= 1e-4 * span:
        print("MATCH: identical up to float rounding.")
        return
    if mx <= 2.5 / 255 * span:
        print("ALMOST: small differences only (about 1-2 pixel levels), e.g. different JPEG decoder or "
              "rounding order. Usually fine; a PNG/BMP test image should match exactly.")
        return

    print("MISMATCH. Testing common causes:")
    cfg = json.loads(args.preprocess.read_text(encoding="utf-8"))
    chw = ours.ndim == 3 and ours.shape[0] < ours.shape[-1]
    ch_axis = 0 if chw else -1
    n_ch = ours.shape[ch_axis]
    mean = np.broadcast_to(np.array(cfg.get("mean", [0.0]), np.float64), (n_ch,))
    std = np.broadcast_to(np.array(cfg.get("std", [1.0]), np.float64), (n_ch,))
    r = np.moveaxis(ref, ch_axis, 0).reshape(n_ch, -1).astype(np.float64)

    def fit(cand):
        """Fit ref = a * cand + b per channel; return (ok, [(a, b)])."""
        o = np.moveaxis(cand, ch_axis, 0).reshape(n_ch, -1).astype(np.float64)
        ab = [np.polyfit(o[c], r[c], 1) for c in range(n_ch)]
        err = max(np.abs(a_ * o[c] + b_ - r[c]).max() for c, (a_, b_) in enumerate(ab))
        return err <= 2.5 / 255 * span, ab

    variants = [("same channel order", ours, list(range(n_ch)))]
    if n_ch == 3:
        variants.append(("channels reversed (RGB <-> BGR)", np.flip(ours, axis=ch_axis), [2, 1, 0]))
    found = False
    for name, cand, src in variants:
        ok, ab = fit(cand)
        print(f"  {'YES' if ok else 'no ':3s} {name}, differing only in scale/mean/std")
        if not ok:
            continue
        found = True
        # cand[c] = (pixel*scale - mean[src[c]]) / std[src[c]];  ref[c] = a*cand[c] + b
        new_std = [std[src[c]] / a_ for c, (a_, b_) in enumerate(ab)]
        new_mean = [mean[src[c]] - b_ * std[src[c]] / a_ for c, (a_, b_) in enumerate(ab)]
        if src != list(range(n_ch)):
            color = cfg.get("color", "RGB")
            print(f'      -> set "color": "{"BGR" if color == "RGB" else "RGB"}"')
        print(f'      -> with the same "scale", use  "mean": [{", ".join(f"{v:.6g}" for v in new_mean)}],'
              f'  "std": [{", ".join(f"{v:.6g}" for v in new_std)}]')
    if not found:
        print("  The pixels themselves differ -> check resize mode, interpolation (PIL vs OpenCV), "
              "crop_pct, input_size ([height, width]) and the order of resize/crop in your training code.")

if __name__ == "__main__":
    main()
