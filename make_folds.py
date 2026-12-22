"""
Leave-one-sample-out folds as ready-made dataset FOLDERS, for training programs that only accept
a dataset folder (no way to plug in your own split).

Input: images in an OK and an NG folder whose name STARTS with the sample number, e.g.
    data/OK/1_-1_1_ROI.png   data/OK/1_0_7_ROI_aug01.png   data/NG/1_0_8_ROI.png   data/OK/4_1_3_ROI.png
Folds are made by the sample number (the first number) only. If the next two parts are numbers they
are read as angle and frame (used for --exclude_near_ng and the overview); anything after that is a
suffix. A suffix containing "aug" (e.g. _ROI_aug01) marks an AUGMENTED image: augmented images go
into training only (with --train_aug include, the default) and never into a test set, because a
test must use real images. Augmented copies of the test sample are never used for training.
The rest of the suffix is the variant (e.g. ROI = cropped, none = no suffix). By default variants
are NOT distinguished: all images are used and only "aug" matters. --variant ROI (or --variant none
for files without a suffix) uses one variant only, e.g. when cropped and uncropped images are mixed.
The same sample number in OK and NG is the same physical sample (its defect frames are in NG,
its clean frames in OK). Angles may be negative.

For every sample s one fold is created (training on OK images only):
    train / OK : OK frames of all OTHER samples
    test  / OK : OK frames of sample s
    test  / NG : NG frames of sample s
So no frame of the test sample - and no overlapping neighbour frame - is ever used in training.

    uv run python make_folds.py --data data --out folds
    uv run python make_folds.py --data data --out folds --layout mvtec        # train/good, test/good, test/defect
    uv run python make_folds.py --data data --out folds --train_ok train/ok --test_ok val/ok --test_ng val/ng

Options for training programs with special needs:
    --all_ng_in_test   put the NG frames of ALL samples into every test set (for programs that fail
                       without NG in the test set, e.g. folds of samples without a defect). NG frames are
                       never trained on, but the clean surface around them is (via neighbouring OK frames),
                       so detection of other samples' defects may look slightly better than it is.
    --exclude_near_ng N  leave out of TRAINING the N OK frames before and after each NG frame (same sample
                       and angle): they may show part of the defect at the image border.
    --link copy|hard|sym  how files are placed (default copy: works for every program, also Windows ones
                       reading /mnt/c; hard links save space on the same drive).

Also writes folds/folds.csv (every file with fold, role, sample, angle, frame) and folds/README.txt.
"""

import argparse
import csv
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

SAMPLE_RE = re.compile(r"^(?P<sample>\d+)(?:_(?P<rest>.*))?$")
AUG_RE = re.compile(r"(?:^|_)(aug[^_]*)", re.IGNORECASE)


def parse_name(stem: str) -> dict | None:
    """'1_-1_3_ROI_aug01' -> sample 1, angle -1, frame 3, variant 'ROI', aug 'aug01'."""
    m = SAMPLE_RE.match(stem)
    if not m:
        return None
    parts = (m["rest"] or "").split("_") if m["rest"] else []
    angle = frame = None
    if len(parts) >= 2 and re.fullmatch(r"-?\d+", parts[0]) and re.fullmatch(r"\d+", parts[1]):
        angle, frame, parts = int(parts[0]), int(parts[1]), parts[2:]
    suffix = "_".join(parts)
    aug = AUG_RE.search(suffix)
    variant = AUG_RE.sub("", suffix).strip("_") or "none"
    return {"sample": int(m["sample"]), "angle": angle, "frame": frame, "variant": variant,
            "aug": aug.group(1) if aug else ""}
IMAGE_EXT = {".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff"}
LAYOUTS = {
    "okng": ("train/OK", "test/OK", "test/NG"),
    "mvtec": ("train/good", "test/good", "test/defect"),
}


def find_class_dir(root: Path, name: str) -> Path:
    for d in root.iterdir():
        if d.is_dir() and d.name.lower() == name.lower():
            return d
    raise SystemExit(f"No folder '{name}' in {root} (found: {[d.name for d in root.iterdir() if d.is_dir()]})")


def scan(folder: Path, label: str) -> list[dict]:
    items, bad = [], []
    for p in sorted(folder.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXT:
            continue
        info = parse_name(p.stem)
        if info is None:
            bad.append(p.name)
            continue
        items.append({"path": p, "label": label, **info})
    if bad:
        print(f"Warning: {len(bad)} file(s) in {folder.name}/ do not start with a sample number and are "
              f"ignored, e.g. {bad[:3]}")
    return items


def place(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if mode == "hard":
        os.link(src, dst)
    elif mode == "sym":
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True, help="folder containing OK/ and NG/")
    p.add_argument("--out", type=Path, required=True, help="output folder (fold_<sample>/ is created inside)")
    p.add_argument("--ok_name", default="OK")
    p.add_argument("--ng_name", default="NG")
    p.add_argument("--layout", choices=list(LAYOUTS), default="okng",
                   help="sub-folder names: okng = train/OK, test/OK, test/NG; mvtec = train/good, test/good, test/defect")
    p.add_argument("--train_ok", help="override: sub-folder for training OK images")
    p.add_argument("--test_ok", help="override: sub-folder for test OK images")
    p.add_argument("--test_ng", help="override: sub-folder for test NG images")
    p.add_argument("--all_ng_in_test", action="store_true", help="NG frames of all samples in every test set")
    p.add_argument("--exclude_near_ng", type=int, default=0, metavar="N",
                   help="leave out of training the N OK frames before/after each NG frame (same sample and angle)")
    p.add_argument("--variant", default="all",
                   help='use only this variant, e.g. ROI (suffix _ROI) or none (no suffix). '
                        'Default all: variants are not distinguished, only "aug" marks augmented images')
    p.add_argument("--train_aug", choices=["include", "exclude"], default="include",
                   help="use augmented images (suffix with 'aug') of the training samples for training (default include)")
    p.add_argument("--link", choices=["copy", "hard", "sym"], default="copy")
    p.add_argument("--force", action="store_true", help="delete an existing output folder first")
    args = p.parse_args()

    ok = scan(find_class_dir(args.data, args.ok_name), "OK")
    ng = scan(find_class_dir(args.data, args.ng_name), "NG")
    variants = Counter(i["variant"] for i in ok + ng)
    listing = ", ".join(f"{v} ({n} files)" for v, n in sorted(variants.items()))
    if args.variant.lower() == "all":
        print(f"Variants (not distinguished): {listing}")
        if len(variants) > 1:
            print("Note: several variants are used together (e.g. cropped and uncropped). "
                  "Use --variant to keep only one.")
    else:
        ok = [i for i in ok if i["variant"].lower() == args.variant.lower()]
        ng = [i for i in ng if i["variant"].lower() == args.variant.lower()]
        print(f"Variant: {args.variant} only   (available: {listing})")
    if not ok:
        sys.exit(f"No OK images found for --variant {args.variant} (available: {listing}).")
    sizes = Counter()
    try:
        from PIL import Image
        for i in ok + ng:
            with Image.open(i["path"]) as im:
                sizes[im.size] += 1
        common = ", ".join(f"{w}x{h} ({n})" for (w, h), n in sizes.most_common(4))
        print(f"Image sizes (width x height): {common}" + (" ..." if len(sizes) > 4 else ""))
        if len(sizes) > 1:
            print("Note: the images have different sizes. Check how your program resizes them (aspect ratio!).")
    except ImportError:
        pass
    train_ok_dir, test_ok_dir, test_ng_dir = LAYOUTS[args.layout]
    train_ok_dir, test_ok_dir, test_ng_dir = (args.train_ok or train_ok_dir, args.test_ok or test_ok_dir,
                                              args.test_ng or test_ng_dir)

    # Overview
    samples = sorted({i["sample"] for i in ok + ng})
    n_aug = sum(bool(i["aug"]) for i in ok + ng)
    print(f"{sum(not i['aug'] for i in ok)} OK and {sum(not i['aug'] for i in ng)} NG real images"
          + (f", {n_aug} augmented" if n_aug else "") + f", {len(samples)} samples\n")
    print(f"  {'sample':>6}  {'OK real':>7}  {'OK aug':>6}  {'NG real':>7}  {'NG aug':>6}  angles")
    for s in samples:
        cnt = Counter((i["label"], bool(i["aug"])) for i in ok + ng if i["sample"] == s)
        angles = sorted({i["angle"] for i in ok + ng if i["sample"] == s and i["angle"] is not None})
        print(f"  {s:>6}  {cnt['OK', False]:>7}  {cnt['OK', True]:>6}  {cnt['NG', False]:>7}  {cnt['NG', True]:>6}  "
              f"{angles if angles else '-'}")

    # Same file name in OK and NG = the same frame labelled twice
    key = lambda i: (i["sample"], i["angle"], i["frame"], i["aug"])   # noqa: E731
    dup = {key(i) for i in ok if i["frame"] is not None} & {key(i) for i in ng if i["frame"] is not None}
    if dup:
        print(f"\nWarning: {len(dup)} frame(s) exist in both OK and NG, e.g. {sorted(dup)[:3]} - check the labels.")

    # OK frames next to NG frames (may show part of the defect)
    ng_frames = defaultdict(set)
    for i in ng:
        if i["frame"] is not None:
            ng_frames[(i["sample"], i["angle"])].add(i["frame"])
    near = set()
    if args.exclude_near_ng > 0:
        for i in ok:
            if i["frame"] is None:
                continue
            frames = ng_frames.get((i["sample"], i["angle"]), ())
            if any(abs(i["frame"] - f) <= args.exclude_near_ng for f in frames):
                near.add(id(i))
        print(f"\n{len(near)} OK image(s) (incl. augmented) within {args.exclude_near_ng} frame(s) of an NG frame are left out of training.")

    if args.out.exists():
        if not args.force and any(args.out.iterdir()):
            sys.exit(f"{args.out} exists and is not empty; use --force to replace it.")
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True)

    rows = []
    print(f"\n  {'fold':<10} {'train OK':>9} {'(aug)':>6} {'test OK':>8} {'test NG':>8}")
    for s in samples:
        fold = f"fold_{s}"
        plan = []
        plan += [(i, train_ok_dir, "train_ok") for i in ok if i["sample"] != s and id(i) not in near
                 and (not i["aug"] or args.train_aug == "include")]
        # test sets: real images only
        plan += [(i, test_ok_dir, "test_ok") for i in ok if i["sample"] == s and not i["aug"]]
        plan += [(i, test_ng_dir, "test_ng") for i in ng if (args.all_ng_in_test or i["sample"] == s)
                 and not i["aug"]]
        for item, sub, role in plan:
            dst = args.out / fold / sub / item["path"].name
            place(item["path"], dst, args.link)
            rows.append({"fold": fold, "role": role, "file": dst.relative_to(args.out).as_posix(),
                         "source": str(item["path"]), "label": item["label"], "sample": item["sample"],
                         "angle": "" if item["angle"] is None else item["angle"],
                         "frame": "" if item["frame"] is None else item["frame"],
                         "variant": item["variant"], "aug": item["aug"],
                         "held_out": int(item["sample"] == s)})
        c = Counter(role for _, _, role in plan)
        n_aug_train = sum(1 for i, _, role in plan if role == "train_ok" and i["aug"])
        note = "" if c["test_ng"] else "   <- no NG in test (sample without defect)"
        print(f"  {fold:<10} {c['train_ok']:>9} {n_aug_train:>6} {c['test_ok']:>8} {c['test_ng']:>8}{note}")

    with (args.out / "folds.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (args.out / "README.txt").write_text(
        "Leave-one-sample-out folds made by make_folds.py\n"
        f"source: {args.data.resolve()}\n"
        f"layout: {train_ok_dir} | {test_ok_dir} | {test_ng_dir}\n"
        f"variant: {args.variant}, train_aug: {args.train_aug}, all_ng_in_test: {args.all_ng_in_test}, exclude_near_ng: {args.exclude_near_ng}, "
        f"link: {args.link}\n"
        "fold_<s>: trained on OK images of all samples except s, tested on the real (not augmented) images of sample s.\n"
        "folds.csv lists every file with its fold, role, sample, angle and frame.\n", encoding="utf-8")
    print(f"\nWrote {len(samples)} folds to {args.out}/ (file list: {args.out / 'folds.csv'})")
    if any(not any(i['sample'] == s for i in ng) for s in samples) and not args.all_ng_in_test:
        print("Folds without NG in the test set measure only overkill (false NG on clean frames). If your "
              "training program refuses a test set without NG, add --all_ng_in_test.")


if __name__ == "__main__":
    main()
