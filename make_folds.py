"""
make_folds.py - leave-one-sample-out folds as ready-made dataset FOLDERS

PURPOSE
    For training programs that only accept a dataset folder (no way to plug in your own split).
    One complete dataset folder is created per sample, so that every sample is evaluated by a model
    that has never seen any of its images. Splitting by SAMPLE (not by image) is necessary because
    frames of one sample overlap (a long sample photographed while it moves) and the same defect
    appears in several frames: a random split by image would put copies of the same surface into
    both training and test ("data leakage").

FILE NAMES
    Images are in an OK folder and an NG folder; each name STARTS with the sample number:
        data/OK/1_-1_1_ROI.png        sample 1, angle -1, frame 1, variant ROI
        data/OK/1_0_7_ROI_aug01.png   sample 1, angle 0, frame 7, variant ROI, augmented (aug01)
        data/NG/1_0_8_ROI.png         sample 1, angle 0, frame 8, defect visible
        data/OK/4_1_3_ROI.png         sample 4 ...
    - sample  : the first number. Folds are made by this number ONLY.
    - angle, frame : the next two parts, if they are numbers (angle may be negative). Only used by
                --exclude_near_ng and for the overview; names without them still work.
    - "aug"   : a suffix containing "aug" (e.g. _ROI_aug01, _aug3) marks an AUGMENTED image.
    - variant : the rest of the suffix (e.g. ROI = cropped; "none" = no suffix). Not distinguished
                by default, see --variant.
    The same sample number in OK and NG is the same physical sample: its frames showing the defect
    are in NG, its clean frames in OK.

COMPANION FOLDERS  (e.g. NG_mask, NG_masked_image)
    Folders next to OK and NG whose name starts with "NG_" are detected automatically. They hold one
    file per NG image (a defect mask, a masked image ...). Each placed NG image takes its companion
    files along into sibling folders of the same name:
        data/NG/1_0_8_ROI.png  ->  fold_2/train/NG/1_0_8_ROI.png
        data/NG_mask/1_0_8_ROI_mask.png        ->  fold_2/train/NG_mask/1_0_8_ROI_mask.png
        data/NG_masked_image/1_0_8_ROI.png     ->  fold_2/train/NG_masked_image/1_0_8_ROI.png
    Matching is by file name: the same name as the NG image, or the same name with extra words such
    as _mask, _masked, _image, _gt, _label, _overlay (also for augmented images: 1_0_8_ROI_aug01_mask).
    Companions follow their NG image everywhere: train/NG (with --include_ng_in_train) and test/NG.
    NG images without a companion file are reported. See --companions.

WHAT EACH FOLD CONTAINS
    fold_<s>/train/OK : OK images of all OTHER samples (+ their augmented images, see --train_aug)
    fold_<s>/train/NG : only with --include_ng_in_train: NG images of all OTHER samples
                        (+ their augmented images, see --train_aug)
    fold_<s>/test/OK  : real OK images of sample s
    fold_<s>/test/NG  : real NG images of sample s (empty for a sample without defect)
    fold_<s>/<train|test>/NG_mask, NG_masked_image ... : the companion files of the NG images placed
                        in that set (see COMPANION FOLDERS)
    - Augmented images are never put into a test set: a test must use real images.
    - Nothing from the test sample s is used for training: not its OK or NG images, not their
      augmented copies.
    - By default NG images are not used for training (OK-only training, e.g. unsupervised
      anomaly detection); --include_ng_in_train is for supervised training.

OUTPUT
    <out>/fold_<s>/...   one dataset folder per sample (sub-folder names: --layout, --train_ok ...)
    <out>/folds.csv      every placed file: fold, role (train_ok / train_ng / test_ok / test_ng, and e.g.
                         train_ng:NG_mask for companion files), file, source,
                         label, sample, angle, frame, variant, aug, held_out (1 = from the test sample)
    <out>/README.txt     the settings used

EXAMPLES
    uv run python make_folds.py --data data --out folds --exclude_near_ng 1
    uv run python make_folds.py --data data --out folds --layout mvtec          # train/good, test/good, test/defect
    uv run python make_folds.py --data data --out folds --train_ok train/ok --test_ok val/ok --test_ng val/ng
    uv run python make_folds.py --data data --out folds --variant ROI --all_ng_in_test --force
    uv run python make_folds.py --data data --out folds --include_ng_in_train --exclude_near_ng 1   # supervised

OPTIONS
    --data DIR          Folder that contains the OK and NG folders. Required.
    --out DIR           Output folder; fold_<sample>/ folders are created inside. Required.
    --ok_name, --ng_name NAME
                        Names of the OK / NG folders inside --data (default OK, NG; case is ignored).

    --layout okng|mvtec Sub-folder names inside each fold:
                          okng  (default): train/OK,   test/OK,   test/NG     (+ train/NG)
                          mvtec          : train/good, test/good, test/defect (+ train/defect)
                                           (MVTec AD style, used by many anomaly detection programs,
                                           e.g. SuperSimpleNet)
    --train_ok, --test_ok, --test_ng, --train_ng PATH
                        Override single sub-folder names when your program expects others,
                        e.g. --train_ok train/ok --test_ok val/ok --test_ng val/ng.

    --include_ng_in_train
                        Supervised training: also put the NG images of the training samples (all samples
                        except the test sample) and, with --train_aug include, their augmented copies into
                        train/NG (default off: OK-only training). The test sample's NG images and their
                        augmented copies are never used for training. Cannot be combined with
                        --all_ng_in_test (training NG would also be test NG). With few defective samples,
                        a fold trains on the defects of the remaining samples only: the test then shows
                        whether the model recognises a defect it has never seen.

    --exclude_near_ng N Leave out of TRAINING the N OK frames directly before and after each NG frame
                        of the same sample and angle (default 0 = off). Augmented copies of those
                        frames are left out too. Why: while the sample moves, a defect enters and leaves
                        the image gradually. The frames next to an NG frame are labelled OK but may
                        still show part of the defect at the image border; training on them would teach
                        the model that "a bit of defect" is normal. Example, angle 0, NG = frames 6-8:
                            frame   3   4   5  [6   7   8]  9  10  11
                            N = 1           x   NG  NG  NG  x
                            N = 2       x   x   NG  NG  NG  x   x       (x = not used for training)
                        Choose N from how far a defect reaches into neighbouring frames (overlap between
                        frames). Only affects training; test sets are unchanged.

    --train_aug include|exclude
                        Whether augmented images of the training samples are used for training
                        (default include; applies to OK and, with --include_ng_in_train, NG).
                        exclude = train on real images only.
    --variant all|ROI|none|<name>
                        all (default): variants are not distinguished, every image is used and only
                        "aug" matters. ROI: only images whose suffix (without the aug part) is ROI.
                        none: only images without a suffix. Use it when cropped and uncropped images
                        are mixed in the same folder - they should not be trained together. With the
                        default, a note is printed if several variants are found.

    --all_ng_in_test    Put the real NG images of ALL samples into every test set (default off: only the
                        test sample's own NG). For programs that fail without NG in the test set (folds of
                        samples without a defect, e.g. when computing AUROC). Caveat: other samples' NG
                        images were never trained on, but the clean surface around those defects was
                        (through their neighbouring OK frames), so detecting them may look slightly easier
                        than for a really new sample. Judge detection by each fold's own sample.

    --link copy|hard|sym
                        How files are placed: copy (default; works for every program, also Windows
                        programs reading /mnt/c), hard (hard links: no extra disk space, same drive only),
                        sym (symbolic links: not readable by Windows programs).
    --companions [FOLDER ...]
                        Companion folders to carry along with the NG images (default: every folder named
                        NG_* next to NG, e.g. NG_mask and NG_masked_image). Give names to choose
                        (--companions NG_mask), or the option alone (--companions) for none.
    --force             Delete an existing, non-empty output folder first (otherwise the script stops).

CHECKS PRINTED
    - files whose name does not start with a sample number (ignored)
    - per sample: number of real / augmented OK and NG images and the angles found
    - image sizes (a note if they differ: check how your program resizes them)
    - frames that exist in both OK and NG (contradicting labels)
    - companion folders found, and NG images without a companion file
    - folds without NG in the test set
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
LAYOUTS = {   # train OK, test OK, test NG, train NG (only with --include_ng_in_train)
    "okng": ("train/OK", "test/OK", "test/NG", "train/NG"),
    "mvtec": ("train/good", "test/good", "test/defect", "train/defect"),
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


COMPANION_TOKENS = {"mask", "masks", "masked", "image", "images", "img", "gt", "label", "overlay"}


def companion_key(info: dict) -> tuple:
    """Matching key that ignores mask-type words in the suffix: 1_0_8_ROI_mask -> (1, 0, 8, 'ROI', '')."""
    variant = "_".join(w for w in info["variant"].split("_") if w.lower() not in COMPANION_TOKENS) or "none"
    return info["sample"], info["angle"], info["frame"], variant.lower(), info["aug"].lower()


def index_companion(folder: Path) -> tuple[dict, dict]:
    """Files of a companion folder (e.g. NG_mask), indexed by exact stem and by companion_key."""
    by_stem, by_key = {}, {}
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXT:
            by_stem[p.stem] = p
            info = parse_name(p.stem)
            if info:
                by_key.setdefault(companion_key(info), p)
    return by_stem, by_key


def find_companions(root: Path, ng_dir: Path, names: list[str] | None) -> list[Path]:
    """Folders next to NG holding per-NG-image files: given names, or all '<NG>_*' folders."""
    if names is not None:
        return [find_class_dir(root, n) for n in names]
    prefix = ng_dir.name.lower() + "_"
    return sorted(d for d in root.iterdir() if d.is_dir() and d.name.lower().startswith(prefix))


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
    p.add_argument("--train_ng", help="override: sub-folder for training NG images (with --include_ng_in_train)")
    p.add_argument("--include_ng_in_train", action="store_true",
                   help="also put the NG images of the training samples (+ their augmented images) into training")
    p.add_argument("--all_ng_in_test", action="store_true", help="NG frames of all samples in every test set")
    p.add_argument("--exclude_near_ng", type=int, default=0, metavar="N",
                   help="leave out of training the N OK frames before/after each NG frame (same sample and angle)")
    p.add_argument("--variant", default="all",
                   help='use only this variant, e.g. ROI (suffix _ROI) or none (no suffix). '
                        'Default all: variants are not distinguished, only "aug" marks augmented images')
    p.add_argument("--train_aug", choices=["include", "exclude"], default="include",
                   help="use augmented images (suffix with 'aug') of the training samples for training (default include)")
    p.add_argument("--link", choices=["copy", "hard", "sym"], default="copy")
    p.add_argument("--companions", nargs="*", default=None, metavar="FOLDER",
                   help="folders next to NG with one file per NG image (masks ...). Default: all folders "
                        "named <NG>_* (e.g. NG_mask, NG_masked_image). --companions with no name: none")
    p.add_argument("--force", action="store_true", help="delete an existing output folder first")
    args = p.parse_args()

    ok = scan(find_class_dir(args.data, args.ok_name), "OK")
    ng_dir = find_class_dir(args.data, args.ng_name)
    ng = scan(ng_dir, "NG")
    companions = {d.name: index_companion(d) for d in find_companions(args.data, ng_dir, args.companions)}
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
    train_ok_dir, test_ok_dir, test_ng_dir, train_ng_dir = LAYOUTS[args.layout]
    train_ok_dir, test_ok_dir, test_ng_dir, train_ng_dir = (
        args.train_ok or train_ok_dir, args.test_ok or test_ok_dir, args.test_ng or test_ng_dir,
        args.train_ng or train_ng_dir)
    if args.include_ng_in_train and args.all_ng_in_test:
        sys.exit("--include_ng_in_train and --all_ng_in_test cannot be combined: the NG images of the training "
                 "samples would be in both the training and the test set (leakage).")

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
    missing = defaultdict(set)

    def companion_of(item: dict, comp: tuple) -> Path | None:
        by_stem, by_key = comp
        return by_stem.get(item["path"].stem) or by_key.get(companion_key(item))

    if companions:
        print("\nCompanion folders (one file per NG image): " + ", ".join(
            f"{n} ({len(c[0])} files)" for n, c in companions.items()))
    ng_cols = f" {'train NG':>9} {'(aug)':>6}" if args.include_ng_in_train else ""
    print(f"\n  {'fold':<10} {'train OK':>9} {'(aug)':>6}{ng_cols} {'test OK':>8} {'test NG':>8}")
    for s in samples:
        fold = f"fold_{s}"
        plan = []
        plan += [(i, train_ok_dir, "train_ok") for i in ok if i["sample"] != s and id(i) not in near
                 and (not i["aug"] or args.train_aug == "include")]
        if args.include_ng_in_train:   # NG of the OTHER samples only; never the test sample's NG or its augs
            plan += [(i, train_ng_dir, "train_ng") for i in ng if i["sample"] != s
                     and (not i["aug"] or args.train_aug == "include")]
        # test sets: real images only
        plan += [(i, test_ok_dir, "test_ok") for i in ok if i["sample"] == s and not i["aug"]]
        plan += [(i, test_ng_dir, "test_ng") for i in ng if (args.all_ng_in_test or i["sample"] == s)
                 and not i["aug"]]
        for item, sub, role in plan:
            targets = [(item["path"], Path(sub), role)]
            if item["label"] == "NG":
                # companion files (mask, masked image ...) go next to the NG folder: train/NG -> train/NG_mask
                for cname, comp in companions.items():
                    src = companion_of(item, comp)
                    if src is None:
                        missing[cname].add(item["path"].name)
                    else:
                        targets.append((src, Path(sub).parent / cname, f"{role}:{cname}"))
            for src, sub_dir, r in targets:
                dst = args.out / fold / sub_dir / src.name
                place(src, dst, args.link)
                rows.append({"fold": fold, "role": r, "file": dst.relative_to(args.out).as_posix(),
                             "source": str(src), "label": item["label"], "sample": item["sample"],
                             "angle": "" if item["angle"] is None else item["angle"],
                             "frame": "" if item["frame"] is None else item["frame"],
                             "variant": item["variant"], "aug": item["aug"],
                             "held_out": int(item["sample"] == s)})
        c = Counter(role for _, _, role in plan)
        n_aug_train = sum(1 for i, _, role in plan if role == "train_ok" and i["aug"])
        n_aug_ng = sum(1 for i, _, role in plan if role == "train_ng" and i["aug"])
        note = "" if c["test_ng"] else "   <- no NG in test (sample without defect)"
        ng_vals = f" {c['train_ng']:>9} {n_aug_ng:>6}" if args.include_ng_in_train else ""
        comp_note = (f"   (+ {sum(1 for r in rows if r['fold'] == fold and ':' in r['role'])} companion files)"
                     if companions else "")
        print(f"  {fold:<10} {c['train_ok']:>9} {n_aug_train:>6}{ng_vals} {c['test_ok']:>8} {c['test_ng']:>8}"
              f"{note}{comp_note}")

    for cname, names in missing.items():
        print(f"Warning: {len(names)} placed NG image(s) have no file in {cname}/, e.g. {sorted(names)[:3]}")
    with (args.out / "folds.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (args.out / "README.txt").write_text(
        "Leave-one-sample-out folds made by make_folds.py\n"
        f"source: {args.data.resolve()}\n"
        f"layout: {train_ok_dir} | {test_ok_dir} | {test_ng_dir}"
        + (f" | {train_ng_dir}" if args.include_ng_in_train else "") + "\n"
        f"variant: {args.variant}, train_aug: {args.train_aug}, include_ng_in_train: {args.include_ng_in_train}, "
        f"all_ng_in_test: {args.all_ng_in_test}, exclude_near_ng: {args.exclude_near_ng}, "
        f"link: {args.link}\n"
        "fold_<s>: trained on OK images of all samples except s, tested on the real (not augmented) images of sample s.\n"
        "folds.csv lists every file with its fold, role, sample, angle and frame.\n", encoding="utf-8")
    print(f"\nWrote {len(samples)} folds to {args.out}/ (file list: {args.out / 'folds.csv'})")
    if any(not any(i['sample'] == s for i in ng) for s in samples) and not args.all_ng_in_test:
        print("Folds without NG in the test set measure only overkill (false NG on clean frames). If your "
              "training program refuses a test set without NG, add --all_ng_in_test.")


if __name__ == "__main__":
    main()
