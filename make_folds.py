"""
make_folds.py - leave-one-sample-out folds as ready-made dataset FOLDERS

QUICK START
    uv run python make_folds.py --data data --out folds                        # unsupervised (OK only)
    uv run python make_folds.py --data data --out folds --mode supervised      # OK + NG + augs + masks
    uv run python make_folds.py --data data --out folds --mode supervised --test_samples 2,4,6
                                             # ONE fold: samples 2, 4, 6 = test -> folds/fold_2_4_6/

TWO MODES  (--mode)
    unsupervised (default) - training on OK images only (e.g. anomaly detection trained on good parts)
        train : OK images of the other samples + their augmented OK images
                NO NG images, NO augmented NG images, NO masks / companion files
        test  : real OK and real NG images of the test sample + the masks of those NG images
    supervised - training on OK and NG images
        train : OK images of the other samples + their augmented OK images
                NG images of the other samples + their augmented NG images
                + the companion files (NG_mask, NG_masked_image ...) of every NG image in train,
                  augmented ones included
        test  : real OK and real NG images of the test sample + the masks of those NG images
    In both modes:
      - nothing from the test sample is used for training (not its images, augs or masks);
      - test sets contain REAL images only, never augmented ones;
      - --train_aug exclude removes all augmented images from training (default include).
    After writing, the script CHECKS every fold against these rules and prints PASS / FAIL.

PURPOSE
    For training programs that only accept a dataset folder (no way to plug in your own split).
    One complete dataset folder is created per sample, so every sample is evaluated by a model that
    has never seen any of its images. Splitting by SAMPLE (not by image) is necessary because frames
    of one sample overlap (a long sample photographed while it moves) and the same defect appears in
    several frames: a random split by image would put the same surface into training and test
    ("data leakage").

INPUT FOLDERS  (inside --data)
    OK/                     clean images
    NG/                     images showing a defect
    NG_mask/, NG_masked_image/, ...   "companion" folders: one file per NG image (detected
                            automatically: every folder named NG_* that is not an aug folder)
    OK_aug/, NG_aug/ ...    optional: folders of augmented images (name contains "aug")
    Sub-folders inside these are searched too. The same sample ID in OK and NG is the same
    physical sample: its frames showing the defect are in NG, its clean frames in OK.

FILE NAMES
    Each name STARTS with the sample ID, followed by "_":
        1_-1_1_ROI.png          sample 1, angle -1, frame 1, variant ROI
        1_0_8_ROI_aug01.png     sample 1, angle 0, frame 8, variant ROI, augmented (aug01)
        1_-1_c1_roi.png         sample 1, angle -1, frame c1 (frame 1 of the "c" series)
        c1_-1_3_ROI.png         sample c1, angle -1, frame 3
        1_0_8_ROI_mask.png      (in NG_mask/) the mask of 1_0_8_ROI.png
    - sample  : everything before the first "_". Letters, digits and "-" with at least one digit:
                1, 12, c1, C12, A-3. Folds are made by this ID ONLY (fold_1, fold_c1 ...). Upper/lower
                case and leading zeros do not matter: C01 and c1 are the same sample; c1 and 1 are
                DIFFERENT samples. An "_" inside the ID (c_1_0_3.png) is not supported.
    - angle, frame : the next two parts if they are numbers (angle may be negative; the frame may have
                1-2 letters in front: c1, c2 ...). Used only by --exclude_near_ng and the overview;
                names without them still work. Frames with a different letter prefix are separate
                series: c5 is a neighbour of c6, but not of 6.
    - augmented : "aug" anywhere after the frame number, in any case and with or without a
                separator: _aug01, _AUG1, aug01, -aug01, _augmented ... ; or a folder whose name
                contains "aug" (NG_aug/, OK/aug/).
    - variant : the rest of the suffix (e.g. ROI = cropped, none = no suffix); see --variant.

COMPANION FILES  (masks ...)
    A companion file belongs to the NG image with the same name, or the same name plus words such as
    _mask, _masked, _image, _gt, _label, _overlay (1_0_8_ROI_mask.png -> 1_0_8_ROI.png; also for augs:
    1_0_8_ROI_aug01_mask.png -> 1_0_8_ROI_aug01.png). It is placed in a sibling folder of the NG folder
    with the companion folder's name (train/NG -> train/NG_mask) and always follows its NG image.
    NG images without a companion file are reported.

OUTPUT
    <out>/fold_<s>/train/OK, train/NG (supervised), test/OK, test/NG, and the companion folders
    <out>/folds.csv   every placed file: fold, role (train_ok, train_ng, test_ok, test_ng; companion files
                      as e.g. train_ng:NG_mask), file, source, label, sample, angle, frame, variant, aug,
                      held_out (1 = belongs to the test sample)
    <out>/README.txt  the settings used

OPTIONS
    --data DIR, --out DIR   Input folder (with OK/ and NG/) and output folder. Required.
    --mode unsupervised|supervised
                        See TWO MODES. Default unsupervised.
    --test_samples 2,4,6
                        Make ONE fold with exactly these samples as the test set and all other samples as
                        training, written to <out>/fold_2_4_6/ (sorted; "2,4,6" or "2 4 6"; also c1,c3).
                        Works in both modes with the same rules: no image, aug or mask of samples 2, 4, 6
                        is used for training. In supervised mode at least one sample with NG images must
                        remain for training. Other folds already in <out> are kept: only fold_2_4_6 is
                        written (--force replaces it if it exists), and its file list and settings are
                        <out>/fold_2_4_6.csv and <out>/fold_2_4_6.txt instead of folds.csv / README.txt.
                        Default (option not given): one fold per sample (leave-one-sample-out).
    --train_aug include|exclude
                        Augmented images of the training samples in training (default include): in
                        unsupervised mode the augmented OK images, in supervised mode also the augmented
                        NG images and their masks. exclude = train on real images only.
    --exclude_near_ng N Leave out of TRAINING the N OK frames directly before and after each NG frame of
                        the same sample and angle, and their augmented copies (default 0 = off). While
                        the sample moves, a defect enters and leaves the image gradually: frames next to
                        an NG frame are labelled OK but may show part of the defect at the border.
                        Example, angle 0, NG = frames 6-8:
                            frame   3   4   5  [6   7   8]  9  10  11
                            N = 1           x   NG  NG  NG  x
                            N = 2       x   x   NG  NG  NG  x   x      (x = not used for training)
                        Test sets are not changed.
    --variant all|ROI|none|<name>
                        all (default): variants are not distinguished; only "aug" matters. ROI: only
                        images with variant ROI (e.g. *_ROI.png, *_ROI_aug01.png). none: only images
                        without a suffix. Use it when cropped and uncropped images are mixed.
    --layout okng|mvtec Folder names: okng = train/OK, train/NG, test/OK, test/NG (default);
                        mvtec = train/good, train/defect, test/good, test/defect.
    --train_ok, --train_ng, --test_ok, --test_ng PATH
                        Override single folder names, e.g. --test_ok val/ok --test_ng val/ng.
    --companions [FOLDER ...]
                        Which companion folders to carry along (default: all NG_* folders). The option
                        alone (--companions) carries none.
    --all_ng_in_test    Unsupervised mode only: put the real NG images of ALL samples into every test set
                        (for programs that fail without NG in the test set). Their surroundings were
                        trained on through neighbouring OK frames, so they may look easier to detect.
    --ok_name, --ng_name NAME   Names of the OK / NG folders (default OK, NG; case is ignored).
    --link copy|hard|sym    copy (default; works everywhere, also for Windows programs reading /mnt/c),
                        hard links (no extra space, same drive), symbolic links (not for Windows programs).
    --force             Replace an existing, non-empty output folder.
"""

import argparse
import csv
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

IMAGE_EXT = {".png", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff"}
# sample ID = everything before the first "_": letters, digits, "-", with at least one digit (1, c1, A-12)
SAMPLE_RE = re.compile(r"^(?!aug)(?P<sample>[a-z\-]*\d[a-z0-9\-]*)(?:_(?P<rest>.*))?$", re.IGNORECASE)
FRAME_RE = re.compile(r"(?P<series>[a-z]{0,2})(?P<frame>\d+)", re.IGNORECASE)   # 7, c7
AUG_RE = re.compile(r"[_\-]?(aug[a-z0-9]*)", re.IGNORECASE)
COMPANION_TOKENS = {"mask", "masks", "masked", "image", "images", "img", "gt", "label", "labels", "overlay"}
LAYOUTS = {   # train OK, train NG, test OK, test NG
    "okng": ("train/OK", "train/NG", "test/OK", "test/NG"),
    "mvtec": ("train/good", "train/defect", "test/good", "test/defect"),
}


def sample_key(sample: str) -> str:
    """Spelling-independent form: 'C01' and 'c1' are the same sample (otherwise it could leak)."""
    return re.sub(r"\d+", lambda m: str(int(m.group())), sample.lower())


def natural(sample: str) -> list:
    """Sort key: 1, 2, 10, c1, c2, c10."""
    return [(0, int(w), "") if w.isdigit() else (1, 0, w) for w in re.findall(r"\d+|\D+", sample_key(sample))]


def parse_name(stem: str) -> dict | None:
    """'1_-1_3_ROI_aug01' -> sample '1', angle -1, frame 3, variant 'ROI', aug 'aug01'."""
    m = SAMPLE_RE.match(stem)
    if not m:
        return None
    parts = m["rest"].split("_") if m["rest"] else []
    angle = frame = None
    series = ""                           # letter prefix of the frame number: c7 -> series 'c', frame 7
    fm = FRAME_RE.fullmatch(parts[1]) if len(parts) >= 2 else None
    if fm and re.fullmatch(r"-?\d+", parts[0]):
        angle, series, frame, parts = int(parts[0]), fm["series"].lower(), int(fm["frame"]), parts[2:]
    suffix = "_".join(parts)
    aug = AUG_RE.search(suffix)
    variant = AUG_RE.sub("", suffix).strip("_-") or "none"
    sample = m["sample"]
    return {"sample": str(int(sample)) if sample.isdigit() else sample, "angle": angle, "series": series, "frame": frame, "variant": variant,
            "aug": aug.group(1).lower() if aug else ""}


def scan(folder: Path, label: str, aug_folder: bool = False) -> tuple[list[dict], list[str]]:
    """Images of one folder (recursive). Files below a folder whose name contains 'aug' are augmented."""
    items, bad = [], []
    for p in sorted(folder.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXT:
            continue
        info = parse_name(p.stem)
        if info is None:
            bad.append(p.name)
            continue
        in_aug_dir = aug_folder or any("aug" in part.lower() for part in p.relative_to(folder).parts[:-1])
        if in_aug_dir and not info["aug"]:
            info["aug"] = "aug-folder"
        items.append({"path": p, "label": label, **info})
    return items, bad


def companion_key(info: dict) -> tuple:
    """Key ignoring mask-type words: 1_0_8_ROI_mask -> (1, 0, 8, 'roi', '')."""
    words = [w for w in re.split(r"[_\-]", info["variant"]) if w and w.lower() not in COMPANION_TOKENS]
    return sample_key(info["sample"]), info["angle"], info["series"], info["frame"], ("_".join(words) or "none").lower(), info["aug"]


def classify_folders(root: Path, ok_name: str, ng_name: str, companions: list[str] | None) -> dict:
    """Top-level folders -> OK images, NG images, augmented OK / NG folders, companion folders."""
    dirs = {d.name.lower(): d for d in root.iterdir() if d.is_dir()}
    if ok_name.lower() not in dirs or ng_name.lower() not in dirs:
        sys.exit(f"--data must contain '{ok_name}' and '{ng_name}' folders; found {sorted(d.name for d in dirs.values())}")
    result = {"ok": dirs[ok_name.lower()], "ng": dirs[ng_name.lower()], "ok_aug": [], "ng_aug": [],
              "companions": [], "ignored": []}
    for low, d in sorted(dirs.items()):
        if low in (ok_name.lower(), ng_name.lower()):
            continue
        companion_like = bool(set(re.split(r"[_\-]", low)) & COMPANION_TOKENS)
        if low.startswith(ng_name.lower() + "_"):
            result["ng_aug" if "aug" in low and not companion_like else "companions"].append(d)
        elif low.startswith(ok_name.lower() + "_") and "aug" in low and not companion_like:
            result["ok_aug"].append(d)
        else:
            result["ignored"].append(d)
    if companions is not None:            # explicit choice
        wanted = {c.lower() for c in companions}
        unknown = wanted - {d.name.lower() for d in result["companions"]}
        if unknown:
            sys.exit(f"--companions: folder(s) not found next to {ng_name}: {sorted(unknown)}")
        result["companions"] = [d for d in result["companions"] if d.name.lower() in wanted]
    return result


def index_companion(folder: Path) -> tuple[dict, dict, int]:
    """Files of a companion folder, indexed by exact stem and by companion_key."""
    by_stem, by_key, n = {}, {}, 0
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXT:
            n += 1
            by_stem[p.stem.lower()] = p
            info = parse_name(p.stem)
            if info:
                if any("aug" in part.lower() for part in p.relative_to(folder).parts[:-1]) and not info["aug"]:
                    info["aug"] = "aug-folder"
                by_key.setdefault(companion_key(info), p)
    return by_stem, by_key, n


def place(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "hard":
        os.link(src, dst)
    elif mode == "sym":
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=["unsupervised", "supervised"], default="unsupervised")
    p.add_argument("--include_ng_in_train", action="store_true", help=argparse.SUPPRESS)  # old name of supervised
    p.add_argument("--test_samples", nargs="+", default=None, metavar="S")
    p.add_argument("--train_aug", choices=["include", "exclude"], default="include")
    p.add_argument("--exclude_near_ng", type=int, default=0, metavar="N")
    p.add_argument("--variant", default="all")
    p.add_argument("--layout", choices=list(LAYOUTS), default="okng")
    p.add_argument("--train_ok")
    p.add_argument("--train_ng")
    p.add_argument("--test_ok")
    p.add_argument("--test_ng")
    p.add_argument("--companions", nargs="*", default=None, metavar="FOLDER")
    p.add_argument("--all_ng_in_test", action="store_true")
    p.add_argument("--ok_name", default="OK")
    p.add_argument("--ng_name", default="NG")
    p.add_argument("--link", choices=["copy", "hard", "sym"], default="copy")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    if args.include_ng_in_train:
        args.mode = "supervised"
    supervised = args.mode == "supervised"
    use_aug = args.train_aug == "include"
    if supervised and args.all_ng_in_test:
        sys.exit("--all_ng_in_test cannot be used in supervised mode: the training samples' NG images would be "
                 "in both training and test (leakage).")
    d_train_ok, d_train_ng, d_test_ok, d_test_ng = (
        a or b for a, b in zip((args.train_ok, args.train_ng, args.test_ok, args.test_ng), LAYOUTS[args.layout]))

    # ---- read folders
    folders = classify_folders(args.data, args.ok_name, args.ng_name, args.companions)
    ok, bad_ok = scan(folders["ok"], "OK")
    ng, bad_ng = scan(folders["ng"], "NG")
    for d in folders["ok_aug"]:
        items, bad = scan(d, "OK", aug_folder=True)
        ok += items
        bad_ok += bad
    for d in folders["ng_aug"]:
        items, bad = scan(d, "NG", aug_folder=True)
        ng += items
        bad_ng += bad
    for name, bad in (("OK", bad_ok), ("NG", bad_ng)):
        if bad:
            print(f"Warning: {len(bad)} {name} file(s) do not start with a sample ID and are ignored, e.g. {bad[:3]}")
    spelling = {}                         # one spelling per sample: C01 / c1 -> the first one found
    for i in ok + ng:
        i["sample"] = spelling.setdefault(sample_key(i["sample"]), i["sample"])
    companions = {d.name: index_companion(d) for d in folders["companions"]}

    print(f"Mode: {args.mode}   (augmented images in training: {args.train_aug})")
    print(f"Folders: OK={folders['ok'].name}, NG={folders['ng'].name}"
          + "".join(f", augmented OK={d.name}" for d in folders["ok_aug"])
          + "".join(f", augmented NG={d.name}" for d in folders["ng_aug"])
          + "".join(f", companion={d.name}" for d in folders["companions"])
          + (f"   (ignored: {', '.join(d.name for d in folders['ignored'])})" if folders["ignored"] else ""))

    # ---- variant filter
    first = {}                            # ROI and roi are the same variant
    for i in ok + ng:
        i["variant"] = first.setdefault(i["variant"].lower(), i["variant"])
    variants = Counter(i["variant"] for i in ok + ng)
    listing = ", ".join(f"{v} ({n})" for v, n in sorted(variants.items()))
    if args.variant.lower() != "all":
        ok = [i for i in ok if i["variant"].lower() == args.variant.lower()]
        ng = [i for i in ng if i["variant"].lower() == args.variant.lower()]
        print(f"Variant: only {args.variant}   (found: {listing})")
    else:
        print(f"Variants (not distinguished): {listing}")
        if len(variants) > 1:
            print("  Note: several variants are used together (e.g. cropped and uncropped); --variant keeps one.")
    if not ok:
        sys.exit("No OK images left.")

    # ---- augmented images: show what was detected
    aug_ok = [i for i in ok if i["aug"]]
    aug_ng = [i for i in ng if i["aug"]]
    example = (aug_ok + aug_ng)[:1]
    print(f"Augmented images detected: {len(aug_ok)} OK, {len(aug_ng)} NG"
          + (f"   e.g. {example[0]['path'].name} -> '{example[0]['aug']}'" if example else ""))
    if not example:
        print("  (augmented files are recognised by 'aug' in the name after the frame number, e.g. "
              "1_0_8_ROI_aug01.png, or by a folder name containing 'aug')")
    if not supervised and aug_ng:
        print(f"  Note: unsupervised mode trains on OK only - the {len(aug_ng)} augmented NG images are not used "
              "(--mode supervised trains with them).")

    # ---- overview per sample
    samples = sorted({i["sample"] for i in ok + ng}, key=natural)
    print(f"\n  {'sample':>6}  {'OK real':>7}  {'OK aug':>6}  {'NG real':>7}  {'NG aug':>6}  angles")
    for s in samples:
        c = Counter((i["label"], bool(i["aug"])) for i in ok + ng if i["sample"] == s)
        angles = sorted({i["angle"] for i in ok + ng if i["sample"] == s and i["angle"] is not None})
        print(f"  {s:>6}  {c['OK', False]:>7}  {c['OK', True]:>6}  {c['NG', False]:>7}  {c['NG', True]:>6}  "
              f"{angles or '-'}")
    try:
        from PIL import Image
        sizes = Counter()
        for i in ok + ng:
            with Image.open(i["path"]) as im:
                sizes[im.size] += 1
        print("Image sizes (w x h): " + ", ".join(f"{w}x{h} ({n})" for (w, h), n in sizes.most_common(4))
              + ("  ... sizes differ: check how your program resizes them" if len(sizes) > 1 else ""))
    except ImportError:
        pass
    key = lambda i: (i["sample"], i["angle"], i["series"], i["frame"], i["aug"])   # noqa: E731
    both = {key(i) for i in ok if i["frame"] is not None} & {key(i) for i in ng if i["frame"] is not None}
    if both:
        print(f"Warning: {len(both)} frame(s) exist in both OK and NG, e.g. {sorted(both)[:3]} - check the labels.")
    for cname, (_, _, n) in companions.items():
        print(f"Companion folder {cname}: {n} files")

    # ---- OK frames next to NG frames
    near = set()
    if args.exclude_near_ng > 0:
        ng_frames = defaultdict(set)
        for i in ng:
            if i["frame"] is not None and not i["aug"]:
                ng_frames[(i["sample"], i["angle"], i["series"])].add(i["frame"])
        near = {id(i) for i in ok if i["frame"] is not None and any(
            abs(i["frame"] - f) <= args.exclude_near_ng for f in ng_frames.get(
                (i["sample"], i["angle"], i["series"]), ()))}
        print(f"{len(near)} OK image(s) (incl. augmented) within {args.exclude_near_ng} frame(s) of an NG frame "
              "are left out of training.")

    # ---- plan every fold: (source, folder inside the fold, role, item)
    def companion_files(item: dict) -> list[tuple[str, Path | None]]:
        return [(cname, by_stem.get(item["path"].stem.lower()) or by_key.get(companion_key(item)))
                for cname, (by_stem, by_key, _) in companions.items()]

    if args.test_samples is None:
        folds = {f"fold_{s}": {s} for s in samples}
    else:
        words = [w.strip() for a in args.test_samples for w in a.split(",") if w.strip()]
        if not words:
            sys.exit("--test_samples needs sample IDs, e.g. --test_samples 2,4,6 or --test_samples c1,c3")
        chosen = sorted({spelling.get(sample_key(w), w) for w in words}, key=natural)
        unknown = [s for s in chosen if s not in samples]
        if unknown:
            sys.exit(f"--test_samples: no images of sample(s) {unknown}; available: {samples}")
        rest = [s for s in samples if s not in chosen]
        if not any(i["sample"] in rest for i in ok):
            sys.exit("--test_samples: no sample with OK images is left for training.")
        if supervised and not any(i["sample"] in rest for i in ng):
            sys.exit(f"--test_samples: all samples with NG images are in the test set, so supervised training would "
                     f"have no NG images. Samples with NG: {sorted({i['sample'] for i in ng}, key=natural)}")
        folds = {"fold_" + "_".join(map(str, chosen)): set(chosen)}
        print(f"\nOne fold: test samples {chosen}, training samples {rest}")

    plans = {}
    for fold, held in folds.items():
        train_ok = [i for i in ok if i["sample"] not in held and id(i) not in near and (use_aug or not i["aug"])]
        train_ng = [i for i in ng if i["sample"] not in held and (use_aug or not i["aug"])] if supervised else []
        test_ok = [i for i in ok if i["sample"] in held and not i["aug"]]
        test_ng = [i for i in ng if (i["sample"] in held or args.all_ng_in_test) and not i["aug"]]
        plan = []
        for items, folder, role in ((train_ok, d_train_ok, "train_ok"), (train_ng, d_train_ng, "train_ng"),
                                    (test_ok, d_test_ok, "test_ok"), (test_ng, d_test_ng, "test_ng")):
            for i in items:
                plan.append((i["path"], Path(folder), role, i))
                if i["label"] == "NG":     # companions follow their NG image
                    for cname, src in companion_files(i):
                        plan.append((src, Path(folder).parent / cname, f"{role}:{cname}", i))
        plans[fold] = plan

    # ---- write
    # leave-one-out replaces the whole output folder; --test_samples only its own fold folder
    single = next(iter(folds)) if args.test_samples is not None else None
    target = args.out / single if single else args.out
    list_csv = args.out / (f"{single}.csv" if single else "folds.csv")
    settings_txt = args.out / (f"{single}.txt" if single else "README.txt")
    if target.exists():
        if any(target.iterdir()) and not args.force:
            sys.exit(f"{target} exists and is not empty; use --force to replace it.")
        shutil.rmtree(target)
    target.mkdir(parents=True)
    rows, missing = [], defaultdict(set)
    for fold, plan in plans.items():
        for src, folder, role, i in plan:
            if src is None:
                missing[role.split(":")[1]].add(i["path"].name)
                continue
            dst = args.out / fold / folder / src.name
            place(src, dst, args.link)
            rows.append({"fold": fold, "role": role, "file": dst.relative_to(args.out).as_posix(),
                         "source": str(src), "label": i["label"], "sample": i["sample"],
                         "angle": "" if i["angle"] is None else i["angle"],
                         "frame": "" if i["frame"] is None else f"{i['series']}{i['frame']}", "variant": i["variant"],
                         "aug": i["aug"], "held_out": int(i["sample"] in folds[fold])})
    with list_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["fold", "role", "file", "source", "label", "sample", "angle", "frame",
                                          "variant", "aug", "held_out"])
        w.writeheader()
        w.writerows(rows)
    settings_txt.write_text(
        (f"{single}: made by make_folds.py --test_samples\n" if single else
         "Leave-one-sample-out folds made by make_folds.py\n") +
        f"source: {args.data.resolve()}\nmode: {args.mode}, train_aug: {args.train_aug}, variant: {args.variant}, "
        f"exclude_near_ng: {args.exclude_near_ng}, all_ng_in_test: {args.all_ng_in_test}, link: {args.link}\n"
        f"folders: {d_train_ok} | {d_train_ng if supervised else '-'} | {d_test_ok} | {d_test_ng}; companions: "
        f"{', '.join(companions) or '-'}\nfold_<numbers>: trained without any file of these samples, tested on "
        f"their real images. {list_csv.name} lists every file.\n", encoding="utf-8")

    # ---- table
    width = max(9, *(len(f) for f in folds))
    print(f"\n  {'fold':<{width}} {'train OK':>8} {'(aug)':>5} {'train NG':>8} {'(aug)':>5} {'train comp':>10}   "
          f"{'test OK':>7} {'test NG':>7} {'test comp':>9}")
    by_fold = defaultdict(list)
    for r in rows:
        by_fold[r["fold"]].append(r)
    for fold in folds:
        fr = by_fold[fold]

        def cnt(pred) -> int:
            return sum(1 for r in fr if pred(r))
        n_test_ng = cnt(lambda r: r["role"] == "test_ng")
        print(f"  {fold:<{width}} {cnt(lambda r: r['role'] == 'train_ok'):>8} "
              f"{cnt(lambda r: r['role'] == 'train_ok' and r['aug']):>5} "
              f"{cnt(lambda r: r['role'] == 'train_ng'):>8} {cnt(lambda r: r['role'] == 'train_ng' and r['aug']):>5} "
              f"{cnt(lambda r: r['role'].startswith('train_ng:')):>10}   "
              f"{cnt(lambda r: r['role'] == 'test_ok'):>7} {n_test_ng:>7} "
              f"{cnt(lambda r: r['role'].startswith('test_ng:')):>9}" + ("   <- no NG in test" if not n_test_ng else ""))
    print("  (comp = companion files such as masks; (aug) = augmented images among them)")
    for cname, names in missing.items():
        print(f"Warning: {len(names)} NG image(s) have no file in {cname}/, e.g. {sorted(names)[:3]}")

    # ---- checks
    print("\nChecks:")
    failed = False
    if bad_ok or bad_ng:
        print(f"  WARN  {len(bad_ok) + len(bad_ng)} image(s) were IGNORED because of their file name (see the first "
              "warning) - they are in no fold")

    def check(passed: bool, text: str) -> None:
        nonlocal failed
        failed |= not passed
        print(f"  {'PASS' if passed else 'FAIL'}  {text}")

    train = [r for r in rows if r["role"].startswith("train")]
    test = [r for r in rows if r["role"].startswith("test")]
    check(not any(r["held_out"] for r in train), "no file of the test sample(s) in training (images, augs, masks)")
    check(not any(r["aug"] for r in test), "test sets contain real images only (no augmented images)")
    if use_aug and aug_ok:
        n = sum(r["role"] == "train_ok" and bool(r["aug"]) for r in train)
        check(n > 0, f"augmented OK images in training ({n} over all folds)")
    if not use_aug:
        check(not any(r["aug"] for r in train), "--train_aug exclude: no augmented image in training")
    if not supervised:
        check(not any(r["label"] == "NG" for r in train),
              "unsupervised: no NG image, no augmented NG image and no NG mask / companion file in training")
    else:
        n_ng = sum(r["role"] == "train_ng" for r in train)
        check(n_ng > 0, f"supervised: NG images in training ({n_ng} over all folds)")
        if use_aug and aug_ng:
            n = sum(r["role"] == "train_ng" and bool(r["aug"]) for r in train)
            check(n > 0, f"supervised: augmented NG images in training ({n} over all folds)")
        elif use_aug:
            print("  ----  supervised: there are no augmented NG images to include")
        for cname in companions:
            n = sum(r["role"] == f"train_ng:{cname}" for r in train)
            n_aug = sum(r["role"] == f"train_ng:{cname}" and bool(r["aug"]) for r in train)
            check(n > 0, f"supervised: {cname} files in training ({n} for {n_ng} NG images, {n_aug} of them "
                         f"for augmented images{'; some missing, see warning above' if n < n_ng else ''})")
    print(f"\nWrote {len(folds)} fold(s) to {target}/ (file list: {list_csv})")
    if failed:
        sys.exit("Some checks FAILED - do not use these folds; please report the output.")


if __name__ == "__main__":
    main()
