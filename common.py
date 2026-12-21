"""
Shared helpers used by every step.

Most important rule: calibration data and evaluation data must go through exactly
the same preprocessing. We always read the model's own preprocessing config from timm
(input size, resize interpolation, crop ratio, mean and std) instead of writing it by hand.
"""

import re
from pathlib import Path

import timm
from PIL import Image
from timm.data import create_transform, resolve_data_config

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def get_data_config(model_name: str) -> dict:
    """Read the model's preprocessing config. pretrained=False: no weights are downloaded."""
    model = timm.create_model(model_name, pretrained=False)
    return resolve_data_config({}, model=model)


def get_eval_transform(model_name: str):
    """Return the evaluation transform (PIL image -> normalized CHW float32 tensor)."""
    return create_transform(**get_data_config(model_name), is_training=False)


def is_image(path: Path) -> bool:
    """Return True if the file is an image.

    Files with a common image extension are accepted directly. Otherwise (e.g. files with
    no extension, as in some ImageNetV2 releases) the file header is checked.
    """
    if not path.is_file() or path.name.startswith("."):
        return False
    if path.suffix.lower() in IMAGE_EXTS:
        return True
    try:
        with Image.open(path) as img:  # reads only the header, does not decode the image
            return img.format is not None
    except Exception:
        return False


def check_dir(folder: Path) -> None:
    """Make sure the folder exists; give a hint when a Windows path is used in WSL / Linux."""
    if folder.is_dir():
        return
    text = str(folder)
    print(f"Folder not found: {text}")
    if re.match(r"^[A-Za-z]:", text) or "\\" in text:
        drive = text[0].lower()
        rest = text[2:].replace("\\", "/").lstrip("/")
        print("This looks like a Windows path. In WSL, Windows drives are mounted under /mnt/<drive>/, e.g.:")
        print(f"  /mnt/{drive}/{rest}")
        print("If bash has already removed the backslashes, quote the path or convert it with wslpath:")
        print("  wslpath 'C:\\path\\to\\folder'")
    raise SystemExit(1)


def report_no_images(folder: Path) -> None:
    """When no images are found, list what the folder actually contains."""
    entries = sorted(folder.rglob("*"))[:10]
    print(f"No images found in {folder}. First entries:")
    for e in entries:
        print(f"  {'[dir] ' if e.is_dir() else ''}{e.relative_to(folder)}")
    if not entries:
        print("  (the folder is empty - please check the path)")


def list_images(folder: Path) -> list[Path]:
    """Recursively list all images in a folder, sorted by path for reproducibility."""
    return sorted(p for p in folder.rglob("*") if is_image(p))


def load_labeled_images(root: Path, exclude: set[Path] | None = None) -> list[tuple[Path, int]]:
    """Read a dataset with one sub-folder per class. Returns a list of (image path, class index).

    Two folder naming schemes are supported:
      - ImageNetV2: the folder name IS the class index (0 ... 999) and is used as a number.
        Sorting by name would be wrong: string order 0, 1, 10, 100, ... shifts every label.
      - Official ImageNet val: folder names are WordNet IDs (n01440764 ...);
        the sorted order of the names gives the class index.
    Images listed in `exclude` (e.g. images already used for calibration) are skipped.
    """
    check_dir(root)
    class_dirs = [d for d in root.iterdir() if d.is_dir()]
    if not class_dirs:
        raise SystemExit(f"No class sub-folders found in {root}")

    if all(d.name.isdigit() for d in class_dirs):
        labels = {d: int(d.name) for d in class_dirs}
        print(f"Numeric class folders detected (ImageNetV2 format): {len(class_dirs)} classes")
    else:
        labels = {d: i for i, d in enumerate(sorted(class_dirs, key=lambda d: d.name))}
        print(f"Class index taken from sorted folder names (ImageNet format): {len(class_dirs)} classes")
    if len(class_dirs) != 1000:
        print("[WARNING] The number of class folders is not 1000 - please check that the dataset is complete")

    exclude = {p.resolve() for p in (exclude or set())}
    samples = [
        (f, labels[d])
        for d in sorted(class_dirs, key=lambda d: labels[d])
        for f in sorted(d.iterdir())
        if is_image(f) and f.resolve() not in exclude
    ]
    if exclude:
        print(f"Excluded {len(exclude)} images used for calibration")
    if not samples:
        report_no_images(root)
        raise SystemExit(1)
    return samples
