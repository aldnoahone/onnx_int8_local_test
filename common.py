"""
Shared helpers used by every step.

Most important rule: calibration data and evaluation data must go through exactly
the same preprocessing. We always read the model's own preprocessing config from timm
(input size, resize interpolation, crop ratio, mean and std) instead of writing it by hand.
"""

import json
import re
from pathlib import Path

import numpy as np
import timm
from PIL import Image
from timm.data import create_transform, resolve_data_config

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def get_data_config(model_name: str) -> dict:
    """Read the model's preprocessing config. pretrained=False: no weights are downloaded."""
    model = timm.create_model(model_name, pretrained=False)
    return resolve_data_config({}, model=model)


def get_eval_transform(model_name: str):
    """Return the timm evaluation transform (PIL image -> normalized CHW float32 torch tensor)."""
    return create_transform(**get_data_config(model_name), is_training=False)


# Resize methods. PIL and OpenCV give DIFFERENT results for methods with similar names
# (e.g. PIL "bilinear" antialiases when shrinking, OpenCV INTER_LINEAR does not), so use the
# library that was used in training.
_PIL_INTERPOLATION = {"nearest": Image.NEAREST, "bilinear": Image.BILINEAR, "bicubic": Image.BICUBIC,
                      "box": Image.BOX, "lanczos": Image.LANCZOS}
_CV2_INTERPOLATION = {"area": "INTER_AREA", "opencv_linear": "INTER_LINEAR", "opencv_cubic": "INTER_CUBIC",
                      "opencv_nearest": "INTER_NEAREST", "opencv_lanczos": "INTER_LANCZOS4"}


def _make_resizer(name: str):
    """Return resize(array HxWxC uint8, (width, height)) -> array, for PIL or OpenCV methods."""
    if name in _PIL_INTERPOLATION:
        flt = _PIL_INTERPOLATION[name]
        return lambda arr, size: np.asarray(Image.fromarray(arr.squeeze(-1) if arr.shape[-1] == 1 else arr)
                                            .resize(size, flt))
    if name in _CV2_INTERPOLATION:
        import cv2   # only needed for OpenCV resize methods
        flag = getattr(cv2, _CV2_INTERPOLATION[name])
        return lambda arr, size: cv2.resize(arr, size, interpolation=flag)
    raise ValueError(f"Unknown interpolation {name!r}. PIL: {sorted(_PIL_INTERPOLATION)}; "
                     f"OpenCV: {sorted(_CV2_INTERPOLATION)}")


def make_custom_transform(cfg: dict):
    """Preprocessing described by a JSON file (see preprocess_example.json), for your own models.

    Keys (all optional except input_size):
      input_size     [height, width]
      resize         "direct" (resize to height x width, aspect ratio not kept) or
                     "shorter_side_center_crop" (resize the shorter side to size / crop_pct, then center crop)
      crop_pct       for "shorter_side_center_crop", default 0.875
      interpolation  PIL (Pillow, torchvision): "bilinear" (default), "bicubic", "nearest", "box", "lanczos"
                     OpenCV (cv2.resize):      "area" (INTER_AREA), "opencv_linear", "opencv_cubic",
                                               "opencv_nearest", "opencv_lanczos"
                     Same-named PIL and OpenCV methods give different results - match your training code.
      color          "RGB" (default), "BGR" (e.g. models trained with OpenCV) or "L" (grayscale, 1 channel)
      scale          multiply pixel values (0-255) by this first; default 1/255 -> range 0..1
      mean, std      per channel, applied after scaling: (x - mean) / std; default 0 and 1
      layout         "CHW" (default, PyTorch) or "HWC"
    """
    h, w = cfg["input_size"]
    mode = cfg.get("resize", "direct")
    crop_pct = cfg.get("crop_pct", 0.875)
    resize = _make_resizer(cfg.get("interpolation", "bilinear"))
    color = cfg.get("color", "RGB")
    scale = float(cfg.get("scale", 1 / 255))
    mean = np.array(cfg.get("mean", [0.0]), dtype=np.float32)
    std = np.array(cfg.get("std", [1.0]), dtype=np.float32)
    layout = cfg.get("layout", "CHW")
    if mode not in ("direct", "shorter_side_center_crop"):
        raise ValueError(f"Unknown resize mode: {mode}")

    def transform(img: Image.Image) -> np.ndarray:
        img = img.convert("L" if color == "L" else "RGB")
        a = np.asarray(img, dtype=np.uint8)
        if a.ndim == 2:
            a = a[:, :, None]
        if mode == "direct":
            a = resize(a, (w, h))
        else:
            target = round(min(h, w) / crop_pct)
            ih, iw = a.shape[:2]
            r = target / min(iw, ih)
            a = resize(a, (max(w, round(iw * r)), max(h, round(ih * r))))
            ih, iw = a.shape[:2]
            left, top = (iw - w) // 2, (ih - h) // 2
            a = a[top:top + h, left:left + w]
        x = a.astype(np.float32)
        if x.ndim == 2:
            x = x[:, :, None]
        if color == "BGR":
            x = x[:, :, ::-1]
        x = (x * scale - mean) / std
        return np.ascontiguousarray(x.transpose(2, 0, 1) if layout == "CHW" else x, dtype=np.float32)

    return transform


def get_transform(model_name: str | None = None, preprocess: Path | None = None):
    """Return a function: PIL image -> preprocessed float32 numpy array.

    preprocess: JSON file for your own model (see make_custom_transform); otherwise the
    preprocessing of the timm model `model_name` is used.
    """
    if preprocess is not None:
        cfg = json.loads(Path(preprocess).read_text(encoding="utf-8"))
        print(f"Preprocessing from {preprocess}: "
              + ", ".join(f"{k}={v}" for k, v in cfg.items() if not k.startswith("_")))
        return make_custom_transform(cfg)
    tf = get_eval_transform(model_name)
    return lambda img: tf(img.convert("RGB")).numpy()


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


def load_okng_images(root: Path, ok_name: str = "ok", ng_name: str = "ng",
                     exclude: set[Path] | None = None) -> list[tuple[Path, int]]:
    """Read an OK/NG dataset: root/<ok_name>/... and root/<ng_name>/... (folder names are matched
    case-insensitively; images are searched recursively, so sub-folders per defect type are fine).
    Returns (image path, label) with label 0 = OK, 1 = NG."""
    check_dir(root)
    subdirs = {d.name.lower(): d for d in root.iterdir() if d.is_dir()}
    found = {}
    for label, name in ((0, ok_name), (1, ng_name)):
        d = subdirs.get(name.lower())
        if d is None:
            raise SystemExit(f"No '{name}' folder in {root}. Found: {sorted(subdirs) or 'no sub-folders'}. "
                             "Use --ok_name / --ng_name if your folders are named differently.")
        found[label] = d
    exclude = {p.resolve() for p in (exclude or set())}
    samples = [(f, label) for label, d in found.items() for f in list_images(d) if f.resolve() not in exclude]
    n_ok = sum(1 for _, l in samples if l == 0)
    print(f"OK/NG dataset: {n_ok} OK images ({found[0].name}/), {len(samples) - n_ok} NG images ({found[1].name}/)")
    if exclude:
        print(f"Excluded {len(exclude)} images used for calibration")
    if not samples:
        report_no_images(root)
        raise SystemExit(1)
    return samples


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
