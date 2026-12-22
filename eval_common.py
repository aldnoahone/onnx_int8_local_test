"""
Evaluation code shared by evaluate.py (native TensorRT) and ort_trt/evaluate_ort.py
(ONNX Runtime + TensorRT execution provider): dataset selection, the evaluation loop,
metrics, results.csv and the per-image .preds.npz file. Both programs therefore compute
exactly the same numbers and their results can be compared directly.

A "runner" is any object with:
    batch_size, in_shape, out_names, out_shapes {name: shape},
    infer(batch: np.ndarray) -> {output name: np.ndarray}
"""

import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image

from common import (check_dir, get_transform, list_images, load_labeled_images, load_okng_images,
                    report_no_images)
from okng_metrics import print_report


def add_data_args(parser: argparse.ArgumentParser) -> None:
    """Command-line options for the dataset, preprocessing, OK/NG decision and results file."""
    data = parser.add_mutually_exclusive_group()
    data.add_argument("--imagenet", type=Path, default=None,
                      help="CLASSIFICATION dataset: one sub-folder per class (ImageNet val, ImageNetV2, or your "
                           "own classification data). Top-1 / top-5 accuracy is computed.")
    data.add_argument("--okng", type=Path, default=None,
                      help="OK/NG dataset: <dir>/ok/... and <dir>/ng/... (searched recursively). The model's score "
                           "is compared with --threshold: accuracy, escapes, overkill, AUROC.")
    data.add_argument("--images", type=Path, default=None,
                      help="UNLABELED image folder (searched recursively): no accuracy, but all model outputs "
                           "are saved so that precisions can be compared with compare_outputs.py")
    parser.add_argument("--exclude", type=Path, default=None,
                        help="list of images to skip (calib.files.txt created by prep_calib.py)")
    parser.add_argument("--model", default="resnet50", help="timm model name (for its preprocessing)")
    parser.add_argument("--preprocess", type=Path, default=None,
                        help="JSON file describing the preprocessing of your own model (replaces --model)")
    parser.add_argument("--output", default=None,
                        help="--imagenet: output with the class scores. --okng: output with the score "
                             "(default: the first output with one value per image, else the first output)")
    okng = parser.add_argument_group("OK/NG options (with --okng)")
    okng.add_argument("--threshold", type=float, default=None,
                      help="decision threshold; without it only AUROC and suggested thresholds are shown")
    okng.add_argument("--lower_is_ng", action="store_true",
                      help="a LOWER score means NG (default: higher score = more likely NG)")
    okng.add_argument("--ok_name", default="ok", help="name of the OK folder (case-insensitive)")
    okng.add_argument("--ng_name", default="ng", help="name of the NG folder (case-insensitive)")
    okng.add_argument("--score_reduce", default="max", choices=["max", "mean"],
                      help="if the score output has several values per image (e.g. an anomaly map), "
                           "reduce them to one score with max (default) or mean")
    parser.add_argument("--max_images", type=int, default=500,
                        help="number of images to evaluate, sampled with a fixed seed so all precisions "
                             "see the same images; 0 = all")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results", type=Path, default=Path("results.csv"),
                        help="append the results to this CSV file, to compare several models")


def check_data_args(parser: argparse.ArgumentParser, args) -> None:
    if not args.no_eval and args.imagenet is None and args.images is None and args.okng is None:
        parser.error("give --imagenet (classes), --okng (OK/NG) or --images (unlabeled); "
                     "add --no_eval to only inspect / measure latency")


def read_exclude(exclude_file: Path | None) -> set[Path] | None:
    if not exclude_file:
        return None
    return {Path(line) for line in exclude_file.read_text(encoding="utf-8").splitlines() if line}


def subsample(samples: list, max_images: int, seed: int) -> list:
    if max_images and len(samples) > max_images:
        rng = np.random.default_rng(seed)
        samples = [samples[i] for i in sorted(rng.choice(len(samples), max_images, replace=False))]
    return samples


def select_samples(root: Path, exclude_file: Path | None, max_images: int, seed: int):
    """Labeled dataset (one sub-folder per class) -> [(path, class index)]."""
    return subsample(load_labeled_images(root, read_exclude(exclude_file)), max_images, seed)


def select_unlabeled(root: Path, exclude_file: Path | None, max_images: int, seed: int):
    """Any image folder (searched recursively), no labels -> [(path, -1)]."""
    check_dir(root)
    exclude = {p.resolve() for p in (read_exclude(exclude_file) or set())}
    files = [f for f in list_images(root) if f.resolve() not in exclude]
    if not files:
        report_no_images(root)
        raise SystemExit(1)
    if exclude:
        print(f"Excluded {len(exclude)} images used for calibration")
    return subsample([(f, -1) for f in files], max_images, seed)


def select_okng(root: Path, ok_name: str, ng_name: str, exclude_file: Path | None,
                max_images: int, seed: int):
    """OK/NG dataset -> [(path, 0 or 1)]. Subsampling keeps the OK/NG ratio (NG images are often rare)."""
    samples = load_okng_images(root, ok_name, ng_name, read_exclude(exclude_file))
    if max_images and len(samples) > max_images:
        rng = np.random.default_rng(seed)
        picked = []
        for label in (0, 1):
            idx = [i for i, (_, l) in enumerate(samples) if l == label]
            k = round(len(idx) / len(samples) * max_images)
            if label == 1:
                k = max(k, min(len(idx), 1))
            picked += list(rng.choice(idx, min(k, len(idx)), replace=False))
        samples = [samples[i] for i in sorted(picked)]
        print(f"Sampled {len(samples)} images, keeping the OK/NG ratio (--max_images 0 uses all)")
    return samples


RESULTS_HEADER = ("model,batch,images,top1,top5,okng_acc,auroc,gpu_ms_mean,gpu_ms_median,gpu_ms_p99,"
                  "infer_ms_per_batch,prep_ms_per_image")


def append_results(path: Path, values: list) -> None:
    """Append one row to the results CSV. A file written by an older version of this script
    (different columns) is renamed instead of being mixed with the new format."""
    if path.exists():
        with path.open(encoding="utf-8") as f:
            header = f.readline().strip()
        if header != RESULTS_HEADER:
            old = path.with_name(path.stem + f".old-{int(time.time())}" + path.suffix)
            path.rename(old)
            print(f"{path} had an older format; renamed to {old.name}")
    new_file = not path.exists()
    with path.open("a", encoding="utf-8") as f:
        if new_file:
            f.write(RESULTS_HEADER + "\n")
        f.write(",".join(str(v) for v in values) + "\n")


def evaluate_dataset(runner, args, gpu_ms: np.ndarray, label: str, preds_path: Path,
                     runner_name: str = "", latency_note: str = "GPU compute only") -> None:
    """Run the dataset through the runner, print the report, append to results.csv and save
    per-image outputs. gpu_ms: latency measurements (ms per batch) of the runner."""
    bs = runner.batch_size
    mode = "class" if args.imagenet else "okng" if args.okng else "unlabeled"
    root = args.imagenet or args.okng or args.images
    if args.output and args.output not in runner.out_names:
        raise SystemExit(f"--output {args.output!r} not found. Outputs: {runner.out_names}")
    if mode == "okng" and not args.output:
        per_image = {n: int(np.prod(runner.out_shapes[n][1:])) for n in runner.out_names}
        sel_out = next((n for n in runner.out_names if per_image[n] == 1), runner.out_names[0])
    else:
        sel_out = args.output or runner.out_names[0]

    transform = get_transform(args.model, args.preprocess)
    if mode == "class":
        samples = select_samples(root, args.exclude, args.max_images, args.seed)
    elif mode == "okng":
        samples = select_okng(root, args.ok_name, args.ng_name, args.exclude, args.max_images, args.seed)
    else:
        samples = select_unlabeled(root, args.exclude, args.max_images, args.seed)
    print(f"Evaluating {len(samples)} images...")

    top1 = top5 = 0
    prep_ms_per_image: list[float] = []   # one entry per batch
    infer_ms_per_batch: list[float] = []
    outputs: dict[str, list[np.ndarray]] = {n: [] for n in runner.out_names}
    t_start = time.perf_counter()
    for start in range(0, len(samples), bs):
        chunk = samples[start:start + bs]

        t0 = time.perf_counter()
        x = np.stack([transform(Image.open(f)) for f, _ in chunk])
        if x.shape[1:] != runner.in_shape[1:]:
            raise SystemExit(f"Preprocessed images have shape {x.shape[1:]}, the model expects "
                             f"{runner.in_shape[1:]}. Check --model / --preprocess.")
        if len(chunk) < bs:  # pad the last batch with zeros and keep only the valid results
            x = np.concatenate([x, np.zeros((bs - len(chunk), *x.shape[1:]), x.dtype)])
        t1 = time.perf_counter()
        outs = runner.infer(x)                # includes CPU->GPU copy, inference, GPU->CPU copy
        t2 = time.perf_counter()
        prep_ms_per_image.append((t1 - t0) * 1000 / len(chunk))
        infer_ms_per_batch.append((t2 - t1) * 1000)

        for name in runner.out_names:
            outputs[name].append(outs[name][:len(chunk)])
        if mode == "class":
            logits = outs[sel_out][:len(chunk)]
            if logits.ndim != 2:
                raise SystemExit(f"Output {sel_out!r} has shape {logits.shape}, not (batch, classes). "
                                 "Choose the class-score output with --output, or use --okng / --images.")
            labels = np.array([label for _, label in chunk])
            pred5 = np.argsort(-logits, axis=1)[:, :5]
            top1 += int((pred5[:, 0] == labels).sum())
            top5 += int((pred5 == labels[:, None]).any(axis=1).sum())
    total_s = time.perf_counter() - t_start

    n = len(samples)
    gpu_mean = gpu_ms.mean()
    nan = float("nan")
    acc1, acc5 = (top1 / n * 100, top5 / n * 100) if mode == "class" else (nan, nan)

    # The first batch is slower (first image decode, first host<->GPU copies, memory allocation,
    # GPU clocks ramping up ...). Exclude it from the averages, but show it separately.
    steady = slice(1, None) if len(infer_ms_per_batch) > 1 else slice(None)
    infer_steady = np.array(infer_ms_per_batch[steady])
    prep_steady = np.array(prep_ms_per_image[steady])

    print("\n" + "=" * 70)
    print(f"Model: {args.onnx.name} (batch={bs}){'  [' + runner_name + ']' if runner_name else ''}")
    print(f"Images evaluated: {n}")
    print("-" * 70)
    okng_acc, auc = nan, nan
    if mode == "class":
        print(f"Top-1 accuracy: {acc1:.2f}%   (output {sel_out!r})")
        print(f"Top-5 accuracy: {acc5:.2f}%")
    elif mode == "okng":
        raw = np.concatenate(outputs[sel_out]).reshape(n, -1).astype(np.float64)
        if raw.shape[1] > 1:
            print(f"Score: {args.score_reduce} over {raw.shape[1]} values per image of output {sel_out!r}")
            scores = raw.max(1) if args.score_reduce == "max" else raw.mean(1)
        else:
            print(f"Score: output {sel_out!r}")
            scores = raw[:, 0]
        okng_labels = np.array([label for _, label in samples])
        rep = print_report(scores, okng_labels, args.threshold, args.lower_is_ng)
        okng_acc, auc = rep["accuracy"] * 100, rep["auroc"]
    else:
        print("Accuracy: not evaluated (unlabeled images). Compare outputs with compare_outputs.py.")
    print("-" * 70)
    print(f"Latency ({latency_note}, {len(gpu_ms)} runs after 50 warm-up runs)")
    print(f"  mean   {gpu_mean:.3f} ms / batch = {gpu_mean / bs:.3f} ms / image")
    print(f"  median {np.median(gpu_ms):.3f} ms, P99 {np.percentile(gpu_ms, 99):.3f} ms")
    print(f"  throughput {bs / gpu_mean * 1000:.0f} images / s")
    print("Time during evaluation (first batch excluded from mean / median)")
    print(f"  inference (incl. GPU copies)  mean {infer_steady.mean():.3f}, median {np.median(infer_steady):.3f} ms / batch")
    print(f"  image loading + preprocessing mean {prep_steady.mean():.2f}, median {np.median(prep_steady):.2f} ms / image")
    print(f"  first batch: inference {infer_ms_per_batch[0]:.3f} ms, preprocessing {prep_ms_per_image[0]:.2f} ms / image")
    print(f"  total evaluation time         {total_s:.1f} s")
    print("=" * 70)

    append_results(args.results, [
        label, bs, n, f"{acc1:.2f}", f"{acc5:.2f}", f"{okng_acc:.2f}", f"{auc:.4f}", f"{gpu_mean:.3f}",
        f"{np.median(gpu_ms):.3f}", f"{np.percentile(gpu_ms, 99):.3f}",
        f"{infer_steady.mean():.3f}", f"{prep_steady.mean():.2f}"])
    print(f"Results appended to {args.results}")

    # Save every output for every image: compare_preds.py (classification) and
    # compare_outputs.py (any model) compare two precisions image by image.
    def rel(f: Path) -> str:
        try:
            return f.relative_to(root).as_posix()
        except ValueError:
            return f"{f.parent.name}/{f.name}"

    arrays = {f"out_{i}": np.concatenate(outputs[name]) for i, name in enumerate(runner.out_names)}
    arrays["output_names"] = np.array(runner.out_names)
    arrays["files"] = np.array([rel(f) for f, _ in samples])
    if mode == "class":
        arrays["logits"] = np.concatenate(outputs[sel_out]).astype(np.float32)
        arrays["labels"] = np.array([label for _, label in samples])
    elif mode == "okng":
        arrays["scores"] = scores
        arrays["okng_labels"] = okng_labels
    np.savez_compressed(preds_path, **arrays)
    print(f"Per-image outputs saved to {preds_path}")

