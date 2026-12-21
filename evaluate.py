"""
Step 4: build a TensorRT engine from an ONNX model and evaluate top-1 / top-5 accuracy and latency.

Corresponds to evaluate.py --engine_precision=stronglyTyped in the official example.
"Strongly typed" means every layer runs in exactly the precision written in the ONNX file
(FP16 layers in FP16, layers wrapped in Q/DQ in INT8); TensorRT does not change precisions.
So the FP16 baseline needs the FP16 ONNX file, and INT8 needs the ModelOpt-quantized ONNX file.

Usage (evaluate the FP16 baseline and the INT8 model, then compare):
    uv run python evaluate.py --onnx models/resnet50.fp16.onnx --imagenet /path/to/val
    uv run python evaluate.py --onnx models/resnet50.int8.onnx --imagenet /path/to/val

Supported dataset layouts (see common.load_labeled_images):
    ImageNetV2: imagenetv2-matched-frequency-format-val/0/ ... /999/   folder name = class index
    ImageNet:   val/n01440764/ ...   (1000 WordNet ID folders; sorted order = class index)

If calibration and evaluation use the same dataset, pass --exclude calib.files.txt to skip
the images already used for calibration.

Your own models (prepared with prepare_onnx.py):
    --preprocess my_preprocess.json   preprocessing of your model instead of a timm config
    --imagenet DIR                    classification with labels: one sub-folder per class, in the same
                                      order as in training (sorted folder names, like torchvision ImageFolder)
    --output NAME                     which output holds the class scores (default: the first output)
    --images DIR                      any other model (detection, segmentation, anomaly detection ...):
                                      no accuracy, but all outputs are saved; compare with compare_outputs.py

Analysis options for learning (can be combined):
    --inspect / --inspect_all   engine inspector: precision actually used by each layer (INT8 / FP16 ...)
    --profile                   per-layer timing: slowest layers, time spent per precision
    --no_eval                   only run the analysis and latency measurement, skip accuracy
Every evaluation saves per-image predictions to <onnx>.preds.npz; compare two models with compare_preds.py.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cupy as cp
import numpy as np
import tensorrt as trt
from PIL import Image

from common import (check_dir, get_transform, list_images, load_labeled_images, load_okng_images,
                    report_no_images)
from okng_metrics import print_report
from trt_tools import inspect_engine, profile_layers


class FilteringLogger(trt.ILogger):
    """Show TensorRT messages of severity WARNING and above, and hide known harmless ones.

    ModelOpt stores Q/DQ scales in FP16. For INT8 convolutions TensorRT converts them to FP32
    and prints two "converting conv ... scales to fp32" messages per Conv.
    FP16 -> FP32 is lossless and does not affect accuracy.
    """

    HARMLESS = ("scales to fp32",)

    def __init__(self):
        trt.ILogger.__init__(self)
        self.suppressed = 0

    def log(self, severity, msg):
        if int(severity) > int(trt.ILogger.Severity.WARNING):   # larger value = less important (INFO, VERBOSE)
            return
        if any(key in msg.lower() for key in self.HARMLESS):
            self.suppressed += 1
            return
        print(f"[TensorRT] {msg}")


LOGGER = FilteringLogger()


def engine_fingerprint(onnx_path: Path) -> dict:
    """What a cached engine depends on: the exact ONNX file, the TensorRT version and the GPU.
    If any of them changes, the cached engine must not be reused."""
    h = hashlib.sha256()
    with onnx_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    gpu = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"]
    if isinstance(gpu, bytes):
        gpu = gpu.decode()
    return {"onnx_sha256": h.hexdigest(), "tensorrt": trt.__version__, "gpu": gpu}


def build_or_load_engine(onnx_path: Path, rebuild: bool, tf32: bool = True) -> trt.ICudaEngine:
    """Build a strongly typed TensorRT engine and cache it as <onnx>.engine.

    The cache is reused only if the ONNX file, the TensorRT version and the GPU are unchanged
    (recorded in <onnx>.engine.json). Otherwise the engine is rebuilt automatically.
    """
    engine_path = onnx_path.with_suffix(".engine")
    meta_path = onnx_path.with_suffix(".engine.json")
    runtime = trt.Runtime(LOGGER)
    fingerprint = engine_fingerprint(onnx_path)
    fingerprint["tf32"] = tf32

    if engine_path.exists() and not rebuild:
        cached = json.loads(meta_path.read_text()) if meta_path.exists() else None
        if cached == fingerprint:
            engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
            if engine is not None:
                print(f"Loading cached engine: {engine_path}")
                return engine
            print("The cached engine could not be loaded - rebuilding.")
        elif cached is None:
            print("The cached engine has no fingerprint (built by an older script) - rebuilding.")
        else:
            changed = [k for k in fingerprint if cached.get(k) != fingerprint[k]]
            print(f"The cached engine is out of date ({', '.join(changed)} changed) - rebuilding.")

    print(f"Building TensorRT engine (this can take a few minutes): {onnx_path}")
    builder = trt.Builder(LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, LOGGER)
    if not parser.parse_from_file(str(onnx_path)):
        errors = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"Failed to parse ONNX:\n{errors}")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)  # 4 GB workspace
    # Store detailed per-layer information in the engine (precision, fused nodes, ...).
    # Needed by --inspect / --profile.
    config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    # By default TensorRT may run FP32 convolutions / matrix multiplies on TF32 Tensor Cores
    # (FP32 range, ~10-bit mantissa): faster, slightly less precise. --no_tf32 forces true FP32.
    if not tf32:
        config.clear_flag(trt.BuilderFlag.TF32)

    t0 = time.perf_counter()
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("Engine build failed - see the TensorRT messages above")
    engine_path.write_bytes(bytes(serialized))
    meta_path.write_text(json.dumps(fingerprint, indent=2))
    print(f"Build finished in {time.perf_counter() - t0:.0f} s, cached as {engine_path}")
    if LOGGER.suppressed:
        print(f"(Hid {LOGGER.suppressed} messages about converting Q/DQ scales from FP16 to FP32. "
              "This conversion is lossless and does not affect accuracy.)")
    return runtime.deserialize_cuda_engine(serialized)


class TrtRunner:
    """Run TensorRT inference with cupy-managed GPU memory.
    The model must have exactly one input (the image batch, fixed shape); any number of outputs."""

    def __init__(self, engine: trt.ICudaEngine):
        self.engine = engine
        self.context = engine.create_execution_context()
        self.io_names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
        inputs = [n for n in self.io_names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        if len(inputs) != 1:
            raise ValueError(f"Only models with one input are supported; this one has {len(inputs)}: {inputs}")
        self.in_name = inputs[0]
        self.out_names = [n for n in self.io_names if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]

        self.in_shape = tuple(engine.get_tensor_shape(self.in_name))
        if any(d < 0 for d in self.in_shape):
            raise ValueError(f"Only fixed input shapes are supported, got {self.in_shape}. "
                             "Fix the shape with prepare_onnx.py.")
        self.in_dtype = trt.nptype(engine.get_tensor_dtype(self.in_name))

        self.buffers = {self.in_name: cp.empty(self.in_shape, dtype=self.in_dtype)}
        for n in self.out_names:
            shape = tuple(self.context.get_tensor_shape(n))
            self.buffers[n] = cp.empty(shape, dtype=trt.nptype(engine.get_tensor_dtype(n)))
        for n, buf in self.buffers.items():
            self.context.set_tensor_address(n, buf.data.ptr)
        self.stream = cp.cuda.Stream(non_blocking=True)

        print(f"Input  {self.in_name}: {self.in_shape} {np.dtype(self.in_dtype).name}")
        for n in self.out_names:
            print(f"Output {n}: {tuple(self.buffers[n].shape)} {self.buffers[n].dtype.name}")

    @property
    def batch_size(self) -> int:
        return self.in_shape[0]

    @property
    def bindings(self) -> list[int]:
        """GPU addresses in tensor index order, for the synchronous execute_v2 call."""
        return [self.buffers[n].data.ptr for n in self.io_names]

    def execute(self) -> None:
        self.context.execute_async_v3(self.stream.ptr)

    def infer(self, batch: np.ndarray) -> dict[str, np.ndarray]:
        self.buffers[self.in_name].set(batch.astype(self.in_dtype, copy=False), stream=self.stream)
        self.execute()
        outs = {n: self.buffers[n].get(stream=self.stream) for n in self.out_names}
        self.stream.synchronize()
        return {n: v.astype(np.float32) if np.issubdtype(v.dtype, np.floating) else v for n, v in outs.items()}

    def measure_latency(self, warmup: int = 50, iters: int = 500) -> np.ndarray:
        """GPU compute time only (no image loading, preprocessing or copies). Returns ms per batch for each run."""
        for _ in range(warmup):
            self.execute()
        self.stream.synchronize()
        times = np.empty(iters)
        for i in range(iters):
            t0 = time.perf_counter()
            self.execute()
            self.stream.synchronize()
            times[i] = (time.perf_counter() - t0) * 1000
        return times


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=Path, required=True)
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
    parser.add_argument("--rebuild", action="store_true", help="ignore the cached engine and rebuild it")
    parser.add_argument("--no_tf32", action="store_true",
                        help="run FP32 layers in true FP32 instead of TF32 (TensorRT allows TF32 by default)")
    parser.add_argument("--results", type=Path, default=Path("results.csv"),
                        help="append the results to this CSV file, to compare several models")
    parser.add_argument("--inspect", action="store_true",
                        help="engine inspector: show the precision actually used by each layer")
    parser.add_argument("--inspect_all", action="store_true", help="like --inspect, plus a per-layer listing")
    parser.add_argument("--profile", action="store_true", help="measure the time of each layer, show the slowest")
    parser.add_argument("--no_eval", action="store_true",
                        help="only inspect / measure latency, no images needed")
    args = parser.parse_args()
    if not args.no_eval and args.imagenet is None and args.images is None and args.okng is None:
        parser.error("give --imagenet (classes), --okng (OK/NG) or --images (unlabeled); "
                     "add --no_eval to only inspect the engine")

    engine = build_or_load_engine(args.onnx, args.rebuild, tf32=not args.no_tf32)
    runner = TrtRunner(engine)
    bs = runner.batch_size

    layer_prec: dict[str, str] = {}
    if args.inspect or args.inspect_all or args.profile:
        try:
            layer_prec = inspect_engine(engine, runner.context, args.onnx.with_suffix(".layers.json"),
                                        show_all=args.inspect_all)
        except Exception as e:  # a failed inspection must not stop the evaluation
            print(f"[inspector] error: {e}")
    if args.profile:
        try:
            profile_layers(engine, runner.context, runner.bindings, layer_prec)
        except Exception as e:
            print(f"[profiler] error: {e}")

    print("\nMeasuring GPU latency...")
    gpu_ms = runner.measure_latency()
    if args.no_eval:
        print(f"Mean {gpu_ms.mean():.3f} ms / batch, median {np.median(gpu_ms):.3f} ms, "
              f"P99 {np.percentile(gpu_ms, 99):.3f} ms (batch={bs})")
        return

    mode = "class" if args.imagenet else "okng" if args.okng else "unlabeled"
    root = args.imagenet or args.okng or args.images
    if args.output and args.output not in runner.out_names:
        raise SystemExit(f"--output {args.output!r} not found. Outputs: {runner.out_names}")
    if mode == "okng" and not args.output:
        per_image = {n: int(np.prod(runner.buffers[n].shape[1:])) for n in runner.out_names}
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
    print(f"Model: {args.onnx.name} (batch={bs})")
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
    print(f"GPU latency (compute only, {len(gpu_ms)} runs after 50 warm-up runs)")
    print(f"  mean   {gpu_mean:.3f} ms / batch = {gpu_mean / bs:.3f} ms / image")
    print(f"  median {np.median(gpu_ms):.3f} ms, P99 {np.percentile(gpu_ms, 99):.3f} ms")
    print(f"  throughput {bs / gpu_mean * 1000:.0f} images / s")
    print("Time during evaluation (first batch excluded from mean / median)")
    print(f"  inference (incl. GPU copies)  mean {infer_steady.mean():.3f}, median {np.median(infer_steady):.3f} ms / batch")
    print(f"  image loading + preprocessing mean {prep_steady.mean():.2f}, median {np.median(prep_steady):.2f} ms / image")
    print(f"  first batch: inference {infer_ms_per_batch[0]:.3f} ms, preprocessing {prep_ms_per_image[0]:.2f} ms / image")
    print(f"  total evaluation time         {total_s:.1f} s")
    print("=" * 70)

    label = args.onnx.name + ("+noTF32" if args.no_tf32 else "")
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

    preds_path = args.onnx.with_suffix(".preds.npz")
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


if __name__ == "__main__":
    main()
