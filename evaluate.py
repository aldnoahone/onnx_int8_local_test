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

from common import get_eval_transform, load_labeled_images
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
    """Run TensorRT inference with cupy-managed GPU memory
    (assumes one input and one output with fixed shapes)."""

    def __init__(self, engine: trt.ICudaEngine):
        self.engine = engine
        self.context = engine.create_execution_context()
        names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
        self.io_names = names
        self.in_name = next(n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.out_name = next(n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)

        self.in_shape = tuple(engine.get_tensor_shape(self.in_name))
        if any(d < 0 for d in self.in_shape):
            raise ValueError(f"Only fixed input shapes are supported, got {self.in_shape}")
        self.in_dtype = trt.nptype(engine.get_tensor_dtype(self.in_name))
        out_shape = tuple(self.context.get_tensor_shape(self.out_name))
        out_dtype = trt.nptype(engine.get_tensor_dtype(self.out_name))

        self.d_in = cp.empty(self.in_shape, dtype=self.in_dtype)
        self.d_out = cp.empty(out_shape, dtype=out_dtype)
        self.context.set_tensor_address(self.in_name, self.d_in.data.ptr)
        self.context.set_tensor_address(self.out_name, self.d_out.data.ptr)
        self.stream = cp.cuda.Stream(non_blocking=True)

        print(f"Input {self.in_name}: {self.in_shape} {np.dtype(self.in_dtype).name}; "
              f"output {self.out_name}: {out_shape} {np.dtype(out_dtype).name}")

    @property
    def batch_size(self) -> int:
        return self.in_shape[0]

    @property
    def bindings(self) -> list[int]:
        """GPU addresses in tensor index order, for the synchronous execute_v2 call."""
        ptr = {self.in_name: self.d_in.data.ptr, self.out_name: self.d_out.data.ptr}
        return [ptr[n] for n in self.io_names]

    def execute(self) -> None:
        self.context.execute_async_v3(self.stream.ptr)

    def infer(self, batch: np.ndarray) -> np.ndarray:
        self.d_in.set(batch.astype(self.in_dtype, copy=False), stream=self.stream)
        self.execute()
        out = self.d_out.get(stream=self.stream)
        self.stream.synchronize()
        return out.astype(np.float32)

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


def select_samples(root: Path, exclude_file: Path | None, max_images: int, seed: int):
    exclude = None
    if exclude_file:
        exclude = {Path(line) for line in exclude_file.read_text(encoding="utf-8").splitlines() if line}
    samples = load_labeled_images(root, exclude)
    if max_images and len(samples) > max_images:
        rng = np.random.default_rng(seed)
        samples = [samples[i] for i in sorted(rng.choice(len(samples), max_images, replace=False))]
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--imagenet", type=Path, default=None,
                        help="evaluation dataset folder (ImageNet val or ImageNetV2)")
    parser.add_argument("--exclude", type=Path, default=None,
                        help="list of images to skip (calib.files.txt created by prep_calib.py)")
    parser.add_argument("--model", default="resnet50", help="timm model name (for the preprocessing config)")
    parser.add_argument("--max_images", type=int, default=500,
                        help="number of images to evaluate, sampled with a fixed seed so FP16 and INT8 "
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
                        help="only inspect / measure latency, skip accuracy (no --imagenet needed)")
    args = parser.parse_args()
    if not args.no_eval and args.imagenet is None:
        parser.error("--imagenet is required for accuracy evaluation; add --no_eval to only inspect the engine")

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

    transform = get_eval_transform(args.model)
    samples = select_samples(args.imagenet, args.exclude, args.max_images, args.seed)
    print(f"Evaluating {len(samples)} images...")

    top1 = top5 = 0
    prep_ms_per_image: list[float] = []   # one entry per batch
    infer_ms_per_batch: list[float] = []
    all_logits = []
    t_start = time.perf_counter()
    for start in range(0, len(samples), bs):
        chunk = samples[start:start + bs]

        t0 = time.perf_counter()
        x = np.stack([transform(Image.open(f).convert("RGB")).numpy() for f, _ in chunk])
        if len(chunk) < bs:  # pad the last batch with zeros and keep only the valid results
            x = np.concatenate([x, np.zeros((bs - len(chunk), *x.shape[1:]), x.dtype)])
        t1 = time.perf_counter()
        logits = runner.infer(x)[:len(chunk)]  # includes CPU->GPU copy, inference, GPU->CPU copy
        t2 = time.perf_counter()
        prep_ms_per_image.append((t1 - t0) * 1000 / len(chunk))
        infer_ms_per_batch.append((t2 - t1) * 1000)

        all_logits.append(logits)
        labels = np.array([label for _, label in chunk])
        pred5 = np.argsort(-logits, axis=1)[:, :5]
        top1 += int((pred5[:, 0] == labels).sum())
        top5 += int((pred5 == labels[:, None]).any(axis=1).sum())
    total_s = time.perf_counter() - t_start

    n = len(samples)
    gpu_mean = gpu_ms.mean()
    acc1, acc5 = top1 / n * 100, top5 / n * 100

    # The first batch is slower (first image decode, first host<->GPU copies, memory allocation,
    # GPU clocks ramping up ...). Exclude it from the averages, but show it separately.
    steady = slice(1, None) if len(infer_ms_per_batch) > 1 else slice(None)
    infer_steady = np.array(infer_ms_per_batch[steady])
    prep_steady = np.array(prep_ms_per_image[steady])

    print("\n" + "=" * 60)
    print(f"Model: {args.onnx.name} (batch={bs})")
    print(f"Images evaluated: {n}")
    print("-" * 60)
    print(f"Top-1 accuracy: {acc1:.2f}%")
    print(f"Top-5 accuracy: {acc5:.2f}%")
    print("-" * 60)
    print(f"GPU latency (compute only, {len(gpu_ms)} runs after 50 warm-up runs)")
    print(f"  mean   {gpu_mean:.3f} ms / batch = {gpu_mean / bs:.3f} ms / image")
    print(f"  median {np.median(gpu_ms):.3f} ms, P99 {np.percentile(gpu_ms, 99):.3f} ms")
    print(f"  throughput {bs / gpu_mean * 1000:.0f} images / s")
    print("Time during evaluation (first batch excluded from mean / median)")
    print(f"  inference (incl. GPU copies)  mean {infer_steady.mean():.3f}, median {np.median(infer_steady):.3f} ms / batch")
    print(f"  image loading + preprocessing mean {prep_steady.mean():.2f}, median {np.median(prep_steady):.2f} ms / image")
    print(f"  first batch: inference {infer_ms_per_batch[0]:.3f} ms, preprocessing {prep_ms_per_image[0]:.2f} ms / image")
    print(f"  total evaluation time         {total_s:.1f} s")
    print("=" * 60)

    new_file = not args.results.exists()
    with args.results.open("a", encoding="utf-8") as f:
        if new_file:
            f.write("model,batch,images,top1,top5,gpu_ms_mean,gpu_ms_median,gpu_ms_p99,"
                    "infer_ms_per_batch,prep_ms_per_image\n")
        label = args.onnx.name + ("+noTF32" if args.no_tf32 else "")
        f.write(f"{label},{bs},{n},{acc1:.2f},{acc5:.2f},{gpu_mean:.3f},"
                f"{np.median(gpu_ms):.3f},{np.percentile(gpu_ms, 99):.3f},"
                f"{infer_steady.mean():.3f},{prep_steady.mean():.2f}\n")
    print(f"Results appended to {args.results}")

    # Save the output for every image, so compare_preds.py can compare two models image by image
    preds_path = args.onnx.with_suffix(".preds.npz")
    np.savez_compressed(
        preds_path,
        logits=np.concatenate(all_logits).astype(np.float32),
        labels=np.array([label for _, label in samples]),
        files=np.array([f"{f.parent.name}/{f.name}" for f, _ in samples]),
    )
    print(f"Per-image predictions saved to {preds_path}")


if __name__ == "__main__":
    main()
