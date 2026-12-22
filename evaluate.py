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

from eval_common import add_data_args, check_data_args, evaluate_dataset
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
    def out_shapes(self) -> dict[str, tuple]:
        return {n: tuple(self.buffers[n].shape) for n in self.out_names}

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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=Path, required=True)
    add_data_args(parser)
    parser.add_argument("--rebuild", action="store_true", help="ignore the cached engine and rebuild it")
    parser.add_argument("--no_tf32", action="store_true",
                        help="run FP32 layers in true FP32 instead of TF32 (TensorRT allows TF32 by default)")
    parser.add_argument("--inspect", action="store_true",
                        help="engine inspector: show the precision actually used by each layer")
    parser.add_argument("--inspect_all", action="store_true", help="like --inspect, plus a per-layer listing")
    parser.add_argument("--profile", action="store_true", help="measure the time of each layer, show the slowest")
    parser.add_argument("--no_eval", action="store_true",
                        help="only inspect / measure latency, no images needed")
    args = parser.parse_args()
    check_data_args(parser, args)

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

    label = args.onnx.name + ("+noTF32" if args.no_tf32 else "")
    evaluate_dataset(runner, args, gpu_ms, label, args.onnx.with_suffix(".preds.npz"))


if __name__ == "__main__":
    main()
