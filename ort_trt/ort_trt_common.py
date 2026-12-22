"""
ONNX Runtime + TensorRT execution provider (TRT EP): library loading, session creation,
node placement check and a runner with the same interface as evaluate.py's TrtRunner.

Why the TRT EP matters for INT8: ORT's CUDA EP runs a Q/DQ model node by node (Quantize ->
Dequantize -> FP32/FP16 Conv ...), which is SLOWER than FP16. The TRT EP hands the graph to
TensorRT, which fuses Q/DQ into real INT8 kernels exactly like the native TensorRT path.

Library loading (the most common cause of TRT EP errors):
  onnxruntime-gpu's TRT EP (libonnxruntime_providers_tensorrt.so / .dll) needs the TensorRT
  libraries (libnvinfer.so.10 / nvinfer_10.dll, the ONNX parser, the builder resource ...).
  ort.preload_dlls() only loads CUDA and cuDNN, NOT TensorRT. setup_libraries() therefore also
  loads the TensorRT libraries from the tensorrt-cu13-libs pip package, so no PATH or
  LD_LIBRARY_PATH changes are needed.
"""

import ctypes
import glob
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

TRT_EP = "TensorrtExecutionProvider"
CUDA_EP = "CUDAExecutionProvider"
CPU_EP = "CPUExecutionProvider"
EP_NAMES = {"trt": TRT_EP, "cuda": CUDA_EP, "cpu": CPU_EP}

_ORT_TYPES = {"tensor(float)": np.float32, "tensor(float16)": np.float16, "tensor(double)": np.float64,
              "tensor(int64)": np.int64, "tensor(int32)": np.int32, "tensor(int8)": np.int8,
              "tensor(uint8)": np.uint8, "tensor(bool)": np.bool_}

# Libraries the TRT EP needs, dependencies first. (The lean/dispatch runtimes are not loaded:
# they export the same symbols as libnvinfer.)
_TRT_LIB_ORDER = ("nvinfer", "nvinfer_plugin", "nvonnxparser", "nvinfer_builder_resource")


def tensorrt_lib_dirs() -> list[Path]:
    """Directories of pip packages that contain the TensorRT libraries."""
    dirs = []
    for mod in ("tensorrt_libs", "tensorrt_cu13_libs", "tensorrt_cu12_libs"):
        try:
            spec = importlib.util.find_spec(mod)
        except (ImportError, ValueError):
            spec = None
        if spec and spec.submodule_search_locations:
            dirs += [Path(p) for p in spec.submodule_search_locations]
    return [d for d in dict.fromkeys(dirs) if d.is_dir()]


def _lib_rank(path: str) -> int:
    """Position in _TRT_LIB_ORDER (libnvinfer_plugin.so.10 / nvinfer_plugin_10.dll -> 1), or -1."""
    stem = Path(path).name.lower().removeprefix("lib").split(".")[0]
    base, _, ver = stem.rpartition("_")
    if base and ver.isdigit():          # Windows: nvinfer_plugin_10 -> nvinfer_plugin
        stem = base
    return _TRT_LIB_ORDER.index(stem) if stem in _TRT_LIB_ORDER else -1


def setup_libraries(verbose: bool = False) -> dict:
    """Load CUDA/cuDNN (ORT's preload_dlls) and the TensorRT libraries from pip packages.
    Returns information for diagnostics. Safe to call more than once."""
    info = {"loaded": [], "failed": [], "trt_dirs": []}
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()          # CUDA + cuDNN from the nvidia-* pip packages
        except Exception as e:          # not fatal: the libraries may be on the system path
            info["failed"].append(("preload_dlls (CUDA/cuDNN)", str(e)))
    for d in tensorrt_lib_dirs():
        info["trt_dirs"].append(str(d))
        if sys.platform == "win32":
            os.add_dll_directory(str(d))
            files = glob.glob(str(d / "nvinfer*.dll")) + glob.glob(str(d / "nvonnxparser*.dll"))
        else:
            files = glob.glob(str(d / "libnvinfer*.so*")) + glob.glob(str(d / "libnvonnxparser*.so*"))
        for f in sorted((f for f in files if _lib_rank(f) >= 0), key=_lib_rank):
            try:
                if sys.platform == "win32":
                    ctypes.WinDLL(f)
                else:
                    ctypes.CDLL(f, mode=ctypes.RTLD_GLOBAL)
                info["loaded"].append(Path(f).name)
            except OSError as e:
                info["failed"].append((Path(f).name, str(e)))
    if verbose:
        print(f"TensorRT library dirs: {info['trt_dirs'] or 'none found (pip install tensorrt-cu13-libs)'}")
        print(f"Loaded: {', '.join(info['loaded']) or '-'}")
        for name, err in info["failed"]:
            print(f"FAILED to load {name}: {err}")
    return info


def tensorrt_version() -> str:
    for dist in ("tensorrt-cu13-libs", "tensorrt-cu13", "tensorrt-cu12-libs", "tensorrt"):
        try:
            return importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            pass
    return "unknown"


def model_info(onnx_path: Path) -> dict:
    """Which precisions the ONNX file contains (reads the graph only, not the weights)."""
    m = onnx.load(str(onnx_path), load_external_data=False)
    ops = Counter(n.op_type for n in m.graph.node)
    elem_types = {t.type.tensor_type.elem_type for t in list(m.graph.input) + list(m.graph.value_info)
                  + list(m.graph.output)}
    elem_types |= {t.data_type for t in m.graph.initializer}
    fp8_types = {onnx.TensorProto.FLOAT8E4M3FN, onnx.TensorProto.FLOAT8E4M3FNUZ,
                 onnx.TensorProto.FLOAT8E5M2, onnx.TensorProto.FLOAT8E5M2FNUZ}
    has_qdq = ops["QuantizeLinear"] + ops["DequantizeLinear"] > 0
    return {
        "qdq": has_qdq,
        "qdq_nodes": ops["QuantizeLinear"] + ops["DequantizeLinear"],
        "fp16": onnx.TensorProto.FLOAT16 in elem_types or any(
            a.name == "to" and a.i == onnx.TensorProto.FLOAT16
            for n in m.graph.node if n.op_type == "Cast" for a in n.attribute),
        "fp8": bool(fp8_types & elem_types),
        "nodes": len(m.graph.node),
    }


def file_sha256(path: Path) -> str:
    """SHA-256 of the ONNX file and its external weight files (if any)."""
    m = onnx.load(str(path), load_external_data=False)
    extra = {e.value for init in m.graph.initializer
             if init.data_location == onnx.TensorProto.EXTERNAL for e in init.external_data if e.key == "location"}
    h = hashlib.sha256()
    for p in [path] + [path.parent / x for x in sorted(extra)]:
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    return h.hexdigest()


def resolve_precision_flags(info: dict, fp16: bool | None, int8: bool | None) -> tuple[bool, bool]:
    """TensorRT EP builds a 'weakly typed' network: precisions must be ALLOWED with flags.
      FP32 model           -> no flags (TensorRT may still use TF32 for FP32 layers)
      FP16 model           -> fp16 (otherwise TensorRT may run FP16 layers in FP32)
      Q/DQ (INT8) model    -> int8 + fp16 (ModelOpt keeps the non-quantized parts in FP16)
    None = automatic; True/False = forced by the user."""
    auto_int8 = info["qdq"]
    auto_fp16 = info["fp16"] or info["qdq"]
    return (auto_fp16 if fp16 is None else fp16), (auto_int8 if int8 is None else int8)


def cache_dir_for(onnx_path: Path, root: Path, flags: dict) -> Path:
    """Engine cache directory unique to this exact ONNX content + options + ORT/TRT versions,
    so a re-quantized model never picks up a stale engine (ORT's own cache key is not
    content based)."""
    key = json.dumps({"onnx": file_sha256(onnx_path), "ort": ort.__version__, "trt": tensorrt_version(),
                      **flags}, sort_keys=True)
    return root / f"{onnx_path.stem}-{hashlib.sha256(key.encode()).hexdigest()[:12]}"


def create_session(onnx_path: Path, ep: str = "trt", fp16: bool = False, int8: bool = False,
                   cache_root: Path | None = Path("trt_cache_ort"), rebuild: bool = False,
                   strict: bool = True, cuda_graph: bool = False, opt_level: int = 3,
                   graph_opt: str | None = None, extra_trt_options: dict | None = None,
                   detailed_build_log: bool = False, log_level: int = 3,
                   profile_dir: Path | None = None) -> tuple[ort.InferenceSession, Path | None]:
    """Create an InferenceSession. Returns (session, engine cache dir or None).

    ep="trt":  strict=True (default): ONLY the TensorRT EP is registered and ORT's automatic CPU
               fallback is disabled, so every node runs in TensorRT or session creation FAILS -
               the same guarantee as the native path. strict=False: CUDA EP for nodes TensorRT
               cannot run (what the ORT docs recommend for general use).
    ep="cuda" / "cpu": for comparison (Q/DQ models are NOT fused there and run slowly).
    graph_opt: ORT graph optimizations. Default "disable" for the TRT EP so that TensorRT receives
               exactly the ONNX graph (as in the native path) and does all fusions itself.
    """
    so = ort.SessionOptions()
    so.log_severity_level = log_level          # 0 verbose, 1 info, 2 warning, 3 error
    graph_opt = graph_opt or ("disable" if ep == "trt" else "all")
    so.graph_optimization_level = {
        "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
        "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
        "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
        "all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL}[graph_opt]
    if profile_dir is not None:                # used once to find out which EP runs each node
        so.enable_profiling = True
        so.profile_file_prefix = str(profile_dir / "ort_profile")

    cache_dir = None
    if ep == "trt":
        trt_opts = {
            "device_id": 0,
            "trt_fp16_enable": fp16,
            "trt_int8_enable": int8,           # Q/DQ models: explicit quantization, no calibration table
            "trt_max_workspace_size": 4 << 30,
            "trt_builder_optimization_level": opt_level,
            "trt_cuda_graph_enable": cuda_graph,
            "trt_detailed_build_log": detailed_build_log,
            "trt_op_types_to_exclude": "",    # never keep operator types away from TensorRT
            "trt_min_subgraph_size": 1,       # never move small pieces to another EP
        }
        if cache_root is not None:
            cache_dir = cache_dir_for(onnx_path, cache_root, {"fp16": fp16, "int8": int8, "opt": opt_level,
                                                                "extra": extra_trt_options or {}})
            if rebuild and cache_dir.exists():
                shutil.rmtree(cache_dir)
            cache_dir.mkdir(parents=True, exist_ok=True)
            trt_opts.update({"trt_engine_cache_enable": True, "trt_engine_cache_path": str(cache_dir),
                             "trt_timing_cache_enable": True, "trt_timing_cache_path": str(cache_root)})
        trt_opts.update(extra_trt_options or {})
        trt_opts = {k: (str(v).lower() if isinstance(v, bool) else str(v)) for k, v in trt_opts.items()}
        providers = [(TRT_EP, trt_opts)]
        if strict:
            so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        else:
            providers.append((CUDA_EP, {"device_id": "0"}))
    elif ep == "cuda":
        providers = [(CUDA_EP, {"device_id": "0"})]
    else:
        providers = [CPU_EP]

    available = ort.get_available_providers()
    wanted = providers[0][0] if isinstance(providers[0], tuple) else providers[0]
    if wanted not in available:
        raise RuntimeError(f"{wanted} is not available in this onnxruntime build ({ort.__version__}). "
                           f"Available: {available}. Install onnxruntime-gpu (not onnxruntime).")
    # enable_fallback=0: the Python API would otherwise print the real error, silently retry on the
    # CPU EP and raise an unrelated error (or, worse, succeed and run everything on the CPU).
    sess = ort.InferenceSession(str(onnx_path), so, providers=providers, enable_fallback=0)
    sess.disable_fallback()      # same for errors during run()
    if wanted not in sess.get_providers():
        raise RuntimeError(f"ONNX Runtime silently dropped {wanted} (session uses {sess.get_providers()}). "
                           "This usually means a library failed to load - run ort_trt/check_ort_trt.py.")
    return sess, cache_dir


def placement_from_profile(profile_file: str) -> dict[str, Counter]:
    """{execution provider: Counter(op type)} from an ORT profile. The TRT EP shows up as one
    fused node per TensorRT subgraph (op type 'TRTKernel_graph_...')."""
    events = json.loads(Path(profile_file).read_text())
    result: dict[str, Counter] = {}
    seen = set()
    for e in events:
        if e.get("cat") != "Node" or not e.get("name", "").endswith("_kernel_time"):
            continue
        args = e.get("args", {})
        prov, op = args.get("provider", "?"), args.get("op_name", "?")
        if e["name"] in seen:
            continue
        seen.add(e["name"])
        result.setdefault(prov, Counter())[op] += 1
    return result


def report_placement(placement: dict[str, Counter], total_nodes: int) -> bool:
    """Print which EP runs what. Returns True if everything runs inside TensorRT."""
    print(f"\nNode placement (from one profiled run; the ONNX file has {total_nodes} nodes):")
    trt_subgraphs = sum(placement.get(TRT_EP, Counter()).values())
    others = {p: c for p, c in placement.items() if p != TRT_EP}
    if TRT_EP in placement:
        print(f"  TensorRT EP : {trt_subgraphs} TensorRT subgraph(s)"
              + ("  <- the graph is split; each split adds copies and limits fusion" if trt_subgraphs > 1 else ""))
    for prov, ops in others.items():
        n = sum(ops.values())
        listing = ", ".join(f"{op} x{k}" for op, k in ops.most_common(8))
        print(f"  {prov.replace('ExecutionProvider', ' EP'):<12}: {n} node(s)  ({listing})")
    if TRT_EP in placement and not others:
        print("  -> the whole model runs inside TensorRT (Q/DQ fusion as in the native path)")
        return True
    if TRT_EP in placement:
        print("  -> some nodes run outside TensorRT. Q/DQ pairs around them are NOT fused there.")
    return False


class OrtRunner:
    """Same interface as evaluate.py's TrtRunner. Uses I/O binding with tensors kept on the GPU,
    so latency measurements contain no host<->GPU copies (like the native measurement)."""

    def __init__(self, sess: ort.InferenceSession, device: str = "cuda", cuda_graph: bool = False):
        self.sess = sess
        self.device = device
        inputs = sess.get_inputs()
        if len(inputs) != 1:
            raise ValueError(f"Only models with one input are supported; this one has {len(inputs)}: "
                             f"{[i.name for i in inputs]}")
        self.in_name = inputs[0].name
        self.in_shape = tuple(inputs[0].shape)
        if any(not isinstance(d, int) or d < 0 for d in self.in_shape):
            raise ValueError(f"Only fixed input shapes are supported, got {self.in_shape}. "
                             "Fix the shape with prepare_onnx.py.")
        self.in_dtype = _ORT_TYPES[inputs[0].type]
        self.out_names = [o.name for o in sess.get_outputs()]

        self.x = ort.OrtValue.ortvalue_from_numpy(np.zeros(self.in_shape, self.in_dtype), device, 0)
        self.io = sess.io_binding()
        self.io.bind_ortvalue_input(self.in_name, self.x)
        out_types = {o.name: _ORT_TYPES.get(o.type, np.float32) for o in sess.get_outputs()}
        self.out_shapes = {o.name: tuple(o.shape) for o in sess.get_outputs()}
        if any(not isinstance(d, int) or d < 0 for s in self.out_shapes.values() for d in s):
            if cuda_graph:
                raise ValueError(f"CUDA graphs need fixed output shapes, got {self.out_shapes}. "
                                 "Run without --cuda_graph.")
            # Output shapes not stored in the model: one run with ORT-allocated outputs to learn them.
            for n in self.out_names:
                self.io.bind_output(n, device, 0)
            sess.run_with_iobinding(self.io)
            self.out_shapes = {n: tuple(v.shape()) for n, v in zip(self.out_names, self.io.get_outputs())}
            self.io.clear_binding_outputs()
        # Pre-allocate the outputs once: every run writes to the same GPU buffers
        # (no allocation per run; required for CUDA graphs).
        self.outs = {}
        for n in self.out_names:
            self.outs[n] = ort.OrtValue.ortvalue_from_shape_and_type(self.out_shapes[n], out_types[n], device, 0)
            self.io.bind_ortvalue_output(n, self.outs[n])
        print(f"Input  {self.in_name}: {self.in_shape} {np.dtype(self.in_dtype).name}")
        for n in self.out_names:
            print(f"Output {n}: {self.out_shapes[n]} {np.dtype(out_types[n]).name}")

    @property
    def batch_size(self) -> int:
        return self.in_shape[0]

    def execute(self) -> None:
        self.sess.run_with_iobinding(self.io)    # returns after the GPU work has finished

    def infer(self, batch: np.ndarray) -> dict[str, np.ndarray]:
        self.x.update_inplace(np.ascontiguousarray(batch, dtype=self.in_dtype))   # host -> GPU
        self.execute()
        outs = {n: v.numpy() for n, v in self.outs.items()}                        # GPU -> host
        return {n: v.astype(np.float32) if np.issubdtype(v.dtype, np.floating) else v for n, v in outs.items()}

    def measure_latency(self, warmup: int = 50, iters: int = 500) -> np.ndarray:
        """Time of one run with input and outputs already on the GPU (includes the small ORT
        overhead per run). Returns ms per batch for each run."""
        for _ in range(warmup):
            self.execute()
        times = np.empty(iters)
        for i in range(iters):
            t0 = time.perf_counter()
            self.execute()
            times[i] = (time.perf_counter() - t0) * 1000
        return times


def open_with_placement(onnx_path: Path, **kwargs):
    """create_session + one profiled run to report node placement.
    Returns (session, cache_dir, everything_in_trt or None if not checked)."""
    if kwargs.get("cuda_graph"):
        # A normal (non-I/O-binding) run would interfere with the CUDA graph capture.
        print("Node placement check skipped with --cuda_graph (run once without it to see the placement).")
        sess, cache_dir = create_session(onnx_path, **kwargs)
        return sess, cache_dir, None
    with tempfile.TemporaryDirectory() as tmp:
        sess, cache_dir = create_session(onnx_path, profile_dir=Path(tmp), **kwargs)
        inp = sess.get_inputs()[0]
        shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
        sess.run(None, {inp.name: np.zeros(shape, _ORT_TYPES.get(inp.type, np.float32))})
        profile = sess.end_profiling()           # profiling stops here; later runs are not profiled
        placement = placement_from_profile(profile)
    all_trt = report_placement(placement, model_info(onnx_path)["nodes"])
    return sess, cache_dir, all_trt
