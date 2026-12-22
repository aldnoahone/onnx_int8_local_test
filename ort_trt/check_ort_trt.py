"""
Diagnose the ONNX Runtime TensorRT execution provider step by step.

    uv run python ort_trt/check_ort_trt.py                       # environment + two tiny test models
    uv run python ort_trt/check_ort_trt.py --onnx models/x.int8.onnx   # also try your own model

Checks, in order:
  1. Python / OS / WSL, ONNX Runtime version and the CUDA version it was built for
  2. GPU and driver (nvidia-smi)
  3. TensorRT pip libraries: found and loaded?
  4. Which TensorRT / CUDA / cuDNN libraries the TRT EP itself needs, and whether each is loaded
  5. A tiny FP32 model and a tiny Q/DQ (INT8) model on the TRT EP (TensorRT only, no fallback),
     compared with the CPU result
  6. Optionally your own model
On an error the full message is printed together with the most likely cause.
"""

import argparse
import contextlib
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

HINTS = [
    (r"nvinfer[_.]?(so\.)?(\d+)?.*(cannot open|not found|error 126|could not be found)|"
     r"(cannot open|not found).*nvinfer",
     "TensorRT libraries not found. Install the TensorRT major version the TRT EP needs (step 4), e.g.\n"
     "  uv pip install \"tensorrt-cu13-libs==10.*\" --extra-index-url https://pypi.nvidia.com\n"
     "(or keep tensorrt-cu13==10.* in pyproject.toml and run uv sync)."),
    (r"Please install TensorRT libraries",
     "ORT could not load the TensorRT libraries. See step 3/4 above: every item must be loaded."),
    (r"nvonnxparser", "The TensorRT ONNX parser library is missing (part of tensorrt-cu13-libs)."),
    (r"builder_resource", "libnvinfer_builder_resource could not be loaded: reinstall tensorrt-cu13-libs "
                          "(it is large; an interrupted download leaves it incomplete)."),
    (r"cudnn", "cuDNN 9 for CUDA 13 is missing: install onnxruntime-gpu with extras: onnxruntime-gpu[cuda,cudnn]."),
    (r"cublas|cudart", "CUDA 13 runtime libraries missing: onnxruntime-gpu[cuda,cudnn] installs them."),
    (r"insufficient|driver version|error 35|CUDA_ERROR_SYSTEM_DRIVER_MISMATCH",
     "The NVIDIA driver is too old for CUDA 13. Update the WINDOWS driver (WSL uses it); CUDA 13 needs 580+.\n"
     "Do not install a Linux driver inside WSL."),
    (r"no CUDA-capable device|error 100|cudaErrorNoDevice",
     "No GPU visible. In WSL check that nvidia-smi works; restart WSL (wsl --shutdown) after driver updates."),
    (r"out of memory|OutOfMemory", "GPU out of memory: close other GPU programs or use a smaller batch."),
    (r"deserializ|Serialization|version tag|magic tag",
     "A cached engine was built by another TensorRT version: delete the trt_cache_ort folder (or use --rebuild)."),
    (r"Failed to load library .*providers_tensorrt",
     "ORT could not load its TensorRT provider library; the line above usually names the missing dependency."),
    (r"Could not find an implementation|NOT_IMPLEMENTED|unsupported|Unsupported",
     "TensorRT cannot run an operator of this model (the message names the node). Step 6 retries with "
     "CUDA EP fallback and shows which nodes would leave TensorRT."),
]


def section(title: str) -> None:
    print("\n" + "=" * 72 + f"\n{title}\n" + "=" * 72)


def explain(err: str) -> None:
    hits = [hint for pattern, hint in HINTS if re.search(pattern, err, re.IGNORECASE)]
    print("Likely cause:" if hits else "No known pattern matched - please share the full output above.")
    for h in hits[:3]:
        print("  - " + h.replace("\n", "\n    "))


@contextlib.contextmanager
def capture_native_stderr():
    """Capture what ORT's C++ code writes to stderr (its log, incl. the exact library load error),
    then print it again. Yields a list that receives the captured text."""
    sys.stderr.flush()
    saved = os.dup(2)
    out: list[str] = []
    with tempfile.TemporaryFile(mode="w+b") as tmp:
        os.dup2(tmp.fileno(), 2)
        try:
            yield out
        finally:
            sys.stderr.flush()
            os.dup2(saved, 2)
            os.close(saved)
            tmp.seek(0)
            text = re.sub(r"\x1b\[[0-9;]*m", "", tmp.read().decode(errors="replace"))
            out.append(text)
            if text.strip():
                print("[ONNX Runtime log]\n" + text.strip())


def needed_libs_linux(path: Path) -> list[str]:
    """Shared libraries a .so depends on (names from ldd; resolution there ignores our preloading)."""
    try:
        out = subprocess.run(["ldd", str(path)], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.split()[0] for line in out.splitlines() if "=>" in line]


def loaded_libs() -> list[str]:
    try:
        return sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
                       if ".so" in line and "/" in line})
    except OSError:
        return []


def needed_dlls_windows(path: Path) -> list[str]:
    try:
        import pefile
    except ImportError:
        print("  (pip install pefile to list the DLL dependencies; or run ../check_trt_deps.py)")
        return []
    pe = pefile.PE(str(path), fast_load=True)
    pe.parse_data_directories([pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"]])
    return [e.dll.decode() for e in getattr(pe, "DIRECTORY_ENTRY_IMPORT", [])]


def make_models(tmp: Path) -> tuple[Path, Path]:
    """Tiny Conv-Relu-GlobalAveragePool models: FP32, and INT8 with Q/DQ (TensorRT style)."""
    import onnx
    from onnx import TensorProto as TP
    from onnx import helper, numpy_helper
    rng = np.random.default_rng(0)
    w = rng.normal(0, 0.1, (16, 3, 3, 3)).astype(np.float32)

    def save(nodes, inits, name):
        g = helper.make_graph(nodes, name, [helper.make_tensor_value_info("x", TP.FLOAT, [1, 3, 32, 32])],
                              [helper.make_tensor_value_info("y", TP.FLOAT, [1, 16, 1, 1])], inits)
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
        m.ir_version = 9
        onnx.checker.check_model(m)
        p = tmp / f"{name}.onnx"
        onnx.save(m, str(p))
        return p

    tail = [helper.make_node("Relu", ["c"], ["r"]), helper.make_node("GlobalAveragePool", ["r"], ["y"])]
    fp32 = save([helper.make_node("Conv", ["x", "w"], ["c"], pads=[1, 1, 1, 1])] + tail,
                [numpy_helper.from_array(w, "w")], "tiny_fp32")
    w_scale = np.abs(w).max(axis=(1, 2, 3)) / 127
    w_q = np.clip(np.round(w / w_scale[:, None, None, None]), -127, 127).astype(np.int8)
    inits = [numpy_helper.from_array(w_q, "w_q"), numpy_helper.from_array(w_scale.astype(np.float32), "w_s"),
             numpy_helper.from_array(np.zeros(16, np.int8), "w_zp"),
             numpy_helper.from_array(np.array(4.0 / 127, np.float32), "x_s"),
             numpy_helper.from_array(np.array(0, np.int8), "x_zp")]
    nodes = [helper.make_node("QuantizeLinear", ["x", "x_s", "x_zp"], ["xq"]),
             helper.make_node("DequantizeLinear", ["xq", "x_s", "x_zp"], ["xd"]),
             helper.make_node("DequantizeLinear", ["w_q", "w_s", "w_zp"], ["wd"], axis=0),
             helper.make_node("Conv", ["xd", "wd"], ["c"], pads=[1, 1, 1, 1])] + tail
    return fp32, save(nodes, inits, "tiny_int8_qdq")


def try_model(path: Path, strict: bool, cache_root: Path | None) -> bool:
    from ort_trt_common import create_session, model_info, open_with_placement, resolve_precision_flags
    info = model_info(path)
    fp16, int8 = resolve_precision_flags(info, None, None)
    print(f"\n--- {path.name}: fp16={fp16}, int8={int8}, strict={strict}")
    log: list[str] = []
    try:
        t0 = time.perf_counter()
        with capture_native_stderr() as log:
            sess, _, all_trt = open_with_placement(path, ep="trt", fp16=fp16, int8=int8, strict=strict,
                                                   cache_root=cache_root, log_level=2)
        print(f"Session created in {time.perf_counter() - t0:.1f} s (includes the TensorRT engine build)")
        inp = sess.get_inputs()[0]
        if not all(isinstance(d, int) and d > 0 for d in inp.shape):
            print(f"Input shape {inp.shape} is not fixed; skipping the numeric comparison.")
            return True
        dtype = np.float16 if "float16" in inp.type else np.float32
        x = np.random.default_rng(1).uniform(-1, 1, inp.shape).astype(dtype)
        y_trt = sess.run(None, {inp.name: x})[0].astype(np.float32)
        cpu, _ = create_session(path, ep="cpu", cache_root=None)
        y_cpu = cpu.run(None, {inp.name: x})[0].astype(np.float32)
        rel = np.linalg.norm(y_trt - y_cpu) / (np.linalg.norm(y_cpu) + 1e-12)
        print(f"Output vs CPU EP: relative difference {rel:.2e} "
              f"({'OK' if rel < 0.05 else 'LARGE - check the model / precision flags'})")
        return True
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"
        print("FAILED:\n" + msg)
        explain("".join(log) + msg + traceback.format_exc())
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx", type=Path, default=None, help="also test this model")
    args = parser.parse_args()

    section("1. Python / ONNX Runtime")
    wsl = "microsoft" in platform.uname().release.lower()
    print(f"Python {platform.python_version()} on {platform.system()} {platform.release()}"
          + ("  (WSL)" if wsl else ""))
    try:
        import onnxruntime as ort
    except ImportError as e:
        print(f"onnxruntime is not installed: {e}")
        return
    try:
        from onnxruntime.capi import build_and_package_info as bi
        cuda_built = getattr(bi, "cuda_version", "?")
    except ImportError:
        cuda_built = "?"
    print(f"onnxruntime {ort.__version__} ({ort.get_device()}), built for CUDA {cuda_built}")
    print(f"Available providers: {ort.get_available_providers()}")
    if "TensorrtExecutionProvider" not in ort.get_available_providers():
        print("TensorrtExecutionProvider is not in this build: install onnxruntime-gpu, and uninstall the CPU "
              "package 'onnxruntime' if both are installed (they conflict).")
        return

    section("2. GPU and driver")
    smi = shutil.which("nvidia-smi") or ("/usr/lib/wsl/lib/nvidia-smi" if Path("/usr/lib/wsl/lib/nvidia-smi").exists() else None)
    if smi:
        r = subprocess.run([smi, "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True)
        print(r.stdout.strip() or r.stderr.strip())
    else:
        print("nvidia-smi not found" + (" (in WSL it is /usr/lib/wsl/lib/nvidia-smi)" if wsl else ""))

    section("3. TensorRT libraries from pip")
    from ort_trt_common import setup_libraries, tensorrt_version
    print(f"TensorRT pip package version: {tensorrt_version()}")
    lib = setup_libraries(verbose=True)

    section("4. Dependencies of the TensorRT EP library")
    capi = Path(ort.__file__).parent / "capi"
    prov = next(iter(sorted(capi.glob("*providers_tensorrt*"))), None)
    if prov is None:
        print(f"No TensorRT provider library in {capi}")
    else:
        print(f"{prov.name}")
        if sys.platform == "win32":
            needed = needed_dlls_windows(prov)
            loaded = []
        else:
            needed = needed_libs_linux(prov)
            loaded = loaded_libs()
        want_major = None
        for name in needed:
            if not re.match(r"(lib)?(nvinfer|nvonnxparser|cudart|cublas|cudnn|nvrtc)", name, re.I):
                continue
            m = re.match(r"(lib)?nvinfer(\.so\.|_)(\d+)", name, re.I)
            if m:
                want_major = m.group(3)
            hit = next((p for p in loaded if Path(p).name.startswith(name)), None)
            print(f"  {name:28s} {'loaded: ' + hit if hit else ('(Windows: see DLL search)' if sys.platform == 'win32' else 'NOT LOADED')}")
        have = tensorrt_version().split(".")[0]
        if want_major:
            ok = have == want_major
            print(f"The TRT EP needs TensorRT {want_major}.x; installed TensorRT pip package: {tensorrt_version()}"
                  + ("" if ok else f"  <- MISMATCH: install tensorrt-cu13-libs=={want_major}.*"))
        if lib["failed"]:
            print("Some libraries failed to load in step 3 - that is the first thing to fix.")

    section("5. Tiny test models on the TensorRT EP (TensorRT only)")
    with tempfile.TemporaryDirectory() as tmp:
        fp32, qdq = make_models(Path(tmp))
        ok = try_model(fp32, strict=True, cache_root=None)
        ok = try_model(qdq, strict=True, cache_root=None) and ok

    if args.onnx:
        section(f"6. Your model: {args.onnx}")
        if not try_model(args.onnx, strict=True, cache_root=None):
            print("\nRetrying with CUDA EP fallback for unsupported nodes:")
            try_model(args.onnx, strict=False, cache_root=None)

    section("Result")
    print("The TensorRT EP works." if ok else
          "The TensorRT EP does not work yet - fix the first FAILED / NOT LOADED item above.")


if __name__ == "__main__":
    main()
