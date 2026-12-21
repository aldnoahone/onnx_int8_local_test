"""
Step 3: post-training quantization (PTQ) with NVIDIA Model Optimizer.

Equivalent to the command line used in the official example:
    python -m modelopt.onnx.quantization --onnx_path=... --quantize_mode=int8 \\
        --calibration_data_path=calib.npy --calibration_method=entropy --output_path=...

Why a Python script: it calls ort.preload_dlls() before quantizing, so the CUDA EP used
for calibration can find the CUDA / cuDNN libraries installed by uv, without editing PATH.

Usage:
    uv run python quantize.py --onnx models/resnet50.onnx --calib calib.npy \\
        --out models/resnet50.int8.onnx
"""

import argparse
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=Path, required=True, help="FP32 (or FP16) ONNX model")
    parser.add_argument("--calib", type=Path, required=True, help=".npy file created by prep_calib.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", default="int8", choices=["int8", "fp8", "int4"])
    parser.add_argument("--method", default="entropy",
                        help="int8/fp8: entropy or max; int4: awq_clip or rtn_dq")
    parser.add_argument("--eps", nargs="+", default=["cuda:0", "cpu"],
                        help="execution providers for calibration, in priority order. "
                             "trt is not used by default, so calibration does not depend on TensorRT libraries")
    parser.add_argument("--high_precision", default="fp16", choices=["fp16", "fp32", "bf16"],
                        help="precision of the non-quantized parts. ModelOpt converts them to FP16 by default")
    args = parser.parse_args()

    # Lets ORT find CUDA / cuDNN installed via pip/uv on Windows (harmless on Linux)
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()

    # Import after preload_dlls()
    from modelopt.onnx.quantization import quantize

    calib = np.load(args.calib)
    print(f"Calibration data: shape={calib.shape}, dtype={calib.dtype}")
    print(f"Available execution providers: {ort.get_available_providers()}")

    t0 = time.perf_counter()
    quantize(
        onnx_path=str(args.onnx),
        quantize_mode=args.mode,
        calibration_data=calib,
        calibration_method=args.method,
        calibration_eps=args.eps,
        high_precision_dtype=args.high_precision,
        output_path=str(args.out),
    )
    print(f"\nQuantization finished in {time.perf_counter() - t0:.0f} s: {args.out}")


if __name__ == "__main__":
    main()
