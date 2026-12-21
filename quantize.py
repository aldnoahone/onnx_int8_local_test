"""
第 3 步：用 NVIDIA Model Optimizer 做训练后量化（PTQ）。

和官方示例的命令行用法等价：
    python -m modelopt.onnx.quantization --onnx_path=... --quantize_mode=int8 \\
        --calibration_data_path=calib.npy --calibration_method=entropy --output_path=...

改成 Python 脚本的原因：可以在量化前先调用 ort.preload_dlls()，
让校准时使用的 CUDA EP 找到 uv 环境里安装的 CUDA / cuDNN，而不用修改 PATH。

用法:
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
    parser.add_argument("--onnx", type=Path, required=True, help="FP32（或 FP16）ONNX 模型")
    parser.add_argument("--calib", type=Path, required=True, help="prep_calib.py 生成的 .npy")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", default="int8", choices=["int8", "fp8", "int4"])
    parser.add_argument("--method", default="entropy",
                        help="int8/fp8：entropy 或 max；int4：awq_clip 或 rtn_dq")
    parser.add_argument("--eps", nargs="+", default=["cuda:0", "cpu"],
                        help="校准用的 EP，按优先级排列。默认不使用 trt，避免校准阶段依赖 TensorRT DLL")
    parser.add_argument("--high_precision", default="fp16", choices=["fp16", "fp32", "bf16"],
                        help="未量化部分的精度。ModelOpt 默认会把 FP32 模型的这部分转成 FP16")
    args = parser.parse_args()

    # Windows 上让 ORT 找到 pip/uv 安装的 CUDA、cuDNN（Linux 上调用它也没有坏处）
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()

    # 放在 preload_dlls() 之后再导入
    from modelopt.onnx.quantization import quantize

    calib = np.load(args.calib)
    print(f"校准数据：shape={calib.shape}, dtype={calib.dtype}")
    print(f"可用的 EP：{ort.get_available_providers()}")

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
    print(f"\n量化完成，用时 {time.perf_counter() - t0:.0f} 秒：{args.out}")


if __name__ == "__main__":
    main()
