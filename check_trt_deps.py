"""
检查 onnxruntime_providers_tensorrt.dll 依赖哪些 DLL，
从而确定应该安装哪个主版本的 TensorRT（nvinfer_10.dll 还是 nvinfer_11.dll）。

不需要 Visual Studio 的 dumpbin，用 pefile 读取 DLL 的导入表即可。

用法（pefile 只临时使用，不会写入项目依赖）:
    uv run --with pefile python check_trt_deps.py
"""

import re
import sysconfig
from pathlib import Path

import pefile


def main() -> None:
    site_packages = Path(sysconfig.get_paths()["purelib"])
    dll_path = site_packages / "onnxruntime" / "capi" / "onnxruntime_providers_tensorrt.dll"

    if not dll_path.exists():
        print(f"找不到 {dll_path}")
        print("请确认安装的是 onnxruntime-gpu（而不是 CPU 版的 onnxruntime）。")
        return

    pe = pefile.PE(str(dll_path), fast_load=True)
    pe.parse_data_directories(directories=[
        pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"],
        pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT"],
    ])

    # 普通导入和延迟导入的 DLL 都要看
    names = set()
    for attr in ("DIRECTORY_ENTRY_IMPORT", "DIRECTORY_ENTRY_DELAY_IMPORT"):
        for entry in getattr(pe, attr, []):
            names.add(entry.dll.decode())

    print(f"{dll_path.name} 依赖的 DLL：")
    for name in sorted(names, key=str.lower):
        print(f"  {name}")
    print()

    trt = [n for n in names if re.fullmatch(r"nvinfer_\d+\.dll", n, re.IGNORECASE)]
    cudart = [n for n in names if re.fullmatch(r"cudart64_\d+\.dll", n, re.IGNORECASE)]

    if trt:
        major = re.search(r"\d+", trt[0]).group()
        print(f"→ 需要 TensorRT {major}.x")
        print(f'  在 pyproject.toml 中写成："tensorrt-cu13-libs=={major}.*"')
    else:
        print("→ 导入表中没有 nvinfer_*.dll（可能是运行时才动态加载）。")
        print("  请查看该版本 ONNX Runtime 的发布说明，确认它对应的 TensorRT 版本。")

    if cudart:
        cuda_major = re.search(r"\d+", cudart[0]).group()
        print(f"→ 这个 ONNX Runtime 包是用 CUDA {cuda_major} 构建的")
        if cuda_major != "13":
            print("  注意：不是 CUDA 13！TensorRT 包也要换成对应 CUDA 版本的（例如 tensorrt-cu12-libs）。")


if __name__ == "__main__":
    main()
