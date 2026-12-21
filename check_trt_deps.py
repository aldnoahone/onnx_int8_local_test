"""
Windows only: check which DLLs onnxruntime_providers_tensorrt.dll depends on, to find out
which TensorRT major version to install (nvinfer_10.dll or nvinfer_11.dll).

No need for Visual Studio's dumpbin: pefile reads the DLL import table.

Usage (pefile is used temporarily and is not added to the project dependencies):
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
        print(f"Not found: {dll_path}")
        print("Make sure onnxruntime-gpu is installed (not the CPU-only onnxruntime package).")
        print("On Linux / WSL this check does not apply (it reads a Windows DLL).")
        return

    pe = pefile.PE(str(dll_path), fast_load=True)
    pe.parse_data_directories(directories=[
        pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"],
        pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT"],
    ])

    # Check both normal and delay-loaded imports
    names = set()
    for attr in ("DIRECTORY_ENTRY_IMPORT", "DIRECTORY_ENTRY_DELAY_IMPORT"):
        for entry in getattr(pe, attr, []):
            names.add(entry.dll.decode())

    print(f"DLLs required by {dll_path.name}:")
    for name in sorted(names, key=str.lower):
        print(f"  {name}")
    print()

    trt = [n for n in names if re.fullmatch(r"nvinfer_\d+\.dll", n, re.IGNORECASE)]
    cudart = [n for n in names if re.fullmatch(r"cudart64_\d+\.dll", n, re.IGNORECASE)]

    if trt:
        major = re.search(r"\d+", trt[0]).group()
        print(f"-> TensorRT {major}.x is required")
        print(f'   In pyproject.toml use: "tensorrt-cu13=={major}.*"')
    else:
        print("-> No nvinfer_*.dll in the import table (it may be loaded dynamically at runtime).")
        print("   Check the release notes of this ONNX Runtime version for the matching TensorRT version.")

    if cudart:
        cuda_major = re.search(r"\d+", cudart[0]).group()
        print(f"-> This ONNX Runtime package was built with CUDA {cuda_major}")
        if cuda_major != "13":
            print("   Note: not CUDA 13! Use the TensorRT package for that CUDA version (e.g. tensorrt-cu12).")


if __name__ == "__main__":
    main()
