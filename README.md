# onnx-ptq-local

不使用 Docker，在 Windows + CUDA 13 + RTX 显卡上复刻 NVIDIA Model Optimizer 的 `examples/onnx_ptq` 流程：

**导出 ONNX → 生成校准数据 → ModelOpt INT8 量化 → TensorRT 强类型引擎评估**

默认模型是 timm 的 `resnet50`。其他 timm 分类模型（如 `vit_base_patch16_224`）只需在每一步加上 `--model <名称>`。

## 文件说明

| 文件 | 作用 | 对应官方脚本 |
|---|---|---|
| `pyproject.toml` | uv 环境配置（CUDA 13 版 ONNX Runtime、cupy、TensorRT 10） | `requirements.txt` |
| `common.py` | 共用的预处理（从 timm 读取模型自带的预处理配置） | — |
| `export_onnx.py` | 导出 FP32 ONNX，可选生成 FP16 基准模型 | `download_example_onnx.py` |
| `prep_calib.py` | 从本地图片文件夹生成 `calib.npy` | `image_prep.py` |
| `quantize.py` | 调用 ModelOpt 做 INT8 / FP8 量化 | `python -m modelopt.onnx.quantization` |
| `evaluate.py` | 构建强类型 TensorRT 引擎，评估 top-1/top-5 精度和延迟 | `evaluate.py` |
| `check_trt_deps.py` | 检查 ONNX Runtime 的 TensorRT EP 需要哪个主版本的 TensorRT | — |

## 前提条件

- NVIDIA 显卡和驱动（`nvidia-smi` 显示的 CUDA Version ≥ 13.0）
- CUDA Toolkit 13.x（`evaluate.py` 中的 cupy 需要；安装程序会自动设置 `CUDA_PATH`）
- [uv](https://docs.astral.sh/uv/)
- 能访问 pypi.org 和 pypi.nvidia.com（内网可在外网执行 `uv sync` 后拷贝 `.venv`）

## 运行步骤

```bash
uv sync

# 1. 导出 FP32 模型，并生成 FP16 基准模型
uv run python export_onnx.py --out models/resnet50.onnx --fp16

# 2. 生成校准数据（用训练集图片，不要用验证集）
uv run python prep_calib.py --images D:\datasets\imagenet\train --size 500 --out calib.npy

# 3. INT8 量化
uv run python quantize.py --onnx models/resnet50.onnx --calib calib.npy --out models/resnet50.int8.onnx

# 4. 分别评估 FP16 基准和 INT8 模型
uv run python evaluate.py --onnx models/resnet50.fp16.onnx --imagenet D:\datasets\imagenet\val
uv run python evaluate.py --onnx models/resnet50.int8.onnx --imagenet D:\datasets\imagenet\val
```

无法下载预训练权重时：

- `export_onnx.py --no_pretrained`：用随机权重跑通流程（精度没有意义）
- `export_onnx.py --checkpoint path\to\weights.pth`：加载本地权重（state_dict）

## 验证集格式

```
val/
  n01440764/  *.JPEG
  n01443537/  *.JPEG
  ...（1000 个类别文件夹，按名称排序后的顺序即 ImageNet 类别编号）
```

## 注意事项

- **对比基准是 FP16，不是 FP32**：ModelOpt 默认把 FP32 模型中未量化的部分转成 FP16。
- **强类型引擎**：TensorRT 严格按照 ONNX 中的精度执行，所以 FP16 基准要用 `.fp16.onnx`。
- **校准时默认不用 TensorRT EP**（`--eps cuda:0 cpu`），避免校准阶段依赖 TensorRT 的 DLL。
- **校准数据至少 500 张**，并且预处理必须和评估时完全一致（脚本统一使用 `common.py`）。
- **引擎缓存（`.engine`）与显卡型号、TensorRT 版本绑定**，更换后加 `--rebuild`。
- **TensorRT 主版本**：`pyproject.toml` 中锁定为 `10.*`。如果 `uv run --with pefile python check_trt_deps.py` 显示需要 `nvinfer_11.dll`，改成 `11.*`。
- 量化后的 `.int8.onnx` 也可以在 C# 中用 ONNX Runtime + TensorRT EP 运行。
