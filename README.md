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
| `trt_tools.py` | 引擎检查器（每层精度）和逐层耗时分析，供 `evaluate.py` 调用 | — |
| `inspect_onnx.py` | 查看 ONNX 结构：算子统计、哪些层被量化、Q/DQ 尺度类型 | — |
| `compare_preds.py` | 逐张比较两个模型的预测，判断精度差异是否显著 | — |
| `check_trt_deps.py` | 检查 ONNX Runtime 的 TensorRT EP 需要哪个主版本的 TensorRT | — |

## 前提条件

- NVIDIA 显卡和驱动（`nvidia-smi` 显示的 CUDA Version ≥ 13.0）
- CUDA Toolkit 13.x（`evaluate.py` 中的 cupy 需要；安装程序会自动设置 `CUDA_PATH`）
- [uv](https://docs.astral.sh/uv/)
- 能访问 pypi.org 和 pypi.nvidia.com（内网可在外网执行 `uv sync` 后拷贝 `.venv`）

## 运行步骤（以 ImageNetV2 为例）

ImageNetV2 MatchedFrequency：1000 类 × 10 张 = 10,000 张。这里从中抽 500 张做校准，
再从剩下的 9,500 张里抽 500 张做评估（`--exclude` 保证两者不重叠；评估默认 500 张，
用 `--max_images 0` 可评估全部）。固定的随机种子保证 FP16 和 INT8 评估的是同一批图片。

```bash
uv sync

# 1. 导出 FP32 模型，并生成 FP16 基准模型
uv run python export_onnx.py --out models/resnet50.onnx --fp16

# 2. 生成校准数据，同时生成校准图片清单 calib.files.txt
uv run python prep_calib.py --images D:\datasets\imagenetv2-matched-frequency-format-val --size 500 --out calib.npy

# 3. INT8 量化
uv run python quantize.py --onnx models/resnet50.onnx --calib calib.npy --out models/resnet50.int8.onnx

# 4. 分别评估 FP16 基准和 INT8 模型（跳过校准用过的图片）
uv run python evaluate.py --onnx models/resnet50.fp16.onnx --imagenet D:\datasets\imagenetv2-matched-frequency-format-val --exclude calib.files.txt
uv run python evaluate.py --onnx models/resnet50.int8.onnx --imagenet D:\datasets\imagenetv2-matched-frequency-format-val --exclude calib.files.txt
```

如果有 ImageNet 官方训练集和验证集，就用训练集做校准、验证集做评估，不需要 `--exclude`。

无法下载预训练权重时：

- `export_onnx.py --no_pretrained`：用随机权重跑通流程（精度没有意义）
- `export_onnx.py --checkpoint path\to\weights.pth`：加载本地权重（state_dict）

## 学习用的分析工具

```bash
# 量化前后的 ONNX 结构对比：哪些算子被插入了 Q/DQ，哪些计算层保留了高精度
uv run python inspect_onnx.py models/resnet50.onnx models/resnet50.int8.onnx

# 引擎检查器 + 逐层耗时（只分析，不评估精度）
uv run python evaluate.py --onnx models/resnet50.int8.onnx --inspect --profile --no_eval
uv run python evaluate.py --onnx models/resnet50.fp16.onnx --inspect --profile --no_eval

# 逐张比较 FP16 和 INT8 的预测（先分别用 evaluate.py 评估，会自动保存 .preds.npz）
uv run python compare_preds.py models/resnet50.fp16.preds.npz models/resnet50.int8.preds.npz
```

- `--inspect`：每层实际使用的精度、没有用上 INT8 的计算层、Reformat（格式转换）层数量。
  完整信息另存为 `<模型>.layers.json`。加 `--inspect_all` 显示逐层明细。
- `--profile`：最慢的 15 层，以及 INT8 / FP16 层各占多少时间。
- `compare_preds.py`：预测一致率、"一个对一个错"的图片数，以及 McNemar 检验 p 值
  （p ≥ 0.05 说明精度差异在统计上不显著）。
- 用旧版脚本构建的缓存引擎没有逐层信息，需要加 `--rebuild` 重新构建。

其他推荐工具（不需要写进项目依赖，用 `uv run --with` 临时使用）：

- Netron：图形化查看 ONNX 结构。`uv run --with netron netron models/resnet50.int8.onnx`，
  然后在浏览器打开显示的地址（WSL 中在 Windows 浏览器打开 `http://localhost:8080`）。
- Polygraphy：NVIDIA 的模型调试工具，可以比较 ONNX Runtime 和 TensorRT 的逐层输出，
  定位精度问题。`uv run --with polygraphy polygraphy inspect model models/resnet50.int8.onnx`

## 在 WSL 中运行

- Windows 的磁盘挂载在 `/mnt/<盘符>/` 下：`C:\datasets\val` → `/mnt/c/datasets/val`。
  也可以用 `wslpath 'C:\datasets\val'` 转换（路径要加引号，否则反斜杠会被 bash 吃掉）。
- WSL 读取 `/mnt/c` 下的文件比读取 Linux 自身目录慢得多。数据集较大时，建议先复制到 WSL 内：
  `cp -r /mnt/c/datasets/imagenetv2-matched-frequency-format-val ~/datasets/`
- WSL 中**不要**另外安装 Linux 版的 NVIDIA 显卡驱动，GPU 由 Windows 的驱动提供。
  在 WSL 里运行 `nvidia-smi` 能看到显卡即可。
- WSL 中构建的 TensorRT 引擎（`.engine`）不能拿到 Windows 上用；但量化后的 `.onnx` 文件可以直接复制给 Windows 端的 C# 程序。

## 评估结果

`evaluate.py` 结束时会显示：

- Top-1 / Top-5 精度
- GPU 推理延迟（纯计算）：平均值、中位数、P99、吞吐量
- 评估过程中的平均耗时：推理（含显存拷贝）、读图 + 预处理、总用时

每次评估的结果会追加到 `results.csv`，方便对比 FP16 和 INT8。

评估 INT8 模型时，TensorRT 会把 Q/DQ 的 FP16 尺度转换成 FP32（每个 Conv 两条提示）。
这是无损转换，脚本会自动隐藏这些提示，只在最后显示隐藏了多少条。

## 数据集格式

自动识别以下两种格式：

```
imagenetv2-matched-frequency-format-val/      ImageNetV2：文件夹名就是类别编号
  0/  *.jpeg
  1/  *.jpeg
  ...
  999/

val/                                          ImageNet 官方验证集：WordNet ID 文件夹
  n01440764/  *.JPEG
  n01443537/  *.JPEG
  ...（按名称排序后的顺序即类别编号）
```

ImageNetV2 是按原 ImageNet 流程重新采集的测试集，难度更高，精度通常会比 ImageNet 官方验证集低一截。
量化评估看的是 **FP16 与 INT8 之间的差距**，不必和论文中的 ImageNet 精度直接比较。

## 注意事项

- **对比基准是 FP16，不是 FP32**：ModelOpt 默认把 FP32 模型中未量化的部分转成 FP16。
- **强类型引擎**：TensorRT 严格按照 ONNX 中的精度执行，所以 FP16 基准要用 `.fp16.onnx`。
- **校准时默认不用 TensorRT EP**（`--eps cuda:0 cpu`），避免校准阶段依赖 TensorRT 的 DLL。
- **校准数据至少 500 张**，并且预处理必须和评估时完全一致（脚本统一使用 `common.py`）。
- **引擎缓存（`.engine`）与显卡型号、TensorRT 版本绑定**，更换后加 `--rebuild`。
- **TensorRT 主版本**：`pyproject.toml` 中锁定为 `10.*`。如果 `uv run --with pefile python check_trt_deps.py` 显示需要 `nvinfer_11.dll`，改成 `11.*`。
- 量化后的 `.int8.onnx` 也可以在 C# 中用 ONNX Runtime + TensorRT EP 运行。
