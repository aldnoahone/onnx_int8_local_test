"""
第 1 步：用 timm 把模型（默认 ResNet-50）导出成 ONNX。

对应官方示例的 download_example_onnx.py。会生成：
  - <out>.onnx        FP32 模型：交给 ModelOpt 量化（ModelOpt 默认会把未量化的部分转成 FP16）
  - <out>.fp16.onnx   FP16 模型（加 --fp16 时生成）：作为对比基准，在 TensorRT 上测 FP16 的精度和速度

用法:
    uv run python export_onnx.py --model resnet50 --out models/resnet50.onnx --fp16

内网无法访问 Hugging Face 时，加 --no_pretrained 可以用随机权重先把流程跑通
（此时精度没有意义），或用 --checkpoint 指定本地权重文件。
"""

import argparse
import warnings
from pathlib import Path

import onnx
import timm
import torch
from onnxconverter_common import float16

from common import get_data_config


def export_fp32(model_name: str, out: Path, batch_size: int, opset: int,
                pretrained: bool, checkpoint: str | None) -> None:
    model = timm.create_model(model_name, pretrained=pretrained and checkpoint is None)
    if checkpoint:
        model.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    model.eval()

    c, h, w = get_data_config(model_name)["input_size"]
    dummy = torch.randn(batch_size, c, h, w)

    out.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            model, (dummy,), str(out),
            input_names=["input"], output_names=["logits"],
            opset_version=opset,
            dynamo=True,
        )

    # 新版导出器可能把权重单独存成 .data 文件；模型小于 2GB 时合并成单个文件，方便管理
    data_file = out.with_name(out.name + ".data")
    merged = onnx.load(str(out))          # 会自动读入外部权重
    onnx.save(merged, str(out))           # 不指定外部数据 → 写成单个文件
    if data_file.exists():
        data_file.unlink()

    onnx.checker.check_model(str(out))
    print(f"FP32 模型已导出：{out}（batch={batch_size}, 输入 {c}x{h}x{w}, opset={opset}）")


def convert_fp16(fp32_path: Path, fp16_path: Path) -> None:
    model = onnx.load(str(fp32_path))
    # 极小的权重值会被截断到 FP16 能表示的范围，并逐个打印警告；这是正常现象，这里不显示
    warnings.filterwarnings("ignore", category=UserWarning, module="onnxconverter_common")
    # keep_io_types=True：输入输出保持 FP32，校准数据和评估代码都不用区分精度
    model16 = float16.convert_float_to_float16(model, keep_io_types=True)
    onnx.save(model16, str(fp16_path))
    print(f"FP16 模型已生成：{fp16_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="resnet50", help="timm 模型名")
    parser.add_argument("--out", type=Path, default=Path("models/resnet50.onnx"))
    parser.add_argument("--batch_size", type=int, default=1, help="固定的 batch 大小，评估时也按这个值推理")
    parser.add_argument("--opset", type=int, default=20, help="INT8/FP8 量化要求 opset ≥ 19")
    parser.add_argument("--fp16", action="store_true", help="同时生成 FP16 版本作为对比基准")
    parser.add_argument("--no_pretrained", action="store_true", help="不下载预训练权重（只用于跑通流程）")
    parser.add_argument("--checkpoint", default=None, help="本地权重文件（state_dict）路径")
    args = parser.parse_args()

    export_fp32(args.model, args.out, args.batch_size, args.opset,
                pretrained=not args.no_pretrained, checkpoint=args.checkpoint)
    if args.fp16:
        convert_fp16(args.out, args.out.with_suffix(".fp16.onnx"))


if __name__ == "__main__":
    main()
