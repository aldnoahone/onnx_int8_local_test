"""
Step 1: export a timm model (default: ResNet-50) to ONNX.

Corresponds to download_example_onnx.py in the official example. Produces:
  - <out>.onnx        FP32 model: input for ModelOpt quantization
                      (ModelOpt converts the non-quantized parts to FP16 by default)
  - <out>.fp16.onnx   FP16 model (with --fp16): baseline for accuracy and speed on TensorRT

Usage:
    uv run python export_onnx.py --model resnet50 --out models/resnet50.onnx --fp16

If Hugging Face is not reachable (e.g. on an internal network), use --no_pretrained to run
the pipeline with random weights (accuracy is meaningless then), or --checkpoint to load
local weights.
"""

import argparse
from pathlib import Path

import onnx
import timm
import torch

from common import get_data_config
from onnx_utils import convert_fp16, save_onnx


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

    # The new exporter may store weights in a separate .data file.
    # For models under 2 GB, merge everything into a single file for convenience.
    save_onnx(onnx.load(str(out)), out)   # external weights are loaded automatically

    onnx.checker.check_model(str(out))
    print(f"FP32 model exported: {out} (batch={batch_size}, input {c}x{h}x{w}, opset={opset})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="resnet50", help="timm model name")
    parser.add_argument("--out", type=Path, default=Path("models/resnet50.onnx"))
    parser.add_argument("--batch_size", type=int, default=1,
                        help="fixed batch size; evaluation also runs with this batch size")
    parser.add_argument("--opset", type=int, default=20, help="INT8/FP8 quantization needs opset >= 19")
    parser.add_argument("--fp16", action="store_true", help="also create an FP16 baseline model")
    parser.add_argument("--no_pretrained", action="store_true",
                        help="do not download pretrained weights (only for testing the pipeline)")
    parser.add_argument("--checkpoint", default=None, help="path to local weights (state_dict)")
    args = parser.parse_args()

    export_fp32(args.model, args.out, args.batch_size, args.opset,
                pretrained=not args.no_pretrained, checkpoint=args.checkpoint)
    if args.fp16:
        convert_fp16(args.out, args.out.with_suffix(".fp16.onnx"))


if __name__ == "__main__":
    main()
