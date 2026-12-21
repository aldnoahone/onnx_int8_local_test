"""
Step 1 for YOUR OWN model: prepare an existing ONNX file (e.g. exported from your PyTorch model)
for quantization and TensorRT evaluation. Replaces export_onnx.py when the model does not come from timm.

What it does:
  1. Prints the model's inputs, outputs and opset.
  2. Fixes dynamic dimensions (e.g. a "batch" dimension) to concrete values. Calibration and the
     evaluation scripts need fixed input shapes.
  3. Saves the FP32 model (single file if < 2 GB), and with --fp16 an FP16 baseline.

Usage:
    uv run python prepare_onnx.py --onnx my_model.onnx --out models/mymodel_bs1.onnx --batch_size 1 --fp16
    # if dimensions other than the batch are dynamic too, give the full input shape:
    uv run python prepare_onnx.py --onnx my_model.onnx --out models/mymodel_bs8.onnx --shape 8,3,256,256 --fp16

Only models with ONE input (the image) are supported by the following steps.
"""

import argparse
from pathlib import Path

import onnx

from onnx_utils import convert_fp16, save_onnx


def dims_text(value_info) -> str:
    t = value_info.type.tensor_type
    dims = [str(d.dim_value) if d.HasField("dim_value") else (d.dim_param or "?") for d in t.shape.dim]
    return f"{value_info.name}: [{', '.join(dims)}] {onnx.TensorProto.DataType.Name(t.elem_type)}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=Path, required=True, help="your ONNX model")
    parser.add_argument("--out", type=Path, required=True, help="output path, e.g. models/mymodel_bs1.onnx")
    parser.add_argument("--batch_size", type=int, default=1, help="value for a dynamic batch (first) dimension")
    parser.add_argument("--shape", default=None,
                        help="full input shape, e.g. 1,3,256,256 (needed if other dimensions are dynamic too)")
    parser.add_argument("--fp16", action="store_true", help="also create an FP16 baseline model")
    args = parser.parse_args()

    model = onnx.load(str(args.onnx))
    g = model.graph
    init_names = {i.name for i in g.initializer}
    inputs = [i for i in g.input if i.name not in init_names]   # old exporters list weights as inputs too
    opset = [o.version for o in model.opset_import if o.domain in ("", "ai.onnx")]

    print(f"{args.onnx.name}: opset {opset[0] if opset else '?'}, {len(g.node)} nodes")
    for i in inputs:
        print("  input  ", dims_text(i))
    for o in g.output:
        print("  output ", dims_text(o))
    if len(inputs) != 1:
        raise SystemExit(f"The model has {len(inputs)} inputs; these scripts support models with exactly one input.")
    if opset and opset[0] < 19:
        print(f"Note: opset {opset[0]} < 19. ModelOpt upgrades the opset automatically when quantizing to INT8/FP8.")

    # --- fix the input shape
    dims = inputs[0].type.tensor_type.shape.dim
    if args.shape:
        shape = [int(s) for s in args.shape.split(",")]
        if len(shape) != len(dims):
            raise SystemExit(f"--shape has {len(shape)} dimensions, the input has {len(dims)}")
    else:
        shape = []
        for k, d in enumerate(dims):
            if d.HasField("dim_value") and d.dim_value > 0:
                shape.append(d.dim_value)
            elif k == 0:
                shape.append(args.batch_size)
            else:
                raise SystemExit(f"Input dimension {k} ({d.dim_param or '?'}) is dynamic. "
                                 "Give the full input shape with --shape, e.g. --shape 1,3,256,256")
    batch_param = dims[0].dim_param if not dims[0].HasField("dim_value") else None
    for d, v in zip(dims, shape):
        d.Clear()
        d.dim_value = v

    # Outputs: replace the symbolic batch dimension with the same value; let shape inference do the rest
    for o in g.output:
        for d in o.type.tensor_type.shape.dim:
            if batch_param and d.dim_param == batch_param:
                d.Clear()
                d.dim_value = shape[0]
    del g.value_info[:]                    # stale intermediate shapes; recomputed below
    try:
        model = onnx.shape_inference.infer_shapes(model)
    except Exception as e:                 # shape inference is optional; TensorRT infers shapes itself
        print(f"Note: ONNX shape inference failed ({e}); continuing without it.")

    print(f"\nFixed input shape: {shape}")
    for o in model.graph.output:
        print("  output ", dims_text(o))

    save_onnx(model, args.out)
    onnx.checker.check_model(str(args.out))
    print(f"FP32 model saved: {args.out}")
    if args.fp16:
        convert_fp16(args.out, args.out.with_suffix(".fp16.onnx"))


if __name__ == "__main__":
    main()
