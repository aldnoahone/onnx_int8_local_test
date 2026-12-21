"""
ONNX helpers shared by export_onnx.py (timm models) and prepare_onnx.py (your own ONNX models).
"""

import warnings
from pathlib import Path

import onnx
from onnxconverter_common import float16

TWO_GB = 2 * 1024**3


def save_onnx(model: onnx.ModelProto, path: Path) -> None:
    """Save as a single file when possible; models over 2 GB must keep their weights in a separate .data file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data_file = path.with_name(path.name + ".data")
    if data_file.exists():
        data_file.unlink()
    if model.ByteSize() < TWO_GB:
        onnx.save(model, str(path))
    else:
        onnx.save(model, str(path), save_as_external_data=True, all_tensors_to_one_file=True,
                  location=data_file.name)
        print(f"Model is larger than 2 GB: weights saved separately in {data_file.name}")


def separate_consumed_outputs(model: onnx.ModelProto) -> int:
    """If a graph output is also used as input by another node (e.g. a 'features' output that also
    feeds the classifier head), give the internal use its own tensor plus an Identity node.
    Without this, the FP16 converter (keep_io_types=True) produces a type mismatch."""
    g = model.graph
    consumed = {i for n in g.node for i in n.input}
    count = 0
    for out in g.output:
        if out.name not in consumed:
            continue
        internal = out.name + "__internal"
        for n in g.node:
            n.output[:] = [internal if o == out.name else o for o in n.output]
            n.input[:] = [internal if i == out.name else i for i in n.input]
        g.node.append(onnx.helper.make_node("Identity", [internal], [out.name], name=out.name + "__identity"))
        count += 1
    return count


def convert_fp16(fp32_path: Path, fp16_path: Path) -> None:
    """Create an FP16 copy of a model. Inputs and outputs stay FP32 (keep_io_types=True),
    so calibration and evaluation code does not need to care about precision."""
    model = onnx.load(str(fp32_path))
    separate_consumed_outputs(model)
    # Very small weights are clamped to the FP16 range with one warning each. This is normal; hide it.
    warnings.filterwarnings("ignore", category=UserWarning, module="onnxconverter_common")
    model16 = float16.convert_float_to_float16(model, keep_io_types=True)
    save_onnx(model16, fp16_path)
    print(f"FP16 model created: {fp16_path}")
