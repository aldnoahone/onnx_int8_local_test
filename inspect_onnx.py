"""
Inspect the structure of an ONNX model, in particular the Q/DQ nodes inserted by ModelOpt.

Answers questions such as:
  - Which operators does the model contain, and how many? What changed after quantization?
  - Which operators are quantized (an input comes from DequantizeLinear), and which compute
    layers stayed in high precision?
  - What data type are the Q/DQ scales? What types are the inputs and outputs?

Usage (pass several models to compare them):
    uv run python inspect_onnx.py models/resnet50.onnx models/resnet50.int8.onnx
"""

import argparse
from collections import Counter
from pathlib import Path

import onnx

COMPUTE_OPS = {"Conv", "ConvTranspose", "MatMul", "Gemm"}


def dtype_name(elem_type: int) -> str:
    return onnx.TensorProto.DataType.Name(elem_type)


def inspect(path: Path) -> None:
    model = onnx.load(str(path))
    g = model.graph
    nodes = list(g.node)
    inits = {i.name: i for i in g.initializer}
    producer = {o: n for n in nodes for o in n.output}

    def fed_by_dq(n) -> bool:
        return any(i in producer and producer[i].op_type == "DequantizeLinear" for i in n.input)

    ops = Counter(n.op_type for n in nodes)
    quantized = Counter(n.op_type for n in nodes
                        if n.op_type not in ("QuantizeLinear", "DequantizeLinear") and fed_by_dq(n))
    high_prec = [n for n in nodes if n.op_type in COMPUTE_OPS and not fed_by_dq(n)]
    scale_types = Counter(
        dtype_name(inits[n.input[1]].data_type) if n.input[1] in inits else "(not a constant)"
        for n in nodes if n.op_type == "DequantizeLinear"
    )
    opset = [o.version for o in model.opset_import if o.domain in ("", "ai.onnx")]

    print("=" * 64)
    print(f"{path.name}   {path.stat().st_size / 2**20:.1f} MB   opset {opset[0] if opset else '?'}")
    print("=" * 64)
    print("Inputs: ", ", ".join(f"{i.name} {dtype_name(i.type.tensor_type.elem_type)}" for i in g.input))
    print("Outputs:", ", ".join(f"{o.name} {dtype_name(o.type.tensor_type.elem_type)}" for o in g.output))
    print(f"\n{len(nodes)} nodes in total. Operator counts:")
    for op, c in ops.most_common():
        print(f"  {op:<22}{c:>5}")

    n_q = ops.get("QuantizeLinear", 0)
    if not n_q and not ops.get("DequantizeLinear", 0):
        print("\nNo Q/DQ nodes: this model is not quantized.")
        return

    print(f"\nQ/DQ nodes: {n_q} QuantizeLinear, {ops.get('DequantizeLinear', 0)} DequantizeLinear")
    print("DequantizeLinear scale types:", dict(scale_types))

    # Weights can be stored in two ways: float weights + Q->DQ (converted to INT8 when the
    # TensorRT engine is built), or INT8 weights + DQ.
    q_on_float_w = [n for n in nodes if n.op_type == "QuantizeLinear" and n.input[0] in inits]
    dq_on_int8_w = [n for n in nodes if n.op_type == "DequantizeLinear" and n.input[0] in inits
                    and inits[n.input[0]].data_type == onnx.TensorProto.INT8]
    n_act = n_q - len(q_on_float_w)
    print(f"  about {n_act} Q/DQ pairs on activations; weight Q/DQ: ", end="")
    if q_on_float_w:
        w_type = dtype_name(inits[q_on_float_w[0].input[0]].data_type)
        print(f"{len(q_on_float_w)} pairs - weights are stored as {w_type} and converted to INT8 "
              "when the TensorRT engine is built")
        print("  (so the file is about as large as the float model; the INT8 size saving shows up in the")
        print("   engine, not in the ONNX file)")
    elif dq_on_int8_w:
        print(f"{len(dq_on_int8_w)} - weights are already stored as INT8 in the ONNX file")
    else:
        print("none detected")
    print("\nQuantized operators (at least one input comes from DequantizeLinear):")
    for op, c in quantized.most_common():
        print(f"  {op:<22}{c:>5} / {ops[op]}")
    if high_prec:
        print(f"\nCompute layers kept in high precision (Conv / MatMul / Gemm without Q/DQ): {len(high_prec)}")
        for n in high_prec[:20]:
            print(f"  {n.op_type:<10} {n.name}")
    else:
        print("\nAll Conv / MatMul / Gemm nodes are quantized.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.models:
        inspect(path)
        print()


if __name__ == "__main__":
    main()
