"""
查看 ONNX 模型的结构，特别是 ModelOpt 量化后插入了哪些 Q/DQ 节点。

可以回答这些问题：
  - 模型里有哪些算子、各有多少个？量化前后有什么变化？
  - 哪些算子被量化了（输入来自 DequantizeLinear），哪些计算层保留了高精度？
  - Q/DQ 的尺度（scale）是什么数据类型？输入输出是什么类型？

用法（可以一次传入多个模型进行对比）:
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
        dtype_name(inits[n.input[1]].data_type) if n.input[1] in inits else "（非常量）"
        for n in nodes if n.op_type == "DequantizeLinear"
    )
    opset = [o.version for o in model.opset_import if o.domain in ("", "ai.onnx")]

    print("=" * 64)
    print(f"{path.name}   {path.stat().st_size / 2**20:.1f} MB   opset {opset[0] if opset else '?'}")
    print("=" * 64)
    print("输入：", ", ".join(f"{i.name} {dtype_name(i.type.tensor_type.elem_type)}" for i in g.input))
    print("输出：", ", ".join(f"{o.name} {dtype_name(o.type.tensor_type.elem_type)}" for o in g.output))
    print(f"\n节点总数 {len(nodes)}，算子统计：")
    for op, c in ops.most_common():
        print(f"  {op:<22}{c:>5}")

    n_q = ops.get("QuantizeLinear", 0)
    if not n_q and not ops.get("DequantizeLinear", 0):
        print("\n没有 Q/DQ 节点：这是未量化的模型。")
        return

    print(f"\nQ/DQ 节点：QuantizeLinear {n_q} 个，DequantizeLinear {ops.get('DequantizeLinear', 0)} 个")
    print("DequantizeLinear 的 scale 类型：", dict(scale_types))

    # 权重有两种存法：浮点权重 + Q→DQ（构建引擎时才转成 INT8），或直接存 INT8 权重 + DQ
    q_on_float_w = [n for n in nodes if n.op_type == "QuantizeLinear" and n.input[0] in inits]
    dq_on_int8_w = [n for n in nodes if n.op_type == "DequantizeLinear" and n.input[0] in inits
                    and inits[n.input[0]].data_type == onnx.TensorProto.INT8]
    n_act = n_q - len(q_on_float_w)
    print(f"  其中 激活值的 Q/DQ 约 {n_act} 对；权重的 Q/DQ：", end="")
    if q_on_float_w:
        w_type = dtype_name(inits[q_on_float_w[0].input[0]].data_type)
        print(f"{len(q_on_float_w)} 对，权重以 {w_type} 存储，构建 TensorRT 引擎时才转换成 INT8")
        print("  （所以文件大小接近浮点模型；INT8 的省空间效果体现在引擎里，而不是 ONNX 文件里）")
    elif dq_on_int8_w:
        print(f"{len(dq_on_int8_w)} 个，权重已经以 INT8 存储在 ONNX 文件中")
    else:
        print("未检测到")
    print("\n被量化的算子（至少一个输入来自 DequantizeLinear）：")
    for op, c in quantized.most_common():
        print(f"  {op:<22}{c:>5} / {ops[op]}")
    if high_prec:
        print(f"\n保留高精度的计算层（Conv / MatMul / Gemm 中没有 Q/DQ 的）：{len(high_prec)} 个")
        for n in high_prec[:20]:
            print(f"  {n.op_type:<10} {n.name}")
    else:
        print("\n所有 Conv / MatMul / Gemm 都已量化。")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("models", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.models:
        inspect(path)
        print()


if __name__ == "__main__":
    main()
