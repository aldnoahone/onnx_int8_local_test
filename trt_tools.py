"""
TensorRT 引擎分析工具（evaluate.py 的 --inspect / --profile 会用到）。

1. 引擎检查器（Engine Inspector）：列出引擎中每一层实际使用的精度（INT8 / FP16 / FP32 ...）。
   注意：TensorRT 会把多个 ONNX 节点融合成一层，例如 "Conv + Relu" 或 "Conv + Add + Relu"，
   所以引擎的层数通常比 ONNX 节点数少很多。
2. 逐层耗时（IProfiler）：测量每一层花了多少时间，找出最慢的层。

要看到完整的逐层信息，引擎必须以 ProfilingVerbosity.DETAILED 构建（evaluate.py 已默认开启）。
用旧版本脚本构建的缓存引擎只包含层名，需要加 --rebuild 重新构建。
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import tensorrt as trt

# "Format/Datatype" 字段中的关键字 → 精度名称（按顺序匹配，先匹配到的优先）
_PRECISION_KEYS = [
    ("int8", "INT8"), ("fp8", "FP8"), ("int4", "INT4"), ("bf16", "BF16"),
    ("fp16", "FP16"), ("half", "FP16"), ("fp32", "FP32"), ("float", "FP32"),
    ("int32", "INT32"), ("int64", "INT64"), ("bool", "BOOL"),
]
_COMPUTE_KEYWORDS = ("conv", "gemm", "matrixmultiply", "fullyconnected", "myelin", "foreign")


def _precision(fmt: str) -> str:
    fmt = fmt.lower()
    for key, name in _PRECISION_KEYS:
        if key in fmt:
            return name
    return "?"


def _tensor_precisions(tensors) -> list[str]:
    return [_precision(t.get("Format/Datatype", "")) for t in tensors or []]


def _short(name: str, width: int = 70) -> str:
    return name if len(name) <= width else name[: width - 3] + "..."


def inspect_engine(engine: trt.ICudaEngine, context: trt.IExecutionContext,
                   json_path: Path, show_all: bool = False) -> dict[str, str]:
    """打印每层精度的汇总，并把完整信息保存为 JSON。返回 {层名: 输入精度}，供逐层耗时使用。"""
    inspector = engine.create_engine_inspector()
    inspector.execution_context = context
    info = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
    json_path.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    layers = info.get("Layers", [])
    if layers and isinstance(layers[0], str):
        print("[检查器] 这个引擎只记录了层名，没有精度信息。请加 --rebuild 重新构建引擎。")
        return {}

    print("\n" + "=" * 70)
    print(f"引擎检查器：共 {len(layers)} 层（完整信息已保存到 {json_path}）")
    print("=" * 70)

    by_type = defaultdict(Counter)
    layer_prec: dict[str, str] = {}
    not_int8_compute = []
    rows = []
    for layer in layers:
        name = layer.get("Name", "?")
        ltype = layer.get("LayerType", "?")
        ins = _tensor_precisions(layer.get("Inputs"))
        outs = _tensor_precisions(layer.get("Outputs"))
        in_prec = ins[0] if ins else "?"
        layer_prec[name] = in_prec
        by_type[ltype][in_prec] += 1
        rows.append((ltype, "/".join(ins) or "-", "/".join(outs) or "-", name))
        if any(k in ltype.lower() for k in _COMPUTE_KEYWORDS) and in_prec != "INT8":
            not_int8_compute.append((ltype, in_prec, name))

    print("\n按层类型和输入精度统计：")
    precs = sorted({p for c in by_type.values() for p in c})
    print(f"  {'层类型':<25}" + "".join(f"{p:>7}" for p in precs))
    for ltype, cnt in sorted(by_type.items(), key=lambda kv: -sum(kv[1].values())):
        print(f"  {ltype:<28}" + "".join(f"{cnt.get(p, 0):>7}" for p in precs))

    n_reformat = sum(1 for r in rows if "reformat" in r[0].lower())
    if n_reformat:
        print(f"\nReformat 层：{n_reformat} 个。它们负责在不同精度或内存布局之间转换数据，")
        print("  本身不做有用的计算。数量多说明精度切换频繁，会拖慢速度。")

    if "INT8" not in layer_prec.values():
        print("\n这个引擎没有 INT8 层（FP16 / FP32 基准模型属于正常情况）。")
    elif not_int8_compute:
        print(f"\n没有使用 INT8 的计算层（卷积 / 矩阵乘）：{len(not_int8_compute)} 个")
        for ltype, prec, name in not_int8_compute:
            print(f"  [{prec:>5}] {ltype:<22} {_short(name, 60)}")
        print("  量化模型中出现这些层，通常是 ModelOpt 有意保留高精度（如最后的全连接层），")
        print("  或者这一层缺少 Q/DQ 信息而退回了浮点计算。")
    else:
        print("\n所有卷积 / 矩阵乘层都在使用 INT8。")

    if show_all:
        print(f"\n逐层明细（输入精度 → 输出精度）：")
        for ltype, ins, outs, name in rows:
            print(f"  {ltype:<22} {ins:>11} → {outs:<11} {_short(name, 60)}")
    else:
        print("\n（加 --inspect_all 可查看逐层明细）")
    return layer_prec


class LayerProfiler(trt.IProfiler):
    """TensorRT 每执行完一层就回调一次，记录该层耗时。"""

    def __init__(self):
        trt.IProfiler.__init__(self)
        self.total_ms = defaultdict(float)
        self.runs = 0

    def report_layer_time(self, layer_name, ms):
        self.total_ms[layer_name] += ms


def profile_layers(engine: trt.ICudaEngine, context: trt.IExecutionContext,
                   bindings: list[int], layer_prec: dict[str, str],
                   iters: int = 50, top: int = 15) -> None:
    """逐层测量耗时，显示最慢的若干层。"""
    profiler = LayerProfiler()
    for _ in range(5):                      # 热身（不计入统计）
        context.execute_v2(bindings)
    context.profiler = profiler
    for _ in range(iters):
        context.execute_v2(bindings)
    context.profiler = None

    avg = {name: t / iters for name, t in profiler.total_ms.items()}
    total = sum(avg.values())
    print("\n" + "=" * 70)
    print(f"逐层耗时（{iters} 次平均）：所有层合计 {total:.3f} ms")
    print("=" * 70)
    print("注意：逐层测量会在每层之后同步 GPU，合计时间会比正常推理慢，")
    print("      这里看的是各层之间的相对比例，不是绝对延迟。\n")
    print(f"  {'耗时(ms)':>9} {'占比':>6} {'精度':>6}  层名")
    for name, ms in sorted(avg.items(), key=lambda kv: -kv[1])[:top]:
        prec = layer_prec.get(name, "")
        print(f"  {ms:>9.4f} {ms / total * 100:>5.1f}% {prec:>6}  {_short(name, 60)}")

    if layer_prec:
        by_prec = defaultdict(float)
        for name, ms in avg.items():
            by_prec[layer_prec.get(name, "?")] += ms
        print("\n按输入精度汇总耗时：")
        for prec, ms in sorted(by_prec.items(), key=lambda kv: -kv[1]):
            print(f"  {prec:>6}: {ms:.3f} ms（{ms / total * 100:.1f}%）")
