"""
TensorRT engine analysis tools (used by evaluate.py --inspect / --profile).

1. Engine Inspector: lists the precision actually used by every layer of the engine
   (INT8 / FP16 / FP32 ...).
   Note: TensorRT fuses several ONNX nodes into one layer, e.g. "Conv + Relu" or
   "Conv + Add + Relu", so an engine usually has far fewer layers than the ONNX model has nodes.
2. Per-layer timing (IProfiler): measures how long each layer takes and finds the slowest ones.

Full per-layer information requires an engine built with ProfilingVerbosity.DETAILED
(evaluate.py enables it). Engines cached by older versions of the script only contain
layer names - rebuild them with --rebuild.
"""

import json
from collections import Counter, defaultdict
from pathlib import Path

import tensorrt as trt

# Keyword in the "Format/Datatype" field -> precision name (checked in order, first match wins)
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
    """Print a summary of per-layer precisions and save the full information as JSON.
    Returns {layer name: input precision}, used by the per-layer timing."""
    inspector = engine.create_engine_inspector()
    inspector.execution_context = context
    info = json.loads(inspector.get_engine_information(trt.LayerInformationFormat.JSON))
    json_path.write_text(json.dumps(info, indent=2), encoding="utf-8")

    layers = info.get("Layers", [])
    if layers and isinstance(layers[0], str):
        print("[inspector] This engine only contains layer names, no precision information. "
              "Rebuild it with --rebuild.")
        return {}

    print("\n" + "=" * 70)
    print(f"Engine inspector: {len(layers)} layers (full information saved to {json_path})")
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

    print("\nLayer count by layer type and input precision:")
    precs = sorted({p for c in by_type.values() for p in c})
    print(f"  {'Layer type':<28}" + "".join(f"{p:>7}" for p in precs))
    for ltype, cnt in sorted(by_type.items(), key=lambda kv: -sum(kv[1].values())):
        print(f"  {ltype:<28}" + "".join(f"{cnt.get(p, 0):>7}" for p in precs))

    n_reformat = sum(1 for r in rows if "reformat" in r[0].lower())
    if n_reformat:
        print(f"\nReformat layers: {n_reformat}. They convert data between precisions or memory layouts")
        print("  and do no useful computation. Many of them mean frequent precision switches, which costs time.")

    if "INT8" not in layer_prec.values():
        print("\nThis engine has no INT8 layers (expected for an FP16 / FP32 baseline).")
    elif not_int8_compute:
        print(f"\nCompute layers (convolution / matrix multiply) NOT running in INT8: {len(not_int8_compute)}")
        for ltype, prec, name in not_int8_compute:
            print(f"  [{prec:>5}] {ltype:<22} {_short(name, 60)}")
        print("  In a quantized model these are usually layers that ModelOpt deliberately kept in high")
        print("  precision (e.g. the final fully connected layer), or layers that fell back to floating")
        print("  point because Q/DQ information was missing.")
    else:
        print("\nAll convolution / matrix multiply layers run in INT8.")

    if show_all:
        print("\nPer-layer listing (input precision -> output precision):")
        for ltype, ins, outs, name in rows:
            print(f"  {ltype:<22} {ins:>11} -> {outs:<11} {_short(name, 60)}")
    else:
        print("\n(add --inspect_all for a per-layer listing)")
    return layer_prec


class LayerProfiler(trt.IProfiler):
    """TensorRT calls report_layer_time after each layer; we accumulate the times."""

    def __init__(self):
        trt.IProfiler.__init__(self)
        self.total_ms = defaultdict(float)

    def report_layer_time(self, layer_name, ms):
        self.total_ms[layer_name] += ms


def profile_layers(engine: trt.ICudaEngine, context: trt.IExecutionContext,
                   bindings: list[int], layer_prec: dict[str, str],
                   iters: int = 50, top: int = 15) -> None:
    """Measure the time of every layer and show the slowest ones."""
    profiler = LayerProfiler()
    for _ in range(5):                      # warm-up (not counted)
        context.execute_v2(bindings)
    context.profiler = profiler
    for _ in range(iters):
        context.execute_v2(bindings)
    context.profiler = None

    avg = {name: t / iters for name, t in profiler.total_ms.items()}
    total = sum(avg.values())
    print("\n" + "=" * 70)
    print(f"Per-layer timing (average of {iters} runs): sum over all layers {total:.3f} ms")
    print("=" * 70)
    print("Note: per-layer timing synchronizes the GPU after every layer, so the sum is higher than")
    print("      normal inference latency. Look at the relative share of each layer, not absolute values.\n")
    print(f"  {'time(ms)':>9} {'share':>6} {'prec':>6}  layer")
    for name, ms in sorted(avg.items(), key=lambda kv: -kv[1])[:top]:
        prec = layer_prec.get(name, "")
        print(f"  {ms:>9.4f} {ms / total * 100:>5.1f}% {prec:>6}  {_short(name, 60)}")

    if layer_prec:
        by_prec = defaultdict(float)
        for name, ms in avg.items():
            by_prec[layer_prec.get(name, "?")] += ms
        print("\nTime by input precision:")
        for prec, ms in sorted(by_prec.items(), key=lambda kv: -kv[1]):
            print(f"  {prec:>6}: {ms:.3f} ms ({ms / total * 100:.1f}%)")
