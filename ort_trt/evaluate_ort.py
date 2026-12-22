"""
Evaluate an ONNX model with ONNX Runtime + the TensorRT execution provider (TRT EP).

The ORT counterpart of ../evaluate.py (native TensorRT): same datasets, same metrics, same
results.csv and .preds.npz files, so both ways of running TensorRT can be compared directly.
TensorRT still builds the engine and fuses Q/DQ into INT8 kernels; ORT only manages the session
and runs the few nodes TensorRT cannot handle on the CUDA EP. This is the path a C# program
using the Microsoft.ML.OnnxRuntime.Gpu NuGet package would take.

Run from the repository root:
    uv run python ort_trt/evaluate_ort.py --onnx models/resnet50_bs1.int8.onnx --imagenet ~/datasets/imagenetv2
    uv run python ort_trt/evaluate_ort.py --onnx models/my_model_bs1.int8.onnx --preprocess my_pre.json --okng ~/data/eval

Precision flags (TensorRT EP builds a "weakly typed" engine; precisions must be allowed):
    automatic from the ONNX file: FP32 -> none, FP16 model -> fp16, Q/DQ (INT8) model -> int8 + fp16
    --fp16 / --no_fp16, --int8 / --no_int8 override (e.g. --fp16 on the FP32 model = TensorRT mixed FP16)

Other useful options:
    --ep cuda            same model on ORT's CUDA EP for comparison (Q/DQ is NOT fused: INT8 runs slowly)
    --allow_fallback     run nodes TensorRT cannot handle on the CUDA EP. Default: TensorRT ONLY -
                         no ORT graph optimizations, no other EP; unsupported nodes are an error
    --cuda_graph         CUDA graph capture: lower CPU launch overhead, helps small batches
    --inspect            layer information of the engine ORT built (needs the tensorrt Python package)
    --trt_option K=V     any other TRT EP option, e.g. --trt_option trt_layer_norm_fp32_fallback=true

Results are labeled "<model>.onnx+ort-trt" in results.csv (summarize_results.py shows them next to
the native results); per-image outputs are saved to <model>.ort-trt.preds.npz (compare with the native <model>.preds.npz using compare_outputs.py).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # shared modules in the repository root

import numpy as np  # noqa: E402

from eval_common import add_data_args, check_data_args, evaluate_dataset  # noqa: E402
from ort_trt_common import (EP_NAMES, OrtRunner, model_info, open_with_placement,  # noqa: E402
                            resolve_precision_flags, setup_libraries, tensorrt_version)


def parse_trt_options(items: list[str]) -> dict:
    opts = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--trt_option needs KEY=VALUE, got {item!r}")
        opts[key.strip()] = value.strip()
    return opts


def inspect_ort_engine(cache_dir: Path, json_path: Path, show_all: bool) -> None:
    """Open the engine file(s) ORT cached and show per-layer information with the native inspector."""
    try:
        import tensorrt as trt
        from trt_tools import inspect_engine
    except ImportError as e:
        print(f"[inspector] needs the tensorrt Python package: {e}")
        return
    engines = sorted(cache_dir.glob("*.engine")) if cache_dir else []
    if not engines:
        print("[inspector] no engine file found in the cache directory (is the engine cache disabled?)")
        return
    logger = trt.Logger(trt.Logger.ERROR)
    for i, path in enumerate(engines):
        engine = trt.Runtime(logger).deserialize_cuda_engine(path.read_bytes())
        if engine is None:
            print(f"[inspector] could not open {path.name}")
            continue
        print(f"\n[inspector] TensorRT subgraph {i + 1}/{len(engines)}: {path.name}")
        out = json_path if len(engines) == 1 else json_path.with_suffix(f".{i}.json")
        layer_prec = inspect_engine(engine, engine.create_execution_context(), out, show_all=show_all)
        if not layer_prec:      # ORT built the engine without detailed layer information
            summarize_layer_names(engine)


def summarize_layer_names(engine) -> None:
    """Without detailed information, layer names still show the fusion: TensorRT joins the names
    of fused ONNX nodes with ' + '. A Q or DQ node that appears as its own layer was NOT fused."""
    import json

    import tensorrt as trt
    info = json.loads(engine.create_engine_inspector().get_engine_information(trt.LayerInformationFormat.JSON))
    names = [n if isinstance(n, str) else n.get("Name", "") for n in info.get("Layers", [])]
    fused = [n for n in names if " + " in n]
    lone_qdq = [n for n in names if " + " not in n and ("QuantizeLinear" in n or "DequantizeLinear" in n)
                and not n.startswith("Reformat")]
    print(f"  {len(names)} layers, {len(fused)} of them fused from several ONNX nodes")
    print(f"  stand-alone Q/DQ layers (not fused into a compute layer): {len(lone_qdq)}")
    for n in lone_qdq[:10]:
        print(f"    {n[:110]}")
    print("  (ORT stores no per-layer precision in the engine. For full information use ../evaluate.py --inspect.)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--onnx", type=Path, required=True)
    add_data_args(parser)
    parser.set_defaults(results=Path("results.csv"))
    ort_opts = parser.add_argument_group("ONNX Runtime / TensorRT EP options")
    ort_opts.add_argument("--ep", choices=list(EP_NAMES), default="trt",
                          help="execution provider (default trt; cuda / cpu for comparison)")
    ort_opts.add_argument("--fp16", dest="fp16", action="store_true", default=None, help="allow FP16 (trt_fp16_enable)")
    ort_opts.add_argument("--no_fp16", dest="fp16", action="store_false", help="do not allow FP16")
    ort_opts.add_argument("--int8", dest="int8", action="store_true", default=None, help="allow INT8 (trt_int8_enable)")
    ort_opts.add_argument("--no_int8", dest="int8", action="store_false", help="do not allow INT8")
    ort_opts.add_argument("--allow_fallback", action="store_true",
                          help="let ORT run nodes TensorRT cannot handle on the CUDA EP (default: TensorRT "
                               "only - session creation fails if any node is unsupported, like the native path)")
    ort_opts.add_argument("--strict", action="store_true", help=argparse.SUPPRESS)   # old name; now the default
    ort_opts.add_argument("--cuda_graph", action="store_true", help="enable CUDA graph capture (trt_cuda_graph_enable)")
    ort_opts.add_argument("--opt_level", type=int, default=3, choices=range(6),
                          help="TensorRT builder optimization level 0-5 (default 3; 5 = slowest build, maybe faster engine)")
    ort_opts.add_argument("--graph_opt", choices=["disable", "basic", "extended", "all"], default=None,
                          help="ORT graph optimizations (default: disable for trt, all for cuda/cpu)")
    ort_opts.add_argument("--trt_option", action="append", default=[], metavar="KEY=VALUE",
                          help="extra TRT EP provider option (can be repeated)")
    ort_opts.add_argument("--cache_dir", type=Path, default=Path("trt_cache_ort"),
                          help="engine cache root (one sub-folder per model content + options)")
    ort_opts.add_argument("--rebuild", action="store_true", help="delete this model's cached engine and rebuild")
    ort_opts.add_argument("--verbose", action="store_true", help="show ORT / TensorRT warnings and info")
    parser.add_argument("--inspect", action="store_true", help="layer information of the engine ORT built")
    parser.add_argument("--inspect_all", action="store_true", help="like --inspect, plus a per-layer listing")
    parser.add_argument("--profile", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no_tf32", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--no_eval", action="store_true", help="only measure latency, no images needed")
    args = parser.parse_args()
    check_data_args(parser, args)
    if args.no_tf32:
        print("Note: --no_tf32 is not available through the TensorRT EP (no such provider option); ignored.")
    if args.profile:
        print("Note: per-layer timing is not available through ORT (it sees one fused TensorRT node). "
              "Use ../evaluate.py --profile for that.")

    lib = setup_libraries(verbose=args.verbose) if args.ep != "cpu" else {"trt_dirs": []}
    info = model_info(args.onnx)
    import onnxruntime as ort
    print(f"ONNX Runtime {ort.__version__}, TensorRT libraries {tensorrt_version()}, EP: {EP_NAMES[args.ep]}")
    if args.ep == "trt" and not lib["trt_dirs"]:
        print("Warning: no TensorRT pip package found (tensorrt-cu13-libs); relying on the system library path.")

    fp16, int8 = resolve_precision_flags(info, args.fp16, args.int8)
    kind = "Q/DQ (quantized)" if info["qdq"] else "FP16" if info["fp16"] else "FP32"
    if info["fp8"]:
        kind += ", FP8"
    print(f"Model: {args.onnx.name}  [{kind}, {info['nodes']} nodes, {info['qdq_nodes']} Q/DQ nodes]")
    if args.ep == "trt":
        print(f"TensorRT EP flags: fp16={fp16}, int8={int8}"
              + ("   (Q/DQ model: explicit quantization, scales come from the ONNX file)" if info["qdq"] else ""))
        if info["fp8"]:
            print("Note: FP8 Q/DQ through the TRT EP depends on the ORT build; if it fails use ../evaluate.py.")
    elif info["qdq"]:
        print(f"Note: on the {args.ep.upper()} EP Q/DQ nodes are executed one by one (no INT8 fusion) - "
              "expect INT8 to be slower than FP16 here.")

    sess, cache_dir, all_trt = open_with_placement(
        args.onnx, ep=args.ep, fp16=fp16, int8=int8, cache_root=args.cache_dir if args.ep == "trt" else None,
        rebuild=args.rebuild, strict=not args.allow_fallback, cuda_graph=args.cuda_graph, opt_level=args.opt_level,
        graph_opt=args.graph_opt, extra_trt_options=parse_trt_options(args.trt_option),
        detailed_build_log=args.verbose, log_level=1 if args.verbose else 3)
    if cache_dir:
        print(f"Engine cache: {cache_dir}")
    runner = OrtRunner(sess, device="cpu" if args.ep == "cpu" else "cuda", cuda_graph=args.cuda_graph)
    bs = runner.batch_size

    if (args.inspect or args.inspect_all) and args.ep == "trt":
        try:
            inspect_ort_engine(cache_dir, args.onnx.with_suffix(".ort-trt.layers.json"), args.inspect_all)
        except Exception as e:
            print(f"[inspector] error: {e}")

    print("\nMeasuring latency...")
    gpu_ms = runner.measure_latency()
    if args.no_eval:
        print(f"Mean {gpu_ms.mean():.3f} ms / batch, median {np.median(gpu_ms):.3f} ms, "
              f"P99 {np.percentile(gpu_ms, 99):.3f} ms (batch={bs})")
        return

    tag = f"ort-{args.ep}"
    auto_fp16, auto_int8 = resolve_precision_flags(info, None, None)
    if args.ep == "trt" and (fp16, int8) != (auto_fp16, auto_int8):
        tag += ("-fp16" if fp16 and not auto_fp16 else "-noFP16" if auto_fp16 and not fp16 else "") + \
               ("-int8" if int8 and not auto_int8 else "-noINT8" if auto_int8 and not int8 else "")
    if args.cuda_graph:
        tag += "-cudagraph"
    note = ("tensors on the GPU, incl. ORT overhead" if args.ep != "cpu" else "CPU")
    if args.ep == "trt" and all_trt is False:
        print("Note: part of the model ran outside TensorRT (see 'Node placement' above).")
    # results.csv label carries all flags; the .preds.npz name only the EP (used by the pipeline scripts)
    evaluate_dataset(runner, args, gpu_ms, f"{args.onnx.name}+{tag}",
                     args.onnx.with_suffix(f".ort-{args.ep}.preds.npz"),
                     runner_name=f"ONNX Runtime {EP_NAMES[args.ep]}", latency_note=note)


if __name__ == "__main__":
    main()
