# ONNX Runtime + TensorRT execution provider

The same evaluation as the main folder, but run through **ONNX Runtime's TensorRT execution
provider (TRT EP)** instead of the native TensorRT Python API. TensorRT still builds the engine
and fuses Q/DQ into real INT8 kernels; ONNX Runtime manages the session. This is the path a C#
program using the `Microsoft.ML.OnnxRuntime.Gpu` NuGet package takes, so these scripts let you
check speed and accuracy of that path before writing C# code.

| | ORT CUDA EP | ORT TensorRT EP (this folder) | native TensorRT (`../evaluate.py`) |
|---|---|---|---|
| Q/DQ fusion into INT8 kernels | no (Q, DQ, FP Conv run one by one: INT8 is slow) | yes, by TensorRT | yes |
| Unsupported operators | - | error (default), or CUDA EP with `--allow_fallback` | build fails |
| Network typing | - | weakly typed (precisions allowed by flags) | strongly typed |
| C# | official NuGet | official NuGet, same options | no official API |

## Files

| File | Purpose |
|---|---|
| `check_ort_trt.py` | Step-by-step diagnosis of the TRT EP: libraries, versions, two tiny test models, optionally your model. **Run this first.** |
| `evaluate_ort.py` | Counterpart of `../evaluate.py`: same datasets (`--imagenet`, `--okng`, `--images`), metrics, `results.csv`, `.preds.npz` |
| `ort_trt_common.py` | Library loading, session creation, node placement report, runner |
| `run_pipeline_ort.sh` | `../run_pipeline.sh` (timm models) with evaluation on the TRT EP; step 5b compares with native TensorRT |
| `run_pipeline_onnx_ort.sh` | `../run_pipeline_onnx.sh` (your own ONNX model) with evaluation on the TRT EP; step 5b compares with native TensorRT |

The evaluation loop itself is shared with the native script (`../eval_common.py`), so both compute
exactly the same metrics. Run everything **from the repository root**.

## 1. Check that the TRT EP works

```bash
uv run python ort_trt/check_ort_trt.py
uv run python ort_trt/check_ort_trt.py --onnx models/resnet50_bs1.int8.onnx    # also your model
```

It prints the ONNX Runtime and CUDA versions, the GPU and driver, which TensorRT/CUDA/cuDNN libraries
the TRT EP needs and whether each one is loaded, then builds and runs a tiny FP32 model and a tiny
Q/DQ model on TensorRT only. On failure it shows the full ONNX Runtime log and the most likely cause.

Two things these scripts do that plain ORT code usually does not, and which explain most TRT EP errors:

1. **They load the TensorRT libraries.** `ort.preload_dlls()` loads only CUDA and cuDNN. The TRT EP
   of onnxruntime-gpu 1.30 (CUDA 13 build) needs `libnvinfer.so.10` / `nvinfer_10.dll` (TensorRT **10**)
   and the ONNX parser; the scripts load them from the `tensorrt-cu13-libs` pip package (already a
   dependency in `pyproject.toml`), so no `PATH` / `LD_LIBRARY_PATH` changes are needed.
2. **They turn off ORT's silent fallback.** When the TRT EP fails, ORT's Python API prints the real error,
   silently retries on the CPU and then raises an unrelated error - or succeeds and runs everything
   on the CPU. The scripts create sessions with `enable_fallback=0`, so you see the real error.

## 2. Evaluate one model

```bash
# classification (timm model preprocessing)
uv run python ort_trt/evaluate_ort.py --onnx models/resnet50_bs1.int8.onnx --imagenet ~/datasets/imagenetv2

# your own model, OK/NG folders
uv run python ort_trt/evaluate_ort.py --onnx models/my_model_bs1.int8.onnx --preprocess my_pre.json \
    --okng ~/data/eval --threshold 0.5
```

All options of `../evaluate.py` for data and metrics work the same way. Additional options:

| Option | Meaning |
|---|---|
| `--ep trt\|cuda\|cpu` | execution provider (default `trt`). `--ep cuda` shows how slow unfused Q/DQ is |
| `--fp16` / `--no_fp16`, `--int8` / `--no_int8` | override the automatic precision flags (see below) |
| `--allow_fallback` | let ORT run nodes TensorRT cannot handle on the CUDA EP (default: TensorRT only, error instead) |
| `--cuda_graph` | CUDA graph capture: lower CPU launch overhead, helps small batches |
| `--opt_level 0-5` | TensorRT builder optimization level (default 3) |
| `--graph_opt` | ORT graph optimizations (default `disable` for trt: TensorRT receives exactly the ONNX graph) |
| `--trt_option KEY=VALUE` | any other TRT EP option, e.g. `--trt_option trt_layer_norm_fp32_fallback=true` |
| `--inspect` | open the engine ORT built with the native inspector (`tensorrt` Python package needed) |
| `--cache_dir`, `--rebuild` | engine cache root (default `trt_cache_ort/`), delete and rebuild this model's engine |
| `--verbose` | ORT / TensorRT warnings and the detailed build log |

### Precision flags

The TRT EP builds a *weakly typed* engine: each precision must be **allowed** with a flag, and TensorRT
then picks the fastest allowed kernel per layer. The flags are chosen automatically from the ONNX file:

| ONNX file | Flags | Meaning |
|---|---|---|
| FP32 (`model.onnx`) | none | FP32 (TensorRT may use TF32 Tensor Cores, as in the native path) |
| FP16 (`model.fp16.onnx`) | `trt_fp16_enable` | FP16 |
| Q/DQ (`model.int8.onnx` from ModelOpt) | `trt_int8_enable` + `trt_fp16_enable` | INT8 where Q/DQ says so, FP16 elsewhere (ModelOpt keeps those parts in FP16). Explicit quantization: the scales come from the ONNX file, no calibration table |

`--fp16` on the FP32 model gives TensorRT's mixed FP16 (labelled `ort-trt-fp16` in the results).
Because the native script builds *strongly typed* engines, tiny accuracy differences between the two
paths are possible; step 5b of the pipeline (below) measures them.

### Node placement

Before evaluating, one profiled run shows where each part of the model runs:

```
Node placement (from one profiled run; the ONNX file has 233 nodes):
  TensorRT EP : 1 TensorRT subgraph(s)
  -> the whole model runs inside TensorRT (Q/DQ fusion as in the native path)
```

**By default the scripts run the model in TensorRT only**, with the same guarantee as the native path:
only the TensorRT EP is registered, ORT's automatic CPU fallback is disabled, ORT graph optimizations
are off (TensorRT receives exactly the ONNX graph), no operator type is excluded and no subgraph is too
small for TensorRT. If any node is not supported, session creation fails with the node's name - just
like a failing native build. The only remaining build difference to the native path is weak vs strong
typing (ORT 1.30 has no strongly typed option); image preprocessing is the same Python code for both.

With `--allow_fallback`, unsupported nodes run on the CUDA EP and appear as `CUDA EP: n node(s)`; the
graph is split into several TensorRT subgraphs, Q/DQ around those nodes is not fused, and each split
adds copies - the usual reason why INT8 through ORT is slower than native TensorRT.

### Latency

Measured with input and outputs already on the GPU (I/O binding), like the native measurement, but
including ONNX Runtime's small per-run overhead (typically some tens of microseconds; it matters only
for very fast models - try `--cuda_graph`).

### Engine cache

The first run of each model builds the TensorRT engine (seconds to minutes); later runs load it from
`trt_cache_ort/<model>-<hash>/`. The hash covers the ONNX content (including external weights), the
precision flags and options, and the ORT and TensorRT versions, so a re-quantized model never picks up
a stale engine. Engines depend on the GPU, the TensorRT version and the OS: an engine built in WSL
cannot be used by a Windows C# program - let the C# program build its own cache on first start.

## 3. Whole pipeline

Same arguments and environment variables as the native pipelines:

```bash
# timm model: export, calibrate, quantize, then evaluate FP32 / FP16 / INT8 on the TRT EP
./ort_trt/run_pipeline_ort.sh resnet50 1 ~/datasets/imagenetv2 500 500

# your own model (here OK/NG)
MODE=okng THRESHOLD=0.5 ./ort_trt/run_pipeline_onnx_ort.sh my_model.onnx 1 my_pre.json ~/data/calib ~/data/eval 500 500
```

Extra environment variables: `ORT_EP=trt|cuda|cpu`, `ALLOW_FALLBACK=1`, `CUDA_GRAPH=1`, and `SKIP_PREP=1`.

To compare with native TensorRT, run the native pipeline first and then this one with `SKIP_PREP=1`:
see the next section.

## 4. Step 5b: native TensorRT vs ORT TensorRT EP (the key check)

This check answers the question that decides the C# deployment: **does the ORT path (the one C# uses)
give the same results as native TensorRT?** It compares the outputs of the two runtimes for the same
ONNX file, image by image. Run it for every model before deploying.

### How to run it

Run the native pipeline first, then the ORT pipeline with `SKIP_PREP=1` and **the same arguments**.
`SKIP_PREP=1` reuses the same ONNX files and calibration list, and with the same arguments both runs
evaluate exactly the same images (same `--max_images`, seed and excluded calibration images).
Step 5b then runs automatically for FP32, FP16 and INT8:

```bash
# timm model (classification)
./run_pipeline.sh resnet50 1 ~/datasets/imagenetv2 500 500
SKIP_PREP=1 ./ort_trt/run_pipeline_ort.sh resnet50 1 ~/datasets/imagenetv2 500 500

# your own OK/NG model: also give THRESHOLD, so step 5b counts OK/NG decisions that change
MODE=okng THRESHOLD=0.5 ./run_pipeline_onnx.sh my_model.onnx 1 my_pre.json ~/data/calib ~/data/eval 500 500
MODE=okng THRESHOLD=0.5 SKIP_PREP=1 ./ort_trt/run_pipeline_onnx_ort.sh my_model.onnx 1 my_pre.json ~/data/calib ~/data/eval 500 500
```

The same comparison by hand, for one model (both `.preds.npz` files must come from the same images):

| Runtime | Per-image outputs |
|---|---|
| native (`evaluate.py`) | `models/<name>_bs<N>.int8.preds.npz` |
| ORT TensorRT EP (`ort_trt/evaluate_ort.py`) | `models/<name>_bs<N>.int8.ort-trt.preds.npz` |

```bash
# any model: raw outputs (maps, scores, logits ...); --threshold counts OK/NG decisions that change
uv run python compare_outputs.py models/my_model_bs1.int8.preds.npz models/my_model_bs1.int8.ort-trt.preds.npz --threshold 0.5
# classification: top-1 agreement, McNemar test, logit cosine
uv run python compare_preds.py models/resnet50_bs1.int8.preds.npz models/resnet50_bs1.int8.ort-trt.preds.npz --show 5
```

### Example output (illustrative layout, not measured numbers)

OK/NG model, INT8, `compare_outputs.py ... --threshold 0.5`:

```
A = my_model_bs1.int8               <- native TensorRT
B = my_model_bs1.int8.ort-trt       <- ONNX Runtime TensorRT EP
Images: 500
------------------------------------------------------------------------
Output 'anomaly_map'   shape per image (1, 256, 256)   value range in A [0, 3.2]
  cosine similarity   mean 0.999998  min 0.999990  max 1.000000
  relative error      mean 4.1e-04  min 1.2e-04  max 1.9e-03
  ...
Output 'score'   shape per image (1,)   value range in A [0.12, 2.87]
  relative error      mean 3.0e-04  ...
  correlation         0.999999
  decisions flipped at threshold 0.5: 0 of 500
```

Classification model, INT8, `compare_preds.py`:

```
Top-1 accuracy      A  79.60%    B  79.60%    diff +0.00%
Top-1 agreement     99.80% (1 images differ)
McNemar test p-value: 1.000
Logit cosine similarity          mean 0.99999, min 0.99962
```

### How to read it

Both runtimes run the model in TensorRT (by default the ORT scripts allow nothing else), so the
results should be practically identical. Judge them in this order:

| Check | Expected | Meaning if not |
|---|---|---|
| **Decisions**: `decisions flipped` (OK/NG) or `Top-1 agreement` (classification) | 0 flips / ~100% agreement. A flipped image is usually one whose score lies right at the threshold (`compare_outputs` lists those) | a real difference that affects production |
| **Size compared with quantization**: native-vs-ORT difference vs. the FP32-vs-INT8 difference from step 5 | **much smaller** (typically by an order of magnitude or more) | the runtime changes the model more than quantization does: investigate |
| **Cosine / relative error**, per precision | FP32: essentially identical. FP16 / INT8: tiny differences are normal | see below |

Why small differences are normal: the native script builds a *strongly typed* engine, the TRT EP a
*weakly typed* one (ORT 1.30 has no strongly typed option), and TensorRT picks kernels by timing
measurements during each build, so two builds can choose different kernels with slightly different
rounding. Even two native builds of the same file can differ slightly.

If the difference is clearly too large:

1. Compare **FP32** first (native vs ORT). If FP32 already differs, the problem is not precision:
   check that both runs used the same ONNX file (`SKIP_PREP=1`) and delete stale engines
   (`--rebuild` in both scripts).
2. FP32 matches but FP16 / INT8 differ: compare the per-layer precisions with `../evaluate.py --inspect`
   and `ort_trt/evaluate_ort.py --inspect`. With weak typing TensorRT may run some layers in another
   precision than the strongly typed engine. For transformer models try
   `--trt_option trt_layer_norm_fp32_fallback=true`.
3. Look at the images with the largest error (`--worst`): are they a special case (very dark, saturated,
   a specific defect type)?

## 5. The same settings in C#

The provider options are the same strings in every language. With `Microsoft.ML.OnnxRuntime.Gpu`:

```csharp
using Microsoft.ML.OnnxRuntime;

var trt = new OrtTensorRTProviderOptions();
trt.UpdateOptions(new Dictionary<string, string>
{
    ["device_id"] = "0",
    ["trt_fp16_enable"] = "1",
    ["trt_int8_enable"] = "1",                    // Q/DQ model
    ["trt_engine_cache_enable"] = "1",
    ["trt_engine_cache_path"] = @"C:\inspection\trt_cache",
    ["trt_timing_cache_enable"] = "1",
    ["trt_op_types_to_exclude"] = "",
});
using var options = SessionOptions.MakeSessionOptionWithTensorrtProvider(trt);
options.GraphOptimizationLevel = GraphOptimizationLevel.ORT_DISABLE_ALL;   // TensorRT gets the original graph
options.AddSessionConfigEntry("session.disable_cpu_ep_fallback", "1");     // TensorRT only: unsupported node = error
// (to allow fallback instead: options.AppendExecutionProvider_CUDA(0); and drop the line above)
using var session = new InferenceSession(@"C:\inspection\model.int8.onnx", options);
```

On Windows there is no Python to load the libraries: the TensorRT 10 DLLs (`nvinfer_10.dll`,
`nvinfer_plugin_10.dll`, `nvonnxparser_10.dll`, `nvinfer_builder_resource_10.dll`), cuDNN 9 and the
CUDA 13 runtime DLLs must be next to the .exe or on `PATH`. `../check_trt_deps.py` lists what is missing.
Run one warm-up inference at program start: the first run builds or loads the engine.

## Troubleshooting

| Message | Cause / fix |
|---|---|
| `libnvinfer.so.10: cannot open shared object file` / `nvinfer_10.dll` not found | TensorRT 10 libraries not installed or wrong major version: `uv sync` (pyproject pins `tensorrt-cu13==10.*`) |
| `Please install TensorRT libraries as mentioned in the GPU requirements page` | the same; the line before it in the ORT log names the missing file |
| `CUDA driver version is insufficient` | update the **Windows** NVIDIA driver (WSL uses it); CUDA 13 needs 580 or newer |
| `TensorrtExecutionProvider` missing from the available providers | CPU package `onnxruntime` installed next to `onnxruntime-gpu`: uninstall `onnxruntime` |
| Engine deserialization error | engine cache from another TensorRT version: delete `trt_cache_ort/` or use `--rebuild` |
| Works, but INT8 is not faster | with `--allow_fallback`: look at the node placement (nodes on the CUDA EP split the graph); compare with `../evaluate.py --inspect` |

If `check_ort_trt.py` cannot explain an error, its complete output is the most useful thing to share.
