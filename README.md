# onnx-ptq-local

Reproduce NVIDIA Model Optimizer's `examples/onnx_ptq` workflow **without Docker**,
on Windows or WSL / Linux with CUDA 13 and an RTX GPU:

**export ONNX → create calibration data → ModelOpt INT8 quantization → strongly typed TensorRT evaluation**

The default model is timm's `resnet50`. For other timm classification models
(e.g. `vit_base_patch16_224`), add `--model <name>` to every step.

## Files

| File | Purpose | Official counterpart |
|---|---|---|
| `pyproject.toml` | uv environment (CUDA 13 ONNX Runtime, cupy, TensorRT 10) | `requirements.txt` |
| `common.py` | Shared preprocessing (timm config, or a JSON file for your own model) and dataset loading | — |
| `onnx_utils.py` | Shared ONNX helpers: saving (with > 2 GB support) and FP16 conversion | — |
| `prepare_onnx.py` | **Your own model**: fix dynamic shapes of an existing ONNX file, create the FP16 baseline | — |
| `preprocess_example.json` | Template describing your model's preprocessing | — |
| `export_onnx.py` | Export the FP32 ONNX model, optionally an FP16 baseline | `download_example_onnx.py` |
| `prep_calib.py` | Create `calib.npy` from a local image folder | `image_prep.py` |
| `quantize.py` | INT8 / FP8 quantization with ModelOpt | `python -m modelopt.onnx.quantization` |
| `evaluate.py` | Build a strongly typed TensorRT engine; top-1/top-5 accuracy and latency | `evaluate.py` |
| `eval_common.py` | Evaluation loop, metrics, `results.csv` and `.preds.npz`, shared by `evaluate.py` and `ort_trt/evaluate_ort.py` | — |
| `trt_tools.py` | Engine inspector (per-layer precision) and per-layer timing, used by `evaluate.py` | — |
| `inspect_onnx.py` | ONNX structure: operator counts, which layers are quantized, Q/DQ scale types | — |
| `okng_metrics.py` | OK/NG metrics: accuracy at a threshold, escapes, overkill, AUROC, suggested thresholds | — |
| `compare_preds.py` | Classification: compare two models image by image; is the accuracy difference significant? | — |
| `compare_outputs.py` | Any model: how far do the raw outputs (maps, scores, boxes ...) drift between two precisions? | — |
| `summarize_results.py` | Table of FP32 / FP16 / INT8 / FP8 results from `results.csv`, with speed-up and accuracy change | — |
| `run_pipeline.sh` | Linux / WSL: run all steps for one model and batch size; evaluates FP32, FP16, INT8 (optionally FP8) | — |
| `run_pipeline_onnx.sh` | Linux / WSL: the same pipeline for your own ONNX model | — |
| `check_trt_deps.py` | Windows only: which TensorRT major version ONNX Runtime's TensorRT EP needs | — |
| `make_folds.py` | Leave-one-sample-out folds as ready-made dataset folders (for training programs that only take a folder) | — |
| `check_preprocess.py` | Check that a preprocessing JSON reproduces your training preprocessing exactly | — |
| [`ort_trt/`](ort_trt/README.md) | **The same evaluation on ONNX Runtime + TensorRT execution provider** (the path a C# program takes), with a diagnosis script for TRT EP errors | — |

## Requirements

- NVIDIA GPU and driver (`nvidia-smi` shows CUDA Version ≥ 13.0)
- CUDA Toolkit 13.x (needed by cupy in `evaluate.py`)
- [uv](https://docs.astral.sh/uv/)
- Access to pypi.org and pypi.nvidia.com (on an internal network, run `uv sync` on a machine
  with internet access and copy `.venv`)

## Steps (example with ImageNetV2)

ImageNetV2 MatchedFrequency has 1000 classes × 10 images = 10,000 images. Here 500 images are
used for calibration and another 500 of the remaining 9,500 for evaluation (`--exclude` keeps
the two sets apart; evaluation uses 500 images by default, `--max_images 0` evaluates all).
A fixed random seed makes sure FP16 and INT8 are evaluated on the same images.

```bash
uv sync

# 1. Export the FP32 model and create the FP16 baseline
uv run python export_onnx.py --out models/resnet50.onnx --fp16

# 2. Create calibration data and the list of calibration images (calib.files.txt)
uv run python prep_calib.py --images /path/to/imagenetv2-matched-frequency-format-val --size 500 --out calib.npy

# 3. INT8 quantization
uv run python quantize.py --onnx models/resnet50.onnx --calib calib.npy --out models/resnet50.int8.onnx

# 4. Evaluate the FP16 baseline and the INT8 model (skipping the calibration images)
uv run python evaluate.py --onnx models/resnet50.fp16.onnx --imagenet /path/to/imagenetv2-matched-frequency-format-val --exclude calib.files.txt
uv run python evaluate.py --onnx models/resnet50.int8.onnx --imagenet /path/to/imagenetv2-matched-frequency-format-val --exclude calib.files.txt
```

If you have the official ImageNet train and val sets, calibrate on train and evaluate on val;
`--exclude` is not needed then.

If pretrained weights cannot be downloaded:

- `export_onnx.py --no_pretrained`: run the pipeline with random weights (accuracy is meaningless)
- `export_onnx.py --checkpoint path/to/weights.pth`: load local weights (state_dict)

## One-command pipeline (Linux / WSL)

```bash
# arguments are positional; the last two are optional numbers (defaults: 512 calibration, 500 evaluation images)
./run_pipeline.sh <timm_model> <batch_size> <dataset_dir> [<calib_images>] [<eval_images>]

./run_pipeline.sh resnet50 1  ~/datasets/imagenetv2 50 50      # quick test: 50 calibration + 50 evaluation images

./run_pipeline.sh resnet50 1  ~/datasets/imagenetv2
./run_pipeline.sh resnet50 32 ~/datasets/imagenetv2
./run_pipeline.sh vit_base_patch16_224 32 ~/datasets/imagenetv2
FP8=1 INSPECT=1 ./run_pipeline.sh vit_large_patch16_224 32 ~/datasets/imagenetv2
```

- FP32, FP16 and INT8 are always evaluated; at the end a table shows accuracy change and speed-up relative to FP32.
- `FP8=1` also quantizes to FP8 and evaluates it (compute capability >= 8.9, e.g. RTX 40/50 series).
- `NO_TF32=1` evaluates the FP32 model in true FP32. By default TensorRT may run FP32 convolutions and
  matrix multiplies on TF32 Tensor Cores (FP32 range, reduced mantissa), which is faster.
- `INSPECT=1` adds the engine inspector and per-layer timing.
- `EXPORT_ARGS="--checkpoint weights.pth"` passes extra arguments to `export_onnx.py`.
- `SKIP_PREP=1` skips export, calibration and quantization and reuses the ONNX files of an earlier run.
- `./ort_trt/run_pipeline_ort.sh` runs the same pipeline with evaluation on ONNX Runtime + TensorRT EP.
  Run it after this pipeline with `SKIP_PREP=1` and the same arguments: its step 5b compares native
  TensorRT and ORT image by image - the key check before deploying through ORT / C#. See
  [ort_trt/README.md](ort_trt/README.md#4-step-5b-native-tensorrt-vs-ort-tensorrt-ep-the-key-check).
- Files are named `models/<model>_bs<batch>.*`, so different models and batch sizes do not overwrite each other.
- The number of calibration images must be a multiple of the batch size; `quantize.py` trims it if needed.

**Why batch size matters:** with batch 1, a small model such as ResNet-50 finishes in well under a
millisecond on a modern GPU, and the time is dominated by fixed per-layer overhead rather than
arithmetic. INT8 then often brings no speed-up, or is even slower than FP16. The INT8 advantage shows up
when the GPU has enough work: larger batch sizes and larger models.

## Your own model (exported from PyTorch)

Everything after the export works on any ONNX file. For your own model you provide three things:

1. **The ONNX file.** `prepare_onnx.py` fixes a dynamic batch dimension (and, with `--shape`, other dynamic
   dimensions) and creates the FP16 baseline. Only models with one input are supported.
2. **The preprocessing**, in a JSON file (copy `preprocess_example.json`): input size, resize mode,
   RGB/BGR/grayscale, scale, mean, std. It **must match the preprocessing used in training**.
   `interpolation`: PIL methods `bilinear` (default), `bicubic`, `nearest`, `box`, `lanczos`
   (as used by torchvision/Pillow), or OpenCV `cv2.resize` methods `area` (INTER_AREA),
   `opencv_linear`, `opencv_cubic`, `opencv_nearest`, `opencv_lanczos`. Use the same library as in
   training: PIL and OpenCV give different results even for similar names (PIL antialiases when
   shrinking, OpenCV INTER_LINEAR does not). If training used `cv2.imread`, the image was BGR: set `"color": "BGR"`.

   The JSON always applies the steps in this order: decode -> grayscale (if `L`) -> resize/crop (on 8-bit
   pixels) -> RGB->BGR (if `BGR`) -> `x * scale` -> `(x - mean) / std` -> layout. `mean`/`std` are in the
   final channel order and in the units after `scale`. **Verify it against your training code**: save one
   preprocessed image from training with `np.save("ref.npy", x)`, then
   ```bash
   uv run python check_preprocess.py --preprocess my_pre.json --image same_image.png --reference ref.npy
   ```
   It reports MATCH / ALMOST / MISMATCH and, for a mismatch, tests RGB/BGR order, layout and
   scale/mean/std, and prints the corrected `mean`/`std` when only those differ.
3. **Images.** Calibration: any folder with representative images (searched recursively).
   Evaluation, three modes:
   - **Classification with labels** (`--imagenet DIR`): one sub-folder per class. Classes are numbered by
     sorted folder name, the same rule as `torchvision.datasets.ImageFolder`, so this matches training if
     you trained with ImageFolder. `--output NAME` selects the class-score output if there are several.
   - **OK/NG inspection** (`--okng DIR`): `DIR/ok/...` and `DIR/ng/...` (names case-insensitive, change them
     with `--ok_name` / `--ng_name`; sub-folders such as one per defect type are fine). The model's score
     (`--output`, default: the output with one value per image; for an anomaly map `--score_reduce max`)
     is compared with `--threshold` (score >= threshold -> NG; `--lower_is_ng` for the opposite). Reports
     accuracy, NG detection rate, escapes (NG judged OK), overkill (OK judged NG), a confusion matrix,
     the threshold-independent AUROC, and suggested thresholds (best balanced accuracy, zero escapes).
     Sampling with `--max_images` keeps the OK/NG ratio.
   - **Any other model** (`--images DIR`): detection, segmentation, anomaly detection ... No accuracy is
     computed, but all outputs are saved, and `compare_outputs.py` shows how far FP16 / INT8 drift from FP32.
     For one value per image (e.g. an anomaly score), `--threshold` counts how many OK/NG decisions flip.

```bash
# step by step
uv run python prepare_onnx.py --onnx my_model.onnx --out models/my_model_bs1.onnx --batch_size 1 --fp16
uv run python prep_calib.py --preprocess my_pre.json --images ~/data/calib --size 512 --out calib_my.npy
uv run python quantize.py --onnx models/my_model_bs1.onnx --calib calib_my.npy --out models/my_model_bs1.int8.onnx
uv run python evaluate.py --onnx models/my_model_bs1.onnx      --preprocess my_pre.json --okng ~/data/okng --threshold 0.5 --exclude calib_my.files.txt
uv run python evaluate.py --onnx models/my_model_bs1.int8.onnx --preprocess my_pre.json --okng ~/data/okng --threshold 0.5 --exclude calib_my.files.txt
uv run python compare_outputs.py models/my_model_bs1.preds.npz models/my_model_bs1.int8.preds.npz --threshold 0.5

# or all at once (FP32, FP16, INT8 + comparison + summary table)
./run_pipeline_onnx.sh my_classifier.onnx 8 my_pre.json ~/data/train ~/data/val
MODE=okng THRESHOLD=0.5 ./run_pipeline_onnx.sh supersimplenet.onnx 1 ssn_pre.json ~/data/okng ~/data/okng
MODE=unlabeled ./run_pipeline_onnx.sh my_detector.onnx 1 det_pre.json ~/data/calib ~/data/test
```

Note for anomaly detection and other score-based models: a small change in the score can flip an OK/NG
decision near the threshold, even when the outputs look "almost identical" on average. Always check the
decisions (`--threshold`), not only the similarity numbers, and re-check the threshold after quantization.

## Evaluation output

At the end, `evaluate.py` prints:

- Top-1 / top-5 accuracy
- GPU latency (compute only): mean, median, P99, throughput
- Time during evaluation: inference (incl. GPU copies) and image loading + preprocessing (mean and median,
  first batch excluded and shown separately), total time. The GPU latency above already excludes 50 warm-up runs.

Each result is appended to `results.csv`. `summarize_results.py` turns it into one table per model and
batch size (latest run of each precision), with accuracy change and speed-up relative to FP32
(`--reference fp16` to compare against FP16, `--filter resnet50_bs32.` to select one model).

When the INT8 model is built, TensorRT converts the FP16 Q/DQ scales to FP32 (two messages per Conv).
Only the scale factors are converted - weights, activations and the multiply-accumulate work stay INT8 -
and FP16 → FP32 is lossless. The script hides these messages and only reports how many were hidden.

## Analysis tools for learning

```bash
# ONNX structure before and after quantization: where Q/DQ was inserted, which compute layers stayed high precision
uv run python inspect_onnx.py models/resnet50.onnx models/resnet50.int8.onnx

# Engine inspector + per-layer timing (analysis only, no accuracy evaluation)
uv run python evaluate.py --onnx models/resnet50.int8.onnx --inspect --profile --no_eval
uv run python evaluate.py --onnx models/resnet50.fp16.onnx --inspect --profile --no_eval

# Compare FP16 and INT8 image by image (evaluate both first; .preds.npz files are saved automatically)
uv run python compare_preds.py models/resnet50.fp16.preds.npz models/resnet50.int8.preds.npz
```

- `--inspect`: precision actually used by each layer, compute layers not running in INT8, and the number
  of Reformat (format conversion) layers. The full information is saved as `<model>.layers.json`.
  `--inspect_all` adds a per-layer listing.
- `--profile`: the 15 slowest layers and the share of time spent in INT8 / FP16 layers.
- `compare_preds.py`: agreement rate, number of "one right, one wrong" images, and a McNemar test
  p-value (p ≥ 0.05 means the accuracy difference is not statistically significant).
- Engines cached by older versions of the script have no per-layer information; rebuild with `--rebuild`.

Other useful tools (no need to add them to the project; use them temporarily with `uv run --with`):

- Netron: visualize the ONNX graph. `uv run --with netron netron models/resnet50.int8.onnx`,
  then open the address it prints (from WSL, open `http://localhost:8080` in a Windows browser).
- Polygraphy: NVIDIA's model debugging tool. It can compare layer outputs between ONNX Runtime and
  TensorRT to locate accuracy problems. `uv run --with polygraphy polygraphy inspect model models/resnet50.int8.onnx`

## Few samples: leave-one-sample-out folders

With very few physical samples, and frames that overlap (a long sample photographed while it moves),
a random split leaks: neighbouring frames share pixels. Split by **sample** instead. `make_folds.py`
creates one complete dataset folder per sample, for training programs that only accept a folder:

```bash
# images: data/OK/<sample>_..., data/NG/<sample>_...  e.g. 1_-1_3_ROI.png, 1_-1_3_ROI_aug01.png
uv run python make_folds.py --data data --out folds --exclude_near_ng 1
#   folds/fold_1/train/OK  <- OK frames of all other samples   (train on OK only)
#   folds/fold_1/test/OK   <- OK frames of sample 1
#   folds/fold_1/test/NG   <- NG frames of sample 1
```

Train and evaluate each `fold_<s>` with your program; every sample is then judged by a model that has
never seen any of its frames. `--layout mvtec` gives `train/good, test/good, test/defect`; `--train_ok`,
`--test_ok`, `--test_ng` set any other folder names. `--exclude_near_ng N` keeps the OK frames next to
an NG frame (which may show part of the defect) out of training. `--all_ng_in_test` adds all NG frames
to every test set for programs that need NG there. `folds/folds.csv` lists every file with its fold,
role, sample, angle and frame.

Folds are made by the **first number of the file name** (the sample). Augmented images (a suffix
containing `aug`, e.g. `_ROI_aug01`) are used for training only, never in a test set; augmented
copies of the test sample are never trained on (`--train_aug exclude` leaves them out entirely).
For supervised training, `--include_ng_in_train` also puts the NG images of the training samples
(and their augmented copies) into `train/NG`; the test sample's images never go into training.
Folders next to `NG` named `NG_*` (e.g. `NG_mask`, `NG_masked_image`) are carried along: each placed
NG image takes its mask / masked image (matched by file name) into `train/NG_mask`, `test/NG_mask` ...
Other suffixes (variants such as `_ROI`) are not distinguished by default; `--variant ROI` /
`--variant none` keeps only one, e.g. if cropped and uncropped images are mixed.
Run `uv run python make_folds.py -h` for details.

## Running in WSL

- Windows drives are mounted under `/mnt/<drive>/`: `C:\datasets\val` → `/mnt/c/datasets/val`.
  You can also convert a path with `wslpath 'C:\datasets\val'` (quote it, or bash removes the backslashes).
- Reading files under `/mnt/c` from WSL is much slower than reading WSL's own file system.
  For large datasets, copy them into WSL first:
  `cp -r /mnt/c/datasets/imagenetv2-matched-frequency-format-val ~/datasets/`
- Do **not** install a Linux NVIDIA driver inside WSL; the GPU is provided by the Windows driver.
  If `nvidia-smi` in WSL shows the GPU, everything is fine.
- Create a separate `.venv` with `uv sync` inside WSL; a Windows `.venv` cannot be used in WSL and vice versa.
- TensorRT engines (`.engine`) built in WSL cannot be used on Windows, but the quantized `.onnx`
  file can be copied to the Windows C# application as is.

## Dataset layout

Both layouts are detected automatically:

```
imagenetv2-matched-frequency-format-val/      ImageNetV2: the folder name is the class index
  0/  images
  1/  images
  ...
  999/

val/                                          Official ImageNet val: WordNet ID folders
  n01440764/  *.JPEG
  n01443537/  *.JPEG
  ...                                         (sorted order of the names = class index)
```

Image files without an extension are also detected (the file header is checked).

ImageNetV2 is a new test set collected with the original ImageNet procedure and is harder; accuracy is
usually noticeably lower than on the official ImageNet val set. For quantization, what matters is the
**gap between FP16 and INT8**, not a comparison with published ImageNet numbers.

## Notes

- **The baseline is FP16, not FP32**: ModelOpt converts the non-quantized parts of an FP32 model to FP16 by default.
- **Strongly typed engines**: TensorRT runs exactly the precisions in the ONNX file, so the FP16 baseline uses `.fp16.onnx`.
- **TensorRT EP is not used for calibration by default** (`--eps cuda:0 cpu`), so calibration does not depend on TensorRT libraries.
- **Use at least 500 calibration images**, preprocessed exactly like the evaluation images (both use `common.py`).
- **Cached engines (`.engine`) are reused only when the ONNX file, TensorRT version and GPU are unchanged.**
  These are recorded in `<model>.engine.json`; if any of them changes (e.g. after re-quantizing),
  the engine is rebuilt automatically. `--rebuild` forces a rebuild.
- **TensorRT major version**: pinned to `10.*` in `pyproject.toml`. On Windows, if
  `uv run --with pefile python check_trt_deps.py` reports `nvinfer_11.dll`, change it to `11.*`.
- The quantized `.int8.onnx` can also be run from C# with ONNX Runtime + the TensorRT EP.
