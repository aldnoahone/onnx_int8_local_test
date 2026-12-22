#!/usr/bin/env bash
# Run the whole pipeline for one timm model and batch size (Linux / WSL):
#   export (FP32 + FP16) -> calibration data -> INT8 (and optionally FP8) quantization
#   -> evaluate FP32, FP16 and quantized models -> compare predictions -> summary table
#
# Usage (arguments are positional; the last two are optional numbers, default 512 and 500):
#   ./run_pipeline.sh <timm_model> <batch_size> <dataset_dir> [<calib_images>] [<eval_images>]
#   e.g. 50 calibration images and 50 evaluation images:
#   ./run_pipeline.sh resnet50 1 ~/datasets/imagenetv2 50 50
#
# Examples:
#   ./run_pipeline.sh resnet50 1  ~/datasets/imagenetv2
#   ./run_pipeline.sh resnet50 32 ~/datasets/imagenetv2
#   ./run_pipeline.sh vit_base_patch16_224 1 ~/datasets/imagenetv2
#   FP8=1 ./run_pipeline.sh vit_base_patch16_224 32 ~/datasets/imagenetv2
#
# Environment variables:
#   FP8=1       also quantize to FP8 and evaluate it (needs compute capability >= 8.9, e.g. RTX 40/50 series)
#   NO_TF32=1   evaluate the FP32 model in true FP32 instead of TF32 (TensorRT allows TF32 by default)
#   INSPECT=1   also run the engine inspector and per-layer timing for each model
#   SKIP_PREP=1  reuse the ONNX files of an earlier run (skip steps 1-3)
#   EXPORT_ARGS extra arguments for export_onnx.py, e.g. EXPORT_ARGS="--checkpoint weights.pth"
#               or EXPORT_ARGS="--no_pretrained" (random weights, only to test the pipeline)
#
# All results are appended to results.csv; summarize_results.py prints the comparison table.

set -euo pipefail

MODEL=${1:?"timm model name required, e.g. resnet50 or vit_base_patch16_224"}
BS=${2:-1}
DATA=${3:?"dataset folder required"}
CALIB=${4:-512}   # 512 is a multiple of every power-of-two batch size up to 512
EVAL=${5:-500}
USAGE_EXAMPLE="./run_pipeline.sh resnet50 1 ~/datasets/imagenetv2 50 50"

# Positional arguments must be plain numbers (e.g. "50", not "calib_images=50")
for pair in "batch_size:$BS" "calib_images:$CALIB" "eval_images:$EVAL"; do
    name=${pair%%:*}; value=${pair#*:}
    if ! [[ "$value" =~ ^[0-9]+$ ]]; then
        echo "ERROR: $name must be a plain number, got '$value'."
        echo "       Pass the numbers only, in order, e.g.:  ${USAGE_EXAMPLE}"
        exit 1
    fi
done
if (( CALIB < BS )); then
    echo "ERROR: calib_images ($CALIB) must be at least the batch size ($BS)."
    exit 1
fi
if (( CALIB < 500 )); then
    echo "Note: $CALIB calibration images. TensorRT recommends at least 500; fewer is fine for a quick test,"
    echo "      but INT8 accuracy may be lower than with a full calibration set."
fi

TAG="${MODEL}_bs${BS}"
OUT="models/${TAG}"
mkdir -p models

# File names: FP32 is models/<tag>.onnx, the others are models/<tag>.<precision>.onnx
onnx_of()  { [[ "$1" == "fp32" ]] && echo "${OUT}.onnx"      || echo "${OUT}.$1.onnx"; }
# Step 4 evaluator. Default: native TensorRT. ort_trt/run_pipeline*_ort.sh sets these to run the
# same pipeline on ONNX Runtime + TensorRT EP (preds files get the suffix .ort-trt).
EVALUATOR=${EVALUATOR:-evaluate.py}
PRED_TAG=${PRED_TAG:-}
read -r -a EVAL_ARGS <<< "${EVAL_ARGS:-}"
preds_of()        { [[ "$1" == "fp32" ]] && echo "${OUT}${PRED_TAG}.preds.npz" || echo "${OUT}.$1${PRED_TAG}.preds.npz"; }
native_preds_of() { [[ "$1" == "fp32" ]] && echo "${OUT}.preds.npz" || echo "${OUT}.$1.preds.npz"; }

VARIANTS="fp32 fp16 int8"
[[ "${FP8:-0}" == "1" ]] && VARIANTS="$VARIANTS fp8"
if [[ "${SKIP_PREP:-0}" == "1" ]]; then
    # Reuse the ONNX files and calibration list of an earlier run (e.g. native run -> ORT run)
    echo "=== [1-3/6] SKIP_PREP=1: reusing existing files"
    for v in $VARIANTS; do
        [[ -f "$(onnx_of "$v")" ]] || { echo "ERROR: $(onnx_of "$v") not found - run once without SKIP_PREP=1"; exit 1; }
    done
else
    echo "=== [1/6] Export ${MODEL} (batch ${BS}): FP32 + FP16"
    # shellcheck disable=SC2086
    uv run python export_onnx.py --model "$MODEL" --batch_size "$BS" --out "${OUT}.onnx" --fp16 ${EXPORT_ARGS:-}

    echo "=== [2/6] Calibration data (${CALIB} images)"
    uv run python prep_calib.py --model "$MODEL" --images "$DATA" --size "$CALIB" --out "calib_${TAG}.npy"

    echo "=== [3/6] Quantization"
    uv run python quantize.py --onnx "${OUT}.onnx" --calib "calib_${TAG}.npy" --out "${OUT}.int8.onnx"
    if [[ "${FP8:-0}" == "1" ]]; then
        uv run python quantize.py --onnx "${OUT}.onnx" --calib "calib_${TAG}.npy" --out "${OUT}.fp8.onnx" \
            --mode fp8 --method max
    fi
fi

echo "=== [4/6] Evaluation (${EVAL} images): ${VARIANTS}"
EXTRA=()
[[ "${INSPECT:-0}" == "1" ]] && EXTRA+=(--inspect --profile)
for v in $VARIANTS; do
    V_EXTRA=("${EXTRA[@]}")
    [[ "$v" == "fp32" && "${NO_TF32:-0}" == "1" ]] && V_EXTRA+=(--no_tf32)
    uv run python "$EVALUATOR" --onnx "$(onnx_of "$v")" "${EVAL_ARGS[@]}" --model "$MODEL" --imagenet "$DATA" \
        --exclude "calib_${TAG}.files.txt" --max_images "$EVAL" "${V_EXTRA[@]}"
done

echo "=== [5/6] Image-by-image comparison"
# Every precision against FP32 (the original model) ...
for v in $VARIANTS; do
    [[ "$v" == "fp32" ]] && continue
    uv run python compare_preds.py "$(preds_of fp32)" "$(preds_of "$v")" --show 0
done
# ... and the quantized models against FP16, because their non-quantized layers run in FP16:
# this isolates the effect of quantization itself.
for v in $VARIANTS; do
    [[ "$v" == "fp32" || "$v" == "fp16" ]] && continue
    uv run python compare_preds.py "$(preds_of fp16)" "$(preds_of "$v")" --show 0
done

if [[ -n "$PRED_TAG" ]]; then
    echo "=== [5b] ${PRED_TAG#.} vs native TensorRT (same model, two runtimes; only if native results exist)"
    for v in $VARIANTS; do
        if [[ -f "$(native_preds_of "$v")" ]]; then
            uv run python compare_outputs.py "$(native_preds_of "$v")" "$(preds_of "$v")" --worst 3 || true
            uv run python compare_preds.py "$(native_preds_of "$v")" "$(preds_of "$v")" --show 5 || true
        else
            echo "($(native_preds_of "$v") not found: run ./run_pipeline.sh first to compare with native TensorRT)"
        fi
    done
    echo "Yardstick: the native-vs-ORT difference of each precision should be MUCH smaller than the"
    echo "FP32-vs-INT8 difference in step 5, and no decision (class / OK-NG) should change."
fi

echo "=== [6/6] Summary"
uv run python summarize_results.py --filter "${TAG}."
