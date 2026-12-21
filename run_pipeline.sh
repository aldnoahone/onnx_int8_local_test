#!/usr/bin/env bash
# Run the whole pipeline for one timm model and batch size (Linux / WSL):
#   export -> calibration data -> INT8 (and optionally FP8) quantization
#   -> evaluate FP16 baseline and quantized models -> compare predictions
#
# Usage:
#   ./run_pipeline.sh <timm_model> <batch_size> <dataset_dir> [calib_images] [eval_images]
#
# Examples:
#   ./run_pipeline.sh resnet50 1  ~/datasets/imagenetv2
#   ./run_pipeline.sh resnet50 32 ~/datasets/imagenetv2
#   ./run_pipeline.sh vit_base_patch16_224 1 ~/datasets/imagenetv2
#   FP8=1 ./run_pipeline.sh vit_base_patch16_224 32 ~/datasets/imagenetv2
#
# Environment variables:
#   FP8=1       also quantize to FP8 and evaluate it (needs compute capability >= 8.9, e.g. RTX 40/50 series)
#   INSPECT=1   also run the engine inspector and per-layer timing for each model
#   EXPORT_ARGS extra arguments for export_onnx.py, e.g. EXPORT_ARGS="--checkpoint weights.pth"
#               or EXPORT_ARGS="--no_pretrained" (random weights, only to test the pipeline)
#
# All results are appended to results.csv.

set -euo pipefail

MODEL=${1:?"timm model name required, e.g. resnet50 or vit_base_patch16_224"}
BS=${2:-1}
DATA=${3:?"dataset folder required"}
CALIB=${4:-512}   # 512 is a multiple of every power-of-two batch size up to 512
EVAL=${5:-500}

TAG="${MODEL}_bs${BS}"
OUT="models/${TAG}"
mkdir -p models

echo "=== [1/5] Export ${MODEL} (batch ${BS})"
# shellcheck disable=SC2086
uv run python export_onnx.py --model "$MODEL" --batch_size "$BS" --out "${OUT}.onnx" --fp16 ${EXPORT_ARGS:-}

echo "=== [2/5] Calibration data (${CALIB} images)"
uv run python prep_calib.py --model "$MODEL" --images "$DATA" --size "$CALIB" --out "calib_${TAG}.npy"

echo "=== [3/5] Quantization"
uv run python quantize.py --onnx "${OUT}.onnx" --calib "calib_${TAG}.npy" --out "${OUT}.int8.onnx"
VARIANTS="fp16 int8"
if [[ "${FP8:-0}" == "1" ]]; then
    uv run python quantize.py --onnx "${OUT}.onnx" --calib "calib_${TAG}.npy" --out "${OUT}.fp8.onnx" \
        --mode fp8 --method max
    VARIANTS="$VARIANTS fp8"
fi

echo "=== [4/5] Evaluation (${EVAL} images)"
EXTRA=()
if [[ "${INSPECT:-0}" == "1" ]]; then
    EXTRA=(--inspect --profile)
fi
for v in $VARIANTS; do
    uv run python evaluate.py --onnx "${OUT}.${v}.onnx" --model "$MODEL" --imagenet "$DATA" \
        --exclude "calib_${TAG}.files.txt" --max_images "$EVAL" "${EXTRA[@]}"
done

echo "=== [5/5] Compare with the FP16 baseline"
for v in $VARIANTS; do
    [[ "$v" == "fp16" ]] && continue
    uv run python compare_preds.py "${OUT}.fp16.preds.npz" "${OUT}.${v}.preds.npz"
done

echo
echo "All results so far (results.csv):"
column -s, -t < results.csv 2>/dev/null || cat results.csv
