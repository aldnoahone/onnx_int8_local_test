#!/usr/bin/env bash
# Run the whole pipeline for YOUR OWN ONNX model (Linux / WSL):
#   prepare (fixed batch, FP32 + FP16) -> calibration data -> INT8 (and optionally FP8) quantization
#   -> evaluate FP32, FP16 and quantized models -> compare outputs -> summary table
#
# Usage:
#   ./run_pipeline_onnx.sh <model.onnx> <batch_size> <preprocess.json> <calib_dir> <eval_dir> [calib_images] [eval_images]
#
#   preprocess.json  preprocessing used in training (see preprocess_example.json)
#   calib_dir        images for calibration (any folder, searched recursively)
#   eval_dir         images for evaluation. Two modes:
#                      LABELED=1 (default): one sub-folder per class, in training order -> accuracy
#                      LABELED=0          : any folder, no accuracy; outputs are compared with FP32
#                    calib_dir and eval_dir may be the same folder: calibration images are excluded
#                    from evaluation automatically.
#
# Examples:
#   ./run_pipeline_onnx.sh my_classifier.onnx 8 my_preprocess.json ~/data/train ~/data/val
#   LABELED=0 ./run_pipeline_onnx.sh supersimplenet.onnx 1 ssn_preprocess.json ~/data/good ~/data/test
#   LABELED=0 THRESHOLD=0.5 ./run_pipeline_onnx.sh supersimplenet.onnx 1 ssn_preprocess.json ~/data/good ~/data/test
#
# Environment variables:
#   LABELED=0     evaluation images have no labels (detection, segmentation, anomaly detection ...)
#   OUTPUT=name   for LABELED=1: name of the output holding the class scores (default: first output)
#   THRESHOLD=x   for outputs with one value per image (e.g. an anomaly score): count OK/NG flips at x
#   FP8=1         also quantize to FP8 (compute capability >= 8.9)
#   NO_TF32=1     evaluate the FP32 model in true FP32 instead of TF32
#   INSPECT=1     engine inspector and per-layer timing for each model

set -euo pipefail

SRC=${1:?"your ONNX model required"}
BS=${2:-1}
PRE=${3:?"preprocessing JSON required (see preprocess_example.json)"}
CALIB_DIR=${4:?"calibration image folder required"}
EVAL_DIR=${5:?"evaluation image folder required"}
CALIB=${6:-512}
EVAL=${7:-500}

NAME=$(basename "$SRC" .onnx)
TAG="${NAME}_bs${BS}"
OUT="models/${TAG}"
mkdir -p models

onnx_of()  { [[ "$1" == "fp32" ]] && echo "${OUT}.onnx"      || echo "${OUT}.$1.onnx"; }
preds_of() { [[ "$1" == "fp32" ]] && echo "${OUT}.preds.npz" || echo "${OUT}.$1.preds.npz"; }

echo "=== [1/6] Prepare ${SRC} (batch ${BS}): FP32 + FP16"
uv run python prepare_onnx.py --onnx "$SRC" --out "${OUT}.onnx" --batch_size "$BS" --fp16

echo "=== [2/6] Calibration data (${CALIB} images from ${CALIB_DIR})"
uv run python prep_calib.py --preprocess "$PRE" --images "$CALIB_DIR" --size "$CALIB" --out "calib_${TAG}.npy"

echo "=== [3/6] Quantization"
uv run python quantize.py --onnx "${OUT}.onnx" --calib "calib_${TAG}.npy" --out "${OUT}.int8.onnx"
VARIANTS="fp32 fp16 int8"
if [[ "${FP8:-0}" == "1" ]]; then
    uv run python quantize.py --onnx "${OUT}.onnx" --calib "calib_${TAG}.npy" --out "${OUT}.fp8.onnx" \
        --mode fp8 --method max
    VARIANTS="$VARIANTS fp8"
fi

echo "=== [4/6] Evaluation (${EVAL} images): ${VARIANTS}"
EXTRA=(--preprocess "$PRE" --exclude "calib_${TAG}.files.txt" --max_images "$EVAL")
if [[ "${LABELED:-1}" == "1" ]]; then
    EXTRA+=(--imagenet "$EVAL_DIR")
    [[ -n "${OUTPUT:-}" ]] && EXTRA+=(--output "$OUTPUT")
else
    EXTRA+=(--images "$EVAL_DIR")
fi
[[ "${INSPECT:-0}" == "1" ]] && EXTRA+=(--inspect --profile)
for v in $VARIANTS; do
    V_EXTRA=("${EXTRA[@]}")
    [[ "$v" == "fp32" && "${NO_TF32:-0}" == "1" ]] && V_EXTRA+=(--no_tf32)
    uv run python evaluate.py --onnx "$(onnx_of "$v")" "${V_EXTRA[@]}"
done

echo "=== [5/6] Output comparison against FP32"
CMP=(--worst 3)
[[ -n "${THRESHOLD:-}" ]] && CMP+=(--threshold "$THRESHOLD")
for v in $VARIANTS; do
    [[ "$v" == "fp32" ]] && continue
    uv run python compare_outputs.py "$(preds_of fp32)" "$(preds_of "$v")" "${CMP[@]}"
    if [[ "${LABELED:-1}" == "1" ]]; then
        uv run python compare_preds.py "$(preds_of fp32)" "$(preds_of "$v")" --show 0
    fi
done

echo "=== [6/6] Summary"
uv run python summarize_results.py --filter "${TAG}."
