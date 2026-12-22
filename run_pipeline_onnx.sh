#!/usr/bin/env bash
# Run the whole pipeline for YOUR OWN ONNX model (Linux / WSL):
#   prepare (fixed batch, FP32 + FP16) -> calibration data -> INT8 (and optionally FP8) quantization
#   -> evaluate FP32, FP16 and quantized models -> compare outputs -> summary table
#
# Usage (arguments are positional; the last two are optional numbers, default 512 and 500):
#   ./run_pipeline_onnx.sh <model.onnx> <batch_size> <preprocess.json> <calib_dir> <eval_dir> [<calib_images>] [<eval_images>]
#
#   preprocess.json  preprocessing used in training (see preprocess_example.json)
#   calib_dir        images for calibration (any folder, searched recursively)
#   eval_dir         images for evaluation. MODE selects how they are used:
#                      MODE=class (default): one sub-folder per class, in training order -> top-1 / top-5
#                      MODE=okng           : eval_dir/ok/... and eval_dir/ng/... -> OK/NG accuracy at
#                                            THRESHOLD, escapes, overkill, AUROC (score-based models)
#                      MODE=unlabeled      : any folder, no accuracy; outputs are compared with FP32
#                    calib_dir and eval_dir may be the same folder: calibration images are excluded
#                    from evaluation automatically.
#
# Examples:
#   ./run_pipeline_onnx.sh my_classifier.onnx 8 my_preprocess.json ~/data/train ~/data/val
#   MODE=okng THRESHOLD=0.5 ./run_pipeline_onnx.sh supersimplenet.onnx 1 ssn_preprocess.json ~/data/okng ~/data/okng
#   MODE=unlabeled ./run_pipeline_onnx.sh my_detector.onnx 1 det_preprocess.json ~/data/calib ~/data/test
#
# Environment variables:
#   MODE=...      class (default) | okng | unlabeled, see above
#   OUTPUT=name   class: output with the class scores; okng: output with the score (default: chosen automatically)
#   THRESHOLD=x   okng: decision threshold (score >= x -> NG); also counts decision flips between precisions
#   LOWER_IS_NG=1 okng: a lower score means NG
#   OK_NAME / NG_NAME  okng: folder names if not ok / ng
#   FP8=1         also quantize to FP8 (compute capability >= 8.9)
#   NO_TF32=1     evaluate the FP32 model in true FP32 instead of TF32
#   INSPECT=1     engine inspector and per-layer timing for each model
#   SKIP_PREP=1   reuse the ONNX files of an earlier run (skip steps 1-3)

set -euo pipefail

SRC=${1:?"your ONNX model required"}
BS=${2:-1}
PRE=${3:?"preprocessing JSON required (see preprocess_example.json)"}
CALIB_DIR=${4:?"calibration image folder required"}
EVAL_DIR=${5:?"evaluation image folder required"}
CALIB=${6:-512}
EVAL=${7:-500}
USAGE_EXAMPLE="./run_pipeline_onnx.sh my_model.onnx 1 pre.json ~/data/calib ~/data/eval 50 50"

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

NAME=$(basename "$SRC" .onnx)
TAG="${NAME}_bs${BS}"
OUT="models/${TAG}"
mkdir -p models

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
    echo "=== [1/6] Prepare ${SRC} (batch ${BS}): FP32 + FP16"
    uv run python prepare_onnx.py --onnx "$SRC" --out "${OUT}.onnx" --batch_size "$BS" --fp16

    echo "=== [2/6] Calibration data (${CALIB} images from ${CALIB_DIR})"
    uv run python prep_calib.py --preprocess "$PRE" --images "$CALIB_DIR" --size "$CALIB" --out "calib_${TAG}.npy"

    echo "=== [3/6] Quantization"
    uv run python quantize.py --onnx "${OUT}.onnx" --calib "calib_${TAG}.npy" --out "${OUT}.int8.onnx"
    if [[ "${FP8:-0}" == "1" ]]; then
        uv run python quantize.py --onnx "${OUT}.onnx" --calib "calib_${TAG}.npy" --out "${OUT}.fp8.onnx" \
            --mode fp8 --method max
    fi
fi

echo "=== [4/6] Evaluation (${EVAL} images): ${VARIANTS}"
MODE=${MODE:-class}
EXTRA=(--preprocess "$PRE" --exclude "calib_${TAG}.files.txt" --max_images "$EVAL")
case "$MODE" in
    class)     EXTRA+=(--imagenet "$EVAL_DIR") ;;
    okng)      EXTRA+=(--okng "$EVAL_DIR" --ok_name "${OK_NAME:-ok}" --ng_name "${NG_NAME:-ng}")
               [[ -n "${THRESHOLD:-}" ]] && EXTRA+=(--threshold "$THRESHOLD")
               [[ "${LOWER_IS_NG:-0}" == "1" ]] && EXTRA+=(--lower_is_ng) ;;
    unlabeled) EXTRA+=(--images "$EVAL_DIR") ;;
    *)         echo "MODE must be class, okng or unlabeled"; exit 1 ;;
esac
[[ -n "${OUTPUT:-}" ]] && EXTRA+=(--output "$OUTPUT")
[[ "${INSPECT:-0}" == "1" ]] && EXTRA+=(--inspect --profile)
for v in $VARIANTS; do
    V_EXTRA=("${EXTRA[@]}")
    [[ "$v" == "fp32" && "${NO_TF32:-0}" == "1" ]] && V_EXTRA+=(--no_tf32)
    uv run python "$EVALUATOR" --onnx "$(onnx_of "$v")" "${EVAL_ARGS[@]}" "${V_EXTRA[@]}"
done

echo "=== [5/6] Output comparison against FP32"
CMP=(--worst 3)
[[ -n "${THRESHOLD:-}" ]] && CMP+=(--threshold "$THRESHOLD")
for v in $VARIANTS; do
    [[ "$v" == "fp32" ]] && continue
    uv run python compare_outputs.py "$(preds_of fp32)" "$(preds_of "$v")" "${CMP[@]}"
    if [[ "$MODE" == "class" ]]; then
        uv run python compare_preds.py "$(preds_of fp32)" "$(preds_of "$v")" --show 0
    fi
done

if [[ -n "$PRED_TAG" ]]; then
    echo "=== [5b] ${PRED_TAG#.} vs native TensorRT (same model, two runtimes; only if native results exist)"
    for v in $VARIANTS; do
        if [[ -f "$(native_preds_of "$v")" ]]; then
            uv run python compare_outputs.py "$(native_preds_of "$v")" "$(preds_of "$v")" "${CMP[@]}" || true
            if [[ "$MODE" == "class" ]]; then
                uv run python compare_preds.py "$(native_preds_of "$v")" "$(preds_of "$v")" --show 5 || true
            fi
        else
            echo "($(native_preds_of "$v") not found: run ./run_pipeline_onnx.sh first to compare with native TensorRT)"
        fi
    done
    echo "Yardstick: the native-vs-ORT difference of each precision should be MUCH smaller than the"
    echo "FP32-vs-INT8 difference in step 5, and no decision (class / OK-NG) should change."
fi

echo "=== [6/6] Summary"
uv run python summarize_results.py --filter "${TAG}."
