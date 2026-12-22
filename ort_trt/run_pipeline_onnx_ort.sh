#!/usr/bin/env bash
# The same pipeline as ../run_pipeline_onnx.sh, but step 4 (evaluation) runs on
# ONNX Runtime + TensorRT execution provider (ort_trt/evaluate_ort.py) instead of native TensorRT.
# All arguments and environment variables of ../run_pipeline_onnx.sh work the same way.
#
# Run from the repository root:
#   ./ort_trt/run_pipeline_onnx_ort.sh <same arguments as ./run_pipeline_onnx.sh>
#
# Extra environment variables:
#   ORT_EP=trt|cuda|cpu   execution provider (default trt; cuda shows how slow unfused Q/DQ is)
#   ALLOW_FALLBACK=1      let unsupported nodes run on the CUDA EP (default: TensorRT only, error instead)
#   CUDA_GRAPH=1          enable CUDA graph capture (lower launch overhead for small batches)
#   SKIP_PREP=1           reuse the ONNX files of an earlier (native) run: only evaluate.
#                         With native results present, step 5b compares native vs ORT outputs.
set -euo pipefail
if [[ ! -f run_pipeline_onnx.sh || ! -d ort_trt ]]; then
    echo "Run this script from the repository root:  ./ort_trt/run_pipeline_onnx_ort.sh ..."
    exit 1
fi
EP=${ORT_EP:-trt}
ARGS="--ep $EP"
[[ "${ALLOW_FALLBACK:-0}" == "1" ]] && ARGS="$ARGS --allow_fallback"
[[ "${CUDA_GRAPH:-0}" == "1" ]] && ARGS="$ARGS --cuda_graph"
export EVALUATOR=ort_trt/evaluate_ort.py PRED_TAG=".ort-$EP" EVAL_ARGS="$ARGS"
exec ./run_pipeline_onnx.sh "$@"
