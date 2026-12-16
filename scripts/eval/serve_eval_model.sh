#!/usr/bin/env bash
# Helper to launch a single-GPU vLLM server for evaluating Qwen2.5-VL / DeepEyes / LoRA checkpoints.
# Usage:
#   bash "${REPO_ROOT}/scripts/eval/serve_eval_model.sh" <GPU_ID> <MODEL_PATH> <PORT> [SERVED_NAME]
# Optional env overrides:
#   VLLM_USE_V1=1 (enables multimodal prefix caching & chunked prefill in vLLM 0.8.5)
#   GPU_MEM_UTIL=0.85

set -euo pipefail

if [ "$#" -lt 3 ]; then
    echo "Usage: $0 <GPU_ID> <MODEL_PATH> <PORT> [SERVED_NAME]" >&2
    exit 1
fi

GPU_ID="$1"
MODEL_PATH="$2"
PORT="$3"
SERVED_NAME="${4:-$(basename "$MODEL_PATH")}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PROJECT_ROOT="${PROJECT_ROOT:-${REPO_ROOT}}"
export DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/data}"
export MODEL_ROOT="${MODEL_ROOT:-${PROJECT_ROOT}/models}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/outputs}"
export LOG_ROOT="${LOG_ROOT:-${PROJECT_ROOT}/logs}"
if [ -f "${PROJECT_ROOT}/env.sh" ]; then
    # shellcheck disable=SC1091
    source "${PROJECT_ROOT}/env.sh"
fi

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_USE_V1="${VLLM_USE_V1:-1}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"

EXTRA_ARGS=()
if [ "${VLLM_USE_V1}" = "1" ]; then
    EXTRA_ARGS+=(--enable-prefix-caching)
fi

exec vllm serve "${MODEL_PATH}" \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --served-model-name "${SERVED_NAME}" \
    --dtype bfloat16 \
    --tensor-parallel-size 1 \
    --max-model-len 32768 \
    --gpu-memory-utilization "${GPU_MEM_UTIL}" \
    --max-num-seqs "${MAX_NUM_SEQS}" \
    --limit-mm-per-prompt '{"image": 6, "video": 0}' \
    --trust-remote-code \
    --disable-log-requests \
    "${EXTRA_ARGS[@]}"
