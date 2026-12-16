#!/usr/bin/env bash
# Launch 1-GPU async vLLM Rollout server for Phase 3 Multi-Tool RL (Exp-3 / Exp-4 / Exp-5).
# Serves the merged Phase 2 Cold-Start SFT base model with stateful 3-tool MultiTurnScheduler.
#
# Usage:
#   bash scripts/start_exp3_rollout.sh [GPU_ID] [PORT] [MODEL_PATH]
# Default: GPU_ID=5, PORT=8002, MODEL_PATH=${OUTPUT_ROOT}/merged/exp2_sft_coldstart_7b

set -euo pipefail

GPU_ID="${1:-5}"
PORT="${2:-8002}"
MODEL_PATH="${3:-${OUTPUT_ROOT}/merged/exp2_sft_coldstart_7b}"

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

# Ensure local trainer <-> rollout server HTTP/NCCL never touches outbound HTTP proxy
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export NCCL_IB_DISABLE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export MAX_PIXELS=602112
export RL_MAX_PIXELS=602112
export RL_CROP_MAX_PIXELS=301056
export RL_ROTATE_MAX_PIXELS=602112
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

echo "[Phase3 Rollout] Model=${MODEL_PATH}"
echo "[Phase3 Rollout] GPU=${GPU_ID}, port=${PORT}, max_pixels=${RL_MAX_PIXELS}, crop_max=${RL_CROP_MAX_PIXELS}, rot_max=${RL_ROTATE_MAX_PIXELS}"

exec swift rollout \
    --model "${MODEL_PATH}" \
    --torch_dtype bfloat16 \
    --vllm_tensor_parallel_size 1 \
    --vllm_data_parallel_size 1 \
    --vllm_use_async_engine true \
    --vllm_enable_lora false \
    --vllm_max_model_len 8192 \
    --vllm_gpu_memory_utilization 0.82 \
    --vllm_limit_mm_per_prompt '{"image": 6, "video": 0}' \
    --max_pixels 602112 \
    --external_plugins ${REPO_ROOT}/src/plugins/deepeyes_multitool_plugin.py \
    --multi_turn_scheduler deepeyes_multitool_scheduler \
    --max_turns 4 \
    --host 127.0.0.1 \
    --port "${PORT}"
