#!/usr/bin/env bash
# Launch 3-GPU LoRA GRPO training for Exp-1 (DeepEyes v1 Baseline on Qwen2.5-VL-7B-Instruct).
# Pairs with `start_exp1_rollout.sh` (1-GPU async vLLM server) -> total 4x RTX A6000.
#
# Usage:
#   bash scripts/train_exp1_baseline_grpo.sh [TRAIN_GPUS] [ROLLOUT_PORT] [MAX_STEPS]
# Default: TRAIN_GPUS="3,5,7", ROLLOUT_PORT=8001, MAX_STEPS=250

set -euo pipefail

TRAIN_GPUS="${1:-3,5,7}"
ROLLOUT_PORT="${2:-8001}"
MAX_STEPS="${3:-250}"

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

# Ensure local trainer <-> rollout server <-> SSH-tunneled 72B Judge bypass outbound proxy
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

export CUDA_VISIBLE_DEVICES="${TRAIN_GPUS}"
export NPROC_PER_NODE=$(echo "${TRAIN_GPUS}" | awk -F',' '{print NF}')
export NCCL_IB_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MAX_PIXELS=602112
export RL_MAX_PIXELS=602112
export RL_CROP_MAX_PIXELS=301056
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

# Shared HybridVerifier -> remote 72B Judge tunnel
export LLM_AS_A_JUDGE_BASE="http://127.0.0.1:18901/v1"
export LLM_AS_A_JUDGE_API_KEY="EMPTY"
export DEEPEYES_REWARD_WORKERS=16

RUN_NAME="exp1_baseline_7b_lora_grpo"
OUTPUT_DIR="${OUTPUT_ROOT}/train/${RUN_NAME}"
TB_DIR="${LOG_ROOT}/tensorboard/${RUN_NAME}"
export DEEPEYES_REWARD_LOG_PATH="${LOG_ROOT}/${RUN_NAME}_reward_metrics.jsonl"

mkdir -p "${OUTPUT_DIR}" "${TB_DIR}"

echo "[Exp-1 Train] GPUs=${TRAIN_GPUS} (NPROC=${NPROC_PER_NODE}) | Rollout=127.0.0.1:${ROLLOUT_PORT} | max_steps=${MAX_STEPS}"
echo "[Exp-1 Train] Output=${OUTPUT_DIR} | TB=${TB_DIR} | RewardLog=${DEEPEYES_REWARD_LOG_PATH}"

exec swift rlhf \
    --rlhf_type grpo \
    --model ${MODEL_ROOT}/Qwen2.5-VL-7B-Instruct \
    --dataset ${DATA_ROOT}/train/curated/rl_train_10k.parquet \
    --val_dataset ${DATA_ROOT}/train/curated/rl_val_300.parquet \
    --load_from_cache_file true \
    --use_vllm true \
    --vllm_mode server \
    --vllm_server_host 127.0.0.1 \
    --vllm_server_port "${ROLLOUT_PORT}" \
    --vllm_server_timeout 1800 \
    --vllm_enable_lora false \
    --external_plugins ${REPO_ROOT}/src/plugins/deepeyes_baseline_plugin.py \
    --multi_turn_scheduler deepeyes_baseline_scheduler \
    --max_turns 4 \
    --stop_words '</tool_call>' \
    --reward_funcs deepeyes_baseline_reward \
    --tuner_type lora \
    --lora_rank 32 \
    --lora_alpha 64 \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner true \
    --torch_dtype bfloat16 \
    --attn_impl flash_attn \
    --gradient_checkpointing true \
    --deepspeed zero2 \
    --max_pixels 602112 \
    --max_completion_length 2048 \
    --loss_type grpo \
    --beta 0.0 \
    --num_generations 6 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 32 \
    --per_device_eval_batch_size 1 \
    --num_generations_eval 1 \
    --learning_rate 5e-6 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.05 \
    --temperature 0.9 \
    --top_p 0.95 \
    --max_steps "${MAX_STEPS}" \
    --save_strategy steps \
    --save_steps 50 \
    --save_total_limit 6 \
    --eval_strategy steps \
    --eval_steps 50 \
    --logging_steps 1 \
    --log_entropy true \
    --log_completions true \
    --dataloader_num_workers 4 \
    --dataset_num_proc 4 \
    --seed 42 \
    --report_to tensorboard \
    --logging_dir "${TB_DIR}" \
    --run_name "${RUN_NAME}" \
    --output_dir "${OUTPUT_DIR}"
