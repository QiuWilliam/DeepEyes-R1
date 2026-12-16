#!/usr/bin/env bash
# Launch 3-GPU LoRA GRPO training for Exp-3 (Cold-Start SFT + Original Binary Reward + Vanilla GRPO).
# Pairs with `start_exp3_rollout.sh` (1-GPU async vLLM server) -> total 4x RTX A6000.
#
# Strictly starts from merged Phase 2 Cold-Start SFT base (`${OUTPUT_ROOT}/merged/exp2_sft_coldstart_7b`)
# with a FRESH LoRA (r=32, alpha=64, all-linear, frozen ViT/aligner) on the shared Phase 3 Multi-Tool RL
# dataset (`rl_train_multitool_10k.parquet` + `rl_val_multitool_360.parquet`).
#
# Usage:
#   bash scripts/train_exp3_sft_grpo.sh [TRAIN_GPUS] [ROLLOUT_PORT] [MAX_STEPS] [RUN_TAG]
# Default: TRAIN_GPUS="0,1,2", ROLLOUT_PORT=8002, MAX_STEPS=250, RUN_TAG="exp3_sft_grpo_7b_lora"
#
# Optional env overrides for smoke testing:
#   DATASET_PATH=${DATA_ROOT}/train/curated_phase3/rl_smoke_multitool_500.parquet
#   GRAD_ACCUM=8 EVAL_STEPS=50 SAVE_STEPS=50

set -euo pipefail

TRAIN_GPUS="${1:-0,1,2}"
ROLLOUT_PORT="${2:-8002}"
MAX_STEPS="${3:-250}"
RUN_NAME="${4:-exp3_sft_grpo_7b_lora}"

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
export RL_ROTATE_MAX_PIXELS=602112
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

# Shared HybridVerifier -> remote 72B Judge tunnel
export LLM_AS_A_JUDGE_BASE="http://127.0.0.1:18901/v1"
export LLM_AS_A_JUDGE_API_KEY="EMPTY"
export DEEPEYES_REWARD_WORKERS=16

MODEL_PATH="${MODEL_PATH:-${OUTPUT_ROOT}/merged/exp2_sft_coldstart_7b}"
DATASET_PATH="${DATASET_PATH:-${DATA_ROOT}/train/curated_phase3/rl_train_multitool_10k.parquet}"
VAL_DATASET_PATH="${VAL_DATASET_PATH:-${DATA_ROOT}/train/curated_phase3/rl_val_multitool_360.parquet}"
GRAD_ACCUM="${GRAD_ACCUM:-32}"
SAVE_STEPS="${SAVE_STEPS:-50}"
EVAL_STEPS="${EVAL_STEPS:-50}"
EVAL_STRATEGY="${EVAL_STRATEGY:-steps}"

OUTPUT_DIR="${OUTPUT_ROOT}/train/${RUN_NAME}"
TB_DIR="${LOG_ROOT}/tensorboard/${RUN_NAME}"
export DEEPEYES_REWARD_LOG_PATH="${LOG_ROOT}/${RUN_NAME}_reward_metrics.jsonl"

mkdir -p "${OUTPUT_DIR}" "${TB_DIR}"

echo "[Exp-3 Train] Model=${MODEL_PATH}"
echo "[Exp-3 Train] GPUs=${TRAIN_GPUS} (NPROC=${NPROC_PER_NODE}) | Rollout=127.0.0.1:${ROLLOUT_PORT} | max_steps=${MAX_STEPS} | grad_accum=${GRAD_ACCUM}"
echo "[Exp-3 Train] Dataset=${DATASET_PATH} | Val=${VAL_DATASET_PATH}"
echo "[Exp-3 Train] Output=${OUTPUT_DIR} | TB=${TB_DIR} | RewardLog=${DEEPEYES_REWARD_LOG_PATH}"

# Warm up vLLM rollout server with 1 tiny dummy /infer/ before initial weight sync
# (prevents vLLM 0.8.5 cold-start multimodal/CUDA-graph glitch on Step 1)
python3 - "${ROLLOUT_PORT}" <<'PY'
import sys, requests
port = sys.argv[1]
r = requests.get(f"http://127.0.0.1:{port}/health/", timeout=10)
r.raise_for_status()
payload = {
    "infer_requests": [{"messages": [{"role": "user", "content": "Hi"}], "uuid": "warmup_preflight"}],
    "request_config": {"max_tokens": 8, "temperature": 0.0, "return_details": True, "logprobs": True},
}
rw = requests.post(f"http://127.0.0.1:{port}/infer/", json=payload, timeout=60)
rw.raise_for_status()
print(f"[Exp-3 Pre-flight] Rollout server 127.0.0.1:{port} health + warmup OK", flush=True)
PY

exec swift rlhf \
    --rlhf_type grpo \
    --model "${MODEL_PATH}" \
    --dataset "${DATASET_PATH}" \
    --val_dataset "${VAL_DATASET_PATH}" \
    --load_from_cache_file true \
    --use_vllm true \
    --vllm_mode server \
    --vllm_server_host 127.0.0.1 \
    --vllm_server_port "${ROLLOUT_PORT}" \
    --vllm_server_timeout 1800 \
    --vllm_enable_lora false \
    --external_plugins ${REPO_ROOT}/src/plugins/deepeyes_multitool_plugin.py \
    --multi_turn_scheduler deepeyes_multitool_scheduler \
    --max_turns 4 \
    --stop_words '</tool_call>' \
    --reward_funcs deepeyes_multitool_binary_reward \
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
    --gradient_accumulation_steps "${GRAD_ACCUM}" \
    --per_device_eval_batch_size 1 \
    --num_generations_eval 1 \
    --learning_rate 5e-6 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.05 \
    --temperature 0.9 \
    --top_p 0.95 \
    --max_steps "${MAX_STEPS}" \
    --save_strategy steps \
    --save_steps "${SAVE_STEPS}" \
    --save_total_limit 6 \
    --eval_strategy "${EVAL_STRATEGY}" \
    --eval_steps "${EVAL_STEPS}" \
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
