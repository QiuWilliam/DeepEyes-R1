#!/usr/bin/env bash
# Launch Multi-Turn DAPO LoRA training for Exp-5 (Cold-Start SFT + Identical Composite Reward + DAPO).
# Pairs with `start_exp5_rollout.sh` on NUMA-0 (default: Train GPUs 0,1 + Rollout GPU 2; or 0,1,2 + 3 when 4 GPUs free).
#
# Pure algorithm ablation vs Exp-4:
#   - IDENTICAL starting checkpoint (`exp2_sft_coldstart_7b`), dataset (`rl_train_multitool_10k`),
#     LoRA config (`r=32/alpha=64`, frozen ViT/Aligner), global generation batch (`96 = 16 prompts x G=6`),
#     and IDENTICAL reward function (`deepeyes_multitool_composite_reward`).
#   - ONLY change is upgrading Vanilla GRPO -> Multi-Turn DAPO:
#       1. Clip-Higher: `--epsilon 0.2 --epsilon_high 0.28` + `--num_iterations 2` (so pi_new/pi_old activates Clip-Higher)
#       2. Dynamic Sampling: `--dynamic_sample true --max_resample_times 3` (replaces std=0 groups)
#       3. Token-Level Policy Gradient Loss: `--loss_type dapo` (removes multi-turn length bias)
#       4. Overlong Filtering: `--overlong_filter true` (masks hard-truncated completions out of PG loss)
#
# Usage:
#   bash scripts/train_exp5_dapo.sh [TRAIN_GPUS] [ROLLOUT_PORT] [MAX_STEPS] [RUN_TAG]
# Default: TRAIN_GPUS="0,1", ROLLOUT_PORT=8005, MAX_STEPS=250, RUN_TAG="exp5_dapo_7b_lora"

set -euo pipefail

TRAIN_GPUS="${1:-0,1}"
ROLLOUT_PORT="${2:-8005}"
MAX_STEPS="${3:-250}"
RUN_NAME="${4:-exp5_dapo_7b_lora}"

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
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY

export CUDA_VISIBLE_DEVICES="${TRAIN_GPUS}"
export NPROC_PER_NODE=$(echo "${TRAIN_GPUS}" | awk -F',' '{print NF}')
export NCCL_IB_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MAX_PIXELS=602112
export RL_MAX_PIXELS=602112
export RL_CROP_MAX_PIXELS=301056
export RL_ROTATE_MAX_PIXELS=602112
export RL_MAX_TURNS=4
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

# Shared HybridVerifier -> remote 72B Judge tunnel
export LLM_AS_A_JUDGE_BASE="http://127.0.0.1:18901/v1"
export LLM_AS_A_JUDGE_API_KEY="EMPTY"
export DEEPEYES_REWARD_WORKERS=16

MODEL_PATH="${MODEL_PATH:-${OUTPUT_ROOT}/merged/exp2_sft_coldstart_7b}"
DATASET_PATH="${DATASET_PATH:-${DATA_ROOT}/train/curated_phase3/rl_train_multitool_10k.parquet}"
VAL_DATASET_PATH="${VAL_DATASET_PATH:-${DATA_ROOT}/train/curated_phase3/rl_val_multitool_360.parquet}"
PER_DEVICE_BS="${PER_DEVICE_BS:-1}"
# Auto-keep global generation batch = 96 (16 prompts x G=6) regardless of 2 or 3 train GPUs
DEFAULT_GA=$(( 96 / (NPROC_PER_NODE * PER_DEVICE_BS) ))
GRAD_ACCUM="${GRAD_ACCUM:-${DEFAULT_GA}}"
EVAL_BS="${EVAL_BS:-9}"
GRAD_CKPT="${GRAD_CKPT:-false}"
NUM_ITERATIONS="${NUM_ITERATIONS:-2}"
EPSILON="${EPSILON:-0.2}"
EPSILON_HIGH="${EPSILON_HIGH:-0.28}"
MAX_RESAMPLE="${MAX_RESAMPLE:-3}"
SAVE_STEPS="${SAVE_STEPS:-50}"
EVAL_STEPS="${EVAL_STEPS:-50}"
EVAL_STRATEGY="${EVAL_STRATEGY:-steps}"

OUTPUT_DIR="${OUTPUT_ROOT}/train/${RUN_NAME}"
TB_DIR="${LOG_ROOT}/tensorboard/${RUN_NAME}"
export DEEPEYES_REWARD_LOG_PATH="${LOG_ROOT}/${RUN_NAME}_reward_metrics.jsonl"
RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-}"
EXTRA_ARGS=()
if [ -n "${RESUME_FROM_CHECKPOINT}" ]; then
    OUTPUT_DIR="$(dirname "${RESUME_FROM_CHECKPOINT}")"
    EXTRA_ARGS+=(--resume_from_checkpoint "${RESUME_FROM_CHECKPOINT}" --add_version false)
fi

mkdir -p "${OUTPUT_DIR}" "${TB_DIR}"

echo "[Exp-5 DAPO] Model=${MODEL_PATH}"
echo "[Exp-5 DAPO] GPUs=${TRAIN_GPUS} (NPROC=${NPROC_PER_NODE}) | Rollout=127.0.0.1:${ROLLOUT_PORT} | max_steps=${MAX_STEPS}"
echo "[Exp-5 DAPO] bs=${PER_DEVICE_BS} | grad_accum=${GRAD_ACCUM} (global=96) | eval_bs=${EVAL_BS} | grad_ckpt=${GRAD_CKPT}"
echo "[Exp-5 DAPO] DAPO: loss_type=dapo | eps=[${EPSILON},${EPSILON_HIGH}] | num_iter=${NUM_ITERATIONS} | dynamic_sample=true(max=${MAX_RESAMPLE}) | overlong_filter=true"
echo "[Exp-5 DAPO] Dataset=${DATASET_PATH} | Val=${VAL_DATASET_PATH}"
echo "[Exp-5 DAPO] Output=${OUTPUT_DIR} | TB=${TB_DIR} | RewardLog=${DEEPEYES_REWARD_LOG_PATH}"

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
print(f"[Exp-5 Pre-flight] Rollout server 127.0.0.1:{port} health + warmup OK", flush=True)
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
    --reward_funcs deepeyes_multitool_composite_reward \
    --tuner_type lora \
    --lora_rank 32 \
    --lora_alpha 64 \
    --target_modules all-linear \
    --freeze_vit true \
    --freeze_aligner true \
    --torch_dtype bfloat16 \
    --attn_impl flash_attn \
    --gradient_checkpointing "${GRAD_CKPT}" \
    --deepspeed zero2 \
    --max_pixels 602112 \
    --max_completion_length 2048 \
    --loss_type dapo \
    --epsilon "${EPSILON}" \
    --epsilon_high "${EPSILON_HIGH}" \
    --num_iterations "${NUM_ITERATIONS}" \
    --dynamic_sample true \
    --max_resample_times "${MAX_RESAMPLE}" \
    --overlong_filter true \
    --beta 0.0 \
    --num_generations 6 \
    --per_device_train_batch_size "${PER_DEVICE_BS}" \
    --gradient_accumulation_steps "${GRAD_ACCUM}" \
    --per_device_eval_batch_size "${EVAL_BS}" \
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
    --output_dir "${OUTPUT_DIR}" \
    "${EXTRA_ARGS[@]}"
