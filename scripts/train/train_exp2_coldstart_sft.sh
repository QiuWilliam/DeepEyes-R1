#!/usr/bin/env bash
# Launch 4-GPU (NUMA-0) 7B LoRA Cold-Start SFT for Exp-2 (Phase 2: Multi-Tool + Self-Correction + No-Tool).
# Tuned for 4 x RTX A6000 (49GB VRAM each): bs=4/gpu x 4 gpus x grad_accum=2 => global batch=32, ~38-44GB/GPU.
#
# Usage:
#   bash scripts/train_exp2_coldstart_sft.sh [GPUS] [EPOCHS]
# Default: GPUS="0,1,2,3", EPOCHS=2

set -euo pipefail

GPUS="${1:-0,1,2,3}"
EPOCHS="${2:-2}"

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

export CUDA_VISIBLE_DEVICES="${GPUS}"
export NPROC_PER_NODE=$(echo "${GPUS}" | awk -F',' '{print NF}')
export NCCL_IB_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export MAX_PIXELS=1605632
export IMAGE_MAX_TOKEN_NUM=2048
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

RUN_NAME="exp2_sft_coldstart_7b_lora"
OUTPUT_DIR="${OUTPUT_ROOT}/train/${RUN_NAME}"
TB_DIR="${LOG_ROOT}/tensorboard/${RUN_NAME}"
mkdir -p "${OUTPUT_DIR}" "${TB_DIR}"

echo "[Exp-2 SFT] GPUs=${GPUS} (NPROC=${NPROC_PER_NODE}) | epochs=${EPOCHS} | max_pixels=${MAX_PIXELS}"
echo "[Exp-2 SFT] Output=${OUTPUT_DIR} | TB=${TB_DIR}"

exec swift sft \
    --model ${MODEL_ROOT}/Qwen2.5-VL-7B-Instruct \
    --dataset ${DATA_ROOT}/train/sft_phase2/sft_train.jsonl \
    --val_dataset ${DATA_ROOT}/train/sft_phase2/sft_val.jsonl \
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
    --max_pixels 1605632 \
    --max_length 8192 \
    --truncation_strategy delete \
    --loss_scale default \
    --per_device_train_batch_size 3 \
    --gradient_accumulation_steps 3 \
    --per_device_eval_batch_size 2 \
    --learning_rate 5e-5 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.05 \
    --weight_decay 0.01 \
    --max_grad_norm 1.0 \
    --num_train_epochs "${EPOCHS}" \
    --eval_strategy steps \
    --eval_steps 60 \
    --save_strategy steps \
    --save_steps 60 \
    --save_total_limit 5 \
    --load_best_model_at_end true \
    --metric_for_best_model eval_loss \
    --greater_is_better false \
    --logging_steps 5 \
    --dataloader_num_workers 4 \
    --dataset_num_proc 8 \
    --seed 42 \
    --report_to tensorboard \
    --logging_dir "${TB_DIR}" \
    --run_name "${RUN_NAME}" \
    --output_dir "${OUTPUT_DIR}"
