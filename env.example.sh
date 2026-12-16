#!/usr/bin/env bash
# Copy this template to `env.sh` and customize paths for your server:
#   cp env.example.sh env.sh && source env.sh

export PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
export MODEL_ROOT="${MODEL_ROOT:-${PROJECT_ROOT}/models}"
export DATA_ROOT="${DATA_ROOT:-${PROJECT_ROOT}/data}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/outputs}"
export LOG_ROOT="${LOG_ROOT:-${PROJECT_ROOT}/logs}"

# Optional: point to your CUDA 12.4 toolkit and virtualenv
# export CUDA_HOME="/usr/local/cuda-12.4"
# export PATH="${CUDA_HOME}/bin:${PATH}"
# export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
# source /path/to/your/venv/bin/activate

# Optional: redirect HuggingFace / vLLM / Triton caches to a large data disk
export HF_HOME="${HF_HOME:-${PROJECT_ROOT}/cache/huggingface}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${PROJECT_ROOT}/cache/vllm}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${PROJECT_ROOT}/cache/triton}"

# Optional: Tier-2 OpenAI-compatible text Judge endpoint for open-ended VQA verification
# (Tier-1 local CPU rules + math_verify handle ~65%-80% of samples with zero GPU cost)
export LLM_AS_A_JUDGE_BASE="${LLM_AS_A_JUDGE_BASE:-http://127.0.0.1:18901/v1}"
export LLM_AS_A_JUDGE_API_KEY="${LLM_AS_A_JUDGE_API_KEY:-EMPTY}"
export DEEPEYES_REWARD_WORKERS="${DEEPEYES_REWARD_WORKERS:-16}"
