#!/usr/bin/env bash
# Unified 3-GPU parallel full 5-benchmark multi-tool evaluation helper.
# Launches 3 dedicated vLLM servers (1 per GPU), evaluates all 5 benchmarks concurrently
# under the exact Phase 2/3 fair protocol (max_pixels=16384*28*28, temp=0, max_turns=5),
# combines results into ${OUTPUT_ROOT}/eval/<RUN_NAME>/combined_summary.json,
# and cleanly shuts down all 3 vLLM servers on exit.
#
# Usage:
#   bash scripts/eval_model_all5_3gpu.sh <MODEL_PATH> <RUN_NAME> <GPU0> <GPU1> <GPU2> <BASE_PORT>

set -euo pipefail

if [ "$#" -lt 6 ]; then
    echo "Usage: $0 <MODEL_PATH> <RUN_NAME> <GPU0> <GPU1> <GPU2> <BASE_PORT>" >&2
    exit 1
fi

MODEL_PATH="$1"
RUN_NAME="$2"
GPU0="$3"
GPU1="$4"
GPU2="$5"
BASE_PORT="$6"

PORT0=$((BASE_PORT))
PORT1=$((BASE_PORT + 1))
PORT2=$((BASE_PORT + 2))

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

LOG_DIR="${LOG_ROOT}/eval_${RUN_NAME}"
OUT_DIR="${OUTPUT_ROOT}/eval/${RUN_NAME}"
mkdir -p "${LOG_DIR}" "${OUT_DIR}"

PIDS=()
cleanup() {
    for pid in "${PIDS[@]:-}"; do
        if kill -0 "${pid}" 2>/dev/null; then
            kill -TERM "${pid}" 2>/dev/null || true
        fi
    done
    sleep 2
    for pid in "${PIDS[@]:-}"; do
        if kill -0 "${pid}" 2>/dev/null; then
            kill -KILL "${pid}" 2>/dev/null || true
        fi
    done
}
trap cleanup EXIT

echo "[Eval3GPU ${RUN_NAME}] Starting 3 vLLM servers on GPUs ${GPU0},${GPU1},${GPU2} ports ${PORT0},${PORT1},${PORT2}..."
bash "${REPO_ROOT}/scripts/eval/serve_eval_model.sh" "${GPU0}" "${MODEL_PATH}" "${PORT0}" "${RUN_NAME}-0" > "${LOG_DIR}/vllm_0.log" 2>&1 &
PIDS+=($!)
bash "${REPO_ROOT}/scripts/eval/serve_eval_model.sh" "${GPU1}" "${MODEL_PATH}" "${PORT1}" "${RUN_NAME}-1" > "${LOG_DIR}/vllm_1.log" 2>&1 &
PIDS+=($!)
bash "${REPO_ROOT}/scripts/eval/serve_eval_model.sh" "${GPU2}" "${MODEL_PATH}" "${PORT2}" "${RUN_NAME}-2" > "${LOG_DIR}/vllm_2.log" 2>&1 &
PIDS+=($!)

# Wait for all 3 vLLM servers to report /v1/models ready
python3 - "${PORT0}" "${PORT1}" "${PORT2}" <<'PY'
import sys, time, requests
ports = sys.argv[1:]
deadline = time.time() + 300
ready = set()
while time.time() < deadline and len(ready) < len(ports):
    for p in ports:
        if p in ready:
            continue
        try:
            r = requests.get(f"http://127.0.0.1:{p}/v1/models", timeout=2)
            if r.status_code == 200:
                ready.add(p)
                print(f"  [vLLM ready] 127.0.0.1:{p}", flush=True)
        except Exception:
            pass
    if len(ready) < len(ports):
        time.sleep(3)
if len(ready) != len(ports):
    raise SystemExit(f"Timed out waiting for vLLM servers; ready={sorted(ready)}, all={ports}")
PY

DIRECT_DIR="${OUTPUT_ROOT}/eval/_base_direct_all5"
COMMON_ARGS=(
    --mode agent
    --toolset multi_tool
    --max-turns 5
    --max-tokens 2048
    --temperature 0.0
    --num-workers 8
    --direct-baseline-dir "${DIRECT_DIR}"
)

echo "[Eval3GPU ${RUN_NAME}] Launching 3 parallel benchmark workers..."
python3 "${REPO_ROOT}/src/eval/run_eval.py" \
    --run-name "${RUN_NAME}_4k" \
    --model-url "http://127.0.0.1:${PORT0}/v1" \
    --served-model-name "${RUN_NAME}-0" \
    --benchmarks hr_bench_4k \
    "${COMMON_ARGS[@]}" > "${LOG_DIR}/eval_4k.log" 2>&1 &
W0=$!

python3 "${REPO_ROOT}/src/eval/run_eval.py" \
    --run-name "${RUN_NAME}_8k" \
    --model-url "http://127.0.0.1:${PORT1}/v1" \
    --served-model-name "${RUN_NAME}-1" \
    --benchmarks hr_bench_8k \
    "${COMMON_ARGS[@]}" > "${LOG_DIR}/eval_8k.log" 2>&1 &
W1=$!

python3 "${REPO_ROOT}/src/eval/run_eval.py" \
    --run-name "${RUN_NAME}_vrotll" \
    --model-url "http://127.0.0.1:${PORT2}/v1" \
    --served-model-name "${RUN_NAME}-2" \
    --benchmarks vstar hr_ocr_rot lowlight_blur \
    "${COMMON_ARGS[@]}" > "${LOG_DIR}/eval_vrotll.log" 2>&1 &
W2=$!

wait "${W0}"
echo "[Eval3GPU ${RUN_NAME}] hr_bench_4k done."
wait "${W1}"
echo "[Eval3GPU ${RUN_NAME}] hr_bench_8k done."
wait "${W2}"
echo "[Eval3GPU ${RUN_NAME}] vstar + hr_ocr_rot + lowlight_blur done."

# Consolidate all 5 benchmark directories & combined_summary.json into OUT_DIR
python3 - "${RUN_NAME}" <<'PY'
import json, shutil, sys
from pathlib import Path

run_name = sys.argv[1]
eval_root = Path("${OUTPUT_ROOT}/eval")
out_dir = eval_root / run_name
out_dir.mkdir(parents=True, exist_ok=True)

sources = {
    "vstar": eval_root / f"{run_name}_vrotll" / "vstar",
    "hr_bench_4k": eval_root / f"{run_name}_4k" / "hr_bench_4k",
    "hr_bench_8k": eval_root / f"{run_name}_8k" / "hr_bench_8k",
    "hr_ocr_rot": eval_root / f"{run_name}_vrotll" / "hr_ocr_rot",
    "lowlight_blur": eval_root / f"{run_name}_vrotll" / "lowlight_blur",
}

combined = {}
for bench, src_dir in sources.items():
    dst_dir = out_dir / bench
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    shutil.copytree(src_dir, dst_dir)
    combined[bench] = json.loads((dst_dir / "summary.json").read_text(encoding="utf-8"))

combined_path = out_dir / "combined_summary.json"
combined_path.write_text(json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8")

# Print concise summary table
s = combined
avg3 = (s["vstar"]["overall_acc"] + s["hr_bench_4k"]["overall_acc"] + s["hr_bench_8k"]["overall_acc"]) / 3.0
avg5 = sum(s[b]["overall_acc"] for b in sources) / 5.0
print(f"\n=== CONSOLIDATED 5-BENCHMARK SUMMARY: {run_name} ===", flush=True)
for b in sources:
    m = s[b]
    reg = (m.get("direct_comparison") or {}).get("tool_induced_regression_rate_over_direct_right")
    print(f"  {b:14s}: acc={m['overall_acc']:5.2f}% | calls={m['avg_tool_calls']:.2f} | rate={m['tool_call_rate']:5.1f}% | reg={reg}% | tools={m.get('tool_usage_counts')}", flush=True)
print(f"  ==> 3-bench avg = {avg3:.2f}% | 5-bench avg = {avg5:.2f}% | saved to {combined_path}", flush=True)
PY
