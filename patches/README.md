# `ms-swift` Compatibility Patch (`Qwen2.5-VL` + `transformers 4.56` + `vLLM 0.8.5`)

Tested against `ms-swift` commit **`9e4d40c`** (`v4.7.0.dev0`).

## Why This Patch Is Needed

1. **`swift/pipelines/infer/rollout.py`** — Bridges a weight-prefix breaking change between `transformers >= 4.52` and `vLLM 0.8.5`:
   - During live async RL weight sync (`trainer -> vLLM rollout server`), `transformers 4.56` emits `Qwen2.5-VL` parameter names prefixed with `model.visual.*` and `model.language_model.*`.
   - `vLLM 0.8.5`'s `hf_to_vllm_mapper` expects `visual.*` and `model.*`.
   - Without `_compat_normalize_vllm_weight_name`, live weight sync silently fails or raises unmatched parameter errors on Step 1.
2. **`swift/model/models/qwen.py`** — Guards optional `vllm.model_executor.models.qwen3_5` import (`ImportError` fallback) so `ms-swift` loads cleanly on `vLLM 0.8.5.post1` (CUDA 12.4 / Driver 550.67).

## How to Apply

```bash
git clone https://github.com/modelscope/ms-swift.git
cd ms-swift
git checkout 9e4d40c   # or latest compatible commit
git apply /path/to/VisionPilot-R1/patches/ms_swift_qwen25vl_vllm085.patch
pip install -e . -c /path/to/VisionPilot-R1/constraints.txt
```
