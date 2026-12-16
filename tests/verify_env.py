#!/usr/bin/env python3
"""Verify installed packages, CUDA runtime compatibility, and downloaded assets without claiming GPU memory."""

import importlib
import os
import sys
from pathlib import Path

PACKAGES = [
    "torch",
    "torchvision",
    "vllm",
    "transformers",
    "trl",
    "peft",
    "accelerate",
    "deepspeed",
    "datasets",
    "swift",
    "qwen_vl_utils",
    "math_verify",
    "flash_attn",
    "cv2",
    "PIL",
    "wandb",
    "tensorboard",
    "huggingface_hub",
    "hf_transfer",
    "openai",
    "ray",
]


def main() -> None:
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    print(f"CUDA_HOME: {os.environ.get('CUDA_HOME', 'unset')}")
    print(f"HF_HOME: {os.environ.get('HF_HOME', 'unset')}")
    print("-" * 60)

    failed = []
    for pkg in PACKAGES:
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", "installed")
            print(f"[OK]   {pkg:<18} {ver}")
        except Exception as e:
            print(f"[FAIL] {pkg:<18} {type(e).__name__}: {e}")
            failed.append(pkg)

    print("-" * 60)
    try:
        import torch

        print(f"torch.version.cuda: {torch.version.cuda}")
        print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"torch.cuda.device_count(): {torch.cuda.device_count()}")
            print(f"GPU[0] name: {torch.cuda.get_device_name(0)}")
        print(f"CXX11_ABI: {torch._C._GLIBCXX_USE_CXX11_ABI}")
    except Exception as e:
        print(f"[FAIL] torch CUDA check: {e}")

    print("-" * 60)
    for rel in [
        "repos/DeepEyes",
        "repos/ms-swift",
        "models/Qwen2.5-VL-7B-Instruct",
        "models/Qwen2.5-VL-3B-Instruct",
        "models/DeepEyes-7B",
        "data/eval/vstar_bench",
        "data/eval/HR-Bench",
    ]:
        p = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[1])) / rel
        if p.exists():
            count = sum(1 for _ in p.iterdir())
            print(f"[FOUND]   {p} ({count} entries)")
        else:
            print(f"[MISSING] {p}")

    if failed:
        print(f"\nMissing/failed imports: {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main()
