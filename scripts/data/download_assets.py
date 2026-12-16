#!/usr/bin/env python3
"""Download base/reference models and datasets into PROJECT_ROOT."""

import argparse
import os
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2]))
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / "cache" / "huggingface"))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(PROJECT_ROOT / "cache" / "huggingface" / "hub"))
os.environ.setdefault("MODELSCOPE_CACHE", str(PROJECT_ROOT / "cache" / "modelscope"))
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

PROXY_KEYS = ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "all_proxy", "ALL_PROXY")

MODELS = {
    "qwen25-vl-7b": {
        "hf": "Qwen/Qwen2.5-VL-7B-Instruct",
        "ms": "Qwen/Qwen2.5-VL-7B-Instruct",
        "dir": PROJECT_ROOT / "models" / "Qwen2.5-VL-7B-Instruct",
    },
    "qwen25-vl-3b": {
        "hf": "Qwen/Qwen2.5-VL-3B-Instruct",
        "ms": "Qwen/Qwen2.5-VL-3B-Instruct",
        "dir": PROJECT_ROOT / "models" / "Qwen2.5-VL-3B-Instruct",
    },
    "deepeyes-7b": {
        "hf": "ChenShawn/DeepEyes-7B",
        "ms": "Lixiang/ChenShawn-DeepEyes-7B",
        "dir": PROJECT_ROOT / "models" / "DeepEyes-7B",
    },
}

EVAL_DATASETS = {
    "vstar": {
        "hf": "craigwu/vstar_bench",
        "ms": None,
        "dir": PROJECT_ROOT / "data" / "eval" / "vstar_bench",
    },
    "hrbench": {
        "hf": "DreamMr/HR-Bench",
        "ms": None,
        "dir": PROJECT_ROOT / "data" / "eval" / "HR-Bench",
        "allow_patterns": ["*.parquet", "README.md", "LICENSE"],
    },
}

TRAIN_DATASETS = {
    "deepeyes-47k": {
        "hf": "ChenShawn/DeepEyes-Datasets-47k",
        "ms": "Lixiang/ChenShawn-DeepEyes-Datasets-47k",
        "dir": PROJECT_ROOT / "data" / "train" / "DeepEyes-Datasets-47k",
    },
}


@contextmanager
def without_proxy():
    saved = {k: os.environ.pop(k) for k in PROXY_KEYS if k in os.environ}
    try:
        yield
    finally:
        os.environ.update(saved)


def _ensure_non_empty(local_dir: Path, label: str) -> None:
    entries = [p for p in local_dir.iterdir() if not p.name.startswith(".cache")]
    if not entries:
        raise RuntimeError(f"Downloaded directory is empty for {label}: {local_dir}")


def download_via_modelscope(repo_id: str, local_dir: Path, repo_type: str = "model", max_workers: int = 8) -> None:
    import time

    with without_proxy():
        from modelscope.hub.snapshot_download import snapshot_download as ms_snapshot_download

        local_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n==> [ModelScope:direct:{repo_type}] Downloading {repo_id} -> {local_dir}", flush=True)
        for attempt in range(1, 21):
            try:
                ms_snapshot_download(
                    repo_id,
                    repo_type=repo_type,
                    local_dir=str(local_dir),
                    max_workers=max_workers,
                )
                break
            except Exception as exc:
                if attempt == 20:
                    raise
                print(f"[ModelScope RETRY {attempt}/20] {type(exc).__name__}: {exc}", flush=True)
                time.sleep(5)
        _ensure_non_empty(local_dir, repo_id)
        print(f"==> [ModelScope:direct] Finished {repo_id}", flush=True)


def _run_hf_subprocess(
    repo_id: str,
    local_dir: Path,
    repo_type: str,
    endpoint: str,
    use_proxy: bool,
    max_workers: int,
    allow_patterns: list[str] | None = None,
) -> None:
    env = os.environ.copy()
    env["HF_ENDPOINT"] = endpoint
    env["HF_HOME"] = str(PROJECT_ROOT / "cache" / "huggingface")
    env["HUGGINGFACE_HUB_CACHE"] = str(PROJECT_ROOT / "cache" / "huggingface" / "hub")
    # Disable hf_xet and hf_transfer over HTTP proxy to avoid stalled downloads on large files
    env["HF_HUB_DISABLE_XET"] = "1"
    env["HF_HUB_ENABLE_HF_TRANSFER"] = "0" if use_proxy else "1"
    env["HF_HUB_DOWNLOAD_TIMEOUT"] = "60"
    if not use_proxy:
        for k in PROXY_KEYS:
            env.pop(k, None)

    code = (
        "import time\n"
        "from huggingface_hub import snapshot_download\n"
        "for attempt in range(1, 41):\n"
        "    try:\n"
        f"        snapshot_download(repo_id={repo_id!r}, repo_type={repo_type!r}, "
        f"local_dir={str(local_dir)!r}, max_workers={max_workers}, "
        f"allow_patterns={allow_patterns!r})\n"
        "        break\n"
        "    except Exception as e:\n"
        "        if attempt == 40:\n"
        "            raise\n"
        "        print(f'[RETRY {attempt}/40] {type(e).__name__}: {e}', flush=True)\n"
        "        time.sleep(3)\n"
    )
    mode = "proxy" if use_proxy else "direct"
    print(f"\n==> [HF:{mode}:{repo_type} @ {endpoint}] Downloading {repo_id} -> {local_dir}", flush=True)
    subprocess.run([sys.executable, "-c", code], env=env, check=True)
    _ensure_non_empty(local_dir, repo_id)
    print(f"==> [HF:{mode}] Finished {repo_id}", flush=True)


def download_via_hf(
    repo_id: str,
    local_dir: Path,
    repo_type: str = "model",
    max_workers: int = 8,
    use_mirror: bool = False,
    allow_patterns: list[str] | None = None,
) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    if use_mirror:
        try:
            _run_hf_subprocess(
                repo_id=repo_id,
                local_dir=local_dir,
                repo_type=repo_type,
                endpoint="https://hf-mirror.com",
                use_proxy=False,
                max_workers=max_workers,
                allow_patterns=allow_patterns,
            )
            return
        except Exception as exc:
            print(f"[WARN] Direct hf-mirror failed for {repo_id} ({exc}); falling back to huggingface.co...", flush=True)

    _run_hf_subprocess(
        repo_id=repo_id,
        local_dir=local_dir,
        repo_type=repo_type,
        endpoint="https://huggingface.co",
        use_proxy=True,
        max_workers=max_workers,
        allow_patterns=allow_patterns,
    )


def download_entry(entry: dict, repo_type: str, backend: str, use_mirror: bool, max_workers: int) -> None:
    local_dir = entry["dir"]
    allow_patterns = entry.get("allow_patterns")
    if backend == "modelscope" and entry["ms"]:
        try:
            download_via_modelscope(entry["ms"], local_dir, repo_type=repo_type, max_workers=max_workers)
            return
        except Exception as exc:
            print(f"[WARN] ModelScope failed for {entry['ms']} ({exc}); falling back to HuggingFace...", flush=True)
    download_via_hf(
        entry["hf"],
        local_dir,
        repo_type=repo_type,
        max_workers=max_workers,
        use_mirror=use_mirror,
        allow_patterns=allow_patterns,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download DeepEyes project models and datasets")
    parser.add_argument(
        "--models",
        nargs="*",
        default=["qwen25-vl-7b", "qwen25-vl-3b", "deepeyes-7b"],
        choices=list(MODELS.keys()),
    )
    parser.add_argument(
        "--eval-datasets",
        nargs="*",
        default=[],
        choices=list(EVAL_DATASETS.keys()),
    )
    parser.add_argument(
        "--train-datasets",
        nargs="*",
        default=[],
        choices=list(TRAIN_DATASETS.keys()),
    )
    parser.add_argument(
        "--backend",
        choices=["modelscope", "hf"],
        default="modelscope",
        help="Preferred download backend (falls back to hf when unavailable)",
    )
    parser.add_argument("--hf-mirror", action="store_true", help="Try direct https://hf-mirror.com before huggingface.co")
    parser.add_argument("--dir-suffix", type=str, default="", help="Optional suffix appended to local target directory")
    parser.add_argument("--max-workers", type=int, default=8)
    args = parser.parse_args()

    def with_suffix(entry: dict) -> dict:
        if not args.dir_suffix:
            return entry
        updated = dict(entry)
        updated["dir"] = Path(f"{entry['dir']}{args.dir_suffix}")
        return updated

    for key in args.models:
        download_entry(
            with_suffix(MODELS[key]),
            repo_type="model",
            backend=args.backend,
            use_mirror=args.hf_mirror,
            max_workers=args.max_workers,
        )

    for key in args.eval_datasets:
        download_entry(
            EVAL_DATASETS[key],
            repo_type="dataset",
            backend=args.backend,
            use_mirror=args.hf_mirror,
            max_workers=args.max_workers,
        )

    for key in args.train_datasets:
        download_entry(
            TRAIN_DATASETS[key],
            repo_type="dataset",
            backend=args.backend,
            use_mirror=args.hf_mirror,
            max_workers=args.max_workers,
        )


if __name__ == "__main__":
    main()
