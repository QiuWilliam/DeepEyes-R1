#!/usr/bin/env python3
"""Unified CLI entrypoint for DeepEyes Route A evaluation (V* Bench, HR-Bench 4K/8K)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Allow running directly as `python src/eval/run_eval.py`
PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2]))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.datasets import DEFAULT_EVAL_ROOT
from src.eval.runner import BenchmarkRunner, EvalConfig
from src.tools.visual_tools import DEFAULT_CROP_MAX_PIXELS, DEFAULT_MAX_PIXELS, DEFAULT_MIN_PIXELS
from src.verifiers.hybrid_verifier import HybridVerifier


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Unified Evaluation Suite for DeepEyes (V*, HR-Bench 4K/8K)")
    parser.add_argument("--run-name", type=str, required=True, help="Output folder name under --output-root")
    parser.add_argument("--model-url", type=str, default="http://127.0.0.1:8000/v1", help="Evaluated model vLLM URL")
    parser.add_argument("--model-api-key", type=str, default="EMPTY")
    parser.add_argument("--served-model-name", type=str, default=None, help="Auto-detected if omitted")
    parser.add_argument("--mode", choices=["direct", "agent"], default="agent")
    parser.add_argument("--toolset", choices=["zoom_in", "multi_tool"], default="zoom_in")
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=["vstar", "hr_bench_4k", "hr_bench_8k"],
        choices=["vstar", "hr_bench_4k", "hr_bench_8k", "hr_ocr_rot", "lowlight_blur"],
    )
    parser.add_argument("--eval-root", type=Path, default=DEFAULT_EVAL_ROOT)
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "outputs" / "eval")
    parser.add_argument("--judge-url", type=str, default=os.environ.get("LLM_AS_A_JUDGE_BASE", "http://127.0.0.1:18901/v1"))
    parser.add_argument("--judge-api-key", type=str, default=os.environ.get("LLM_AS_A_JUDGE_API_KEY", "EMPTY"))
    parser.add_argument("--judge-model", type=str, default=os.environ.get("LLM_AS_A_JUDGE_MODEL", "judge"))
    parser.add_argument("--disable-llm-judge", action="store_true", help="Use Tier-1 CPU rules only")
    parser.add_argument("--max-turns", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-pixels", type=int, default=DEFAULT_MAX_PIXELS)
    parser.add_argument("--crop-max-pixels", type=int, default=DEFAULT_CROP_MAX_PIXELS)
    parser.add_argument("--min-pixels", type=int, default=DEFAULT_MIN_PIXELS)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None, help="Optional max samples per benchmark for smoke test")
    parser.add_argument("--no-resume", action="store_true", help="Overwrite existing predictions.jsonl")
    parser.add_argument(
        "--direct-baseline-dir",
        type=Path,
        default=None,
        help="Optional direct-mode eval output dir (containing <benchmark>/predictions.jsonl) for Grounding Drift comparison",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_root / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    verifier = HybridVerifier(
        judge_base_url=args.judge_url,
        judge_api_key=args.judge_api_key,
        judge_model=args.judge_model,
        enable_llm_judge=not args.disable_llm_judge,
    )
    cfg = EvalConfig(
        model_api_url=args.model_url,
        model_api_key=args.model_api_key,
        served_model_name=args.served_model_name,
        mode=args.mode,
        toolset=args.toolset,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        max_pixels=args.max_pixels,
        crop_max_pixels=args.crop_max_pixels,
        min_pixels=args.min_pixels,
        num_workers=args.num_workers,
    )
    runner = BenchmarkRunner(config=cfg, verifier=verifier)

    all_summaries = {}
    for bench in args.benchmarks:
        direct_pred_path = None
        if args.direct_baseline_dir is not None:
            candidate = args.direct_baseline_dir / bench / "predictions.jsonl"
            if candidate.exists():
                direct_pred_path = candidate
        summary = runner.run_benchmark(
            benchmark=bench,
            output_dir=output_dir,
            eval_root=args.eval_root,
            limit=args.limit,
            resume=not args.no_resume,
            direct_baseline_path=direct_pred_path,
        )
        all_summaries[bench] = summary

    combined_path = output_dir / "combined_summary.json"
    combined_path.write_text(json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n==> All summaries saved to {combined_path}", flush=True)


if __name__ == "__main__":
    main()
