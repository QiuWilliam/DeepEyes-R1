#!/usr/bin/env python3
"""Aggregate per-benchmark summaries, compute cross-run Grounding Drift vs Direct baseline, and print Markdown tables."""

from __future__ import annotations

import argparse
import json
import sys
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2]))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.metrics import compute_benchmark_metrics, load_jsonl


BENCHMARKS = ["vstar", "hr_bench_4k", "hr_bench_8k"]


def recompute_run_summaries(run_dir: Path, direct_dir: Optional[Path] = None) -> Dict[str, Any]:
    combined: Dict[str, Any] = {}
    for bench in BENCHMARKS:
        pred_path = run_dir / bench / "predictions.jsonl"
        if not pred_path.exists():
            continue
        records = load_jsonl(pred_path)
        dedup = {str(r["sample_id"]): r for r in records}
        final_records = list(dedup.values())

        direct_records = None
        if direct_dir is not None and direct_dir.resolve() != run_dir.resolve():
            dp = direct_dir / bench / "predictions.jsonl"
            if dp.exists():
                d_recs = load_jsonl(dp)
                direct_records = list({str(r["sample_id"]): r for r in d_recs}.values())

        summary_path = run_dir / bench / "summary.json"
        old_cfg = {}
        if summary_path.exists():
            old_cfg = json.loads(summary_path.read_text(encoding="utf-8")).get("config", {})

        summary = compute_benchmark_metrics(final_records, direct_baseline_records=direct_records)
        if old_cfg:
            summary["config"] = old_cfg
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        combined[bench] = summary

    combined_path = run_dir / "combined_summary.json"
    combined_path.write_text(json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8")
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute summaries & Grounding Drift comparison across eval runs")
    parser.add_argument("--runs", nargs="+", type=Path, required=True, help="Eval run directories under outputs/eval/")
    parser.add_argument("--direct-dir", type=Path, default=None, help="Direct baseline dir for Grounding Drift analysis")
    args = parser.parse_args()

    results: List[tuple[str, Dict[str, Any]]] = []
    for run_dir in args.runs:
        combined = recompute_run_summaries(run_dir, direct_dir=args.direct_dir)
        results.append((run_dir.name, combined))

    print("\n| Run | V* Overall (Attr / Pos) | HR-4K Overall (FSP / FCP) | HR-8K Overall (FSP / FCP) | Avg Calls | V* Avg Max IoU | Tool Regression (V*/4K/8K) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for name, comb in results:
        def fmt_vstar(s: Dict[str, Any]) -> str:
            if not s:
                return "-"
            pc = s.get("per_category_acc", {})
            return f"{s['overall_acc']:.2f} ({pc.get('direct_attributes', 0):.2f} / {pc.get('relative_position', 0):.2f})"

        def fmt_hr(s: Dict[str, Any]) -> str:
            if not s:
                return "-"
            pc = s.get("per_category_acc", {})
            return f"{s['overall_acc']:.2f} ({pc.get('single', 0):.2f} / {pc.get('cross', 0):.2f})"

        calls = [comb[b]["avg_tool_calls"] for b in BENCHMARKS if b in comb]
        avg_calls = f"{sum(calls)/len(calls):.2f}" if calls else "-"
        v_iou = comb.get("vstar", {}).get("grounding", {}).get("avg_max_iou")
        v_iou_str = f"{v_iou:.4f}" if v_iou is not None else "-"

        regs = []
        for b in BENCHMARKS:
            dc = comb.get(b, {}).get("direct_comparison")
            if dc and dc.get("tool_induced_regression_rate_over_direct_right") is not None:
                regs.append(f"{dc['tool_induced_regression_rate_over_direct_right']:.1f}%")
            else:
                regs.append("-")
        reg_str = " / ".join(regs)

        print(
            f"| `{name}` | {fmt_vstar(comb.get('vstar', {}))} | "
            f"{fmt_hr(comb.get('hr_bench_4k', {}))} | "
            f"{fmt_hr(comb.get('hr_bench_8k', {}))} | "
            f"{avg_calls} | {v_iou_str} | {reg_str} |"
        )


if __name__ == "__main__":
    main()
