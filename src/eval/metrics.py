"""Metrics aggregation: accuracy, tool efficiency, visual tokens, Grounding IoU, and Grounding Drift."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional


def _safe_mean(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return float(sum(values) / len(values))


def compute_benchmark_metrics(
    records: List[Dict[str, Any]],
    direct_baseline_records: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compute comprehensive accuracy, efficiency, grounding IoU, and Grounding Drift statistics."""
    n = len(records)
    if n == 0:
        return {"num_samples": 0}

    overall_acc = sum(float(r.get("acc", 0.0)) for r in records) / n * 100.0

    # Per-category accuracy
    cat_groups: Dict[str, List[float]] = defaultdict(list)
    for r in records:
        cat_groups[str(r.get("category", "unknown"))].append(float(r.get("acc", 0.0)))
    per_category_acc = {
        cat: round(sum(vals) / len(vals) * 100.0, 2) for cat, vals in sorted(cat_groups.items())
    }
    macro_category_acc = (
        round(sum(per_category_acc.values()) / len(per_category_acc), 2) if per_category_acc else overall_acc
    )

    # Tool calling & efficiency stats
    tool_calls = [int(r.get("num_tool_calls", 0)) for r in records]
    valid_calls = [int(r.get("num_valid_tool_calls", 0)) for r in records]
    invalid_calls = [int(r.get("num_invalid_tool_calls", 0)) for r in records]
    vis_tokens = [int(r.get("visual_tokens", 0)) for r in records]
    latencies = [float(r.get("latency_s", 0.0)) for r in records]

    used_tool_count = sum(1 for c in tool_calls if c > 0)
    tool_name_counts = Counter()
    for r in records:
        for t in r.get("tools_used", []):
            tool_name_counts[t] += 1

    # Verifier tier distribution (shows how much load Tier 1 rules saved from Tier 2 72B Judge!)
    tier_counts = Counter(str(r.get("judge_tier", "unknown")) for r in records)
    status_counts = Counter(str(r.get("status", "unknown")) for r in records)

    # Grounding IoU & within-trajectory Grounding Drift (on samples with GT bboxes, e.g., V* Bench)
    max_ious = [float(r["max_iou"]) for r in records if r.get("max_iou") is not None]
    first_ious = [float(r["first_iou"]) for r in records if r.get("first_iou") is not None]
    last_ious = [float(r["last_iou"]) for r in records if r.get("last_iou") is not None]

    # Multi-turn IoU-drop Grounding Drift: >=2 valid crops where first_iou > last_iou AND final answer is wrong
    multi_crop_with_gt = [
        r for r in records if r.get("turn_ious") and len(r["turn_ious"]) >= 2
    ]
    iou_drop_drift_cases = [
        r
        for r in multi_crop_with_gt
        if float(r["turn_ious"][0]) > float(r["turn_ious"][-1]) + 1e-6 and float(r.get("acc", 0.0)) < 0.5
    ]

    # Good-crop-but-wrong cases (max_iou >= 0.3 yet answered wrong)
    good_crop_cases = [r for r in records if r.get("max_iou") is not None and float(r["max_iou"]) >= 0.3]
    good_crop_wrong = [r for r in good_crop_cases if float(r.get("acc", 0.0)) < 0.5]

    summary: Dict[str, Any] = {
        "num_samples": n,
        "overall_acc": round(overall_acc, 2),
        "macro_category_acc": macro_category_acc,
        "per_category_acc": per_category_acc,
        "avg_tool_calls": round(sum(tool_calls) / n, 3),
        "avg_valid_tool_calls": round(sum(valid_calls) / n, 3),
        "avg_invalid_tool_calls": round(sum(invalid_calls) / n, 3),
        "tool_call_rate": round(used_tool_count / n * 100.0, 2),
        "tool_usage_counts": dict(tool_name_counts),
        "avg_visual_tokens": round(sum(vis_tokens) / n, 1),
        "avg_latency_s": round(sum(latencies) / n, 2),
        "judge_tier_counts": dict(tier_counts),
        "rule_hit_rate": round(
            (tier_counts.get("rule", 0) + tier_counts.get("math_verify", 0)) / n * 100.0, 2
        ),
        "status_counts": dict(status_counts),
        "grounding": {
            "num_with_gt_and_crop": len(max_ious),
            "avg_max_iou": round(_safe_mean(max_ious), 4) if max_ious else None,
            "avg_first_iou": round(_safe_mean(first_ious), 4) if first_ious else None,
            "avg_last_iou": round(_safe_mean(last_ious), 4) if last_ious else None,
            "iou_ge_0.5_rate": (
                round(sum(1 for v in max_ious if v >= 0.5) / len(max_ious) * 100.0, 2) if max_ious else None
            ),
            "multi_crop_count": len(multi_crop_with_gt),
            "iou_drop_drift_count": len(iou_drop_drift_cases),
            "iou_drop_drift_rate": (
                round(len(iou_drop_drift_cases) / len(multi_crop_with_gt) * 100.0, 2)
                if multi_crop_with_gt
                else None
            ),
            "good_crop_wrong_rate": (
                round(len(good_crop_wrong) / len(good_crop_cases) * 100.0, 2) if good_crop_cases else None
            ),
        },
    }

    # Optional cross-run Grounding Drift comparison against Direct (0-tool) baseline
    if direct_baseline_records:
        direct_map = {str(r["sample_id"]): r for r in direct_baseline_records}
        overlap = 0
        direct_right = 0
        regression_all = 0
        regression_with_tool = 0
        gain_all = 0
        gain_with_tool = 0
        for r in records:
            sid = str(r["sample_id"])
            if sid not in direct_map:
                continue
            overlap += 1
            d_acc = float(direct_map[sid].get("acc", 0.0)) >= 0.5
            a_acc = float(r.get("acc", 0.0)) >= 0.5
            used_tool = int(r.get("num_tool_calls", 0)) > 0
            if d_acc:
                direct_right += 1
                if not a_acc:
                    regression_all += 1
                    if used_tool:
                        regression_with_tool += 1
            elif a_acc:
                gain_all += 1
                if used_tool:
                    gain_with_tool += 1

        summary["direct_comparison"] = {
            "overlap_samples": overlap,
            "direct_right_count": direct_right,
            "tool_induced_regression_count": regression_with_tool,
            "tool_induced_regression_rate_over_direct_right": (
                round(regression_with_tool / direct_right * 100.0, 2) if direct_right else None
            ),
            "total_regression_count": regression_all,
            "tool_gain_count": gain_with_tool,
            "total_gain_count": gain_all,
        }

    return summary


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out
