#!/usr/bin/env python3
"""Extract complete training dynamics (Exp-1..5) and 5-benchmark ablation metrics (all 8 models)."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

OUT_DIR = (Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2])) / "reports/training_and_ablation_analysis")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def parse_step(val: Any) -> int:
    if isinstance(val, int):
        return val
    s = str(val)
    if "/" in s:
        return int(s.split("/")[0])
    return int(float(s))


def load_rl_logging(path: Path, is_exp5: bool = False) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rows = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
    train_raw = [r for r in rows if "loss" in r]
    eval_raw = [r for r in rows if "eval_loss" in r]

    if is_exp5:
        # Segment 1 ran steps 1..224 (idx 0..223); Segment 2 resumed from ckpt-200 for steps 201..250 (idx 224..273).
        # Keep steps 1..200 from seg1 and steps 201..250 from seg2.
        seg1 = [r for r in train_raw[:224] if parse_step(r["global_step/max_steps"]) <= 200]
        seg2 = train_raw[224:]
        train_rows = seg1 + seg2
    else:
        train_rows = train_raw

    def _opt_float(row: Dict[str, Any], key: str) -> Optional[float]:
        v = row.get(key)
        return float(v) if v is not None else None

    # Deduplicate by step keeping latest
    by_step: Dict[int, Dict[str, Any]] = {}
    for r in train_rows:
        st = parse_step(r["global_step/max_steps"])
        by_step[st] = {
            "step": st,
            "loss": _opt_float(r, "loss"),
            "grad_norm": _opt_float(r, "grad_norm"),
            "lr": _opt_float(r, "learning_rate"),
            "reward": _opt_float(r, "reward"),
            "reward_std": _opt_float(r, "reward_std"),
            "frac_reward_zero_std": _opt_float(r, "frac_reward_zero_std"),
            "entropy_mean": _opt_float(r, "entropy/mean"),
            "entropy_min": _opt_float(r, "entropy/min"),
            "entropy_max": _opt_float(r, "entropy/max"),
            "num_turns": _opt_float(r, "num_turns"),
            "mean_len": _opt_float(r, "completions/mean_length"),
            "clipped_ratio": _opt_float(r, "completions/clipped_ratio"),
            "clip_low": _opt_float(r, "clip_ratio/low_mean"),
            "clip_high": _opt_float(r, "clip_ratio/high_mean"),
            "clip_region": _opt_float(r, "clip_ratio/region_mean"),
            "step_time": _opt_float(r, "step_time"),
            "memory_gib": _opt_float(r, "memory(GiB)"),
        }
    train_sorted = [by_step[s] for s in sorted(by_step)]

    eval_by_step: Dict[int, Dict[str, Any]] = {}
    for r in eval_raw:
        st = parse_step(r["global_step/max_steps"])
        eval_by_step[st] = {
            "step": st,
            "eval_reward": float(r.get("eval_reward", 0.0)),
            "eval_reward_std": float(r.get("eval_reward_std", 0.0)),
            "eval_entropy_mean": float(r.get("eval_entropy/mean", 0.0)),
            "eval_num_turns": float(r.get("eval_num_turns", 0.0)),
            "eval_mean_len": float(r.get("eval_completions/mean_length", 0.0)),
        }
    eval_sorted = [eval_by_step[s] for s in sorted(eval_by_step)]
    return train_sorted, eval_sorted


def load_sft_logging(path: Path) -> Dict[str, Any]:
    rows = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
    train = []
    ev = []
    for r in rows:
        if "global_step/max_steps" not in r:
            continue
        st = parse_step(r["global_step/max_steps"])
        if "loss" in r:
            train.append({
                "step": st,
                "loss": float(r["loss"]),
                "token_acc": float(r.get("token_acc", 0.0)),
                "grad_norm": float(r.get("grad_norm", 0.0)),
                "lr": float(r.get("learning_rate", 0.0)),
                "memory_gib": float(r.get("memory(GiB)", 0.0)),
            })
        elif "eval_loss" in r:
            ev.append({
                "step": st,
                "eval_loss": float(r["eval_loss"]),
                "eval_token_acc": float(r.get("eval_token_acc", 0.0)),
            })
    return {"train": train, "eval": ev}


def load_reward_metrics(path: Path, is_exp5: bool = False) -> Dict[str, Any]:
    rows = [json.loads(l) for l in path.open(encoding="utf-8") if l.strip()]
    if is_exp5:
        # Find resume jump index where step drops from 224 -> 200
        jump_idx = None
        for i in range(1, len(rows)):
            if rows[i]["global_step"] < rows[i - 1]["global_step"] - 5:
                jump_idx = i
                break
        assert jump_idx is not None, "Could not locate Exp-5 resume jump in reward_metrics"
        seg1 = rows[:jump_idx]
        seg2 = rows[jump_idx:]
        # Keep train rows < 200 and eval rows <= 200 from seg1, plus all rows from seg2
        clean_rows = [
            r for r in seg1
            if (r["batch_size"] >= 16 and r["global_step"] < 200)
            or (r["batch_size"] < 16 and r["global_step"] <= 200)
        ] + seg2
    else:
        clean_rows = rows

    def aggregate_by_step(subset: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        grouped: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for r in subset:
            grouped[int(r["global_step"])].append(r)
        out = []
        for st in sorted(grouped):
            items = grouped[st]
            tot_n = sum(int(x["batch_size"]) for x in items)

            def wavg(key: str) -> Optional[float]:
                vals = [(float(x[key]), int(x["batch_size"])) for x in items if x.get(key) is not None]
                if not vals:
                    return None
                denom = sum(w for _, w in vals)
                return sum(v * w for v, w in vals) / max(1, denom)

            def sum_key(key: str) -> int:
                return sum(int(x.get(key, 0) or 0) for x in items)

            # Aggregate variant acc weighted by variant n
            var_corr: Dict[str, float] = defaultdict(float)
            var_n: Dict[str, int] = defaultdict(int)
            for x in items:
                pva = x.get("per_variant_acc") or {}
                pvn = x.get("per_variant_n") or {}
                for vk, vn in pvn.items():
                    if vk in pva and vn:
                        var_corr[vk] += float(pva[vk]) * int(vn)
                        var_n[vk] += int(vn)

            # Aggregate source acc
            src_corr: Dict[str, float] = defaultdict(float)
            src_n: Dict[str, int] = defaultdict(int)
            for x in items:
                psa = x.get("per_source_acc") or {}
                psn = x.get("per_source_n") or {}
                if psn:
                    for sk, sn in psn.items():
                        if sk in psa and sn:
                            src_corr[sk] += float(psa[sk]) * int(sn)
                            src_n[sk] += int(sn)

            rot_counts = Counter()
            tool_counts = Counter()
            for x in items:
                for rk, rv in (x.get("rotate_angle_counts") or {}).items():
                    rot_counts[str(rk)] += int(rv)
                for tk, tv in (x.get("tool_type_counts") or {}).items():
                    tool_counts[str(tk)] += int(tv)

            out.append({
                "step": st,
                "n_samples": tot_n,
                "n_calls": len(items),
                "mean_reward": wavg("mean_reward"),
                "overall_acc": wavg("overall_acc"),
                "format_ok_rate": wavg("format_ok_rate"),
                "visual_tool_call_rate": wavg("visual_tool_call_rate"),
                "avg_visual_tool_calls": wavg("avg_visual_tool_calls"),
                "visual_2plus_turn_rate": wavg("visual_2plus_turn_rate"),
                "visual_no_tool_rate": wavg("visual_no_tool_rate"),
                "dup_crop_traj_rate": wavg("dup_crop_traj_rate"),
                "rotated_exact_orient_rate": wavg("rotated_exact_orient_rate"),
                "degraded_mode_match_rate": wavg("degraded_mode_match_rate"),
                "mean_r_eff": wavg("mean_r_eff"),
                "mean_r_proc": wavg("mean_r_proc"),
                "mean_p_invalid": wavg("mean_p_invalid"),
                "false_rotate_calls": sum_key("false_rotate_calls"),
                "invalid_tool_calls": sum_key("invalid_tool_calls"),
                "bad_area_boxes": sum_key("bad_area_boxes"),
                "per_variant_acc": {k: var_corr[k] / var_n[k] for k in sorted(var_n) if var_n[k] > 0},
                "per_source_acc": {k: src_corr[k] / src_n[k] for k in sorted(src_n) if src_n[k] > 0},
                "rotate_angle_counts": dict(rot_counts),
                "tool_type_counts": dict(tool_counts),
            })
        return out

    train_sub = [r for r in clean_rows if r.get("batch_size", 0) >= 16]
    eval_sub = [r for r in clean_rows if r.get("batch_size", 0) < 16]
    return {
        "train": aggregate_by_step(train_sub),
        "eval": aggregate_by_step(eval_sub),
    }


def iou(b1: List[float], b2: List[float]) -> float:
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0:
        return 0.0
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    return inter / max(1e-9, a1 + a2 - inter)


def extract_tool_calls(pred: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract only actually executed tool calls (assistant turns followed by a tool_response)."""
    out = []
    traj = pred.get("trajectory") or []
    for i, st in enumerate(traj):
        if st.get("role") != "assistant":
            continue
        # Only parse tool calls from turns that actually triggered a tool_response (not trailing text after <answer>)
        has_tool_resp = (i + 1 < len(traj) and traj[i + 1].get("role") == "tool_response")
        if not has_tool_resp:
            continue
        for m in re.findall(r"<tool_call>(.*?)</tool_call>", st.get("text") or "", flags=re.DOTALL):
            try:
                d = json.loads(m.strip())
                if isinstance(d, dict):
                    out.append(d)
                    break  # runner executes first tool_call per turn
            except Exception:
                pass
    return out


def compute_eval_ablation() -> Dict[str, Any]:
    eval_root = (Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2])) / "outputs/eval")
    benches = ["vstar", "hr_bench_4k", "hr_bench_8k", "hr_ocr_rot", "lowlight_blur"]

    model_specs = [
        ("base_direct", "Base Direct\n(Qwen2.5-VL-7B)", {
            "vstar": eval_root / "qwen25_vl_7b_base_direct/vstar",
            "hr_bench_4k": eval_root / "qwen25_vl_7b_base_direct/hr_bench_4k",
            "hr_bench_8k": eval_root / "qwen25_vl_7b_base_direct/hr_bench_8k",
            "hr_ocr_rot": eval_root / "qwen25_vl_7b_base_direct_ext/hr_ocr_rot",
            "lowlight_blur": eval_root / "qwen25_vl_7b_base_direct_ext_ll/lowlight_blur",
        }),
        ("official_7b", "Official DeepEyes-7B\n(32xH100 Full)", {
            "vstar": eval_root / "deepeyes_7b_official_agent/vstar",
            "hr_bench_4k": eval_root / "deepeyes_7b_official_agent/hr_bench_4k",
            "hr_bench_8k": eval_root / "deepeyes_7b_official_agent/hr_bench_8k",
            "hr_ocr_rot": eval_root / "deepeyes_7b_official_agent_ext/hr_ocr_rot",
            "lowlight_blur": eval_root / "deepeyes_7b_official_agent_ext_ll/lowlight_blur",
        }),
        ("exp1_baseline", "Exp-1: Zero-CS GRPO\n(4xA6000 Baseline)", {
            "vstar": eval_root / "exp1_baseline_7b_lora_grpo_ckpt250_agent/vstar",
            "hr_bench_4k": eval_root / "exp1_baseline_7b_lora_grpo_ckpt250_agent/hr_bench_4k",
            "hr_bench_8k": eval_root / "exp1_baseline_7b_lora_grpo_ckpt250_agent/hr_bench_8k",
            "hr_ocr_rot": eval_root / "exp1_ckpt250_agent_ext/hr_ocr_rot",
            "lowlight_blur": eval_root / "exp1_ckpt250_agent_ext_ll/lowlight_blur",
        }),
        ("exp2_sft", "Exp-2: Cold-Start SFT\n(Multi-Tool + Self-Corr)", {
            "vstar": eval_root / "exp2_sft_coldstart_7b_multi_vrot/vstar",
            "hr_bench_4k": eval_root / "exp2_sft_coldstart_7b_multi_4k/hr_bench_4k",
            "hr_bench_8k": eval_root / "exp2_sft_coldstart_7b_multi_8k/hr_bench_8k",
            "hr_ocr_rot": eval_root / "exp2_sft_coldstart_7b_multi_rot/hr_ocr_rot",
            "lowlight_blur": eval_root / "exp2_sft_coldstart_7b_multi_ll/lowlight_blur",
        }),
        ("exp3_binary_grpo", "Exp-3: SFT + Binary\nGRPO (ckpt250)", {
            b: eval_root / "exp3_sft_grpo_7b_ckpt250_multi" / b for b in benches
        }),
        ("exp4_comp_grpo", "Exp-4: SFT + Composite\nGRPO (ckpt250)", {
            b: eval_root / "exp4_composite_grpo_7b_ckpt250_multi" / b for b in benches
        }),
        ("exp5_dapo_200", "Exp-5: + Multi-Turn\nDAPO (ckpt200 BestVal)", {
            b: eval_root / "exp5_dapo_7b_ckpt200_multi" / b for b in benches
        }),
        ("exp5_dapo_250", "Exp-5: + Multi-Turn\nDAPO (ckpt250 Final)", {
            b: eval_root / "exp5_dapo_7b_ckpt250_multi" / b for b in benches
        }),
    ]

    # Preload direct baseline acc map for consistent regression rate calculation
    direct_acc: Dict[str, Dict[str, float]] = {}
    for b, bdir in model_specs[0][2].items():
        direct_acc[b] = {
            str(json.loads(l)["sample_id"]): float(json.loads(l)["acc"])
            for l in (bdir / "predictions.jsonl").open(encoding="utf-8") if l.strip()
        }

    results: Dict[str, Any] = {}
    for key, label, bmap in model_specs:
        m_out: Dict[str, Any] = {"label": label, "benchmarks": {}}
        accs, calls, vtoks, dups = [], [], [], []
        false_rot_upright = 0
        for b in benches:
            s = json.loads((bmap[b] / "summary.json").read_text(encoding="utf-8"))
            preds = [json.loads(l) for l in (bmap[b] / "predictions.jsonl").open(encoding="utf-8") if l.strip()]

            # Compute duplicate crop rate (>0.75 IoU between consecutive zoom bboxes) & false rotate
            dup_cnt = 0
            frot_cnt = 0
            rot_angles = Counter()
            rot_exact = 0
            rot_calls_total = 0
            for p in preds:
                tcs = extract_tool_calls(p)
                zoom_boxes = []
                cum_rot = 0
                called_rot = False
                for tc in tcs:
                    nm = tc.get("name")
                    ag = tc.get("arguments") or {}
                    if nm == "image_zoom_in_tool":
                        bb = ag.get("bbox_2d")
                        if isinstance(bb, list) and len(bb) == 4:
                            try:
                                zoom_boxes.append([float(v) for v in bb])
                            except Exception:
                                pass
                    elif nm == "rotate_image":
                        called_rot = True
                        try:
                            ang = int(ag.get("angle", 0)) % 360
                            rot_angles[ang] += 1
                            cum_rot = (cum_rot + ang) % 360
                        except Exception:
                            pass
                if any(iou(zoom_boxes[i], zoom_boxes[i + 1]) > 0.75 for i in range(len(zoom_boxes) - 1)):
                    dup_cnt += 1
                if b in ("vstar", "hr_bench_4k", "hr_bench_8k") and called_rot:
                    frot_cnt += 1
                if b == "hr_ocr_rot" and called_rot:
                    rot_calls_total += 1
                    cat = str(p.get("category", ""))
                    expected = {"rot_90": 270, "rot_180": 180, "rot_270": 90}.get(cat)
                    if expected is not None and cum_rot == expected:
                        rot_exact += 1

            # Regression rate over direct-right samples
            dir_right = 0
            reg_cnt = 0
            gain_cnt = 0
            for p in preds:
                sid = str(p["sample_id"])
                da = direct_acc[b].get(sid, 0.0)
                pa = float(p.get("acc", 0.0))
                if da >= 0.5:
                    dir_right += 1
                    if pa < 0.5:
                        reg_cnt += 1
                elif pa >= 0.5:
                    gain_cnt += 1
            reg_rate = round(reg_cnt / max(1, dir_right) * 100.0, 2)
            dup_rate = round(dup_cnt / max(1, len(preds)) * 100.0, 2)

            grd = s.get("grounding") or {}
            m_out["benchmarks"][b] = {
                "overall_acc": float(s["overall_acc"]),
                "per_category_acc": s.get("per_category_acc") or {},
                "avg_tool_calls": float(s["avg_tool_calls"]),
                "tool_call_rate": float(s.get("tool_call_rate", 0.0)),
                "avg_visual_tokens": float(s.get("avg_visual_tokens", 0.0)),
                "avg_latency_s": float(s.get("avg_latency_s", 0.0)),
                "dup_crop_rate": dup_rate,
                "dup_crop_count": dup_cnt,
                "false_rot_count": frot_cnt,
                "reg_rate": reg_rate,
                "reg_count": reg_cnt,
                "gain_count": gain_cnt,
                "avg_max_iou": grd.get("avg_max_iou"),
                "avg_first_iou": grd.get("avg_first_iou"),
                "avg_last_iou": grd.get("avg_last_iou"),
                "iou_drop_drift_rate": grd.get("iou_drop_drift_rate"),
                "rot_angles": dict(rot_angles),
                "rot_exact_rate": round(rot_exact / rot_calls_total * 100.0, 2) if rot_calls_total else None,
            }
            accs.append(float(s["overall_acc"]))
            calls.append(float(s["avg_tool_calls"]))
            vtoks.append(float(s.get("avg_visual_tokens", 0.0)))
            dups.append(dup_rate)
            false_rot_upright += frot_cnt

        m_out["avg3"] = round(sum(accs[:3]) / 3.0, 2)
        m_out["avg5"] = round(sum(accs) / 5.0, 2)
        m_out["mean_calls"] = round(sum(calls) / 5.0, 2)
        m_out["mean_vtok"] = round(sum(vtoks) / 5.0, 1)
        m_out["mean_dup_rate"] = round(sum(dups) / 5.0, 2)
        m_out["upright_false_rot_total"] = false_rot_upright
        m_out["vstar_first_iou"] = m_out["benchmarks"]["vstar"]["avg_first_iou"]
        m_out["vstar_max_iou"] = m_out["benchmarks"]["vstar"]["avg_max_iou"]
        m_out["vstar_drift"] = m_out["benchmarks"]["vstar"]["iou_drop_drift_rate"]
        results[key] = m_out
    return results


def summarize_rl_run(name: str, tr: List[Dict[str, Any]], ev: List[Dict[str, Any]], rm: Dict[str, Any]) -> Dict[str, Any]:
    def mean_slice(rows: List[Dict[str, Any]], key: str) -> float:
        vals = [float(r[key]) for r in rows if r.get(key) is not None]
        return sum(vals) / len(vals) if vals else float("nan")

    blocks = []
    for lo, hi in [(1, 50), (51, 100), (101, 150), (151, 200), (201, 250)]:
        sub = [r for r in tr if lo <= r["step"] <= hi]
        rm_sub = [r for r in rm["train"] if (lo - 1) <= r["step"] <= (hi - 1)]
        blocks.append({
            "range": f"{lo}-{hi}",
            "reward": round(mean_slice(sub, "reward"), 4),
            "reward_std": round(mean_slice(sub, "reward_std"), 4),
            "zero_std_pct": round(mean_slice(sub, "frac_reward_zero_std") * 100.0, 2),
            "entropy": round(mean_slice(sub, "entropy_mean"), 4),
            "num_turns": round(mean_slice(sub, "num_turns"), 3),
            "mean_len": round(mean_slice(sub, "mean_len"), 1),
            "clip_high": round(mean_slice(sub, "clip_high"), 5),
            "clip_low": round(mean_slice(sub, "clip_low"), 5),
            "rm_acc_pct": round(mean_slice(rm_sub, "overall_acc") * 100.0, 2) if rm_sub else None,
            "rm_fmt_pct": round(mean_slice(rm_sub, "format_ok_rate") * 100.0, 2) if rm_sub else None,
            "rm_tool_rate_pct": round(mean_slice(rm_sub, "visual_tool_call_rate") * 100.0, 2) if rm_sub else None,
            "rm_avg_calls": round(mean_slice(rm_sub, "avg_visual_tool_calls"), 3) if rm_sub else None,
            "rm_2plus_pct": round(mean_slice(rm_sub, "visual_2plus_turn_rate") * 100.0, 2) if rm_sub and rm_sub[0].get("visual_2plus_turn_rate") is not None else None,
            "rm_dup_pct": round(mean_slice(rm_sub, "dup_crop_traj_rate") * 100.0, 2) if rm_sub and rm_sub[0].get("dup_crop_traj_rate") is not None else None,
            "rm_frot_sum": sum(r.get("false_rotate_calls", 0) for r in rm_sub),
        })

    return {
        "n_steps": len(tr),
        "overall_zero_std_pct": round(mean_slice(tr, "frac_reward_zero_std") * 100.0, 2),
        "overall_reward_std": round(mean_slice(tr, "reward_std"), 4),
        "entropy_start10": round(mean_slice(tr[:10], "entropy_mean"), 4),
        "entropy_end10": round(mean_slice(tr[-10:], "entropy_mean"), 4),
        "entropy_min": round(min(r["entropy_mean"] for r in tr), 4),
        "peak_memory_gib": round(max(r["memory_gib"] for r in tr), 2),
        "avg_step_time_s": round(mean_slice(tr, "step_time"), 1),
        "total_hours_est": round(sum(r["step_time"] for r in tr) / 3600.0, 2),
        "blocks": blocks,
        "eval_points": ev,
        "rm_eval_points": rm["eval"],
    }


def main() -> None:
    rl_specs = {
        "exp1": (
            (Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2])) / "outputs/train/exp1_baseline_7b_lora_grpo/v0-20261204-162410/logging.jsonl"),
            (Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2])) / "logs/exp1_baseline_7b_lora_grpo_reward_metrics.jsonl"),
            False,
        ),
        "exp3": (
            (Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2])) / "outputs/train/exp3_sft_grpo_7b_lora/v0-20261214-224321/logging.jsonl"),
            (Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2])) / "logs/exp3_sft_grpo_7b_lora_reward_metrics.jsonl"),
            False,
        ),
        "exp4": (
            (Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2])) / "outputs/train/exp4_composite_grpo_7b_lora/v0-20261215-104249/logging.jsonl"),
            (Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2])) / "logs/exp4_composite_grpo_7b_lora_reward_metrics.jsonl"),
            False,
        ),
        "exp5": (
            (Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2])) / "outputs/train/exp5_dapo_7b_lora/v0-20261216-013235/logging.jsonl"),
            (Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2])) / "logs/exp5_dapo_7b_lora_reward_metrics.jsonl"),
            True,
        ),
    }

    training_data: Dict[str, Any] = {}
    training_summary: Dict[str, Any] = {}
    for k, (log_p, rm_p, is_exp5) in rl_specs.items():
        tr, ev = load_rl_logging(log_p, is_exp5=is_exp5)
        rm = load_reward_metrics(rm_p, is_exp5=is_exp5)
        training_data[k] = {"train": tr, "eval": ev, "rm_train": rm["train"], "rm_eval": rm["eval"]}
        training_summary[k] = summarize_rl_run(k, tr, ev, rm)

    sft_data = load_sft_logging(
        (Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2])) / "outputs/train/exp2_sft_coldstart_7b_lora/v0-20261214-144939/logging.jsonl")
    )
    ablation = compute_eval_ablation()

    payload = {
        "training_series": training_data,
        "training_summary": training_summary,
        "sft_series": sft_data,
        "ablation_eval": ablation,
    }
    out_path = OUT_DIR / "all_training_and_ablation_metrics.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Saved] {out_path}")

    print("\n================ TRAINING DYNAMICS SUMMARY ================")
    for k in ["exp1", "exp3", "exp4", "exp5"]:
        s = training_summary[k]
        print(f"\n[{k.upper()}] steps={s['n_steps']} | zero_std={s['overall_zero_std_pct']}% | rew_std={s['overall_reward_std']} | "
              f"ent: {s['entropy_start10']} -> {s['entropy_end10']} (min {s['entropy_min']}) | peak_mem={s['peak_memory_gib']}GiB | avg_step={s['avg_step_time_s']}s")
        for b in s["blocks"]:
            print(f"  {b['range']:7s}: rew={b['reward']:.4f} std={b['reward_std']:.3f} zs={b['zero_std_pct']:5.1f}% "
                  f"ent={b['entropy']:.4f} turns={b['num_turns']:.2f} len={b['mean_len']:5.1f} "
                  f"rm_acc={b['rm_acc_pct']}% fmt={b['rm_fmt_pct']}% calls={b['rm_avg_calls']} "
                  f"2+t={b['rm_2plus_pct']} dup={b['rm_dup_pct']} frot={b['rm_frot_sum']}")
        print("  Eval points:", [(e["step"], round(e["eval_reward"], 4), round(e["eval_num_turns"], 2), round(e["eval_entropy_mean"], 4)) for e in s["eval_points"]])
        print("  RM Eval pts:", [(e["step"], round((e["overall_acc"] or 0)*100, 2), round((e["format_ok_rate"] or 0)*100, 1), round(e["avg_visual_tool_calls"] or 0, 2), e["false_rotate_calls"]) for e in s["rm_eval_points"]])

    print("\n================ ABLATION EVAL SUMMARY ================")
    for k, m in ablation.items():
        bs = m["benchmarks"]
        print(f"{k:18s} | V*={bs['vstar']['overall_acc']:5.2f} 4K={bs['hr_bench_4k']['overall_acc']:5.2f} "
              f"8K={bs['hr_bench_8k']['overall_acc']:5.2f} | 3avg={m['avg3']:5.2f} | "
              f"Rot={bs['hr_ocr_rot']['overall_acc']:5.2f} LL={bs['lowlight_blur']['overall_acc']:5.2f} | "
              f"5avg={m['avg5']:5.2f} | calls={m['mean_calls']:.2f} vtok={m['mean_vtok']:.0f} "
              f"dup={m['mean_dup_rate']:5.2f}% (4K:{bs['hr_bench_4k']['dup_crop_rate']:5.2f}%) "
              f"frot={m['upright_false_rot_total']:2d} | V*1stIoU={m['vstar_first_iou']} maxIoU={m['vstar_max_iou']} drift={m['vstar_drift']}")


if __name__ == "__main__":
    main()
