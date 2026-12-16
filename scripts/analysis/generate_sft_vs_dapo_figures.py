#!/usr/bin/env python3
"""Generate publication-quality comparison charts & annotated Case Study panels for SFT-Only (Exp-2) vs Multi-Turn DAPO (Exp-5)."""

from __future__ import annotations

import json
import re
import sys
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2]))))
from src.eval.datasets import iter_benchmark_samples
from src.tools.visual_tools import VisualToolExecutor

# Configure clean Chinese + English typography
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 180

OUT_DIR = (Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2])) / "reports/sft_vs_exp5_analysis")
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

C_SFT = "#E07A5F"     # warm terracotta (Exp-2 SFT-Only)
C_RL = "#2A9D8F"      # deep teal (Exp-5 Multi-Turn DAPO)
C_OFF = "#264653"     # slate navy (32xH100 Official)
C_GOLD = "#E9C46A"    # gold (GT / accent)
C_RED = "#D62828"     # error / SFT wrong
C_GREEN = "#2B9348"   # success / RL right
C_GRAY = "#6C757D"


def extract_tcs(pred: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for s in (pred.get("trajectory") or []):
        if s.get("role") == "assistant":
            for m in re.findall(r"<tool_call>(.*?)</tool_call>", s.get("text") or "", flags=re.DOTALL):
                try:
                    d = json.loads(m.strip())
                    if isinstance(d, dict):
                        out.append(d)
                except Exception:
                    pass
    return out


def make_fig1_dashboard() -> None:
    d = json.loads((OUT_DIR / "metrics_comparison.json").read_text(encoding="utf-8"))
    sft_m, rl_m, flips = d["sft_only"], d["exp5_dapo"], d["flips"]
    benches = ["vstar", "hr_bench_4k", "hr_bench_8k", "hr_ocr_rot", "lowlight_blur"]
    labels = ["V* Bench", "HR-4K", "HR-8K", "HR-OCR-Rot", "LowLight-Blur"]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6))
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "Exp-2 (Cold-Start SFT-Only) vs Exp-5 (Multi-Turn DAPO, ckpt-250) 全五榜综合对比",
        fontsize=15.5, fontweight="bold", y=0.975, color="#1D3557",
    )

    # -------- Panel A: Accuracy across 5 benchmarks + 3-avg & 5-avg --------
    ax = axes[0, 0]
    x_labels = labels + ["三榜均分", "五榜均分"]
    sft_acc = [sft_m[b]["overall_acc"] for b in benches]
    rl_acc = [rl_m[b]["overall_acc"] for b in benches]
    sft_acc += [sum(sft_acc[:3]) / 3, sum(sft_acc) / 5]
    rl_acc += [sum(rl_acc[:3]) / 3, sum(rl_acc) / 5]
    x = np.arange(len(x_labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, sft_acc, w, label="Exp-2: SFT-Only (ckpt-240)", color=C_SFT, alpha=0.90, edgecolor="white")
    b2 = ax.bar(x + w / 2, rl_acc, w, label="Exp-5: Multi-Turn DAPO (ckpt-250)", color=C_RL, alpha=0.95, edgecolor="white")
    ax.axhline(76.79, color=C_OFF, linestyle="--", linewidth=1.3, alpha=0.75, label="32×H100 官方 DeepEyes-7B 均分 (76.79%)")
    ax.axvline(4.5, color="#CCCCCC", linestyle=":", linewidth=1.2)
    for idx, (v1, v2) in enumerate(zip(sft_acc, rl_acc)):
        ax.text(idx - w / 2, v1 + 0.35, f"{v1:.1f}", ha="center", va="bottom", fontsize=7.8, color="#8C3B28")
        delta = v2 - v1
        col = C_GREEN if delta >= 0 else C_RED
        ax.text(idx + w / 2, v2 + 0.35, f"{v2:.1f}\n({delta:+.2f})", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)
    ax.set_ylim(68, 91.5)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=9, rotation=12)
    ax.set_ylabel("准确率 (%)", fontsize=10)
    ax.set_title("(A) 全 5 榜与综合均分对比（4/5 胜出，五榜均分 +0.81%）", fontsize=11, fontweight="bold", pad=8)
    ax.legend(loc="upper right", fontsize=8.3, frameon=True, facecolor="#F8F9FA")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # -------- Panel B: Tool Call Count Distribution (0 / 1 / 2+ calls) --------
    ax = axes[0, 1]
    y_pos = np.arange(len(benches) * 2)
    y_labels = []
    c0, c1, c2 = [], [], []
    for b, lbl in zip(benches, labels):
        for tag, m in [("SFT", sft_m[b]), ("RL", rl_m[b])]:
            y_labels.append(f"{lbl} ({tag})")
            h = m["calls_hist_pct"]
            c0.append(h["0"])
            c1.append(h["1"])
            c2.append(h["2"] + h["3"])
    c0, c1, c2 = np.array(c0), np.array(c1), np.array(c2)
    ax.barh(y_pos, c0, height=0.68, color="#8D99AE", label="0 次调用 (直答)")
    ax.barh(y_pos, c1, left=c0, height=0.68, color=C_RL, label="1 次调用 (一击命中)")
    ax.barh(y_pos, c2, left=c0 + c1, height=0.68, color=C_SFT, label="2+ 次调用 (多轮/重复)")
    for i in range(len(y_pos)):
        if c0[i] >= 8:
            ax.text(c0[i] / 2, i, f"{c0[i]:.0f}%", va="center", ha="center", fontsize=7.5, color="white", fontweight="bold")
        if c1[i] >= 12:
            ax.text(c0[i] + c1[i] / 2, i, f"{c1[i]:.1f}%", va="center", ha="center", fontsize=7.8, color="white", fontweight="bold")
        if c2[i] >= 10:
            ax.text(c0[i] + c1[i] + c2[i] / 2, i, f"{c2[i]:.1f}%", va="center", ha="center", fontsize=7.8, color="white", fontweight="bold")
    for sep in [1.5, 3.5, 5.5, 7.5]:
        ax.axhline(sep, color="#DDDDDD", linewidth=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_labels, fontsize=8.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("样本占比 (%)", fontsize=10)
    ax.set_title("(B) 工具调用次数分布：RL 打破 SFT 的 40–79% 仪式化两轮习惯", fontsize=11, fontweight="bold", pad=8)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=8.5, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # -------- Panel C: Efficiency, Grounding, Format & Response Length --------
    ax = axes[1, 0]
    metrics_names = [
        "平均调用轮次\n(越低越省)",
        "相邻重复裁剪率%\n(越低越好)",
        "回复总Token\n(÷100)",
        "V* 首轮IoU\n(×100, 越高越准)",
        "V* 好框答错率%\n(越低越好)",
        "旋转精确摆正率%\n(调旋时, 越高越好)",
    ]
    macro_calls_s = sum(sft_m[b]["avg_tool_calls"] for b in benches) / 5
    macro_calls_r = sum(rl_m[b]["avg_tool_calls"] for b in benches) / 5
    macro_dup_s = sum(sft_m[b]["dup_crop_rate"] for b in benches) / 5
    macro_dup_r = sum(rl_m[b]["dup_crop_rate"] for b in benches) / 5
    macro_tok_s = sum(sft_m[b]["avg_total_tokens"] for b in benches) / 5 / 100.0
    macro_tok_r = sum(rl_m[b]["avg_total_tokens"] for b in benches) / 5 / 100.0
    v_1st_s = sft_m["vstar"]["grounding"]["avg_first_iou"] * 100.0
    v_1st_r = rl_m["vstar"]["grounding"]["avg_first_iou"] * 100.0
    v_gcw_s = sft_m["vstar"]["grounding"]["good_crop_wrong_rate"]
    v_gcw_r = rl_m["vstar"]["grounding"]["good_crop_wrong_rate"]
    rot_ex_s = sft_m["hr_ocr_rot"]["rot_stats"]["exact_if_rot_pct"]
    rot_ex_r = rl_m["hr_ocr_rot"]["rot_stats"]["exact_if_rot_pct"]

    # Normalize bars visually by displaying actual values with side-by-side normalized ratio (SFT=100% baseline)
    raw_s = [macro_calls_s, macro_dup_s, macro_tok_s, v_1st_s, v_gcw_s, rot_ex_s]
    raw_r = [macro_calls_r, macro_dup_r, macro_tok_r, v_1st_r, v_gcw_r, rot_ex_r]
    raw_lbl_s = [f"{macro_calls_s:.2f}", f"{macro_dup_s:.2f}%", f"{macro_tok_s*100:.1f}", f"{v_1st_s/100:.4f}", f"{v_gcw_s:.1f}%", f"{rot_ex_s:.1f}%"]
    raw_lbl_r = [f"{macro_calls_r:.2f}", f"{macro_dup_r:.2f}%", f"{macro_tok_r*100:.1f}", f"{v_1st_r/100:.4f}", f"{v_gcw_r:.1f}%", f"{rot_ex_r:.1f}%"]
    # Plot log/max-normalized bars so all 6 heterogeneous metrics read cleanly
    norm_s = [s / max(s, r) * 100 for s, r in zip(raw_s, raw_r)]
    norm_r = [r / max(s, r) * 100 for s, r in zip(raw_s, raw_r)]
    mx = np.arange(len(metrics_names))
    ax.bar(mx - w / 2, norm_s, w, color=C_SFT, alpha=0.90, label="SFT-Only")
    ax.bar(mx + w / 2, norm_r, w, color=C_RL, alpha=0.95, label="Exp-5 DAPO")
    for i in range(len(mx)):
        ax.text(i - w / 2, norm_s[i] + 2, raw_lbl_s[i], ha="center", va="bottom", fontsize=7.8, color="#8C3B28")
        ax.text(i + w / 2, norm_r[i] + 2, raw_lbl_r[i], ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1A6E63")
    ax.set_ylim(0, 120)
    ax.set_xticks(mx)
    ax.set_xticklabels(metrics_names, fontsize=8.1)
    ax.set_ylabel("相对量级 (% of max)", fontsize=9.5)
    ax.set_title("(C) 关键行为与效率指标（标注为真实数值；V* 首轮 IoU 飙升 5.7×）", fontsize=11, fontweight="bold", pad=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # -------- Panel D: Paired Sample Flip Breakdown (RL wins vs SFT wins) --------
    ax = axes[1, 1]
    rl_wins = [flips[b]["sft_fail_rl_pass"] for b in benches]
    sft_wins = [-flips[b]["sft_pass_rl_fail"] for b in benches]
    fx = np.arange(len(benches))
    ax.bar(fx, rl_wins, width=0.52, color=C_GREEN, alpha=0.88, label="SFT 失败 → RL 成功 (RL 净赚)")
    ax.bar(fx, sft_wins, width=0.52, color=C_RED, alpha=0.78, label="SFT 成功 → RL 失败 (退化回撤)")
    ax.axhline(0, color="#333333", linewidth=1.0)
    for i, (rw, sw) in enumerate(zip(rl_wins, sft_wins)):
        net = rw + sw
        ax.text(i, rw + 0.8, f"+{rw}", ha="center", va="bottom", fontsize=9, fontweight="bold", color=C_GREEN)
        ax.text(i, sw - 0.9, f"{sw}", ha="center", va="top", fontsize=9, fontweight="bold", color=C_RED)
        ax.text(i, max(rw, 12) + 4.8, f"净增 {net:+d}", ha="center", va="bottom", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#E8F5E9" if net >= 0 else "#FFEBEE", edgecolor="none"),
                color="#1B5E20" if net >= 0 else "#B71C1C", fontweight="bold")
    ax.set_ylim(-31, 36)
    ax.set_xticks(fx)
    ax.set_xticklabels(labels, fontsize=9.2)
    ax.set_ylabel("反转样本数（题）", fontsize=10)
    ax.set_title("(D) 逐题成对反转统计（总计 RL 翻盘 84 题 vs 75 题，V* 相对位置 +10.5%）", fontsize=11, fontweight="bold", pad=8)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0, 0.02, 1, 0.945])
    out_path = FIG_DIR / "fig1_metrics_dashboard.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path}")


def load_samples_by_id(needed: Dict[str, List[str]]) -> Dict[str, Any]:
    found = {}
    for bench, ids in needed.items():
        id_set = set(ids)
        for sample in iter_benchmark_samples(bench):
            if sample.sample_id in id_set:
                found[sample.sample_id] = sample
                if len(id_set.intersection(found.keys())) == len(id_set):
                    break
    return found


def replay_tools(ori_img: Image.Image, input_size: Tuple[int, int], tcs: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Image.Image]]:
    """Replay exact tool calls with VisualToolExecutor and return per-step metadata & output PIL images."""
    ex = VisualToolExecutor(
        ori_img,
        input_size=tuple(int(v) for v in input_size),
        allowed_tools=("image_zoom_in_tool", "rotate_image", "enhance_crop"),
        crop_max_pixels=2048 * 28 * 28,
        rotate_max_pixels=6144 * 28 * 28,
    )
    steps_meta = []
    imgs = []
    for tc in tcs:
        res = ex.execute(tc)
        assert res.success and res.image is not None, f"Tool replay failed for {tc}: {res.error}"
        steps_meta.append({
            "name": tc.get("name"),
            "args": tc.get("arguments") or {},
            "native_bbox": res.native_bbox,
            "success": res.success,
            "cum_rot": ex.cumulative_rotation_deg,
        })
        imgs.append(res.image.copy())
    return steps_meta, imgs


def draw_boxes_on_image(
    img: Image.Image,
    gt_boxes: List[List[float]],
    sft_boxes: List[Tuple[List[int], str]],
    rl_boxes: List[Tuple[List[int], str]],
) -> Image.Image:
    """Draw thick, legible GT / SFT / RL bounding boxes onto a downscaled copy for display."""
    w, h = img.size
    max_side = 900
    scale = min(1.0, max_side / max(w, h))
    disp = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS).convert("RGB")
    draw = ImageDraw.Draw(disp)
    lw = max(3, int(round(min(disp.size) * 0.008)))

    def _rect(b, color, width):
        x1, y1, x2, y2 = [int(round(v * scale)) for v in b]
        # Ensure tiny boxes are still visible
        if x2 - x1 < 8:
            cx = (x1 + x2) // 2
            x1, x2 = cx - 5, cx + 5
        if y2 - y1 < 8:
            cy = (y1 + y2) // 2
            y1, y2 = cy - 5, cy + 5
        draw.rectangle([x1, y1, x2, y2], outline=color, width=width)

    for gb in gt_boxes:
        _rect(gb, "#FFD700", lw + 1)
    for sb, _ in sft_boxes:
        _rect(sb, "#E63946", lw)
    for rb, _ in rl_boxes:
        _rect(rb, "#00C853", lw + 1)
    return disp


def fit_crop_display(img: Image.Image, max_side: int = 560) -> Image.Image:
    w, h = img.size
    if max(w, h) <= max_side:
        # Upscale very tiny crops with nearest/bicubic so readers can inspect clearly
        if max(w, h) < 200:
            s = 240 / max(w, h)
            return img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.Resampling.BICUBIC)
        return img
    s = max_side / max(w, h)
    return img.resize((max(1, int(w * s)), max(1, int(h * s))), Image.Resampling.LANCZOS)


def make_fig2_zoom_cases(cases_json: Dict[str, Any], samples: Dict[str, Any]) -> None:
    specs = [
        ("vstar_175", "Case 1 (V* Rel-Pos): 破除 SFT 合成自纠错仪式 → 1-Shot IoU 0.916"),
        ("vstar_130", "Case 2 (V* Rel-Pos): 根治 Grounding Drift（SFT 二轮漂移 IoU 0.66→0.10）"),
        ("hr_bench_8k_73", "Case 3 (HR-8K Single): 8K 超高分精准锁框 vs SFT 偏框 1,000px 幻觉"),
        ("hr_bench_4k_318", "Case 4 (HR-4K Single): 根治相邻重复裁剪死循环（SFT IoU=1.0 重复裁）"),
    ]
    fig, axes = plt.subplots(4, 3, figsize=(15.5, 16.2), gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "核心 Case Study（上）：定位精度、Grounding Drift 修复与重复裁剪根治（红框=SFT | 绿框=Exp-5 | 黄框=GT）",
        fontsize=14.5, fontweight="bold", y=0.99, color="#1D3557",
    )

    for row, (sid, row_title) in enumerate(specs):
        rec = cases_json[sid]
        ps, pr = rec["sft"], rec["rl"]
        samp = samples[sid]
        ori_img = samp.load_image()

        sft_tcs = extract_tcs(ps)
        rl_tcs = extract_tcs(pr)
        sft_steps, sft_imgs = replay_tools(ori_img, ps["input_size"], sft_tcs)
        rl_steps, rl_imgs = replay_tools(ori_img, pr["input_size"], rl_tcs)

        sft_boxes = [(st["native_bbox"], f"SFT T{i+1}") for i, st in enumerate(sft_steps) if st["native_bbox"]]
        rl_boxes = [(st["native_bbox"], f"RL T{i+1}") for i, st in enumerate(rl_steps) if st["native_bbox"]]
        annotated = draw_boxes_on_image(ori_img, samp.gt_bboxes, sft_boxes, rl_boxes)

        # Col 0: Annotated original
        ax0 = axes[row, 0]
        ax0.imshow(annotated)
        ax0.set_title(
            f"{row_title}\nQ: {ps['question']}  |  GT: {ps['answer_letter']}. {ps['answer_text']}",
            fontsize=8.6, fontweight="bold", loc="left", color="#1D3557", pad=4,
        )
        ax0.axis("off")

        # Col 1: SFT crop(s)
        ax1 = axes[row, 1]
        if len(sft_imgs) == 2:
            # Side-by-side T1 & T2 crops
            im1, im2 = fit_crop_display(sft_imgs[0], 320), fit_crop_display(sft_imgs[1], 320)
            th = max(im1.height, im2.height)
            r1 = im1.resize((max(1, int(im1.width * th / im1.height)), th), Image.Resampling.LANCZOS)
            r2 = im2.resize((max(1, int(im2.width * th / im2.height)), th), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (r1.width + r2.width + 14, th), (245, 245, 245))
            canvas.paste(r1, (0, 0))
            canvas.paste(r2, (r1.width + 14, 0))
            ax1.imshow(canvas)
        else:
            ax1.imshow(fit_crop_display(sft_imgs[0], 450))
        iou_s = f"IoU={ps.get('turn_ious')}" if ps.get("turn_ious") else f"Calls={ps['num_valid_tool_calls']}"
        ax1.set_title(
            f"SFT-Only [错]  答: {ps['pred_answer']}  ({iou_s})",
            fontsize=9.0, fontweight="bold", color=C_RED, pad=4,
        )
        for sp in ax1.spines.values():
            sp.set_edgecolor(C_RED)
            sp.set_linewidth(2.2)
        ax1.set_xticks([]); ax1.set_yticks([])

        # Col 2: Exp-5 RL crop
        ax2 = axes[row, 2]
        ax2.imshow(fit_crop_display(rl_imgs[0], 450))
        iou_r = f"1-Shot IoU={pr['turn_ious'][0]:.4f}" if pr.get("turn_ious") else f"Calls={pr['num_valid_tool_calls']}"
        ax2.set_title(
            f"Exp-5 DAPO [对]  答: {pr['pred_answer']}  ({iou_r})",
            fontsize=9.0, fontweight="bold", color=C_GREEN, pad=4,
        )
        for sp in ax2.spines.values():
            sp.set_edgecolor(C_GREEN)
            sp.set_linewidth(2.2)
        ax2.set_xticks([]); ax2.set_yticks([])

    plt.tight_layout(rect=[0, 0.005, 1, 0.968])
    out_path = FIG_DIR / "fig2_cases_zoom_grounding.png"
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path}")


def make_fig3_multitool_cases(cases_json: Dict[str, Any], samples: Dict[str, Any]) -> None:
    specs = [
        ("hr_ocr_rot_0139", "Case 5a (HR-OCR-Rot 180°): 破除 SFT 270° 错旋坍塌 → 精裁答对"),
        ("hr_ocr_rot_0165", "Case 5b (HR-OCR-Rot 180°): 精确识别 180° 一步摆正 vs SFT 错旋 270° + 2 轮冗余"),
        ("lowlight_blur_0144", "Case 6 (LowLight-Blur 4K 低对比): 局部 CLAHE 增强一步到位 vs SFT 整图增强"),
        ("hr_bench_4k_564", "Case 7 (诚实边界 Case · HR-4K Cross): SFT 免调用全局答对 vs RL 过度局部缩放"),
    ]
    fig, axes = plt.subplots(4, 3, figsize=(15.5, 16.2), gridspec_kw={"width_ratios": [1.2, 1.0, 1.0]})
    fig.patch.set_facecolor("white")
    fig.suptitle(
        "核心 Case Study（下）：多工具协同（旋转校正 / 局部对比度增强）与诚实边界案例分析",
        fontsize=14.5, fontweight="bold", y=0.99, color="#1D3557",
    )

    for row, (sid, row_title) in enumerate(specs):
        rec = cases_json[sid]
        ps, pr = rec["sft"], rec["rl"]
        samp = samples[sid]
        ori_img = samp.load_image()

        sft_tcs = extract_tcs(ps)
        rl_tcs = extract_tcs(pr)
        sft_steps, sft_imgs = replay_tools(ori_img, ps["input_size"], sft_tcs) if sft_tcs else ([], [])
        rl_steps, rl_imgs = replay_tools(ori_img, pr["input_size"], rl_tcs) if rl_tcs else ([], [])

        # Col 0: Original input image (with box overlay if clean upright or direct crop)
        ax0 = axes[row, 0]
        if sid in ("lowlight_blur_0144", "hr_bench_4k_564"):
            rl_b = [(st["native_bbox"], "RL") for st in rl_steps if st["native_bbox"]]
            ax0.imshow(draw_boxes_on_image(ori_img, [], [], rl_b))
        else:
            ax0.imshow(fit_crop_display(ori_img, 760))
        q_short = ps["question"] if len(ps["question"]) <= 72 else ps["question"][:69] + "..."
        ax0.set_title(
            f"{row_title}\nQ: {q_short} | GT: {ps['answer_letter']}. {ps['answer_text']}",
            fontsize=8.5, fontweight="bold", loc="left", color="#1D3557", pad=4,
        )
        ax0.axis("off")

        # Col 1: SFT observation
        ax1 = axes[row, 1]
        if not sft_imgs:
            ax1.imshow(fit_crop_display(ori_img, 480))
            sft_desc = "NO_TOOL (直接全图作答)"
        elif len(sft_imgs) >= 2:
            im1, im2 = fit_crop_display(sft_imgs[0], 300), fit_crop_display(sft_imgs[1], 300)
            th = max(im1.height, im2.height)
            r1 = im1.resize((max(1, int(im1.width * th / im1.height)), th), Image.Resampling.LANCZOS)
            r2 = im2.resize((max(1, int(im2.width * th / im2.height)), th), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (r1.width + r2.width + 12, th), (245, 245, 245))
            canvas.paste(r1, (0, 0))
            canvas.paste(r2, (r1.width + 12, 0))
            ax1.imshow(canvas)
            sft_desc = " → ".join(
                f"rot({st['args'].get('angle')}°)" if st["name"] == "rotate_image" else st["name"].replace("image_", "")
                for st in sft_steps
            )
        else:
            ax1.imshow(fit_crop_display(sft_imgs[0], 480))
            st0 = sft_steps[0]
            sft_desc = f"enhance({st0['args'].get('mode')}, 全图无裁剪)" if st0["name"] == "enhance_crop" and not st0["native_bbox"] else st0["name"]

        sft_ok = ps["acc"] > 0.5
        sft_col = C_GREEN if (sid == "hr_bench_4k_564") else (C_SFT if sft_ok else C_RED)
        mark_s = "[对]" if sft_ok else "[错]"
        ax1.set_title(
            f"SFT-Only {mark_s} [{sft_desc}]\n答: {ps['pred_answer'][:34]}",
            fontsize=8.6, fontweight="bold", color=sft_col, pad=4,
        )
        for sp in ax1.spines.values():
            sp.set_edgecolor(sft_col)
            sp.set_linewidth(2.2)
        ax1.set_xticks([]); ax1.set_yticks([])

        # Col 2: Exp-5 RL observation
        ax2 = axes[row, 2]
        if len(rl_imgs) >= 2:
            im1, im2 = fit_crop_display(rl_imgs[0], 300), fit_crop_display(rl_imgs[1], 300)
            th = max(im1.height, im2.height)
            r1 = im1.resize((max(1, int(im1.width * th / im1.height)), th), Image.Resampling.LANCZOS)
            r2 = im2.resize((max(1, int(im2.width * th / im2.height)), th), Image.Resampling.LANCZOS)
            canvas = Image.new("RGB", (r1.width + r2.width + 12, th), (245, 245, 245))
            canvas.paste(r1, (0, 0))
            canvas.paste(r2, (r1.width + 12, 0))
            ax2.imshow(canvas)
            rl_desc = " → ".join(
                f"rot({st['args'].get('angle')}°)" if st["name"] == "rotate_image" else "zoom_in"
                for st in rl_steps
            )
        else:
            ax2.imshow(fit_crop_display(rl_imgs[0], 480))
            st0 = rl_steps[0]
            if st0["name"] == "enhance_crop":
                rl_desc = f"enhance({st0['args'].get('mode')}, 局部精裁)"
            elif st0["name"] == "rotate_image":
                rl_desc = f"rot({st0['args'].get('angle')}°, 一步精确摆正)"
            else:
                rl_desc = "zoom_in (1-Shot 精裁)"
        rl_ok = pr["acc"] > 0.5
        rl_col = C_GREEN if rl_ok else C_RED
        mark_r = "[对]" if rl_ok else "[错]"
        ax2.set_title(
            f"Exp-5 DAPO {mark_r} [{rl_desc}]\n答: {pr['pred_answer'][:34]}",
            fontsize=8.6, fontweight="bold", color=rl_col, pad=4,
        )
        for sp in ax2.spines.values():
            sp.set_edgecolor(rl_col)
            sp.set_linewidth(2.2)
        ax2.set_xticks([]); ax2.set_yticks([])

    plt.tight_layout(rect=[0, 0.005, 1, 0.968])
    out_path = FIG_DIR / "fig3_cases_multitool_and_boundary.png"
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path}")


if __name__ == "__main__":
    make_fig1_dashboard()
    cases_json = json.loads((OUT_DIR / "selected_cases.json").read_text(encoding="utf-8"))
    needed = {
        "vstar": ["vstar_175", "vstar_130"],
        "hr_bench_8k": ["hr_bench_8k_73"],
        "hr_bench_4k": ["hr_bench_4k_318", "hr_bench_4k_564"],
        "hr_ocr_rot": ["hr_ocr_rot_0139", "hr_ocr_rot_0165"],
        "lowlight_blur": ["lowlight_blur_0144"],
    }
    samples = load_samples_by_id(needed)
    print(f"[Loaded {len(samples)} original eval samples]")
    make_fig2_zoom_cases(cases_json, samples)
    make_fig3_multitool_cases(cases_json, samples)
    print("[ALL FIGURES GENERATED SUCCESSFULLY]")
