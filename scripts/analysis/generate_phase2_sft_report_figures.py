#!/usr/bin/env python3
"""Generate publication-quality training curves, diagnostic plots, and real Agent Case Study visuals
for the Phase 2 Cold-Start SFT (Exp-2) deep-dive report.

Outputs:
  - assets/phase2_sft/fig1_sft_training_curves.png
  - assets/phase2_sft/fig2_eval_diagnostics.png
  - assets/phase2_sft/fig3_cases_success.jpg
  - assets/phase2_sft/fig4_cases_diagnostics.jpg
Also copies lightweight assets to the Antigravity artifact directory if passed via --artifact-dir.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter, defaultdict
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.datasets import iter_benchmark_samples
from src.tools.visual_tools import (
    DEFAULT_CROP_MAX_PIXELS,
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    IMAGE_FACTOR,
    VisualToolExecutor,
    parse_tool_call,
    smart_resize,
)

# Palette
C_BLUE = "#2563EB"
C_ORANGE = "#EA580C"
C_GREEN = "#16A34A"
C_RED = "#DC2626"
C_PURPLE = "#7C3AED"
C_TEAL = "#0D9488"
C_GRAY = "#64748B"
C_AMBER = "#D97706"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "figure.facecolor": "white",
    "axes.facecolor": "#FAFBFD",
})


def load_preds(path: str) -> Dict[str, Dict[str, Any]]:
    return {
        r["sample_id"]: r
        for r in (json.loads(l) for l in Path(path).read_text().splitlines() if l.strip())
    }


def make_fig1_training_curves(out_path: Path) -> None:
    log_path = PROJECT_ROOT / "outputs/train/exp2_sft_coldstart_7b_lora/v0-20261214-144939/logging.jsonl"
    manifest = json.loads((PROJECT_ROOT / "data/train/sft_phase2/manifest.json").read_text())

    rows = [json.loads(l) for l in log_path.read_text().splitlines() if l.strip()]
    hist = rows[-1]["log_history"]

    tr_steps, tr_loss, tr_acc, tr_lr, tr_gn = [], [], [], [], []
    ev_steps, ev_loss, ev_acc = [], [], []
    for h in hist:
        if "loss" in h:
            tr_steps.append(h["step"])
            tr_loss.append(h["loss"])
            tr_acc.append(h["token_acc"] * 100.0)
            tr_lr.append(h["learning_rate"] * 1e5)
            tr_gn.append(h["grad_norm"])
        elif "eval_loss" in h:
            ev_steps.append(h["step"])
            ev_loss.append(h["eval_loss"])
            ev_acc.append(h["eval_token_acc"] * 100.0)

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), dpi=160)
    fig.suptitle(
        "Phase 2 Cold-Start SFT (Exp-2): Training Dynamics & Data Composition (4x A6000, 1h 23m)",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Loss
    ax = axes[0, 0]
    ax.plot(tr_steps, tr_loss, color=C_BLUE, alpha=0.35, lw=1.2, label="Train Loss (raw)")
    # 5-point moving average
    kernel = np.ones(3) / 3.0
    sm_loss = np.convolve(tr_loss, kernel, mode="same")
    sm_loss[0], sm_loss[-1] = tr_loss[0], tr_loss[-1]
    ax.plot(tr_steps, sm_loss, color=C_BLUE, lw=2.2, label="Train Loss (smoothed)")
    ax.plot(ev_steps, ev_loss, color=C_ORANGE, lw=2.4, marker="o", markersize=6.5, label="Eval Loss (val=201)")
    best_idx = int(np.argmin(ev_loss))
    ax.scatter([ev_steps[best_idx]], [ev_loss[best_idx]], color=C_RED, s=110, zorder=6, marker="*", label=f"Best ckpt-{ev_steps[best_idx]} ({ev_loss[best_idx]:.4f})")
    ax.annotate(
        f"Best ckpt-240\nloss={ev_loss[best_idx]:.5f}",
        xy=(ev_steps[best_idx], ev_loss[best_idx]),
        xytext=(155, 0.36),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.3),
        fontsize=8.8,
        fontweight="bold",
        color=C_RED,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec=C_RED, lw=0.8),
    )
    ax.axvline(125, color=C_GRAY, linestyle=":", lw=1.1, alpha=0.8)
    ax.text(127, 0.75, "Epoch 1 -> 2", fontsize=8, color=C_GRAY)
    ax.set_title("(A) Assistant-Only Cross-Entropy Loss", fontsize=11, fontweight="bold")
    ax.set_xlabel("Optimizer Step (Global Batch = 36)")
    ax.set_ylabel("Loss")
    ax.set_ylim(0.12, 0.86)
    ax.legend(fontsize=8.3, loc="upper right", framealpha=0.92)

    # Panel B: Token Accuracy
    ax = axes[0, 1]
    ax.plot(tr_steps, tr_acc, color=C_TEAL, lw=2.0, alpha=0.85, label="Train Token Acc (%)")
    ax.plot(ev_steps, ev_acc, color=C_PURPLE, lw=2.4, marker="s", markersize=6.0, label="Eval Token Acc (%)")
    for s, a in zip(ev_steps, ev_acc):
        if s == 240:
            off = (-22, 8)
        elif s == 250:
            off = (-6, -15)
        else:
            off = (0, -14)
        ax.annotate(f"{a:.2f}%", (s, a), textcoords="offset points", xytext=off, ha="center", fontsize=8.0, color=C_PURPLE, fontweight="bold")
    ax.axvline(125, color=C_GRAY, linestyle=":", lw=1.1, alpha=0.8)
    ax.set_title("(B) Assistant Token Prediction Accuracy", fontsize=11, fontweight="bold")
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel("Token Accuracy (%)")
    ax.set_ylim(80.0, 96.0)
    ax.legend(fontsize=8.5, loc="lower right", framealpha=0.92)

    # Panel C: LR & Grad Norm (dual y-axis)
    ax = axes[1, 0]
    l1 = ax.plot(tr_steps, tr_lr, color=C_AMBER, lw=2.2, label="Learning Rate (x1e-5, Cosine)")
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel("Learning Rate (x1e-5)", color=C_AMBER)
    ax.tick_params(axis="y", labelcolor=C_AMBER)
    ax.set_ylim(-0.2, 5.6)

    ax2 = ax.twinx()
    ax2.grid(False)
    l2 = ax2.plot(tr_steps, tr_gn, color=C_RED, lw=1.6, alpha=0.75, linestyle="-", label="Gradient Norm (clip=1.0)")
    ax2.axhline(1.0, color=C_RED, linestyle="--", lw=0.9, alpha=0.45)
    ax2.set_ylabel("Grad Norm", color=C_RED)
    ax2.tick_params(axis="y", labelcolor=C_RED)
    ax2.set_ylim(0.0, 1.45)
    ax.set_title("(C) Learning Rate Schedule & Gradient Stability", fontsize=11, fontweight="bold")
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], fontsize=8.3, loc="upper right", framealpha=0.92)

    # Panel D: SFT Dataset Composition (7 categories)
    ax = axes[1, 1]
    cat_order = [
        ("zoom_in", "Zoom-In (1-hop)", C_BLUE),
        ("self_correction", "Self-Correction (2-hop)", C_ORANGE),
        ("no_tool_direct", "No-Tool Direct (0-hop)", C_GREEN),
        ("enhance_crop", "Enhance Crop (3 modes)", C_TEAL),
        ("rotate_1hop", "Rotate Image (1-hop)", C_PURPLE),
        ("rotate_zoom_2hop", "Rotate -> Zoom (2-hop)", "#9333EA"),
        ("thinklite_math", "ThinkLite Math (boxed)", C_GRAY),
    ]
    counts = manifest["category_counts"]
    total = manifest["total_verified"]
    labels = [x[1] for x in cat_order][::-1]
    vals = [counts[x[0]] for x in cat_order][::-1]
    cols = [x[2] for x in cat_order][::-1]
    bars = ax.barh(labels, vals, color=cols, alpha=0.88, edgecolor="white", height=0.65)
    for bar, v in zip(bars, vals):
        ax.text(v + 30, bar.get_y() + bar.get_height() / 2.0, f"{v:,} ({v/total*100:.1f}%)", va="center", fontsize=8.5, fontweight="bold", color="#1E293B")
    ax.set_xlim(0, 2120)
    ax.set_xlabel("Verified Trajectories (Total = 4,680 | Train = 4,479, Val = 201)")
    ax.set_title("(D) Rejection-Sampled SFT Mix (Zero RL/Eval Overlap)", fontsize=11, fontweight="bold")

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"[Saved] {out_path}")


def make_fig2_eval_diagnostics(out_path: Path) -> None:
    exp2_vstar = load_preds(str(PROJECT_ROOT / "outputs/eval/exp2_sft_coldstart_7b_multi_vrot/vstar/predictions.jsonl"))
    exp2_rot = load_preds(str(PROJECT_ROOT / "outputs/eval/exp2_sft_coldstart_7b_multi_rot/hr_ocr_rot/predictions.jsonl"))
    exp2_ll = load_preds(str(PROJECT_ROOT / "outputs/eval/exp2_sft_coldstart_7b_multi_ll/lowlight_blur/predictions.jsonl"))

    fig = plt.figure(figsize=(14.5, 9.2), dpi=160)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], hspace=0.36, wspace=0.30)
    fig.suptitle(
        "Exp-2 (Cold-Start SFT) Behavioral & Quantitative Diagnostics Across 5 Benchmarks",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )

    # Top row spans all 3 cols: 5-Benchmark Grouped Bar Chart
    ax_top = fig.add_subplot(gs[0, :])
    benches = ["V* Bench\n(191)", "HR-Bench 4K\n(800)", "HR-Bench 8K\n(800)", "HR-OCR-Rot\n(300)", "LowLight-Blur\n(240)", "3-Bench Avg\n(Paper)", "5-Bench Avg\n(All)"]
    scores = {
        "Base Direct (7B)": [76.96, 73.00, 70.75, 73.67, 65.83, 73.57, 72.04],
        "Exp-1 (4xA6000 Zero-SFT GRPO)": [71.73, 69.12, 65.00, 75.33, 61.25, 68.62, 68.49],
        "Exp-2 (4xA6000 Cold-Start SFT)": [83.25, 75.00, 71.88, 76.00, 75.83, 76.71, 76.39],
        "Official DeepEyes-7B (32xH100 Full)": [85.86, 73.25, 71.25, 77.33, 76.25, 76.79, 76.79],
    }
    colors = [C_GRAY, C_RED, C_BLUE, C_GREEN]
    x = np.arange(len(benches))
    w = 0.19
    for idx, (name, vals) in enumerate(scores.items()):
        offset = (idx - 1.5) * w
        bars = ax_top.bar(x + offset, vals, width=w, label=name, color=colors[idx], alpha=0.90 if idx >= 2 else 0.78, edgecolor="white")
        for b, v in zip(bars, vals):
            ax_top.text(b.get_x() + b.get_width() / 2.0, v + 0.65, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold" if idx == 2 else "normal", color="#0F172A")
    ax_top.axvline(4.5, color="#94A3B8", linestyle="--", lw=1.0)
    ax_top.set_xticks(x)
    ax_top.set_xticklabels(benches, fontsize=9.5, fontweight="bold")
    ax_top.set_ylim(55, 92)
    ax_top.set_ylabel("Accuracy (%)")
    ax_top.set_title("(A) Unified 5-Benchmark Comparison (max_pixels=16384x28x28, temp=0)", fontsize=11.2, fontweight="bold")
    ax_top.legend(ncol=4, loc="upper right", fontsize=8.5, framealpha=0.95)

    # Bottom-left: LowLight-Blur Mode Confusion Matrix
    ax_ll = fig.add_subplot(gs[1, 0])
    ll_cats = ["dark", "low_contrast", "blur"]
    ll_cols = ["brighten", "clahe", "sharpen", "no_enh"]
    mat_ll = np.zeros((3, 4), dtype=int)
    for r in exp2_ll.values():
        i = ll_cats.index(r["category"])
        calls = [parse_tool_call(t["text"]) for t in r["trajectory"] if t["role"] == "assistant" and "<tool_call>" in t.get("text", "")]
        enh = [c for c in calls if c and c.get("name") == "enhance_crop"]
        j = ll_cols.index(enh[0]["arguments"].get("mode", "clahe").lower()) if enh else 3
        mat_ll[i, j] += 1
    im1 = ax_ll.imshow(mat_ll, cmap="Blues", aspect="auto", vmin=0, vmax=80)
    ax_ll.grid(False)
    for i in range(3):
        for j in range(4):
            val = mat_ll[i, j]
            ax_ll.text(j, i, f"{val}\n({val/80*100:.0f}%)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="white" if val > 42 else "#0F172A")
    ax_ll.set_xticks(range(4))
    ax_ll.set_xticklabels(["brighten", "clahe", "sharpen", "no_enh"], fontsize=8.5)
    ax_ll.set_yticks(range(3))
    ax_ll.set_yticklabels(["dark (80)", "low_cnt (80)", "blur (80)"], fontsize=8.5)
    ax_ll.set_xlabel("Predicted enhance_crop Mode")
    ax_ll.set_title("(B) LowLight-Blur Routing (87.9% Exact!)", fontsize=10.5, fontweight="bold", color=C_TEAL)

    # Bottom-mid: HR-OCR-Rot Angle Confusion Matrix (exposing rot_270 collapse)
    ax_rot = fig.add_subplot(gs[1, 1])
    rot_cats = ["rot_90", "rot_180", "rot_270"]
    rot_cols = ["270*", "180*", "90*", "no_rot"]
    # Map expected diagonal: rot_90 -> 270, rot_180 -> 180, rot_270 -> 90
    ang_to_col = {270: 0, 180: 1, 90: 2}
    mat_rot = np.zeros((3, 4), dtype=int)
    for r in exp2_rot.values():
        i = rot_cats.index(r["category"])
        calls = [parse_tool_call(t["text"]) for t in r["trajectory"] if t["role"] == "assistant" and "<tool_call>" in t.get("text", "")]
        rc = [c for c in calls if c and c.get("name") == "rotate_image"]
        j = ang_to_col.get(rc[0]["arguments"].get("angle"), 3) if rc else 3
        mat_rot[i, j] += 1
    im2 = ax_rot.imshow(mat_rot, cmap="OrRd", aspect="auto", vmin=0, vmax=60)
    ax_rot.grid(False)
    for i in range(3):
        for j in range(4):
            val = mat_rot[i, j]
            ax_rot.text(j, i, f"{val}", ha="center", va="center", fontsize=9.0, fontweight="bold", color="white" if val > 34 else "#0F172A")
            if i == j:
                rect = patches.Rectangle((j - 0.48, i - 0.48), 0.96, 0.96, linewidth=2.0, edgecolor=C_GREEN, facecolor="none")
                ax_rot.add_patch(rect)
    ax_rot.set_xticks(range(4))
    ax_rot.set_xticklabels(["angle=270", "angle=180", "angle=90", "no_rot"], fontsize=8.5)
    ax_rot.set_yticks(range(3))
    ax_rot.set_yticklabels(["rot_90\n(need 270)", "rot_180\n(need 180)", "rot_270\n(need 90)"], fontsize=8.3)
    ax_rot.set_xlabel("Predicted rotate_image Angle (Green=Ideal)")
    ax_rot.set_title("(C) HR-OCR-Rot: angle=270 Mode Collapse", fontsize=10.5, fontweight="bold", color=C_RED)

    # Bottom-right: V* Turn-1 vs Turn-2 IoU Paired Scatter (exposing SFT ritualistic 2-turn)
    ax_iou = fig.add_subplot(gs[1, 2])
    t1_ok, t2_ok, t1_ng, t2_ng = [], [], [], []
    for r in exp2_vstar.values():
        ious = [x for x in (r.get("turn_ious") or []) if x is not None]
        if len(ious) >= 2:
            if float(r["acc"]) > 0.5:
                t1_ok.append(ious[0]); t2_ok.append(ious[-1])
            else:
                t1_ng.append(ious[0]); t2_ng.append(ious[-1])
    ax_iou.scatter(t1_ok, t2_ok, color=C_BLUE, alpha=0.65, s=26, label=f"Correct (n={len(t1_ok)})")
    ax_iou.scatter(t1_ng, t2_ng, color=C_RED, alpha=0.75, s=30, marker="x", label=f"Wrong (n={len(t1_ng)})")
    ax_iou.plot([0, 1], [0, 1], color=C_GRAY, linestyle="--", lw=1.0, alpha=0.7)
    ax_iou.annotate(
        "90/150 cases (60%):\nTurn-1 IoU ~ 0.00\n-> Turn-2 IoU = 0.67\n(SFT 2-turn habit!)",
        xy=(0.03, 0.68),
        xytext=(0.24, 0.72),
        arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.3),
        fontsize=8.0,
        fontweight="bold",
        color="#9A3412",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FFF7ED", ec=C_ORANGE, lw=0.8),
    )
    ax_iou.set_xlim(-0.04, 1.02)
    ax_iou.set_ylim(-0.04, 1.02)
    ax_iou.set_xlabel("Turn-1 Crop IoU (mean = 0.080)")
    ax_iou.set_ylabel("Turn-2 Crop IoU (mean = 0.472)")
    ax_iou.set_title("(D) V* 2-Turn IoU Jump (150 Multi-Crop Cases)", fontsize=10.5, fontweight="bold", color=C_ORANGE)
    ax_iou.legend(fontsize=8.0, loc="lower right", framealpha=0.92)

    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path}")


def draw_boxes_on_copy(img: Image.Image, boxes: Sequence[Tuple[Sequence[float], str, str, int]]) -> Image.Image:
    """Draw labeled rectangles on a copy of img. Each entry: (xyxy, color, label, width)."""
    vis = img.convert("RGB").copy()
    # Resize for crisp display while scaling boxes cleanly
    w, h = vis.size
    max_side = 1100
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        vis = vis.resize((int(round(w * scale)), int(round(h * scale))), Image.BICUBIC)
    draw = ImageDraw.Draw(vis)
    for box, color, label, lw in boxes:
        x1, y1, x2, y2 = [v * scale for v in box]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=lw)
        if label:
            # Small solid label pill
            tx = max(2, min(vis.width - 110, x1))
            ty = max(2, y1 - 18) if y1 > 22 else min(vis.height - 20, y2 + 2)
            draw.rectangle([tx, ty, tx + len(label) * 7 + 8, ty + 16], fill=color)
            draw.text((tx + 4, ty + 2), label, fill="white")
    return vis


def replay_executor_steps(sample, rec: Dict[str, Any]) -> Tuple[Image.Image, List[Tuple[str, Dict[str, Any], Any]]]:
    """Re-execute Exp-2's exact tool calls on the sample image to obtain pixel-exact tool outputs."""
    ori = sample.load_image().convert("RGB")
    in_h, in_w = smart_resize(ori.height, ori.width, factor=IMAGE_FACTOR, min_pixels=DEFAULT_MIN_PIXELS, max_pixels=DEFAULT_MAX_PIXELS)
    rotate_cap = min(max(DEFAULT_CROP_MAX_PIXELS, in_w * in_h), 6144 * IMAGE_FACTOR * IMAGE_FACTOR)
    exe = VisualToolExecutor(
        ori_image=ori,
        input_size=(in_w, in_h),
        allowed_tools=["image_zoom_in_tool", "rotate_image", "enhance_crop"],
        min_pixels=DEFAULT_MIN_PIXELS,
        crop_max_pixels=DEFAULT_CROP_MAX_PIXELS,
        rotate_max_pixels=rotate_cap,
    )
    outputs = []
    for st in rec["trajectory"]:
        if st["role"] == "assistant" and "<tool_call>" in st.get("text", ""):
            tc = parse_tool_call(st["text"])
            if tc:
                res = exe.execute(tc)
                outputs.append((tc["name"], tc.get("arguments") or {}, res))
    return ori, outputs


def pad_to_fit(img: Image.Image, target_w: int = 460, target_h: int = 310, upscale: bool = True) -> Image.Image:
    im = img.convert("RGB")
    w, h = im.size
    if upscale:
        scale = min(target_w / max(1, w), target_h / max(1, h))
        nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
        if (nw, nh) != (w, h):
            im = im.resize((nw, nh), Image.BICUBIC)
    else:
        im.thumbnail((target_w, target_h), Image.BICUBIC)
    canvas = Image.new("RGB", (target_w, target_h), (245, 247, 250))
    ox = (target_w - im.width) // 2
    oy = (target_h - im.height) // 2
    canvas.paste(im, (ox, oy))
    return canvas


def make_fig3_success_cases(out_path: Path) -> None:
    ds_vstar = {s.sample_id: s for s in iter_benchmark_samples("vstar")}
    ds_rot = {s.sample_id: s for s in iter_benchmark_samples("hr_ocr_rot")}
    ds_ll = {s.sample_id: s for s in iter_benchmark_samples("lowlight_blur")}

    p_vstar = load_preds(str(PROJECT_ROOT / "outputs/eval/exp2_sft_coldstart_7b_multi_vrot/vstar/predictions.jsonl"))
    p_rot = load_preds(str(PROJECT_ROOT / "outputs/eval/exp2_sft_coldstart_7b_multi_rot/hr_ocr_rot/predictions.jsonl"))
    p_ll = load_preds(str(PROJECT_ROOT / "outputs/eval/exp2_sft_coldstart_7b_multi_ll/lowlight_blur/predictions.jsonl"))

    fig, axes = plt.subplots(4, 3, figsize=(14.0, 14.2), dpi=145)
    fig.suptitle(
        "Real Exp-2 Agent Success Cases (Exact Tool Outputs Replayed via VisualToolExecutor)",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )

    # Row 0: vstar_59 (Self-Correction Win)
    s0, r0 = ds_vstar["vstar_59"], p_vstar["vstar_59"]
    ori0, outs0 = replay_executor_steps(s0, r0)
    vis0 = draw_boxes_on_copy(ori0, [
        (s0.gt_bboxes[0], "#06B6D4", "GT", 3),
        (outs0[0][2].native_bbox, "#DC2626", "T1 Miss (IoU=0.00)", 4),
        (outs0[1][2].native_bbox, "#16A34A", "T2 Hit (IoU=0.73)", 4),
    ])
    row0_imgs = [
        (vis0, "Case 1 [vstar_59]: Cyclist's bag color?\nBase=X, Official=X -> Exp-2=OK (A. orange & black)"),
        (outs0[0][2].image, "Turn-1 zoom_in: Misses bag (IoU=0.00)\nReflects: 'shift right & lower down'"),
        (outs0[1][2].image, "Turn-2 zoom_in: Hits bag (IoU=0.73!)\nConfirms 'orange and black' -> A"),
    ]

    # Row 1: hr_ocr_rot_0090 (True Pixel-Accurate 2-Hop Stateful Rotate -> Zoom hitting boat "15")
    s1, r1 = ds_rot["hr_ocr_rot_0090"], p_rot["hr_ocr_rot_0090"]
    ori1, outs1 = replay_executor_steps(s1, r1)
    rot_upright = outs1[0][2].image
    rot_with_box = draw_boxes_on_copy(rot_upright, [
        (outs1[1][2].input_bbox, "#16A34A", "T2 Zoom Boat", 5),
    ])
    row1_imgs = [
        (ori1, "Case 2 [hr_ocr_rot_0090]: Boat number? (90 CW 4K)\nStateful 2-hop: rotate_image(270) -> zoom_in -> OK (C. 15)"),
        (rot_with_box, "Turn-1 rotate_image(270): Restored upright!\nTurn-2 maps bbox cleanly onto rotated 4K canvas"),
        (outs1[1][2].image, "Turn-2 image_zoom_in_tool: Bullseye on canoe!\nNumber '15' clearly legible on bow -> C"),
    ]

    # Row 2: lowlight_blur_0211 (Blurry OCR Sharpen beating Official!)
    s2, r2 = ds_ll["lowlight_blur_0211"], p_ll["lowlight_blur_0211"]
    ori2, outs2 = replay_executor_steps(s2, r2)
    nb2 = outs2[0][2].native_bbox
    vis2 = draw_boxes_on_copy(ori2, [(nb2, "#2563EB", "enhance(sharpen)", 5)])
    raw_crop2 = ori2.crop(tuple(nb2))
    row2_imgs = [
        (vis2, "Case 3 [lowlight_blur_0211]: Jacket sleeve text?\nBase=X, Exp1=X, Official=X -> Exp-2=OK (D. epio MIX)"),
        (raw_crop2, "Raw blurry crop (what Zoom-only sees):\nOfficial misread blurred letters as 'epog MIX'"),
        (outs2[0][2].image, "Turn-1 enhance_crop(mode='sharpen'):\nEdges crisped -> reads 'epio MIX' -> D"),
    ]

    # Row 3: lowlight_blur_0099 (Low-Contrast Haze CLAHE beating Base, Exp-1 & Official!)
    s3, r3 = ds_ll["lowlight_blur_0099"], p_ll["lowlight_blur_0099"]
    ori3, outs3 = replay_executor_steps(s3, r3)
    enh3 = outs3[0][2].image
    # Draw GT car box on enhanced image & show zoomed pier inset so black car is unmistakable
    sx3 = enh3.width / ori3.width
    sy3 = enh3.height / ori3.height
    gx1, gy1, gx2, gy2 = s3.gt_bboxes[0]
    gt3_scaled = [gx1 * sx3, gy1 * sy3, gx2 * sx3, gy2 * sy3]
    enh3_box = draw_boxes_on_copy(enh3, [(gt3_scaled, "#16A34A", "Black Car", 4)])
    inset3 = enh3.crop((
        max(0, int(gt3_scaled[0] - 90)),
        max(0, int(gt3_scaled[1] - 60)),
        min(enh3.width, int(gt3_scaled[2] + 90)),
        min(enh3.height, int(gt3_scaled[3] + 60)),
    ))
    row3_imgs = [
        (ori3, "Case 4 [lowlight_blur_0099]: Car color? (Low-Contrast)\nBase=X, Exp1=X, Official=X(White) -> Exp-2=OK (B. black)"),
        (enh3_box, "Turn-1 enhance_crop(mode='clahe', full):\nLAB L-channel stretch + CLAHE removes haze"),
        (inset3, "Magnified pier view of CLAHE output:\nBlack car on pier clearly recovered -> B"),
    ]

    for row_idx, row in enumerate([row0_imgs, row1_imgs, row2_imgs, row3_imgs]):
        for col_idx, (img, title) in enumerate(row):
            ax = axes[row_idx, col_idx]
            ax.imshow(pad_to_fit(img, 460, 310))
            ax.set_title(title, fontsize=8.8, fontweight="bold" if col_idx == 0 else "normal", pad=5, color="#0F172A")
            ax.axis("off")

    fig.tight_layout(rect=[0, 0, 1, 0.97], h_pad=1.6, w_pad=0.8)
    fig.savefig(out_path, dpi=145, pil_kwargs={"quality": 90})
    plt.close(fig)
    print(f"[Saved] {out_path}")


def make_fig4_diagnostic_cases(out_path: Path) -> None:
    ds_4k = {s.sample_id: s for s in iter_benchmark_samples("hr_bench_4k")}
    ds_vstar = {s.sample_id: s for s in iter_benchmark_samples("vstar")}
    ds_rot = {s.sample_id: s for s in iter_benchmark_samples("hr_ocr_rot")}

    p_4k = load_preds(str(PROJECT_ROOT / "outputs/eval/exp2_sft_coldstart_7b_multi_4k/hr_bench_4k/predictions.jsonl"))
    p_vstar = load_preds(str(PROJECT_ROOT / "outputs/eval/exp2_sft_coldstart_7b_multi_vrot/vstar/predictions.jsonl"))
    p_rot = load_preds(str(PROJECT_ROOT / "outputs/eval/exp2_sft_coldstart_7b_multi_rot/hr_ocr_rot/predictions.jsonl"))

    fig, axes = plt.subplots(3, 3, figsize=(14.0, 10.6), dpi=145)
    fig.suptitle(
        "Real Exp-2 Agent Deep-Dive: Tool-Driven Prior Reversal, SFT Habit Artifact & Rotation Failure",
        fontsize=13.2,
        fontweight="bold",
        y=0.985,
    )

    # Row 0: hr_bench_4k_396 (Turn-0 guessed WRONG 'right', zoomed in, overturned to CORRECT 'left'!)
    s0, r0 = ds_4k["hr_bench_4k_396"], p_4k["hr_bench_4k_396"]
    ori0, outs0 = replay_executor_steps(s0, r0)
    nb0 = outs0[0][2].native_bbox
    vis0 = draw_boxes_on_copy(ori0, [(nb0, "#16A34A", "T1 Zoom", 6)])
    # Also wider context around bbox so reader sees silver car + black motorcycle
    cx, cy = (nb0[0] + nb0[2]) // 2, (nb0[1] + nb0[3]) // 2
    ctx0 = ori0.crop((max(0, cx - 220), max(0, cy - 120), min(ori0.width, cx + 220), min(ori0.height, cy + 120)))
    row0 = [
        (vis0, "Case 5 [hr_bench_4k_396]: Moto vs silver car? (4K FCP)\nBase=X(C), Official=X(C) -> Exp-2=OK (A. left)"),
        (outs0[0][2].image, "Turn-0 guessed WRONG ('right'), then called zoom_in:\nClose-up inspects silver car & refutes right-side guess"),
        (ctx0, "Wider local context around zoom region:\nBlack moto is indeed on LEFT of silver car -> A"),
    ]

    # Row 1: vstar_118 (SFT Behavioral Cloning Artifact: deliberate sky miss -> jumps LEFT while parroting 'right')
    s1, r1 = ds_vstar["vstar_118"], p_vstar["vstar_118"]
    ori1, outs1 = replay_executor_steps(s1, r1)
    vis1 = draw_boxes_on_copy(ori1, [
        (s1.gt_bboxes[0], "#06B6D4", "GT Dog", 3),
        (s1.gt_bboxes[1], "#06B6D4", "GT Moto", 3),
        (outs1[0][2].native_bbox, "#DC2626", "T1 Ritual Miss (IoU=0.00)", 4),
        (outs1[1][2].native_bbox, "#16A34A", "T2 Hit (IoU=0.81)", 4),
    ])
    row1 = [
        (vis1, "Case 6 [vstar_118]: SFT 2-Turn Habit Artifact!\nExp-2=OK (A. left), Official=X — BUT wasted Turn 1!"),
        (outs1[0][2].image, "Turn-1 crops empty upper-right sky (IoU=0.00)\nParrots template: 'shift further to the RIGHT...'"),
        (outs1[1][2].image, "Turn-2 actually jumps LEFT & down (IoU=0.81!)\nProves Phase 3 needs step-efficiency decay R_eff(k)"),
    ]

    # Row 2: hr_ocr_rot_0180 (Failure: rot_180 collapsed to angle=270 -> still sideways -> hallucinated 'Sunny')
    s2, r2 = ds_rot["hr_ocr_rot_0180"], p_rot["hr_ocr_rot_0180"]
    ori2, outs2 = replay_executor_steps(s2, r2)
    rot_bad = outs2[0][2].image
    rot_bad_box = draw_boxes_on_copy(rot_bad, [(outs2[1][2].input_bbox, "#DC2626", "T2 Zoom (Sideways!)", 5)])
    row2 = [
        (ori2, "Case 7 [hr_ocr_rot_0180]: FAILURE - Angle Collapse!\nInput is 180 upside-down; GT=B. Windy (Official=OK)"),
        (rot_bad_box, "Turn-1 called rotate_image(270) instead of 180!\nResult is STILL 90 sideways, yet thinks 'upright'"),
        (outs2[1][2].image, "Turn-2 zoom on sideways glider text:\nHallucinates 'C. Sunny' -> Phase 3 RL must fix angle!"),
    ]

    for row_idx, row in enumerate([row0, row1, row2]):
        for col_idx, (img, title) in enumerate(row):
            ax = axes[row_idx, col_idx]
            ax.imshow(pad_to_fit(img, 460, 310))
            ax.set_title(title, fontsize=8.8, fontweight="bold" if col_idx == 0 else "normal", pad=5, color="#0F172A")
            ax.axis("off")

    fig.tight_layout(rect=[0, 0, 1, 0.96], h_pad=1.6, w_pad=0.8)
    fig.savefig(out_path, dpi=145, pil_kwargs={"quality": 90})
    plt.close(fig)
    print(f"[Saved] {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "docs/assets/phase2_sft")
    parser.add_argument("--artifact-dir", type=Path, default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    f1 = args.out_dir / "fig1_sft_training_curves.png"
    f2 = args.out_dir / "fig2_eval_diagnostics.png"
    f3 = args.out_dir / "fig3_cases_success.jpg"
    f4 = args.out_dir / "fig4_cases_diagnostics.jpg"

    make_fig1_training_curves(f1)
    make_fig2_eval_diagnostics(f2)
    make_fig3_success_cases(f3)
    make_fig4_diagnostic_cases(f4)

    if args.artifact_dir is not None:
        art_assets = args.artifact_dir / "assets"
        art_assets.mkdir(parents=True, exist_ok=True)
        for p in (f1, f2, f3, f4):
            # Save optimized PNG/JPEG under artifact dir (keep small!)
            dst = art_assets / p.name
            shutil.copy2(p, dst)
            print(f"[Copied to artifact] {dst} ({dst.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
