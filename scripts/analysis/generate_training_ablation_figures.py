#!/usr/bin/env python3
"""Generate publication-quality RL training dynamics, diagnostic, and full ablation figures."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

# Clean Chinese + English typography
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 180
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

OUT_DIR = (Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2])) / "reports/training_and_ablation_analysis")
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR = None  # Optional local mirror directory

# Consistent academic palette
C_BASE = "#8D99AE"
C_OFF = "#1D3557"
C_EXP1 = "#8E5572"   # muted plum-purple (Exp-1 Zero-CS GRPO)
C_EXP2 = "#E07A5F"   # warm terracotta (Exp-2 Cold-Start SFT)
C_EXP3 = "#D62828"   # crimson red (Exp-3 Binary GRPO - Reward Hacking)
C_EXP4 = "#3A86FF"   # crisp blue (Exp-4 Composite GRPO)
C_EXP5 = "#1B998B"   # deep emerald teal (Exp-5 Multi-Turn DAPO - Final)
C_GOLD = "#F4A261"
C_GRAY = "#6C757D"


def smooth_ema(xs: List[float], ys: List[float], alpha: float = 0.16) -> Tuple[np.ndarray, np.ndarray]:
    arr_x = np.asarray(xs, dtype=float)
    arr_y = np.asarray(ys, dtype=float)
    if len(arr_y) == 0:
        return arr_x, arr_y
    out = np.empty_like(arr_y)
    out[0] = arr_y[0]
    for i in range(1, len(arr_y)):
        out[i] = alpha * arr_y[i] + (1.0 - alpha) * out[i - 1]
    return arr_x, out


def smooth_ma(xs: List[float], ys: List[float], window: int = 11) -> Tuple[np.ndarray, np.ndarray]:
    arr_x = np.asarray(xs, dtype=float)
    arr_y = np.asarray(ys, dtype=float)
    if len(arr_y) == 0:
        return arr_x, arr_y
    out = np.empty_like(arr_y)
    half = window // 2
    for i in range(len(arr_y)):
        lo = max(0, i - half)
        hi = min(len(arr_y), i + half + 1)
        out[i] = float(np.mean(arr_y[lo:hi]))
    return arr_x, out


def get_xy(rows: List[dict], key: str, scale: float = 1.0, step_offset: int = 0) -> Tuple[List[float], List[float]]:
    xs, ys = [], []
    for r in rows:
        v = r.get(key)
        if v is not None:
            xs.append(float(r["step"] + step_offset))
            ys.append(float(v) * scale)
    return xs, ys


def style_ax(ax: plt.Axes) -> None:
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.35, color="#ADB5BD")
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=9.5, colors="#2B2D42")
    ax.spines["left"].set_color("#6C757D")
    ax.spines["bottom"].set_color("#6C757D")


def make_fig1_training_dynamics(data: dict) -> Path:
    ts = data["training_series"]
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.6), facecolor="white")
    fig.suptitle(
        "4×RTX A6000 多轮 Agentic RL 核心训练动态对比（Exp-1 / Exp-3 / Exp-4 / Exp-5 · 250 Steps）",
        fontsize=15.0, fontweight="bold", color="#1D3557", y=0.985,
    )

    runs_meta = [
        ("exp1", "Exp-1: 零冷启动 Baseline GRPO (Binary R)", C_EXP1, ":", 1.8),
        ("exp3", "Exp-3: SFT + 原版二值奖励 GRPO (Binary R)", C_EXP3, "--", 2.0),
        ("exp4", "Exp-4: SFT + 复合过程奖励 GRPO (Composite R)", C_EXP4, "-", 2.2),
        ("exp5", "Exp-5: SFT + 同复合奖励 + Multi-Turn DAPO", C_EXP5, "-", 2.5),
    ]

    # ---------- (a) Reward (Train Smoothed + Val Markers) ----------
    ax = axes[0, 0]
    style_ax(ax)
    for k, lbl, col, ls, lw in runs_meta:
        xs, ys = get_xy(ts[k]["train"], "reward")
        win = 7 if k == "exp5" else 13
        sx, sy = smooth_ma(xs, ys, window=win)
        ax.plot(xs, ys, color=col, alpha=0.14, linewidth=0.9)
        ax.plot(sx, sy, color=col, linestyle=ls, linewidth=lw, label=lbl, zorder=4)
        # Eval markers for Exp-4 & Exp-5 (identical reward scale) and Exp-3
        ex, ey = get_xy(ts[k]["eval"], "eval_reward")
        if k in ("exp4", "exp5"):
            mk = "*" if k == "exp5" else "D"
            ms = 10.5 if k == "exp5" else 6.2
            ax.plot(ex, ey, color=col, marker=mk, markersize=ms, linestyle="none",
                    markeredgecolor="white", markeredgewidth=0.7, zorder=6)
        elif k == "exp3":
            ax.plot(ex, ey, color=col, marker="s", markersize=5.2, linestyle="none",
                    markeredgecolor="white", markeredgewidth=0.6, alpha=0.85, zorder=5)

    ax.annotate(
        "Exp-5 Val@200 = 0.8733\n(提前 50 步超越 Exp-4 Val@250 = 0.8709)",
        xy=(200, 0.8733), xytext=(102, 1.075),
        fontsize=8.6, fontweight="bold", color=C_EXP5,
        bbox=dict(boxstyle="round,pad=0.3", fc="#E8F8F5", ec=C_EXP5, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C_EXP5, lw=1.3, connectionstyle="arc3,rad=-0.12"),
        zorder=8,
    )
    ax.annotate(
        "Exp-3 Val@100 见顶 (1.020)\n随后多轮刷分导致训练塌陷",
        xy=(100, 1.020), xytext=(12, 1.08),
        fontsize=8.3, color=C_EXP3,
        bbox=dict(boxstyle="round,pad=0.28", fc="#FDEDEC", ec=C_EXP3, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_EXP3, lw=1.2, connectionstyle="arc3,rad=0.1"),
        zorder=8,
    )
    ax.annotate(
        "Exp-1 零冷启动停滞\n(0.24 → 0.41)",
        xy=(190, 0.41), xytext=(145, 0.22),
        fontsize=8.3, color=C_EXP1,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F5EEF8", ec=C_EXP1, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_EXP1, lw=1.1),
        zorder=7,
    )
    ax.text(
        0.02, 0.03,
        "注：Exp-4 与 Exp-5 使用 100% 相同复合奖励（★/◆ 为 Val@50..250）；\nExp-1/Exp-3 为原版二值尺度，仅作趋势对照。",
        transform=ax.transAxes, fontsize=7.9, color="#495057",
        bbox=dict(boxstyle="round,pad=0.25", fc="#F8F9FA", ec="#DEE2E6", lw=0.7),
    )
    ax.set_title("(a) 训练 Reward 曲线与验证集评估点（同奖直比 & 趋势对照）", fontsize=11.0, fontweight="bold", pad=8)
    ax.set_xlabel("Training Step", fontsize=9.8)
    ax.set_ylabel("Mean Reward", fontsize=9.8)
    ax.set_xlim(0, 258)
    ax.set_ylim(0.03, 1.24)

    # ---------- (b) Policy Entropy (Zoomed Exp-3/4/5 + Inset for Exp-1) ----------
    ax = axes[0, 1]
    style_ax(ax)
    for k, lbl, col, ls, lw in runs_meta[1:]:
        xs, ys = get_xy(ts[k]["train"], "entropy_mean")
        sx, sy = smooth_ma(xs, ys, window=13)
        ax.plot(xs, ys, color=col, alpha=0.14, linewidth=0.9)
        ax.plot(sx, sy, color=col, linestyle=ls, linewidth=lw, zorder=4)
        ex, ey = get_xy(ts[k]["eval"], "eval_entropy_mean")
        if k in ("exp4", "exp5"):
            ax.plot(ex, ey, color=col, marker="*" if k == "exp5" else "D",
                    markersize=9.0 if k == "exp5" else 5.5, linestyle="none",
                    markeredgecolor="white", markeredgewidth=0.6, zorder=6)

    ax.axhline(0.1630, color=C_EXP5, linestyle=":", linewidth=1.0, alpha=0.6)
    ax.annotate(
        "Exp-5 (Clip-Higher ε_hi=0.28)\n稳控策略熵 0.1630（防坍塌）",
        xy=(230, 0.163), xytext=(108, 0.193),
        fontsize=8.6, fontweight="bold", color=C_EXP5,
        bbox=dict(boxstyle="round,pad=0.3", fc="#E8F8F5", ec=C_EXP5, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C_EXP5, lw=1.3, connectionstyle="arc3,rad=-0.12"),
        zorder=8,
    )
    ax.annotate(
        "Exp-4 (Vanilla GRPO)\n后期熵坍塌至 0.1416 (Val 0.1374)",
        xy=(240, 0.1416), xytext=(126, 0.114),
        fontsize=8.3, color=C_EXP4,
        bbox=dict(boxstyle="round,pad=0.28", fc="#EBF5FB", ec=C_EXP4, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_EXP4, lw=1.2, connectionstyle="arc3,rad=0.12"),
        zorder=8,
    )

    # Inset for Exp-1 high-entropy raw-base regime
    ax_in = inset_axes(ax, width="30%", height="27%", loc="lower left", borderpad=1.6)
    xs1, ys1 = get_xy(ts["exp1"]["train"], "entropy_mean")
    sx1, sy1 = smooth_ma(xs1, ys1, window=13)
    ax_in.plot(xs1, ys1, color=C_EXP1, alpha=0.2, lw=0.8)
    ax_in.plot(sx1, sy1, color=C_EXP1, lw=1.6)
    ax_in.set_title("Exp-1 零冷启动高熵区间", fontsize=7.6, color=C_EXP1, fontweight="bold", pad=2)
    ax_in.set_xlim(0, 255)
    ax_in.set_ylim(0.42, 0.65)
    ax_in.tick_params(labelsize=7.0)
    ax_in.grid(True, linestyle="--", alpha=0.35, lw=0.5)
    ax_in.set_facecolor("#FAF8FC")

    ax.set_title("(b) 策略熵 Policy Entropy（Clip-Higher 遏制熵坍塌）", fontsize=11.0, fontweight="bold", pad=8)
    ax.set_xlabel("Training Step", fontsize=9.8)
    ax.set_ylabel("Mean Token Entropy (nats)", fontsize=9.8)
    ax.set_xlim(0, 258)
    ax.set_ylim(0.105, 0.215)

    # ---------- (c) frac_reward_zero_std (Dynamic Sampling Core Proof) ----------
    ax = axes[1, 0]
    style_ax(ax)
    for k, lbl, col, ls, lw in runs_meta:
        xs, ys = get_xy(ts[k]["train"], "frac_reward_zero_std", scale=100.0)
        if k == "exp5":
            sx, sy = smooth_ema(xs, ys, alpha=0.28)
        else:
            sx, sy = smooth_ma(xs, ys, window=13)
        ax.plot(xs, ys, color=col, alpha=0.14, linewidth=0.9)
        ax.plot(sx, sy, color=col, linestyle=ls, linewidth=lw, zorder=4)

    # Shade wasted compute gap between Exp-4 and Exp-5
    x4, y4 = get_xy(ts["exp4"]["train"], "frac_reward_zero_std", scale=100.0)
    sx4, sy4 = smooth_ma(x4, y4, window=13)
    ax.fill_between(sx4, 1.1, sy4, color=C_EXP4, alpha=0.07, zorder=1)

    ax.annotate(
        "Exp-4 (Vanilla GRPO)\n后期 55.0% 组 std=0 零梯度浪费\n(全程均值 43.3%)",
        xy=(235, 55.0), xytext=(110, 62.5),
        fontsize=8.5, fontweight="bold", color=C_EXP4,
        bbox=dict(boxstyle="round,pad=0.3", fc="#EBF5FB", ec=C_EXP4, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C_EXP4, lw=1.3, connectionstyle="arc3,rad=-0.1"),
        zorder=8,
    )
    ax.annotate(
        "Exp-5 (DAPO Dynamic Sampling)\n全程浪费率压至 1.10% (-97.5%)\n4/5 阶段为 0.0%，reward_std 翻倍",
        xy=(140, 0.6), xytext=(72, 13.5),
        fontsize=8.6, fontweight="bold", color=C_EXP5,
        bbox=dict(boxstyle="round,pad=0.3", fc="#E8F8F5", ec=C_EXP5, lw=1.1),
        arrowprops=dict(arrowstyle="->", color=C_EXP5, lw=1.4, connectionstyle="arc3,rad=0.12"),
        zorder=8,
    )
    ax.set_title("(c) 无效组零方差浪费率 frac_reward_zero_std（Dynamic Sampling 效果）", fontsize=11.0, fontweight="bold", pad=8)
    ax.set_xlabel("Training Step", fontsize=9.8)
    ax.set_ylabel("Zero-Std Prompt Groups (%)", fontsize=9.8)
    ax.set_xlim(0, 258)
    ax.set_ylim(-3.5, 78)

    # ---------- (d) Avg Visual Tool Calls per Trajectory ----------
    ax = axes[1, 1]
    style_ax(ax)
    for k, lbl, col, ls, lw in runs_meta:
        xs, ys = get_xy(ts[k]["rm_train"], "avg_visual_tool_calls", step_offset=1)
        win = 7 if k == "exp5" else 13
        sx, sy = smooth_ma(xs, ys, window=win)
        ax.plot(xs, ys, color=col, alpha=0.15, linewidth=0.9)
        ax.plot(sx, sy, color=col, linestyle=ls, linewidth=lw, zorder=4)

    ax.axhline(1.0, color="#6C757D", linestyle="--", linewidth=0.9, alpha=0.65)
    ax.text(252, 0.94, "1-Shot 目标线 (1.0)", fontsize=8.0, color="#495057", ha="right")

    ax.annotate(
        "Exp-3 (二值奖励 Reward Hacking)\n盲目刷轮数：1.19 → 2.22 轮\n2+ 轮轨迹占比暴涨至 90.5%",
        xy=(225, 2.22), xytext=(82, 2.25),
        fontsize=8.5, fontweight="bold", color=C_EXP3,
        bbox=dict(boxstyle="round,pad=0.3", fc="#FDEDEC", ec=C_EXP3, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C_EXP3, lw=1.3, connectionstyle="arc3,rad=0.08"),
        zorder=8,
    )
    ax.annotate(
        "Exp-4 / Exp-5 (复合效率衰减奖)\n稳定收敛至 1.02~1.04 轮（一击命中）",
        xy=(190, 1.03), xytext=(95, 1.42),
        fontsize=8.5, fontweight="bold", color=C_EXP5,
        bbox=dict(boxstyle="round,pad=0.28", fc="#E8F8F5", ec=C_EXP5, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C_EXP5, lw=1.3, connectionstyle="arc3,rad=-0.12"),
        zorder=8,
    )
    ax.annotate(
        "Exp-1 (零冷启动 Stage 1→2 低谷)\n0.89 → 0.13，后期仅弱反弹至 0.19",
        xy=(130, 0.13), xytext=(110, 0.48),
        fontsize=8.3, color=C_EXP1,
        bbox=dict(boxstyle="round,pad=0.28", fc="#F5EEF8", ec=C_EXP1, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_EXP1, lw=1.2, connectionstyle="arc3,rad=0.1"),
        zorder=8,
    )
    ax.set_title("(d) 训练期视觉题平均工具调用次数（冷启动低谷 / 刷轮作弊 / 1-Shot 收敛）", fontsize=11.0, fontweight="bold", pad=8)
    ax.set_xlabel("Training Step", fontsize=9.8)
    ax.set_ylabel("Avg Visual Tool Calls / Trajectory", fontsize=9.8)
    ax.set_xlim(0, 258)
    ax.set_ylim(-0.05, 2.75)

    # Unified top legend
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.948),
        ncol=2, frameon=True, facecolor="#F8F9FA", edgecolor="#DEE2E6",
        fontsize=9.6, columnspacing=2.2, handlelength=2.8,
    )
    plt.tight_layout(rect=[0.005, 0.005, 0.995, 0.895], h_pad=2.0, w_pad=2.0)

    out_path = FIG_DIR / "fig1_rl_training_dynamics_4panel.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path}")
    return out_path


def make_fig2_diagnostics(data: dict) -> Path:
    ts = data["training_series"]
    tsum = data["training_summary"]
    abl = data["ablation_eval"]

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.2), facecolor="white")
    fig.suptitle(
        "机制深度诊断 4 联图：格式合规、无效行为抑制、组内梯度信号与评测期 Reward Hacking 根治",
        fontsize=14.8, fontweight="bold", color="#1D3557", y=0.985,
    )

    runs_meta = [
        ("exp1", "Exp-1 (Zero-CS GRPO)", C_EXP1, ":", 1.8),
        ("exp3", "Exp-3 (Binary GRPO)", C_EXP3, "--", 2.0),
        ("exp4", "Exp-4 (Composite GRPO)", C_EXP4, "-", 2.2),
        ("exp5", "Exp-5 (Composite DAPO)", C_EXP5, "-", 2.5),
    ]

    # ---------- (a) Format Compliance Rate ----------
    ax = axes[0, 0]
    style_ax(ax)
    for k, lbl, col, ls, lw in runs_meta:
        xs, ys = get_xy(ts[k]["rm_train"], "format_ok_rate", scale=100.0, step_offset=1)
        win = 7 if k == "exp5" else 13
        sx, sy = smooth_ma(xs, ys, window=win)
        ax.plot(xs, ys, color=col, alpha=0.14, lw=0.9)
        ax.plot(sx, sy, color=col, linestyle=ls, lw=lw, label=lbl, zorder=4)

    ax.annotate(
        "Exp-3 后期撞满 max_turns=4\n格式率从 98.6% 跌至 87.5%",
        xy=(225, 87.5), xytext=(110, 74.0),
        fontsize=8.5, fontweight="bold", color=C_EXP3,
        bbox=dict(boxstyle="round,pad=0.28", fc="#FDEDEC", ec=C_EXP3, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_EXP3, lw=1.2, connectionstyle="arc3,rad=0.12"),
    )
    ax.annotate(
        "Exp-1 冷启动前期\n格式率仅 66%",
        xy=(20, 62.0), xytext=(42, 54.0),
        fontsize=8.3, color=C_EXP1,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F5EEF8", ec=C_EXP1, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_EXP1, lw=1.1),
    )
    ax.annotate(
        "Exp-4 & Exp-5 全程稳居 98%–99.7%",
        xy=(160, 98.5), xytext=(75, 102.2),
        fontsize=8.5, fontweight="bold", color=C_EXP5,
        bbox=dict(boxstyle="round,pad=0.25", fc="#E8F8F5", ec=C_EXP5, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_EXP5, lw=1.1),
    )
    ax.set_title("(a) 训练期格式合规率 Format Compliance (%)", fontsize=11.0, fontweight="bold", pad=8)
    ax.set_xlabel("Training Step", fontsize=9.8)
    ax.set_ylabel("Format OK Rate (%)", fontsize=9.8)
    ax.set_xlim(0, 258)
    ax.set_ylim(45, 108)

    # ---------- (b) Within-Group Reward Std (Gradient Signal Strength) ----------
    ax = axes[0, 1]
    style_ax(ax)
    for k, lbl, col, ls, lw in runs_meta:
        xs, ys = get_xy(ts[k]["train"], "reward_std")
        win = 7 if k == "exp5" else 13
        sx, sy = smooth_ma(xs, ys, window=win)
        ax.plot(xs, ys, color=col, alpha=0.14, lw=0.9)
        ax.plot(sx, sy, color=col, linestyle=ls, lw=lw, zorder=4)

    ax.annotate(
        "Exp-5 (DAPO) 有效组内方差翻倍\nSteps 201-250: 0.660 vs Exp-4 0.304 (+117%)",
        xy=(220, 0.660), xytext=(55, 0.725),
        fontsize=8.6, fontweight="bold", color=C_EXP5,
        bbox=dict(boxstyle="round,pad=0.3", fc="#E8F8F5", ec=C_EXP5, lw=1.0),
        arrowprops=dict(arrowstyle="->", color=C_EXP5, lw=1.3, connectionstyle="arc3,rad=-0.08"),
    )
    ax.annotate(
        "Exp-4 (GRPO) 方差持续萎缩\n0.417 → 0.304（优势信号钝化）",
        xy=(225, 0.304), xytext=(110, 0.165),
        fontsize=8.4, color=C_EXP4,
        bbox=dict(boxstyle="round,pad=0.28", fc="#EBF5FB", ec=C_EXP4, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_EXP4, lw=1.2, connectionstyle="arc3,rad=0.12"),
    )
    ax.set_title("(b) 组内奖励标准差 reward_std（优势信号信噪比）", fontsize=11.0, fontweight="bold", pad=8)
    ax.set_xlabel("Training Step", fontsize=9.8)
    ax.set_ylabel("Within-Group Reward Std", fontsize=9.8)
    ax.set_xlim(0, 258)
    ax.set_ylim(0.10, 0.84)

    # ---------- (c) Composite Penalty P_invalid & False Rotate Decay (Exp-4 vs Exp-5) ----------
    ax = axes[1, 0]
    style_ax(ax)
    ranges = ["1–50", "51–100", "101–150", "151–200", "201–250"]
    x_pos = np.arange(len(ranges))
    w = 0.34
    frot4 = [b["rm_frot_sum"] for b in tsum["exp4"]["blocks"]]
    frot5 = [b["rm_frot_sum"] for b in tsum["exp5"]["blocks"]]

    b4 = ax.bar(x_pos - w / 2, frot4, width=w, color=C_EXP4, alpha=0.80, label="Exp-4 正立图误旋转次数 (柱)")
    b5 = ax.bar(x_pos + w / 2, frot5, width=w, color=C_EXP5, alpha=0.88, label="Exp-5 正立图误旋转次数 (柱)")
    for bars, col in [(b4, C_EXP4), (b5, C_EXP5)]:
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2, h + 7, f"{int(h)}", ha="center", va="bottom",
                fontsize=8.3, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.78),
                zorder=6,
            )

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_color("#495057")
    # Compute 50-step average mean_p_invalid
    def block_pinv(k: str) -> List[float]:
        out = []
        rm = ts[k]["rm_train"]
        for lo, hi in [(0, 49), (50, 99), (100, 149), (150, 199), (200, 249)]:
            vs = [r["mean_p_invalid"] for r in rm if lo <= r["step"] <= hi and r.get("mean_p_invalid") is not None]
            out.append(float(np.mean(vs)) if vs else 0.0)
        return out

    pinv4 = block_pinv("exp4")
    pinv5 = block_pinv("exp5")
    l4, = ax2.plot(x_pos, pinv4, color="#1D3557", marker="D", markersize=6.0, lw=2.0, linestyle="--", label="Exp-4 平均惩罚 P_invalid (右轴)")
    l5, = ax2.plot(x_pos, pinv5, color="#E76F51", marker="o", markersize=6.5, lw=2.3, linestyle="-", label="Exp-5 平均惩罚 P_invalid (右轴)")
    ax2.set_ylabel("Mean Invalid Penalty P_invalid", fontsize=9.5, color="#495057")
    ax2.set_ylim(0, 0.078)
    ax2.tick_params(labelsize=9.0, colors="#495057")

    ax.annotate(
        "Exp-5 在 Step 51–150 更快压灭误旋转\n(404 → 75 → 11，P_invalid 降 87.3%)",
        xy=(2.17, 34), xytext=(1.55, 295),
        fontsize=8.3, fontweight="bold", color=C_EXP5,
        bbox=dict(boxstyle="round,pad=0.28", fc="#E8F8F5", ec=C_EXP5, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_EXP5, lw=1.2, connectionstyle="arc3,rad=-0.12"),
    )
    ax.set_title("(c) 复合奖励惩罚项 P_invalid 与误旋转抑制速度（Exp-4 vs Exp-5）", fontsize=11.0, fontweight="bold", pad=8)
    ax.set_xlabel("Training Step Interval", fontsize=9.8)
    ax.set_ylabel("False-Rotate Calls on Upright Images", fontsize=9.5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(ranges)
    ax.set_ylim(0, 495)

    # Combine legends for panel (c)
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, loc="upper right", fontsize=7.8, frameon=True, facecolor="white", framealpha=0.92)

    # ---------- (d) Eval Behavioral Transformation: Hacking Eradication ----------
    ax = axes[1, 1]
    style_ax(ax)
    cats = ["HR-4K 重复裁剪率\n(%↓ 越低越好)", "正立图误旋转次数\n(次↓ 越低越好)", "V* 首轮定位 IoU\n(%↑ 越高越好)"]
    models_d = [
        ("exp2_sft", "Exp-2 (SFT)", C_EXP2),
        ("exp3_binary_grpo", "Exp-3 (二值 GRPO)", C_EXP3),
        ("exp4_comp_grpo", "Exp-4 (复合 GRPO)", C_EXP4),
        ("exp5_dapo_250", "Exp-5 (DAPO ckpt250)", C_EXP5),
    ]
    x_c = np.arange(len(cats))
    bw = 0.19
    for idx, (mk, mlbl, mcol) in enumerate(models_d):
        m = abl[mk]
        vals = [
            m["benchmarks"]["hr_bench_4k"]["dup_crop_rate"],
            float(m["upright_false_rot_total"]),
            float(m["vstar_first_iou"] or 0.0) * 100.0,
        ]
        bars = ax.bar(x_c + (idx - 1.5) * bw, vals, width=bw, color=mcol, alpha=0.90, label=mlbl, edgecolor="white", lw=0.6)
        for j, bar in enumerate(bars):
            v = bar.get_height()
            txt = f"{int(round(v))}" if j == 1 else f"{v:.1f}%"
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.9, txt, ha="center", va="bottom",
                    fontsize=7.6, fontweight="bold", color=mcol)

    ax.set_title("(d) 评测期 Reward Hacking 彻底治理与 1-Shot 定位跃升（全 2,331 题）", fontsize=11.0, fontweight="bold", pad=8)
    ax.set_xticks(x_c)
    ax.set_xticklabels(cats, fontsize=9.3)
    ax.set_ylabel("Percentage (%) / Count", fontsize=9.5)
    ax.set_ylim(0, 58)
    ax.legend(loc="upper center", ncol=2, fontsize=8.1, frameon=True, facecolor="#F8F9FA", edgecolor="#DEE2E6")

    # Shared top legend for (a) & (b)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.948),
        ncol=4, frameon=True, facecolor="#F8F9FA", edgecolor="#DEE2E6",
        fontsize=9.3, columnspacing=1.5, handlelength=2.4,
    )
    plt.tight_layout(rect=[0.005, 0.005, 0.995, 0.902], h_pad=2.1, w_pad=2.0)

    out_path = FIG_DIR / "fig2_reward_hacking_and_optimization_diagnostics.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path}")
    return out_path


def make_fig3_ablation_and_pareto(data: dict) -> Path:
    abl = data["ablation_eval"]

    fig = plt.figure(figsize=(16.8, 11.4), facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], width_ratios=[1.22, 1.0], hspace=0.34, wspace=0.22)
    fig.suptitle(
        "全流程同起点消融递进、精度-效率帕累托前沿与 5 大基准全景矩阵（4×A6000 LoRA vs 32×H100 全参官方）",
        fontsize=14.8, fontweight="bold", color="#1D3557", y=0.985,
    )

    # ---------- (a) Top-Left: Ablation Progression (3-Bench Avg & 5-Bench Avg, strict 1-ckpt/exp) ----------
    ax1 = fig.add_subplot(gs[0, 0])
    style_ax(ax1)

    order_a = [
        ("base_direct", "Base\nDirect", C_BASE),
        ("exp1_baseline", "Exp-1\n零冷启动\nGRPO", C_EXP1),
        ("exp2_sft", "Exp-2\n多工具\nSFT", C_EXP2),
        ("exp3_binary_grpo", "Exp-3\n二值奖励\nGRPO", C_EXP3),
        ("exp4_comp_grpo", "Exp-4\n复合奖励\nGRPO", C_EXP4),
        ("exp5_dapo_250", "Exp-5\nMulti-Turn\nDAPO", C_EXP5),
    ]
    x = np.arange(len(order_a))
    w = 0.35
    avg3_vals = [abl[k]["avg3"] for k, _, _ in order_a]
    avg5_vals = [abl[k]["avg5"] for k, _, _ in order_a]
    cols = [c for _, _, c in order_a]

    ax1.bar(x - w / 2, avg3_vals, width=w, color=cols, alpha=0.58, edgecolor=cols, linewidth=1.2, label="原论文三榜均分 (V* / 4K / 8K)")
    ax1.bar(x + w / 2, avg5_vals, width=w, color=cols, alpha=0.96, edgecolor="white", linewidth=0.8, label="全五榜宏平均 (+Rot / LowLight)")

    off_score = abl["official_7b"]["avg3"]  # 76.79
    ax1.axhline(off_score, color=C_OFF, linestyle="--", linewidth=1.8, zorder=5,
                label=f"32×H100 全参官方 DeepEyes-7B ({off_score:.2f}%)")

    for i, (v3, v5) in enumerate(zip(avg3_vals, avg5_vals)):
        ax1.text(
            x[i] - w / 2, v3 + 0.16, f"{v3:.2f}", ha="center", va="bottom", fontsize=7.9,
            color="#343A40", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.84), zorder=6,
        )
        ax1.text(
            x[i] + w / 2, v5 + 0.16, f"{v5:.2f}", ha="center", va="bottom", fontsize=8.0,
            color=C_EXP5 if i == 5 else "#1D3557", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.84), zorder=6,
        )

    # Key step-delta callouts
    ax1.annotate("零冷启动小算力失效\n(-3.55% vs Base)", xy=(1.0, 69.2), xytext=(0.42, 71.1),
                 fontsize=8.0, color=C_EXP1, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#F5EEF8", ec=C_EXP1, lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=C_EXP1, lw=1.1), zorder=7)
    ax1.annotate("SFT 跃升 +7.90%\n追平官方", xy=(2.0, 77.25), xytext=(1.22, 79.4),
                 fontsize=8.0, color=C_EXP2, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#FEF5E7", ec=C_EXP2, lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=C_EXP2, lw=1.1), zorder=7)
    ax1.annotate("二值奖反跌\n(-0.41%)", xy=(3.17, 75.45), xytext=(2.82, 72.1),
                 fontsize=8.0, color=C_EXP3, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.22", fc="#FDEDEC", ec=C_EXP3, lw=0.8),
                 arrowprops=dict(arrowstyle="->", color=C_EXP3, lw=1.1), zorder=7)
    ax1.annotate("全面超越 32×H100 全参官方\n三榜 77.36% (+0.57%) | 五榜 77.20% (+0.41%)\n且 5/5 全榜正增益胜出 Exp-4",
                 xy=(5.0, 77.85), xytext=(2.75, 79.25),
                 fontsize=8.2, color=C_EXP5, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.28", fc="#E8F8F5", ec=C_EXP5, lw=1.1),
                 arrowprops=dict(arrowstyle="->", color=C_EXP5, lw=1.3, connectionstyle="arc3,rad=-0.08"), zorder=7)

    ax1.set_title("(a) 统一原始基座 Qwen2.5-VL-7B 全流程消融递进（RL 统一 250-Step 终点）", fontsize=10.8, fontweight="bold", pad=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _ in order_a], fontsize=8.8)
    ax1.set_ylabel("Macro Average Accuracy (%)", fontsize=9.8)
    ax1.set_ylim(64.0, 82.0)
    ax1.legend(loc="lower right", fontsize=8.1, frameon=True, facecolor="white", framealpha=0.95)

    # ---------- (b) Top-Right: Accuracy-Efficiency Pareto Frontier ----------
    ax2 = fig.add_subplot(gs[0, 1])
    style_ax(ax2)

    # Explicit non-overlapping label anchor positions (tx, ty) in data coordinates
    pts = [
        ("base_direct", "Base Direct", C_BASE, "o", 115, (0.12, 71.55)),
        ("exp1_baseline", "Exp-1 (零冷启动 GRPO)", C_EXP1, "X", 135, (0.62, 68.30)),
        ("exp2_sft", "Exp-2 (Cold-Start SFT)", C_EXP2, "s", 135, (1.36, 72.80)),
        ("exp3_binary_grpo", "Exp-3 (二值 GRPO · 刷轮作弊)", C_EXP3, "v", 155, (1.32, 74.65)),
        ("exp4_comp_grpo", "Exp-4 (复合 GRPO)", C_EXP4, "D", 135, (0.10, 74.75)),
        ("official_7b", "Official DeepEyes-7B (32×H100)", C_OFF, "*", 260, (-0.06, 77.70)),
        ("exp5_dapo_250", "Exp-5 (Multi-Turn DAPO · 帕累托最优)", C_EXP5, "*", 310, (1.24, 77.85)),
    ]

    # Draw directed evolution path: Base -> Exp-1 -> Exp-2 -> Exp-3 -> Exp-4 -> Exp-5(250)
    path_keys = ["base_direct", "exp1_baseline", "exp2_sft", "exp3_binary_grpo", "exp4_comp_grpo", "exp5_dapo_250"]
    for i in range(len(path_keys) - 1):
        k1, k2 = path_keys[i], path_keys[i + 1]
        x1, y1 = abl[k1]["mean_calls"], abl[k1]["avg5"]
        x2, y2 = abl[k2]["mean_calls"], abl[k2]["avg5"]
        ax2.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>", color="#ADB5BD" if i < 2 else (C_EXP3 if i == 2 else C_EXP5),
                lw=1.4 if i < 3 else 1.9, linestyle="--" if i < 3 else "-",
                shrinkA=9, shrinkB=9, alpha=0.84,
            ),
            zorder=2,
        )

    for k, lbl, col, mk, sz, (tx, ty) in pts:
        xc, yc = abl[k]["mean_calls"], abl[k]["avg5"]
        ax2.scatter(xc, yc, s=sz, c=col, marker=mk, edgecolors="white", linewidths=1.0, zorder=5)
        is_hero = k in ("exp5_dapo_250", "official_7b")
        ax2.annotate(
            f"{lbl}\n({xc:.2f} 轮, {yc:.2f}%)",
            xy=(xc, yc), xytext=(tx, ty),
            fontsize=7.9 if not is_hero else 8.3,
            fontweight="bold" if is_hero or k == "exp3_binary_grpo" else "normal",
            color=col,
            bbox=dict(boxstyle="round,pad=0.24", fc="white", ec=col, lw=0.9, alpha=0.95),
            arrowprops=dict(arrowstyle="->", color=col, lw=0.9, alpha=0.82, shrinkA=2, shrinkB=5),
            zorder=6,
        )

    # Highlight Pareto-optimal region (top-left of tool-using zone)
    ax2.axvspan(0.88, 1.24, ymin=0.72, ymax=0.98, color=C_EXP5, alpha=0.07, zorder=1)
    ax2.text(0.82, 79.15, "高精低耗最优区 (≈1.0 轮)", fontsize=8.2, color=C_EXP5, fontweight="bold")

    ax2.set_title("(b) 准确率-调用效率帕累托前沿与策略演进路径", fontsize=11.0, fontweight="bold", pad=8)
    ax2.set_xlabel("5-Bench Mean Visual Tool Calls / Sample (越左越高效)", fontsize=9.6)
    ax2.set_ylabel("5-Bench Macro Accuracy (% 越高越准)", fontsize=9.6)
    ax2.set_xlim(-0.14, 2.48)
    ax2.set_ylim(67.2, 79.7)

    # ---------- (c) Bottom Full-Width: Complete Annotated Benchmark & Efficiency Matrix (7 clean rows) ----------
    ax3 = fig.add_subplot(gs[1, :])
    ax3.axis("off")

    row_keys = [
        ("base_direct", "Qwen2.5-VL-7B (Base Direct)"),
        ("official_7b", "Official DeepEyes-7B (32×H100 Full)"),
        ("exp1_baseline", "Exp-1: 4×A6000 零冷启动 Baseline GRPO"),
        ("exp2_sft", "Exp-2: 4×A6000 多工具+自纠错 SFT"),
        ("exp3_binary_grpo", "Exp-3: SFT + 原版二值奖励 GRPO"),
        ("exp4_comp_grpo", "Exp-4: SFT + 复合过程奖励 GRPO"),
        ("exp5_dapo_250", "Exp-5: SFT + 复合奖励 + Multi-Turn DAPO"),
    ]

    col_headers = [
        "V* Bench\n(191 题)", "HR-Bench 4K\n(800 题)", "HR-Bench 8K\n(800 题)", "三榜均分\n(原论文)",
        "HR-OCR-Rot\n(300 题)", "LowLight-Blur\n(240 题)", "五榜宏平均\n(2,331 题)",
        "平均调用\n(轮 ↓)", "4K 重复裁\n(% ↓)", "正立误旋\n(次 ↓)", "V* 首轮 IoU\n(↑)",
    ]

    # Build numeric values for color normalization (first 7 cols = higher better; cols 7..9 = lower better; col 10 = higher better)
    raw_mat = []
    str_mat = []
    for k, _ in row_keys:
        m = abl[k]
        bs = m["benchmarks"]
        vals = [
            bs["vstar"]["overall_acc"],
            bs["hr_bench_4k"]["overall_acc"],
            bs["hr_bench_8k"]["overall_acc"],
            m["avg3"],
            bs["hr_ocr_rot"]["overall_acc"],
            bs["lowlight_blur"]["overall_acc"],
            m["avg5"],
            m["mean_calls"],
            bs["hr_bench_4k"]["dup_crop_rate"],
            float(m["upright_false_rot_total"]),
            float(m["vstar_first_iou"]) if m["vstar_first_iou"] is not None else np.nan,
        ]
        raw_mat.append(vals)
        str_mat.append([
            f"{vals[0]:.2f}%", f"{vals[1]:.2f}%", f"{vals[2]:.2f}%", f"{vals[3]:.2f}%",
            f"{vals[4]:.2f}%", f"{vals[5]:.2f}%", f"{vals[6]:.2f}%",
            f"{vals[7]:.2f}", f"{vals[8]:.2f}%", f"{int(vals[9])}",
            f"{vals[10]:.4f}" if not np.isnan(vals[10]) else "—",
        ])

    raw_arr = np.asarray(raw_mat, dtype=float)
    # Find best in each column among tool-using models (rows 1..7) for accuracy & IoU
    col_best = []
    for c in range(raw_arr.shape[1]):
        if c <= 6 or c == 10:
            col_best.append(np.nanmax(raw_arr[:, c]))
        else:
            col_best.append(np.nan)

    # Render crisp styled table manually via matplotlib table
    cell_colors = []
    for r in range(len(row_keys)):
        row_c = []
        is_exp5 = r >= 6
        is_off = r == 1
        is_bad = r in (2, 4)
        for c in range(len(col_headers)):
            v = raw_arr[r, c]
            if c <= 6:
                # Subtle green-tint for top performers, pale red for low performers
                if abs(v - col_best[c]) < 1e-6:
                    bg = "#D1F2EB" if is_exp5 else "#D6EAF8"
                elif is_exp5:
                    bg = "#EBF9F6"
                elif is_off:
                    bg = "#EEF3F8"
                elif r == 4 and c in (1, 2, 4):
                    bg = "#FDEDEC"
                elif r == 2:
                    bg = "#F8F1F6"
                else:
                    bg = "#FFFFFF"
            elif c == 8 and v > 10.0:
                bg = "#FADBD8"
            elif c == 9 and v > 0:
                bg = "#FADBD8" if v >= 20 else "#FEF5E7"
            elif c == 10 and not np.isnan(v) and v < 0.15:
                bg = "#FEF5E7"
            elif is_exp5:
                bg = "#EBF9F6"
            elif is_off:
                bg = "#EEF3F8"
            else:
                bg = "#FFFFFF"
            row_c.append(bg)
        cell_colors.append(row_c)

    table = ax3.table(
        cellText=str_mat,
        rowLabels=[lbl for _, lbl in row_keys],
        colLabels=col_headers,
        cellColours=cell_colors,
        rowColours=["#F8F9FA", "#E8EEF5", "#F5EEF8", "#FEF5E7", "#FDEDEC", "#EBF5FB", "#C8EFE6"],
        colColours=["#1D3557"] * len(col_headers),
        cellLoc="center",
        loc="center",
        bbox=[0.245, 0.04, 0.755, 0.86],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.0)

    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#CED4DA")
        cell.set_linewidth(0.7)
        if r == 0:  # header
            cell.set_text_props(color="white", fontweight="bold", fontsize=8.6)
            cell.set_height(0.155)
        elif c == -1:  # row label
            cell.set_text_props(
                ha="left",
                fontweight="bold" if r in (2, 7) else "normal",
                color="#0E6251" if r == 7 else ("#1D3557" if r == 2 else "#2B2D42"),
                fontsize=8.8,
            )
        else:
            val = raw_arr[r - 1, c]
            is_best = (not np.isnan(col_best[c])) and (abs(val - col_best[c]) < 1e-6)
            is_exp5_row = (r - 1) == 6
            txt_col = "#2B2D42"
            fw = "normal"
            if is_best:
                txt_col = "#0B5345" if is_exp5_row else "#1B4F72"
                fw = "bold"
            elif is_exp5_row and c in (3, 6, 7, 8, 9):
                txt_col = "#0E6251"
                fw = "bold"
            elif (r - 1) == 4 and c in (7, 8, 9):
                txt_col = "#B03A2E"
                fw = "bold"
            cell.set_text_props(color=txt_col, fontweight=fw, fontsize=8.9)

    ax3.set_title(
        "(c) 7 组实验全 5 榜精度与工具行为全景消融矩阵（RL 统一 250-Step 终点口径，加粗高亮列最优）",
        fontsize=11.0, fontweight="bold", color="#1D3557", y=0.925,
    )

    out_path = FIG_DIR / "fig3_full_ablation_progression_and_pareto.png"
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_path}")
    return out_path


def main() -> None:
    data = json.loads((OUT_DIR / "all_training_and_ablation_metrics.json").read_text(encoding="utf-8"))
    for fn in (make_fig1_training_dynamics, make_fig2_diagnostics, make_fig3_ablation_and_pareto):
        fn(data)
    print("[ALL 3 FIGURES GENERATED & SYNCED]")


if __name__ == "__main__":
    main()
