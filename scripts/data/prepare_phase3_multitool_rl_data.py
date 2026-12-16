#!/usr/bin/env python3
"""Build Phase 3 Multi-Tool RL Datasets (Exp-3 / Exp-4 / Exp-5 Shared Fair Benchmark).

Constructs strictly zero-leakage multi-tool RL parquet datasets aligned 100% with Phase 2
Cold-Start SFT (`SYSTEM_PROMPT_AGENT_MULTI` + `USER_PROMPT_AGENT_MULTI` + `THINKLITE_SYSTEM_PROMPT`):
  - `rl_train_multitool_10k.parquet` (10,000 rows, shuffled seed=42):
      * 4,700 `vstar` + 3,000 `chart` + 2,300 `thinklite_eureka` (same source mix as Exp-1)
      * 15.0% (1,500 rows) in-place visual tool augmentations on `vstar` + `chart`:
          - 840 `rotated` (420 vstar + 420 chart): 1:1:1 balanced applied CW 90/180/270 deg
            (expected_fix_angle = 270/180/90 deg), excluding orientation-ambiguous questions.
          - 660 `degraded` (420 vstar + 240 chart): 1:1:1 balanced dark/low_contrast/blur
            (expected_enhance_mode = brighten/clahe/sharpen), saved as lossless PNG.
      * 6,200 clean upright visual rows + 2,300 `thinklite_eureka` math rows.
  - `rl_val_multitool_360.parquet` (360 rows):
      * All 300 clean rows from `rl_val_300.parquet` (directly comparable to Exp-1 val curve)
      * + 30 fresh disjoint `rotated` rows (10x90 / 10x180 / 10x270; 15 vstar + 15 chart)
      * + 30 fresh disjoint `degraded` rows (10xdark / 10xlow_contrast / 10xblur; 15 vstar + 15 chart)
        drawn from unused rows in `candidates_18k.parquet` with strict 0 overlap against
        RL-train, RL-val-300, Phase-2 SFT (4,680), and all 5 eval benchmarks.
  - `rl_smoke_multitool_500.parquet` (500 rows): stratified subset for pre-flight smoke tests.
  - `manifest.json`: full audit report & zero-leakage checksum.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2]))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.prompts import (
    SYSTEM_PROMPT_AGENT_MULTI,
    USER_PROMPT_AGENT_MULTI,
    format_options_block,
)

CURATED_P1_DIR = PROJECT_ROOT / "data/train/curated"
SFT_P2_DIR = PROJECT_ROOT / "data/train/sft_phase2"
EVAL_RESERVED_JSON = PROJECT_ROOT / "data/eval/eval_reserved_uids.json"
OUT_DIR = PROJECT_ROOT / "data/train/curated_phase3"

THINKLITE_SYSTEM_PROMPT = (
    "You are a helpful assistant. A conversation between User and Assistant. "
    "The user asks a question, and the Assistant solves it. The assistant first thinks about "
    "the reasoning process in the mind and then provides the user with the answer. "
    "The reasoning process and answer are enclosed within <think></think>and <answer></answer>tags, "
    "respectively, i.e., <think>reasoning process here </think><answer>answer here </answer>."
)

ABSTAIN_RE = re.compile(
    r"(cannot be determined|not contain|does not show|not possible to determine|"
    r"unable to determine|not visible|cannot determine|no visible|not present|not in the image)",
    re.IGNORECASE,
)
ORIENT_AMBIG_RE = re.compile(
    r"\b(left|right|above|below|top|bottom|upside|clockwise|counterclockwise|upper|lower)\b",
    re.IGNORECASE,
)

DEG_TO_ENHANCE = {
    "dark": "brighten",
    "low_contrast": "clahe",
    "blur": "sharpen",
}

PHASE3_ARROW_SCHEMA = pa.schema(
    [
        ("source_uid", pa.string()),
        ("data_source", pa.string()),
        ("messages", pa.list_(pa.struct([("content", pa.string()), ("role", pa.string())]))),
        ("images", pa.list_(pa.struct([("bytes", pa.binary()), ("path", pa.string())]))),
        ("ability", pa.string()),
        ("env_name", pa.string()),
        ("reward_model", pa.struct([("ground_truth", pa.string()), ("style", pa.string())])),
        (
            "extra_info",
            pa.struct(
                [
                    ("answer", pa.string()),
                    ("index", pa.string()),
                    ("question", pa.string()),
                    ("split", pa.string()),
                    ("task_variant", pa.string()),
                    ("applied_rotation_deg", pa.string()),
                    ("expected_fix_angle", pa.string()),
                    ("degradation_mode", pa.string()),
                    ("expected_enhance_mode", pa.string()),
                ]
            ),
        ),
        ("img_width", pa.int32()),
        ("img_height", pa.int32()),
        ("stratum", pa.string()),
        ("base_pass_count", pa.int32()),
        ("base_pass_rate", pa.float32()),
    ]
)


def parse_chart_question_options(raw_q: str) -> Optional[Tuple[str, Dict[str, str]]]:
    s = (raw_q or "").strip()
    m = re.search(r"A\.\s*(.+?)\nB\.\s*(.+?)\nC\.\s*(.+?)\nD\.\s*(.+)$", s, flags=re.DOTALL)
    if not m:
        return None
    stem = s[: m.start()].strip()
    opts = {
        "A": m.group(1).strip(),
        "B": m.group(2).strip(),
        "C": m.group(3).strip(),
        "D": m.group(4).strip(),
    }
    if not stem or any(not v for v in opts.values()):
        return None
    return stem, opts


def build_multitool_messages(row: Dict[str, Any]) -> Tuple[List[Dict[str, str]], str]:
    """Return (messages, env_name) aligned 100% with Phase 2 SFT & Eval prompts."""
    ds = str(row["data_source"])
    if ds == "thinklite_eureka":
        # Preserve exact thinklite user message; align system prompt with Phase 2 SFT
        orig_msgs = row["messages"]
        user_content = ""
        for m in orig_msgs:
            if m.get("role") == "user":
                user_content = str(m.get("content", ""))
                break
        if not user_content:
            q = str((row.get("extra_info") or {}).get("question", "")).strip()
            user_content = (
                "<image>\nYou must put your answer inside <answer> </answer> tags, i.e., "
                "<answer> answer here </answer>. And your final answer will be extracted "
                f"automatically by the \\boxed{{}} tag. Please reason step by step.\nQuestion:\n{q}"
            )
        msgs = [
            {"role": "system", "content": THINKLITE_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        return msgs, ""

    q = str((row.get("extra_info") or {}).get("question", "")).strip()
    if not q:
        # Fallback: strip old prompt prefix/suffix from original user message
        for m in row["messages"]:
            if m.get("role") == "user":
                q = str(m.get("content", "")).replace("<image>", "").strip()
                q = q.split("\nThink first,")[0].strip()
                break

    if ds == "chart":
        parsed = parse_chart_question_options(q)
        if parsed is not None:
            stem, opts = parsed
            user_text = f"<image>\nQuestion: {stem}\nOptions: {format_options_block(opts)}{USER_PROMPT_AGENT_MULTI}"
        else:
            user_text = f"<image>\nQuestion: {q}{USER_PROMPT_AGENT_MULTI}"
    else:
        user_text = f"<image>\nQuestion: {q}{USER_PROMPT_AGENT_MULTI}"

    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT_AGENT_MULTI},
        {"role": "user", "content": user_text},
    ]
    return msgs, "visual_toolbox_multi"


def apply_random_degradation(img: Image.Image, deg_mode: str, rng: random.Random) -> Image.Image:
    """Apply randomized realistic dark / low-contrast / blur degradation (matches Phase 2 SFT)."""
    arr = np.array(img.convert("RGB")).astype(np.float32)
    np_rng = np.random.default_rng(rng.randint(0, 10**9))
    if deg_mode == "dark":
        gamma = rng.uniform(2.2, 2.9)
        gain = rng.uniform(0.30, 0.45)
        dark = np.power(np.clip(arr / 255.0, 0.0, 1.0), gamma) * gain
        noise = np_rng.normal(0.0, 0.0035, size=dark.shape).astype(np.float32)
        return Image.fromarray(np.clip((dark + noise) * 255.0, 0, 255).astype(np.uint8))
    if deg_mode == "low_contrast":
        mid = rng.uniform(125.0, 155.0)
        scale = rng.uniform(0.14, 0.24)
        hazy = mid + scale * (arr - mid)
        noise = np_rng.normal(0.0, 1.1, size=hazy.shape).astype(np.float32)
        return Image.fromarray(np.clip(hazy + noise, 0, 255).astype(np.uint8))
    if deg_mode == "blur":
        h, w = arr.shape[:2]
        base_sig = 1.9 if max(h, w) <= 1800 else 2.6
        sigma = rng.uniform(base_sig * 0.85, base_sig * 1.2)
        blurred = cv2.GaussianBlur(arr, (0, 0), sigmaX=sigma)
        mean_val = float(blurred.mean())
        dip = rng.uniform(0.68, 0.85)
        dipped = mean_val + dip * (blurred - mean_val)
        return Image.fromarray(np.clip(dipped, 0, 255).astype(np.uint8))
    raise ValueError(f"Unknown deg_mode: {deg_mode}")


def _extract_img_bytes(images_field: Any) -> bytes:
    item = images_field[0]
    if isinstance(item, dict):
        return bytes(item["bytes"])
    return bytes(item)


def _encode_image(img: Image.Image, fmt: str) -> bytes:
    buf = io.BytesIO()
    if fmt == "PNG":
        img.convert("RGB").save(buf, format="PNG")
    else:
        img.convert("RGB").save(buf, format="JPEG", quality=95)
    return buf.getvalue()


def _prioritized_pick(
    indices: Sequence[int],
    rows: Sequence[Dict[str, Any]],
    k: int,
    rng: random.Random,
    pass_gt0_ratio: float = 0.85,
) -> List[int]:
    """Select `k` indices favoring `base_pass_count >= 1` (~85%) + `base_pass_count == 0` (~15%)."""
    hi = [i for i in indices if int(rows[i].get("base_pass_count", 0)) >= 1]
    lo = [i for i in indices if int(rows[i].get("base_pass_count", 0)) == 0]
    rng.shuffle(hi)
    rng.shuffle(lo)
    n_hi = min(len(hi), int(round(k * pass_gt0_ratio)))
    n_lo = min(len(lo), k - n_hi)
    picked = hi[:n_hi] + lo[:n_lo]
    if len(picked) < k:
        rem = hi[n_hi:] + lo[n_lo:]
        picked.extend(rem[: k - len(picked)])
    assert len(picked) == k, f"Requested {k} samples, only {len(picked)} eligible!"
    rng.shuffle(picked)
    return picked


def _transform_row(
    row: Dict[str, Any],
    task_variant: str,
    applied_rot: int,
    deg_mode: str,
    seed: int,
) -> Dict[str, Any]:
    """Rebuild one row with multi-tool prompt, optional rotation/degradation, and extended extra_info."""
    rng = random.Random(seed)
    messages, env_name = build_multitool_messages(row)
    orig_img_bytes = _extract_img_bytes(row["images"])
    orig_path = None
    if isinstance(row["images"][0], dict):
        orig_path = row["images"][0].get("path")

    img_w = int(row["img_width"])
    img_h = int(row["img_height"])
    out_bytes = orig_img_bytes

    if task_variant == "rotated":
        with Image.open(io.BytesIO(orig_img_bytes)) as im:
            rgb = im.convert("RGB")
            # Clockwise rotation matches build_multitool_eval_suites.py & visual_tools.py
            rot_im = rgb.rotate(-applied_rot, expand=True)
            img_w, img_h = rot_im.size
            out_bytes = _encode_image(rot_im, fmt="JPEG")
        expected_fix = (360 - applied_rot) % 360
        expected_enh = ""
    elif task_variant == "degraded":
        with Image.open(io.BytesIO(orig_img_bytes)) as im:
            rgb = im.convert("RGB")
            deg_im = apply_random_degradation(rgb, deg_mode=deg_mode, rng=rng)
            img_w, img_h = deg_im.size
            # Lossless PNG preserves 8-bit dark dynamic range (matches LowLight-Blur & SFT)
            out_bytes = _encode_image(deg_im, fmt="PNG")
        expected_fix = 0
        expected_enh = DEG_TO_ENHANCE[deg_mode]
    else:
        expected_fix = 0
        expected_enh = ""

    ei = row.get("extra_info") or {}
    rm = row.get("reward_model") or {}
    return {
        "source_uid": str(row["source_uid"]),
        "data_source": str(row["data_source"]),
        "messages": messages,
        "images": [{"bytes": out_bytes, "path": orig_path}],
        "ability": str(row.get("ability", "")),
        "env_name": env_name,
        "reward_model": {
            "ground_truth": str(rm.get("ground_truth", "")),
            "style": str(rm.get("style", "model")),
        },
        "extra_info": {
            "answer": str(ei.get("answer", "")),
            "index": str(ei.get("index", "")),
            "question": str(ei.get("question", "")),
            "split": str(ei.get("split", "train")),
            "task_variant": task_variant,
            "applied_rotation_deg": str(applied_rot),
            "expected_fix_angle": str(expected_fix),
            "degradation_mode": deg_mode,
            "expected_enhance_mode": expected_enh,
        },
        "img_width": int(img_w),
        "img_height": int(img_h),
        "stratum": str(row.get("stratum", "")),
        "base_pass_count": int(row.get("base_pass_count", -1)),
        "base_pass_rate": float(row.get("base_pass_rate", -1.0)),
    }


def load_exclusion_uids() -> Tuple[Set[str], Set[str]]:
    sft_uids: Set[str] = set()
    sft_meta = SFT_P2_DIR / "sft_all_meta.jsonl"
    with sft_meta.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                obj = json.loads(line)
                if obj.get("source_uid"):
                    sft_uids.add(str(obj["source_uid"]))

    eval_uids: Set[str] = set()
    if EVAL_RESERVED_JSON.exists():
        ed = json.loads(EVAL_RESERVED_JSON.read_text(encoding="utf-8"))
        for v in ed.values():
            if isinstance(v, list):
                eval_uids.update(str(x) for x in v)
    return sft_uids, eval_uids


def write_parquet(rows: List[Dict[str, Any]], out_path: Path, row_group_size: int = 500) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with pq.ParquetWriter(out_path, schema=PHASE3_ARROW_SCHEMA, compression="snappy") as writer:
        for start in range(0, len(rows), row_group_size):
            batch = rows[start : start + row_group_size]
            table = pa.Table.from_pylist(batch, schema=PHASE3_ARROW_SCHEMA)
            writer.write_table(table)


def verify_with_ms_swift(paths: Sequence[Path]) -> None:
    from swift.dataset import load_dataset

    for p in paths:
        train_ds, _ = load_dataset([str(p)], split_dataset_ratio=0.0, num_proc=2, remove_unused_columns=False)
        row0 = train_ds[0]
        assert "messages" in row0 and "images" in row0, f"Missing core columns in {p}"
        assert "extra_info" in row0 and "task_variant" in row0["extra_info"], f"Missing extra_info.task_variant in {p}"
        print(
            f"[ms-swift OK] {p.name}: rows={len(train_ds)}, "
            f"keys={sorted(row0.keys())}, sample_variant={row0['extra_info']['task_variant']}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase 3 Multi-Tool RL datasets.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--n-rot-vstar", type=int, default=420)
    parser.add_argument("--n-rot-chart", type=int, default=420)
    parser.add_argument("--n-deg-vstar", type=int, default=420)
    parser.add_argument("--n-deg-chart", type=int, default=240)
    parser.add_argument("--skip-swift-verify", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    rng = random.Random(args.seed)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    sft_uids, eval_uids = load_exclusion_uids()
    print(f"[Audit] Loaded exclusion sets: sft_uids={len(sft_uids)}, eval_reserved_uids={len(eval_uids)}", flush=True)

    # 1. Load rl_train_10k.parquet
    train_src_path = CURATED_P1_DIR / "rl_train_10k.parquet"
    print(f"[Load] Reading {train_src_path} ...", flush=True)
    train_rows = pq.read_table(train_src_path).to_pylist()
    train_uids = {str(r["source_uid"]) for r in train_rows}
    assert len(train_uids & sft_uids) == 0, f"Leakage train vs SFT: {len(train_uids & sft_uids)}"
    assert len(train_uids & eval_uids) == 0, f"Leakage train vs eval: {len(train_uids & eval_uids)}"

    # Select rotated (840 = 420 vstar + 420 chart) & degraded (660 = 420 vstar + 240 chart) in-place
    rot_elig = {"vstar": [], "chart": []}
    deg_elig = {"vstar": [], "chart": []}
    for idx, r in enumerate(train_rows):
        ds = str(r["data_source"])
        if ds not in ("vstar", "chart"):
            continue
        gt = str((r.get("reward_model") or {}).get("ground_truth", ""))
        q = str((r.get("extra_info") or {}).get("question", ""))
        if ABSTAIN_RE.search(gt):
            continue
        deg_elig[ds].append(idx)
        if not ORIENT_AMBIG_RE.search(q):
            rot_elig[ds].append(idx)

    rot_vstar_idx = _prioritized_pick(rot_elig["vstar"], train_rows, args.n_rot_vstar, rng)
    rot_chart_idx = _prioritized_pick(rot_elig["chart"], train_rows, args.n_rot_chart, rng)
    rot_set = set(rot_vstar_idx) | set(rot_chart_idx)

    deg_vstar_pool = [i for i in deg_elig["vstar"] if i not in rot_set]
    deg_chart_pool = [i for i in deg_elig["chart"] if i not in rot_set]
    deg_vstar_idx = _prioritized_pick(deg_vstar_pool, train_rows, args.n_deg_vstar, rng)
    deg_chart_idx = _prioritized_pick(deg_chart_pool, train_rows, args.n_deg_chart, rng)

    # Strictly 1:1:1 balanced angles (90/180/270) & degradation modes (dark/low_contrast/blur) within each source
    plan: Dict[int, Tuple[str, int, str]] = {}
    angles = (90, 180, 270)
    deg_modes = ("dark", "low_contrast", "blur")
    for idx_list in (rot_vstar_idx, rot_chart_idx):
        for k, idx in enumerate(idx_list):
            plan[idx] = ("rotated", angles[k % 3], "")
    for idx_list in (deg_vstar_idx, deg_chart_idx):
        for k, idx in enumerate(idx_list):
            plan[idx] = ("degraded", 0, deg_modes[k % 3])

    print(
        f"[Train Plan] Total={len(train_rows)} | rotated={len(rot_vstar_idx)+len(rot_chart_idx)} "
        f"| degraded={len(deg_vstar_idx)+len(deg_chart_idx)} | clean={len(train_rows)-len(plan)}",
        flush=True,
    )

    def _build_train_item(idx: int) -> Dict[str, Any]:
        variant, rot, deg = plan.get(idx, ("clean", 0, ""))
        return _transform_row(train_rows[idx], variant, rot, deg, seed=args.seed * 100000 + idx)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        train_out = list(pool.map(_build_train_item, range(len(train_rows))))

    # Deterministically shuffle so every step sees a balanced mixture
    rng.shuffle(train_out)
    train_out_path = OUT_DIR / "rl_train_multitool_10k.parquet"
    print(f"[Write] Saving {train_out_path} ({len(train_out)} rows) ...", flush=True)
    write_parquet(train_out, train_out_path)

    # 2. Build 500-row stratified smoke subset from train_out
    by_bucket: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    for r in train_out:
        key = (r["data_source"], r["extra_info"]["task_variant"])
        by_bucket.setdefault(key, []).append(r)
    smoke_rows: List[Dict[str, Any]] = []
    for key, grp in sorted(by_bucket.items()):
        take = max(1, int(round(len(grp) * 500 / len(train_out))))
        smoke_rows.extend(grp[:take])
    rng.shuffle(smoke_rows)
    smoke_rows = smoke_rows[:500]
    smoke_out_path = OUT_DIR / "rl_smoke_multitool_500.parquet"
    write_parquet(smoke_rows, smoke_out_path)

    # 3. Build rl_val_multitool_360.parquet: 300 clean (rl_val_300) + 30 fresh rotated + 30 fresh degraded
    val_src_path = CURATED_P1_DIR / "rl_val_300.parquet"
    val_clean_raw = pq.read_table(val_src_path).to_pylist()
    val_clean_uids = {str(r["source_uid"]) for r in val_clean_raw}
    assert len(val_clean_uids & train_uids) == 0
    assert len(val_clean_uids & sft_uids) == 0
    assert len(val_clean_uids & eval_uids) == 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        val_clean_out = list(
            pool.map(
                lambda pair: _transform_row(pair[1], "clean", 0, "", seed=args.seed * 700000 + pair[0]),
                enumerate(val_clean_raw),
            )
        )

    # Pull 60 strictly disjoint visual candidates from candidates_18k.parquet for val rotated + degraded
    used_uids = train_uids | val_clean_uids | sft_uids | eval_uids
    pass4_map: Dict[str, Tuple[int, float]] = {}
    pass4_path = CURATED_P1_DIR / "candidates_18k_pass4.jsonl"
    if pass4_path.exists():
        with pass4_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                uid = str(obj.get("source_uid", ""))
                if uid:
                    pc = int(obj.get("pass_count", obj.get("base_pass_count", 0)))
                    pr = float(obj.get("pass_rate", pc / 4.0))
                    pass4_map[uid] = (pc, pr)

    cand_path = CURATED_P1_DIR / "candidates_18k.parquet"
    print(f"[Load] Scanning unused candidates from {cand_path} for 60 multi-tool val rows ...", flush=True)
    # Read metadata columns first to avoid loading all 2GB of image bytes
    meta_tbl = pq.read_table(
        cand_path,
        columns=["source_uid", "data_source", "reward_model", "extra_info"],
    )
    meta_rows = meta_tbl.to_pylist()

    cand_rot_elig = {"vstar": [], "chart": []}
    cand_deg_elig = {"vstar": [], "chart": []}
    for i, m in enumerate(meta_rows):
        uid = str(m["source_uid"])
        ds = str(m["data_source"])
        if uid in used_uids or ds not in ("vstar", "chart"):
            continue
        gt = str((m.get("reward_model") or {}).get("ground_truth", ""))
        q = str((m.get("extra_info") or {}).get("question", ""))
        if ABSTAIN_RE.search(gt):
            continue
        pc = pass4_map.get(uid, (1, 0.25))[0]
        # Prefer pass 1..3 (informative & solvable once rotated/enhanced)
        entry = (i, pc)
        cand_deg_elig[ds].append(entry)
        if not ORIENT_AMBIG_RE.search(q):
            cand_rot_elig[ds].append(entry)

    def _pick_val_indices(entries: List[Tuple[int, int]], k: int, exclude: Set[int]) -> List[int]:
        avail = [(i, pc) for i, pc in entries if i not in exclude]
        mid = [i for i, pc in avail if pc in (1, 2, 3)]
        other = [i for i, pc in avail if pc not in (1, 2, 3)]
        rng.shuffle(mid)
        rng.shuffle(other)
        picked = (mid + other)[:k]
        assert len(picked) == k, f"Not enough unused val candidates: need {k}, got {len(picked)}"
        return picked

    picked_val_rot_v = _pick_val_indices(cand_rot_elig["vstar"], 15, set())
    picked_val_rot_c = _pick_val_indices(cand_rot_elig["chart"], 15, set())
    val_rot_indices = picked_val_rot_v + picked_val_rot_c
    val_rot_set = set(val_rot_indices)
    picked_val_deg_v = _pick_val_indices(cand_deg_elig["vstar"], 15, val_rot_set)
    picked_val_deg_c = _pick_val_indices(cand_deg_elig["chart"], 15, val_rot_set)
    val_deg_indices = picked_val_deg_v + picked_val_deg_c

    need_set = set(val_rot_indices) | set(val_deg_indices)
    cand_by_idx: Dict[int, Dict[str, Any]] = {}
    pf = pq.ParquetFile(cand_path)
    global_offset = 0
    for rg_i in range(pf.num_row_groups):
        rg_n = pf.metadata.row_group(rg_i).num_rows
        local_need = [idx - global_offset for idx in need_set if global_offset <= idx < global_offset + rg_n]
        if local_need:
            rg_tbl = pf.read_row_group(rg_i)
            for loc_i in sorted(local_need):
                cand_by_idx[global_offset + loc_i] = rg_tbl.slice(loc_i, 1).to_pylist()[0]
        global_offset += rg_n
    assert len(cand_by_idx) == len(need_set), f"Expected {len(need_set)} rows, loaded {len(cand_by_idx)}"

    val_extra_out: List[Dict[str, Any]] = []
    # Balance angles 10/10/10 across 15 vstar + 15 chart
    for src_list in (picked_val_rot_v, picked_val_rot_c):
        for k, orig_i in enumerate(src_list):
            r = cand_by_idx[orig_i]
            pc, pr = pass4_map.get(str(r["source_uid"]), (-1, -1.0))
            r["base_pass_count"] = pc
            r["base_pass_rate"] = pr
            r["extra_info"]["split"] = "val"
            val_extra_out.append(_transform_row(r, "rotated", angles[k % 3], "", seed=args.seed * 800000 + orig_i))

    for src_list in (picked_val_deg_v, picked_val_deg_c):
        for k, orig_i in enumerate(src_list):
            r = cand_by_idx[orig_i]
            pc, pr = pass4_map.get(str(r["source_uid"]), (-1, -1.0))
            r["base_pass_count"] = pc
            r["base_pass_rate"] = pr
            r["extra_info"]["split"] = "val"
            val_extra_out.append(_transform_row(r, "degraded", 0, deg_modes[k % 3], seed=args.seed * 900000 + orig_i))

    val_out = val_clean_out + val_extra_out
    val_uids = {str(r["source_uid"]) for r in val_out}
    assert len(val_out) == 360
    assert len(val_uids) == 360
    assert len(val_uids & train_uids) == 0, "Leakage val vs train!"
    assert len(val_uids & sft_uids) == 0, "Leakage val vs SFT!"
    assert len(val_uids & eval_uids) == 0, "Leakage val vs eval!"

    val_out_path = OUT_DIR / "rl_val_multitool_360.parquet"
    print(f"[Write] Saving {val_out_path} ({len(val_out)} rows) ...", flush=True)
    write_parquet(val_out, val_out_path)

    # 4. Compute audit manifest
    def _summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "total": len(rows),
            "by_source": dict(sorted(Counter(r["data_source"] for r in rows).items())),
            "by_variant": dict(sorted(Counter(r["extra_info"]["task_variant"] for r in rows).items())),
            "by_source_variant": dict(
                sorted(Counter(f"{r['data_source']}::{r['extra_info']['task_variant']}" for r in rows).items())
            ),
            "rotated_fix_angle": dict(
                sorted(
                    Counter(
                        r["extra_info"]["expected_fix_angle"]
                        for r in rows
                        if r["extra_info"]["task_variant"] == "rotated"
                    ).items()
                )
            ),
            "degraded_mode": dict(
                sorted(
                    Counter(
                        r["extra_info"]["degradation_mode"]
                        for r in rows
                        if r["extra_info"]["task_variant"] == "degraded"
                    ).items()
                )
            ),
            "by_env_name": dict(sorted(Counter(r["env_name"] for r in rows).items())),
        }

    manifest = {
        "seed": args.seed,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "zero_overlap_verified": {
            "train_vs_sft": len(train_uids & sft_uids),
            "train_vs_eval": len(train_uids & eval_uids),
            "train_vs_val": len(train_uids & val_uids),
            "val_vs_sft": len(val_uids & sft_uids),
            "val_vs_eval": len(val_uids & eval_uids),
        },
        "files": {
            "rl_train_multitool_10k": str(train_out_path),
            "rl_val_multitool_360": str(val_out_path),
            "rl_smoke_multitool_500": str(smoke_out_path),
        },
        "train_10k": _summarize(train_out),
        "val_360": _summarize(val_out),
        "smoke_500": _summarize(smoke_rows),
    }
    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Manifest] Written to {manifest_path}", flush=True)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)

    if not args.skip_swift_verify:
        verify_with_ms_swift([train_out_path, val_out_path, smoke_out_path])

    print(f"[DONE] Phase 3 Multi-Tool RL datasets ready in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
