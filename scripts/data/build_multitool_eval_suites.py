#!/usr/bin/env python3
"""Build deterministic, strictly train-disjoint multi-tool evaluation suites for Phase 2:

1. `hr_ocr_rot` (300 samples: rot_90=100, rot_180=100, rot_270=100)
   - 150 held-out high-res ArxivQA `chart` MCQs (strictly excluded from RL & SFT via eval_reserved_uids.json)
   - 150 high-res `HR-Bench 4K` (`single` category) text/OCR/attribute MCQs (orientation-unambiguous)
2. `lowlight_blur` (240 samples: dark=80, low_contrast=80, blur=80)
   - 115 `V* Bench` (`direct_attributes`, preserving COCO gt_bboxes for Grounding IoU!)
   - 125 `HR-Bench 4K` (`single` category, strictly disjoint from the 150 used in `hr_ocr_rot`)
   - Saved as lossless PNG so dark/haze bit precision is preserved for `enhance_crop`.
"""

from __future__ import annotations

import hashlib
import io
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2]))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.datasets import DEFAULT_EVAL_ROOT, iter_hrbench_samples, iter_vstar_samples

RAW_CHART_PQ = PROJECT_ROOT / "data/train/DeepEyes-Datasets-47k/data/data_v0.8_visual_toolbox_v2.parquet"
RL_UIDS_JSON = PROJECT_ROOT / "data/train/curated/selected_rl_10k_uids.json"
EVAL_RESERVED_JSON = DEFAULT_EVAL_ROOT / "eval_reserved_uids.json"

ORIENTATION_AMBIGUOUS_RE = re.compile(
    r"\b(left|right|above|below|top|bottom|upside|clockwise|counterclockwise|direction|facing|pointing|upper|lower)\b",
    re.IGNORECASE,
)
OCR_PRIORITY_RE = re.compile(
    r"\b(text|word|letter|number|sign|label|brand|logo|name|written|says|read|price|time|clock|plate|license|title|axis|value|legend|year|percent|table|chart)\b",
    re.IGNORECASE,
)


def parse_chart_question_options(raw_q: str) -> Optional[Tuple[str, Dict[str, str]]]:
    """Parse ArxivQA chart `question` into (stem, {'A': ..., 'B': ..., 'C': ..., 'D': ...})."""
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


def make_chart_uid(raw_idx: Any, question_text: str) -> str:
    """Match prepare_rl_data.py UID convention AND raw extra_info.index."""
    return f"chart::{raw_idx}"


def apply_degradation(img: Image.Image, mode: str, seed: int) -> Image.Image:
    """Apply calibrated physical degradation (dark / low_contrast / blur)."""
    arr = np.array(img.convert("RGB")).astype(np.float32)
    rng = np.random.default_rng(seed)

    if mode == "dark":
        # Underexposed night / backlit look: severe gamma darkening + low gain + mild sensor noise
        norm = arr / 255.0
        dark = np.power(np.clip(norm, 0.0, 1.0), 2.6) * 0.36
        noise = rng.normal(0.0, 0.004, size=dark.shape).astype(np.float32)
        out = np.clip((dark + noise) * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(out)

    if mode == "low_contrast":
        # Heavy haze / fog compressing dynamic range to ~16% around light gray
        mid = 142.0
        hazy = mid + 0.16 * (arr - mid)
        noise = rng.normal(0.0, 1.2, size=hazy.shape).astype(np.float32)
        out = np.clip(hazy + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(out)

    if mode == "blur":
        # Defocus blur proportional to image size + gentle contrast dip
        h, w = arr.shape[:2]
        sigma = 2.2 if max(h, w) <= 2600 else 3.2
        blurred = cv2.GaussianBlur(arr, (0, 0), sigmaX=sigma)
        mean_val = float(blurred.mean())
        dipped = mean_val + 0.72 * (blurred - mean_val)
        out = np.clip(dipped, 0, 255).astype(np.uint8)
        return Image.fromarray(out)

    raise ValueError(f"Unknown degradation mode: {mode}")


def load_rl_excluded_uids() -> set[str]:
    """Return exact `source_uid` set (e.g. 'chart::10005') from selected_rl_10k_uids.json."""
    sel = json.loads(RL_UIDS_JSON.read_text(encoding="utf-8"))
    return set(sel.get("rl_train_10k_uids", [])) | set(sel.get("rl_val_300_uids", []))


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--only-rot", action="store_true", help="Only rebuild hr_ocr_rot (keep existing lowlight_blur)")
    cli_args = ap.parse_args()

    rng = random.Random(42)
    excluded_uids = load_rl_excluded_uids()
    print(f"Loaded {len(excluded_uids)} exact RL+val excluded source_uids", flush=True)

    # ------------------------------------------------------------------
    # 1. Gather HR-Bench 4K `single` pool (400 samples) -> split disjointly:
    #    - 150 orientation-unambiguous (prioritizing OCR/text) -> hr_ocr_rot
    #    - 125 disjoint -> lowlight_blur
    # ------------------------------------------------------------------
    hr4k_single = [s for s in iter_hrbench_samples("hr_bench_4k") if s.category == "single"]
    print(f"Loaded {len(hr4k_single)} HR-Bench 4K single samples", flush=True)

    hr4k_unambig = [s for s in hr4k_single if not ORIENTATION_AMBIGUOUS_RE.search(s.question)]
    hr4k_ocr_pref = [s for s in hr4k_unambig if OCR_PRIORITY_RE.search(s.question)]
    hr4k_non_ocr = [s for s in hr4k_unambig if not OCR_PRIORITY_RE.search(s.question)]
    rng.shuffle(hr4k_ocr_pref)
    rng.shuffle(hr4k_non_ocr)
    hr4k_rot_selected = (hr4k_ocr_pref + hr4k_non_ocr)[:150]
    rot_hr4k_ids = {s.sample_id for s in hr4k_rot_selected}
    print(
        f"HR-4K for hr_ocr_rot: selected {len(hr4k_rot_selected)} "
        f"(OCR-keyword matches: {sum(1 for s in hr4k_rot_selected if OCR_PRIORITY_RE.search(s.question))})",
        flush=True,
    )

    hr4k_remaining = [s for s in hr4k_single if s.sample_id not in rot_hr4k_ids]
    rng.shuffle(hr4k_remaining)
    hr4k_ll_selected = hr4k_remaining[:125]
    print(f"HR-4K for lowlight_blur: selected {len(hr4k_ll_selected)} (strictly disjoint)", flush=True)

    # ------------------------------------------------------------------
    # 2. Gather 150 held-out ArxivQA `chart` MCQs for hr_ocr_rot
    #    (strictly excluding all RL+val UIDs & saving reserved UIDs!)
    # ------------------------------------------------------------------
    pf = pq.ParquetFile(RAW_CHART_PQ)
    chart_candidates: List[Dict[str, Any]] = []
    row_idx = 0
    for batch in pf.iter_batches(batch_size=128, columns=["extra_info", "reward_model", "images"]):
        for row in batch.to_pylist():
            cur_idx = row_idx
            row_idx += 1
            source_uid = f"chart::{cur_idx}"
            if source_uid in excluded_uids:
                continue
            ei = row.get("extra_info") or {}
            rm = row.get("reward_model") or {}
            idx = str(ei.get("index", ""))
            gt = str(rm.get("ground_truth", "")).strip().upper()
            if gt not in ("A", "B", "C", "D"):
                continue
            parsed = parse_chart_question_options(str(ei.get("question", "")))
            if parsed is None:
                continue
            stem, opts = parsed
            # Skip purely positional panel references that can feel ambiguous even on charts
            if re.search(r"\b(top-left|top-right|bottom-left|bottom-right|left panel|right panel)\b", stem, re.I):
                continue
            imgs = row.get("images") or []
            if not imgs or not isinstance(imgs[0], dict) or not imgs[0].get("bytes"):
                continue
            im = Image.open(io.BytesIO(imgs[0]["bytes"]))
            w, h = im.size
            if min(w, h) < 500 or w * h < 450_000:
                continue
            ocr_score = 1 if OCR_PRIORITY_RE.search(stem) else 0
            chart_candidates.append(
                {
                    "source_uid": source_uid,
                    "raw_index": idx,
                    "stem": stem,
                    "options": opts,
                    "answer_letter": gt,
                    "answer_text": opts[gt],
                    "img_bytes": imgs[0]["bytes"],
                    "size": (w, h),
                    "ocr_score": ocr_score,
                }
            )
            if len(chart_candidates) >= 600:
                break
        if len(chart_candidates) >= 600:
            break

    chart_ocr = [c for c in chart_candidates if c["ocr_score"] == 1]
    chart_other = [c for c in chart_candidates if c["ocr_score"] == 0]
    rng.shuffle(chart_ocr)
    rng.shuffle(chart_other)
    chart_rot_selected = (chart_ocr + chart_other)[:150]
    assert len(chart_rot_selected) == 150, f"Only found {len(chart_rot_selected)} chart candidates"
    assert not (excluded_uids & {c["source_uid"] for c in chart_rot_selected}), "LEAKAGE DETECTED!"
    print(
        f"Chart for hr_ocr_rot: selected {len(chart_rot_selected)} (0 overlap with RL+val) "
        f"(OCR-keyword matches: {sum(c['ocr_score'] for c in chart_rot_selected)})",
        flush=True,
    )

    # Save reserved eval chart UIDs so Phase 2 SFT strictly excludes them too!
    reserved_payload = {
        "hr_ocr_rot_chart_source_uids": [c["source_uid"] for c in chart_rot_selected],
        "hr_ocr_rot_chart_indices": [c["raw_index"] for c in chart_rot_selected],
    }
    EVAL_RESERVED_JSON.write_text(json.dumps(reserved_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(chart_rot_selected)} reserved eval chart source_uids -> {EVAL_RESERVED_JSON}", flush=True)

    # ------------------------------------------------------------------
    # 3. Materialize `hr_ocr_rot` (300 samples: 100 rot_90, 100 rot_180, 100 rot_270)
    # ------------------------------------------------------------------
    rot_dir = DEFAULT_EVAL_ROOT / "hr_ocr_rot"
    rot_img_dir = rot_dir / "images"
    rot_img_dir.mkdir(parents=True, exist_ok=True)
    angles = [90, 180, 270]

    rot_records: List[Dict[str, Any]] = []
    rot_jobs: List[Tuple[int, int, int, str, Any]] = []
    idx_counter = 0
    for ang_i, ang in enumerate(angles):
        fix_angle = (360 - ang) % 360
        for c in chart_rot_selected[ang_i * 50 : (ang_i + 1) * 50]:
            rot_jobs.append((idx_counter, ang, fix_angle, "chart", c))
            idx_counter += 1
        for s in hr4k_rot_selected[ang_i * 50 : (ang_i + 1) * 50]:
            rot_jobs.append((idx_counter, ang, fix_angle, "hr4k", s))
            idx_counter += 1

    def _run_rot(job: Tuple[int, int, int, str, Any]) -> Dict[str, Any]:
        jid, ang, fix_angle, kind, obj = job
        sid = f"hr_ocr_rot_{jid:04d}"
        rel_img = f"images/{sid}.jpg"
        if kind == "chart":
            img = Image.open(io.BytesIO(obj["img_bytes"])).convert("RGB")
            img.rotate(-ang, expand=True).save(rot_dir / rel_img, format="JPEG", quality=95)
            return {
                "sample_id": sid,
                "benchmark": "hr_ocr_rot",
                "category": f"rot_{ang}",
                "question": obj["stem"],
                "options": obj["options"],
                "answer_letter": obj["answer_letter"],
                "answer_text": obj["answer_text"],
                "image": rel_img,
                "gt_bboxes": [],
                "meta": {
                    "source": "arxivqa_chart",
                    "source_uid": obj["source_uid"],
                    "source_id": obj["raw_index"],
                    "applied_rotation_cw": ang,
                    "correct_fix_angle_cw": fix_angle,
                },
            }
        img = obj.load_image().convert("RGB")
        img.rotate(-ang, expand=True).save(rot_dir / rel_img, format="JPEG", quality=95)
        return {
            "sample_id": sid,
            "benchmark": "hr_ocr_rot",
            "category": f"rot_{ang}",
            "question": obj.question,
            "options": obj.options,
            "answer_letter": obj.answer_letter,
            "answer_text": obj.answer_text,
            "image": rel_img,
            "gt_bboxes": [],
            "meta": {
                "source": "hr_bench_4k",
                "source_id": obj.sample_id,
                "applied_rotation_cw": ang,
                "correct_fix_angle_cw": fix_angle,
            },
        }

    with ThreadPoolExecutor(max_workers=16) as pool:
        rot_records = list(pool.map(_run_rot, rot_jobs))

    with (rot_dir / "questions.jsonl").open("w", encoding="utf-8") as fout:
        for rec in rot_records:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[DONE] hr_ocr_rot: {len(rot_records)} samples saved to {rot_dir}", flush=True)

    if cli_args.only_rot:
        return

    # ------------------------------------------------------------------
    # 4. Materialize `lowlight_blur` (240 samples: 80 dark, 80 low_contrast, 80 blur)
    #    115 V* direct_attributes (with COCO gt_bboxes!) + 125 disjoint HR-Bench 4K single
    # ------------------------------------------------------------------
    vstar_attr = [s for s in iter_vstar_samples() if s.category == "direct_attributes"]
    rng.shuffle(vstar_attr)
    assert len(vstar_attr) == 115, f"Expected 115 V* direct_attributes, got {len(vstar_attr)}"

    ll_dir = DEFAULT_EVAL_ROOT / "lowlight_blur"
    ll_img_dir = ll_dir / "images"
    ll_img_dir.mkdir(parents=True, exist_ok=True)

    # Split 115 V* into (39, 38, 38) and 125 HR-4K into (41, 42, 42) -> exact (80, 80, 80)!
    v_splits = [vstar_attr[:39], vstar_attr[39:77], vstar_attr[77:115]]
    h_splits = [hr4k_ll_selected[:41], hr4k_ll_selected[41:83], hr4k_ll_selected[83:125]]
    modes = ["dark", "low_contrast", "blur"]

    ll_jobs: List[Tuple[int, str, str, Any]] = []
    ll_idx = 0
    for mode, v_sl, h_sl in zip(modes, v_splits, h_splits):
        for src_name, sl in (("vstar", v_sl), ("hr_bench_4k", h_sl)):
            for s in sl:
                ll_jobs.append((ll_idx, mode, src_name, s))
                ll_idx += 1

    def _run_ll(job: Tuple[int, str, str, Any]) -> Dict[str, Any]:
        jid, mode, src_name, s = job
        sid = f"lowlight_blur_{jid:04d}"
        rel_img = f"images/{sid}.png"
        img = s.load_image().convert("RGB")
        deg_img = apply_degradation(img, mode=mode, seed=1000 + jid)
        # Fast zlib level 1 lossless PNG preserves exact 8-bit dark/haze gradients
        deg_img.save(ll_dir / rel_img, format="PNG", compress_level=1)
        return {
            "sample_id": sid,
            "benchmark": "lowlight_blur",
            "category": mode,
            "question": s.question,
            "options": s.options,
            "answer_letter": s.answer_letter,
            "answer_text": s.answer_text,
            "image": rel_img,
            "gt_bboxes": s.gt_bboxes,
            "meta": {
                "source": src_name,
                "source_id": s.sample_id,
                "degradation": mode,
                "expected_enhance_mode": "brighten" if mode == "dark" else ("clahe" if mode == "low_contrast" else "sharpen"),
            },
        }

    with ThreadPoolExecutor(max_workers=16) as pool:
        ll_records = list(pool.map(_run_ll, ll_jobs))

    with (ll_dir / "questions.jsonl").open("w", encoding="utf-8") as fout:
        for rec in ll_records:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[DONE] lowlight_blur: {len(ll_records)} samples saved to {ll_dir}", flush=True)


if __name__ == "__main__":
    main()
