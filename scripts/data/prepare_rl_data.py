#!/usr/bin/env python3
"""Option B RL Dataset Curation Pipeline for DeepEyes (4x A6000 LoRA RL).

Three clean, reproducible, resumable subcommands:
  1. `stage1` : Quality cleaning, deduplication, and source-aware stratified sampling
                from DeepEyes-Datasets-47k -> ~18,000 candidates (`candidates_18k.parquet`).
  2. `stage2` : Offline Base Qwen2.5-VL-7B-Instruct `pass@4` difficulty scoring at RL
                resolution (`max_pixels=768*28*28=602112`) via local vLLM V1 + HybridVerifier
                -> resumable `candidates_18k_pass4.jsonl`.
  3. `stage3` : Difficulty-aware final selection (prioritizing pass 1..3 & high-value
                direct-hard zoom-in cases, capping trivial 4/4 samples) ->
                - `rl_train_10k.parquet` (4,700 vstar + 3,000 chart + 2,300 thinklite)
                - `rl_smoke_1k.parquet`  (stratified 1,000-row smoke subset)
                - `rl_val_300.parquet`   (held-out 300-row validation set, disjoint from 10k)
                - `selected_rl_10k_uids.json` (exclusion list for Phase 2 Cold-Start SFT)
                - `curation_manifest.json` (full audit report)
                + ms-swift `load_dataset` verification.
"""

from __future__ import annotations

import argparse
import base64
import collections
import hashlib
import io
import json
import math
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import httpx
import pyarrow as pa
import pyarrow.parquet as pq
from openai import OpenAI
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2]))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.tools.visual_tools import DEFAULT_MIN_PIXELS, IMAGE_FACTOR, smart_resize
from src.verifiers.hybrid_verifier import HybridVerifier, extract_answer_tag, extract_boxed

RAW_TRAIN_DIR = PROJECT_ROOT / "data" / "train" / "DeepEyes-Datasets-47k" / "data"
CURATED_DIR = PROJECT_ROOT / "data" / "train" / "curated"

SOURCE_FILES = {
    "vstar": RAW_TRAIN_DIR / "data_0.1.2_visual_toolbox_v2.parquet",
    "chart": RAW_TRAIN_DIR / "data_v0.8_visual_toolbox_v2.parquet",
    "thinklite_eureka": RAW_TRAIN_DIR / "data_thinklite_reasoning_acc.parquet",
}

# RL input pixel budget matching ms-swift deepeyes.sh & 4x A6000 VRAM budget (768 * 28 * 28)
RL_MAX_PIXELS = 768 * IMAGE_FACTOR * IMAGE_FACTOR  # 602,112

# Unified Arrow schema compatible with ms-swift GRPO (`messages` instead of `prompt`, no extra `rationale`)
CURATED_ARROW_SCHEMA = pa.schema(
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


def _norm_question(q: str) -> str:
    return re.sub(r"\s+", " ", q.strip().lower())


def _extract_image_bytes(images_field: Any) -> Optional[bytes]:
    if not images_field or len(images_field) == 0:
        return None
    item = images_field[0]
    if isinstance(item, dict):
        b = item.get("bytes")
        if isinstance(b, (bytes, bytearray, memoryview)):
            return bytes(b)
    elif isinstance(item, (bytes, bytearray, memoryview)):
        return bytes(item)
    return None


def _inspect_image(img_bytes: bytes, full_decode: bool = False) -> Optional[Tuple[int, int]]:
    try:
        with Image.open(io.BytesIO(img_bytes)) as im:
            w, h = im.size
            if w <= 0 or h <= 0:
                return None
            if full_decode:
                im.load()
            return int(w), int(h)
    except Exception:
        return None


def _classify_stratum(source: str, gt: str, extra_info: Dict[str, Any]) -> str:
    gt_s = gt.strip()
    gt_l = gt_s.lower()
    if source == "vstar":
        if re.match(r"^(yes|no)\b", gt_l):
            return "yes_no"
        return "open"
    if source == "chart":
        idx = str(extra_info.get("index", "")).strip()
        prefix = re.split(r"[-_/\d]+", idx)[0].lower() if idx else "other"
        if prefix in {"cond", "cs", "physics", "astro", "quant", "math", "q", "stat"}:
            return prefix
        return "other"
    if source == "thinklite_eureka":
        if re.fullmatch(r"(yes|no)", gt_l):
            return "yes_no"
        if re.fullmatch(r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)%?", gt_s.replace(",", "")):
            return "numeric"
        return "symbolic"
    return "other"


def _weighted_sample_indices(
    items: List[Dict[str, Any]],
    k: int,
    rng: random.Random,
    area_weight_power: float = 0.0,
) -> List[Dict[str, Any]]:
    """Weighted sampling without replacement (Efraimidis-Spirakis key), biased gently toward larger images."""
    if k >= len(items):
        out = list(items)
        rng.shuffle(out)
        return out
    if area_weight_power <= 0.0:
        return rng.sample(items, k)
    keyed = []
    for it in items:
        area_mp = max(0.02, (it["img_width"] * it["img_height"]) / 1_000_000.0)
        w = area_mp ** area_weight_power
        u = max(1e-12, rng.random())
        key = u ** (1.0 / w)
        keyed.append((key, it))
    keyed.sort(key=lambda x: x[0], reverse=True)
    return [it for _, it in keyed[:k]]


def _select_vstar_candidates(
    valid_meta: List[Dict[str, Any]],
    target_n: int,
    yes_no_ratio: float,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    yn_items = [m for m in valid_meta if m["stratum"] == "yes_no"]
    open_items = [m for m in valid_meta if m["stratum"] == "open"]

    target_yn = min(len(yn_items), int(round(target_n * yes_no_ratio)))
    target_open = min(len(open_items), target_n - target_yn)
    if target_yn + target_open < target_n:
        rem = target_n - (target_yn + target_open)
        if len(yn_items) > target_yn:
            add = min(rem, len(yn_items) - target_yn)
            target_yn += add
            rem -= add
        if rem > 0 and len(open_items) > target_open:
            target_open += min(rem, len(open_items) - target_open)

    # Bias gently toward higher-resolution natural images (power=0.5)
    sel_yn = _weighted_sample_indices(yn_items, target_yn, rng, area_weight_power=0.5)
    sel_open = _weighted_sample_indices(open_items, target_open, rng, area_weight_power=0.5)
    return sel_yn + sel_open


def _select_chart_candidates(
    valid_meta: List[Dict[str, Any]],
    target_n: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    by_subj: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for m in valid_meta:
        by_subj[m["stratum"]].append(m)

    # Tempered proportional allocation (count^0.8) so smaller STEM subjects (math/q-bio/stat) stay well covered
    weights = {s: (len(lst) ** 0.8) for s, lst in by_subj.items()}
    total_w = sum(weights.values())
    quotas: Dict[str, int] = {}
    for s, lst in by_subj.items():
        quotas[s] = min(len(lst), int(round(target_n * weights[s] / total_w)))

    # Adjust rounding residual
    diff = target_n - sum(quotas.values())
    subjects_by_avail = sorted(by_subj.keys(), key=lambda s: len(by_subj[s]) - quotas[s], reverse=True)
    idx = 0
    while diff != 0 and idx < 1000:
        s = subjects_by_avail[idx % len(subjects_by_avail)]
        if diff > 0 and quotas[s] < len(by_subj[s]):
            quotas[s] += 1
            diff -= 1
        elif diff < 0 and quotas[s] > 1:
            quotas[s] -= 1
            diff += 1
        idx += 1

    selected: List[Dict[str, Any]] = []
    for s in sorted(by_subj.keys()):
        selected.extend(_weighted_sample_indices(by_subj[s], quotas[s], rng, area_weight_power=0.35))
    return selected


def _select_thinklite_candidates(
    valid_meta: List[Dict[str, Any]],
    target_n: int,
    rng: random.Random,
) -> List[Dict[str, Any]]:
    yn_items = [m for m in valid_meta if m["stratum"] == "yes_no"]
    num_items = [m for m in valid_meta if m["stratum"] == "numeric"]
    sym_items = [m for m in valid_meta if m["stratum"] == "symbolic"]

    # Cap Yes/No to 10%, split remaining proportionally between numeric & symbolic
    target_yn = min(len(yn_items), int(round(target_n * 0.10)))
    rem = target_n - target_yn
    non_yn_total = len(num_items) + len(sym_items)
    target_num = min(len(num_items), int(round(rem * len(num_items) / max(1, non_yn_total))))
    target_sym = min(len(sym_items), rem - target_num)
    if target_num + target_sym < rem:
        short = rem - (target_num + target_sym)
        if len(num_items) > target_num:
            add = min(short, len(num_items) - target_num)
            target_num += add
            short -= add
        if short > 0 and len(sym_items) > target_sym:
            target_sym += min(short, len(sym_items) - target_sym)

    sel = (
        _weighted_sample_indices(yn_items, target_yn, rng, area_weight_power=0.0)
        + _weighted_sample_indices(num_items, target_num, rng, area_weight_power=0.0)
        + _weighted_sample_indices(sym_items, target_sym, rng, area_weight_power=0.0)
    )
    return sel


def _write_rows_to_parquet(rows: List[Dict[str, Any]], out_path: Path, row_group_size: int = 500) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = pq.ParquetWriter(out_path, CURATED_ARROW_SCHEMA, compression="snappy")
    try:
        for start in range(0, len(rows), row_group_size):
            chunk = rows[start : start + row_group_size]
            cols = {field.name: [r[field.name] for r in chunk] for field in CURATED_ARROW_SCHEMA}
            batch = pa.Table.from_pydict(cols, schema=CURATED_ARROW_SCHEMA)
            writer.write_table(batch)
    finally:
        writer.close()


def _normalize_row(
    raw_row: Dict[str, Any],
    source_uid: str,
    img_w: int,
    img_h: int,
    stratum: str,
    base_pass_count: int = -1,
    base_pass_rate: float = -1.0,
) -> Dict[str, Any]:
    prompt = raw_row["prompt"]
    if hasattr(prompt, "tolist"):
        prompt = prompt.tolist()
    messages = [{"content": str(m["content"]), "role": str(m["role"])} for m in prompt]

    imgs = raw_row["images"]
    if hasattr(imgs, "tolist"):
        imgs = imgs.tolist()
    norm_imgs = []
    for im in imgs:
        if isinstance(im, dict):
            b = im.get("bytes")
            p = im.get("path")
            norm_imgs.append(
                {
                    "bytes": bytes(b) if b is not None else None,
                    "path": str(p) if p is not None else None,
                }
            )
        elif isinstance(im, (bytes, bytearray, memoryview)):
            norm_imgs.append({"bytes": bytes(im), "path": None})

    rm = raw_row["reward_model"] or {}
    ei = raw_row["extra_info"] or {}
    return {
        "source_uid": source_uid,
        "data_source": str(raw_row["data_source"]),
        "messages": messages,
        "images": norm_imgs,
        "ability": str(raw_row.get("ability", "")),
        "env_name": str(raw_row.get("env_name", "")),
        "reward_model": {
            "ground_truth": str(rm.get("ground_truth", "")),
            "style": str(rm.get("style", "")),
        },
        "extra_info": {
            "answer": str(ei.get("answer", "")),
            "index": str(ei.get("index", "")),
            "question": str(ei.get("question", "")),
            "split": str(ei.get("split", "train")),
        },
        "img_width": int(img_w),
        "img_height": int(img_h),
        "stratum": stratum,
        "base_pass_count": int(base_pass_count),
        "base_pass_rate": float(base_pass_rate),
    }


def run_stage1(args: argparse.Namespace) -> None:
    """Stage 1: CPU cleaning, dedup, and stratified candidate selection (~18k)."""
    rng = random.Random(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_parquet = out_dir / "candidates_18k.parquet"

    targets = {
        "vstar": args.cand_vstar,
        "chart": args.cand_chart,
        "thinklite_eureka": args.cand_thinklite,
    }
    stats: Dict[str, Any] = {"seed": args.seed, "sources": {}}
    all_selected_rows: List[Dict[str, Any]] = []

    for source, target_n in targets.items():
        src_path = SOURCE_FILES[source]
        pf = pq.ParquetFile(src_path)
        total_rows = pf.metadata.num_rows
        print(f"\n==> [Stage 1] Scanning {source} ({src_path.name}, {total_rows} rows)...", flush=True)

        drop_reasons: collections.Counter = collections.Counter()
        seen_img_q: set[Tuple[str, str]] = set()
        img_counts: collections.Counter = collections.Counter()
        q_counts: collections.Counter = collections.Counter()
        valid_meta: List[Dict[str, Any]] = []

        # Stream in batches so RAM stays bounded
        row_idx = 0
        cols_to_read = ["data_source", "images", "reward_model", "extra_info"]
        pbar = tqdm(total=total_rows, desc=f"Clean {source}")
        for batch in pf.iter_batches(batch_size=512, columns=cols_to_read):
            py_batch = batch.to_pylist()
            for r in py_batch:
                cur_idx = row_idx
                row_idx += 1
                pbar.update(1)

                rm = r.get("reward_model") or {}
                ei = r.get("extra_info") or {}
                gt = str(rm.get("ground_truth", "")).strip()
                q = str(ei.get("question", "")).strip()
                if not gt:
                    drop_reasons["empty_gt"] += 1
                    continue
                if not q:
                    drop_reasons["empty_question"] += 1
                    continue
                if len(q) > args.max_question_chars:
                    drop_reasons["overlong_question"] += 1
                    continue
                if source == "chart" and not re.fullmatch(r"[A-F]", gt.upper()):
                    drop_reasons["invalid_chart_gt"] += 1
                    continue

                img_bytes = _extract_image_bytes(r.get("images"))
                if not img_bytes:
                    drop_reasons["missing_image"] += 1
                    continue
                dims = _inspect_image(img_bytes)
                if dims is None:
                    drop_reasons["corrupt_image"] += 1
                    continue
                w, h = dims
                if min(w, h) < args.min_edge:
                    drop_reasons["too_small_image"] += 1
                    continue
                if max(w, h) / min(w, h) > args.max_aspect_ratio:
                    drop_reasons["extreme_aspect_ratio"] += 1
                    continue

                img_md5 = hashlib.md5(img_bytes).hexdigest()
                nq = _norm_question(q)
                if (img_md5, nq) in seen_img_q:
                    drop_reasons["exact_dup"] += 1
                    continue
                seen_img_q.add((img_md5, nq))

                # Cap per-image & per-identical-question saturation
                max_per_img = 3 if source == "vstar" else 4
                max_per_q = 15 if source == "vstar" else 20
                if img_counts[img_md5] >= max_per_img:
                    drop_reasons["per_image_cap"] += 1
                    continue
                if q_counts[nq] >= max_per_q:
                    drop_reasons["per_question_cap"] += 1
                    continue
                img_counts[img_md5] += 1
                q_counts[nq] += 1

                stratum = _classify_stratum(source, gt, ei)
                valid_meta.append(
                    {
                        "row_idx": cur_idx,
                        "source_uid": f"{source}::{cur_idx}",
                        "img_width": w,
                        "img_height": h,
                        "stratum": stratum,
                    }
                )
        pbar.close()

        # Stratified selection
        if source == "vstar":
            picked_meta = _select_vstar_candidates(valid_meta, target_n, args.vstar_yesno_ratio, rng)
        elif source == "chart":
            picked_meta = _select_chart_candidates(valid_meta, target_n, rng)
        else:
            picked_meta = _select_thinklite_candidates(valid_meta, target_n, rng)

        picked_map = {m["row_idx"]: m for m in picked_meta}
        stratum_counts = dict(collections.Counter(m["stratum"] for m in picked_meta))
        mp_list = sorted((m["img_width"] * m["img_height"]) / 1e6 for m in picked_meta)
        n_p = len(mp_list)
        stats["sources"][source] = {
            "raw_rows": total_rows,
            "clean_valid_rows": len(valid_meta),
            "selected_candidates": len(picked_meta),
            "drop_reasons": dict(drop_reasons),
            "stratum_counts": stratum_counts,
            "mpix_p10_p50_p90": [
                round(mp_list[int(n_p * 0.1)], 3),
                round(mp_list[n_p // 2], 3),
                round(mp_list[int(n_p * 0.9)], 3),
            ],
        }
        print(
            f"  [{source}] raw={total_rows} -> valid={len(valid_meta)} -> picked={len(picked_meta)} | "
            f"strata={stratum_counts} | drops={dict(drop_reasons)}",
            flush=True,
        )

        # Second pass: materialize full rows for selected indices
        full_cols = ["data_source", "prompt", "images", "ability", "env_name", "reward_model", "extra_info"]
        row_idx = 0
        for batch in pf.iter_batches(batch_size=512, columns=full_cols):
            py_batch = batch.to_pylist()
            for r in py_batch:
                cur_idx = row_idx
                row_idx += 1
                m = picked_map.get(cur_idx)
                if m is not None:
                    img_bytes = _extract_image_bytes(r.get("images"))
                    if not img_bytes or _inspect_image(img_bytes, full_decode=True) is None:
                        continue
                    all_selected_rows.append(
                        _normalize_row(
                            raw_row=r,
                            source_uid=m["source_uid"],
                            img_w=m["img_width"],
                            img_h=m["img_height"],
                            stratum=m["stratum"],
                        )
                    )

    rng.shuffle(all_selected_rows)
    _write_rows_to_parquet(all_selected_rows, out_parquet, row_group_size=500)
    stats["total_candidates"] = len(all_selected_rows)
    stats_path = out_dir / "stage1_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Stage 1 DONE] Wrote {len(all_selected_rows)} candidates -> {out_parquet}", flush=True)
    print(f"Stats saved -> {stats_path}", flush=True)


def _encode_resized_jpeg_b64(img_bytes: bytes, max_pixels: int) -> Tuple[str, Tuple[int, int]]:
    with Image.open(io.BytesIO(img_bytes)) as im:
        rgb = im.convert("RGB")
        new_h, new_w = smart_resize(
            height=rgb.height,
            width=rgb.width,
            factor=IMAGE_FACTOR,
            min_pixels=DEFAULT_MIN_PIXELS,
            max_pixels=max_pixels,
        )
        if (new_w, new_h) != (rgb.width, rgb.height):
            rgb = rgb.resize((new_w, new_h), resample=Image.BICUBIC)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=92)
        return base64.b64encode(buf.getvalue()).decode("utf-8"), (new_w, new_h)


def _build_direct_prompt(source: str, question: str) -> Tuple[str, str, int]:
    if source == "chart":
        sys_p = "You are a helpful assistant."
        user_p = (
            f"Question: {question}\n"
            "Analyze the image carefully and output ONLY the final choice letter inside <answer></answer> "
            "(e.g., <answer>A</answer>)."
        )
        return sys_p, user_p, 256
    if source == "vstar":
        sys_p = "You are a helpful assistant."
        user_p = (
            f"Question: {question}\n"
            "Answer the question concisely based on the image. Put your final answer inside <answer></answer>."
        )
        return sys_p, user_p, 160
    # thinklite_eureka (math/reasoning)
    sys_p = "You are a helpful assistant."
    user_p = (
        f"Question:\n{question}\n\n"
        "Solve the problem step by step and put your final answer inside \\boxed{}."
    )
    return sys_p, user_p, 512


def run_stage2(args: argparse.Namespace) -> None:
    """Stage 2: Offline Base Qwen2.5-VL-7B pass@4 difficulty filtering (resumable)."""
    cand_path = Path(args.output_dir) / "candidates_18k.parquet"
    out_jsonl = Path(args.output_dir) / "candidates_18k_pass4.jsonl"
    if not cand_path.exists():
        raise FileNotFoundError(f"Missing Stage 1 candidates: {cand_path}")

    # Load already scored UIDs for seamless resume
    done_uids: set[str] = set()
    if out_jsonl.exists():
        with out_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if rec.get("status") == "ok":
                        done_uids.add(str(rec["source_uid"]))
                except Exception:
                    continue

    # Connect to local Base 7B vLLM server (bypass proxy)
    http_client = httpx.Client(trust_env=False, timeout=180.0)
    vllm_client = OpenAI(api_key="EMPTY", base_url=args.model_url, http_client=http_client)
    served_model = args.served_model_name or vllm_client.models.list().data[0].id
    print(f"==> [Stage 2] Base model={served_model} @ {args.model_url} | judge={args.judge_url}", flush=True)

    verifier = HybridVerifier(
        judge_base_url=args.judge_url,
        judge_api_key="EMPTY",
        enable_llm_judge=not args.disable_judge,
        timeout=45.0,
    )
    if not args.disable_judge:
        _, jm = verifier._get_client()
        print(f"==> [Stage 2] Verified 72B Judge model={jm}", flush=True)

    pf = pq.ParquetFile(cand_path)
    total_rows = pf.metadata.num_rows
    if args.limit and args.limit > 0:
        total_rows = min(total_rows, args.limit)
    print(
        f"==> [Stage 2] Scoring {total_rows} candidates (n={args.n_samples}, max_pixels={args.max_pixels}, "
        f"workers={args.num_workers}, already_done={len(done_uids)})",
        flush=True,
    )

    write_lock = threading.Lock()
    tier_counts: collections.Counter = collections.Counter()
    pass_hist: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)

    def score_one(row: Dict[str, Any]) -> Dict[str, Any]:
        uid = str(row["source_uid"])
        source = str(row["data_source"])
        gt = str(row["reward_model"]["ground_truth"]).strip()
        question = str(row["extra_info"]["question"]).strip()
        img_bytes = _extract_image_bytes(row["images"])
        t0 = time.perf_counter()

        try:
            b64_img, resized_wh = _encode_resized_jpeg_b64(img_bytes, max_pixels=args.max_pixels)
            sys_p, user_p, max_toks = _build_direct_prompt(source, question)
            resp = vllm_client.chat.completions.create(
                model=served_model,
                messages=[
                    {"role": "system", "content": sys_p},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                            {"type": "text", "text": user_p},
                        ],
                    },
                ],
                n=args.n_samples,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=max_toks,
            )

            raw_texts = [(c.message.content or "").strip() for c in resp.choices]
            extracted: List[str] = []
            for txt in raw_texts:
                if source == "thinklite_eureka":
                    bx = extract_boxed(txt)
                    extracted.append(bx if bx is not None else extract_answer_tag(txt))
                else:
                    extracted.append(extract_answer_tag(txt))

            # Deduplicate identical extracted answers within the 4 samples to cut Judge calls 2-3x
            cache: Dict[str, Tuple[float, str]] = {}
            scores: List[float] = []
            tiers: List[str] = []
            for ans in extracted:
                key = re.sub(r"\s+", " ", ans.strip().lower())
                if key not in cache:
                    if source == "chart":
                        vr = verifier.verify_open_vqa(pred_answer=ans, ground_truth=gt, question=question)
                    elif source == "vstar":
                        vr = verifier.verify_open_vqa(pred_answer=ans, ground_truth=gt, question=question)
                    else:
                        vr = verifier.verify_math(pred_answer=ans, ground_truth=gt, question=question)
                    cache[key] = (float(vr.score), vr.tier)
                sc, tr = cache[key]
                scores.append(sc)
                tiers.append(tr)

            pass_cnt = int(sum(1 for s in scores if s >= 0.5))
            return {
                "source_uid": uid,
                "data_source": source,
                "stratum": row["stratum"],
                "pass_count": pass_cnt,
                "n_samples": len(scores),
                "pass_rate": round(pass_cnt / max(1, len(scores)), 4),
                "scores": scores,
                "tiers": tiers,
                "pred_samples": [a[:160] for a in extracted],
                "resized_wh": list(resized_wh),
                "latency_s": round(time.perf_counter() - t0, 3),
                "status": "ok",
            }
        except Exception as exc:
            return {
                "source_uid": uid,
                "data_source": source,
                "stratum": row["stratum"],
                "pass_count": -1,
                "n_samples": args.n_samples,
                "pass_rate": -1.0,
                "error": f"{type(exc).__name__}: {exc}",
                "status": "error",
            }

    max_inflight = max(args.num_workers * 3, 24)
    seen = 0
    errors = 0
    pbar = tqdm(total=total_rows, initial=min(len(done_uids), total_rows), desc="Base7B pass@4")
    with out_jsonl.open("a", encoding="utf-8") as fout:
        with ThreadPoolExecutor(max_workers=args.num_workers) as pool:
            inflight = set()

            def drain_one(fut) -> None:
                nonlocal errors
                rec = fut.result()
                with write_lock:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    if rec["status"] == "ok":
                        pass_hist[rec["data_source"]][rec["pass_count"]] += 1
                        for t in rec["tiers"]:
                            tier_counts[t] += 1
                    else:
                        errors += 1
                pbar.update(1)

            cols = ["source_uid", "data_source", "images", "reward_model", "extra_info", "stratum"]
            for batch in pf.iter_batches(batch_size=128, columns=cols):
                for row in batch.to_pylist():
                    if seen >= total_rows:
                        break
                    seen += 1
                    if str(row["source_uid"]) in done_uids:
                        continue
                    fut = pool.submit(score_one, row)
                    inflight.add(fut)
                    if len(inflight) >= max_inflight:
                        done_futs = next(as_completed(inflight))
                        inflight.remove(done_futs)
                        drain_one(done_futs)
                if seen >= total_rows:
                    break

            for fut in as_completed(inflight):
                drain_one(fut)
    pbar.close()

    print("\n[Stage 2 DONE] Session summary:", flush=True)
    print("  Errors:", errors, flush=True)
    print("  Verifier tiers:", dict(tier_counts), flush=True)
    for src, h in sorted(pass_hist.items()):
        print(f"  {src} pass_count hist:", dict(sorted(h.items())), flush=True)


def run_stage3(args: argparse.Namespace) -> None:
    """Stage 3: Select final 10k RL + 1k smoke + 300 val from scored candidates & verify ms-swift load."""
    rng = random.Random(args.seed)
    out_dir = Path(args.output_dir)
    cand_path = out_dir / "candidates_18k.parquet"
    scores_path = out_dir / "candidates_18k_pass4.jsonl"

    # Load latest ok score per UID
    score_map: Dict[str, Dict[str, Any]] = {}
    with scores_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("status") == "ok":
                score_map[str(rec["source_uid"])] = rec

    pf = pq.ParquetFile(cand_path)
    meta_tbl = pf.read(columns=["source_uid", "data_source", "stratum", "img_width", "img_height"]).to_pylist()
    by_source: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    before_hist: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)

    for idx, m in enumerate(meta_tbl):
        uid = str(m["source_uid"])
        sc = score_map.get(uid)
        if sc is None:
            continue
        pc = int(sc["pass_count"])
        m["cand_idx"] = idx
        m["pass_count"] = pc
        m["pass_rate"] = float(sc["pass_rate"])
        by_source[m["data_source"]].append(m)
        before_hist[m["data_source"]][pc] += 1

    final_quotas = {
        "vstar": args.final_vstar,
        "chart": args.final_chart,
        "thinklite_eureka": args.final_thinklite,
    }
    val_quotas = {
        "vstar": args.val_vstar,
        "chart": args.val_chart,
        "thinklite_eureka": args.val_thinklite,
    }

    selected_train_uids: Dict[str, Dict[str, Any]] = {}
    selected_val_uids: Dict[str, Dict[str, Any]] = {}
    after_hist: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    after_strata: Dict[str, collections.Counter] = collections.defaultdict(collections.Counter)

    for source, target_n in final_quotas.items():
        pool = list(by_source[source])
        rng.shuffle(pool)

        # Split into difficulty buckets:
        #   - medium (pass 1, 2, 3): GOLD tier — immediate non-zero GRPO advantage variance
        #   - hard   (pass 0):       High zoom-in utility for vstar/chart; challenging headroom for thinklite
        #   - easy   (pass 4):       Capped small anchor to prevent forgetting / unnecessary cropping
        med = [x for x in pool if x["pass_count"] in (1, 2, 3)]
        hard = [x for x in pool if x["pass_count"] == 0]
        easy = [x for x in pool if x["pass_count"] == 4]

        rng.shuffle(med)
        hard.sort(key=lambda x: (x["img_width"] * x["img_height"]) * (0.85 + 0.3 * rng.random()), reverse=True)
        rng.shuffle(easy)

        # Reserve held-out val set FIRST with matching difficulty mix (~55% med, ~35% hard, ~10% easy)
        # so rl_val_300 is both strictly disjoint from rl_train_10k and non-trivial to evaluate
        vq = val_quotas[source]
        v_med_n = min(len(med), int(round(vq * 0.55)))
        v_hard_n = min(len(hard), int(round(vq * 0.35)))
        v_easy_n = min(len(easy), vq - v_med_n - v_hard_n)
        v_pick = med[:v_med_n] + hard[:v_hard_n] + easy[:v_easy_n]
        med = med[v_med_n:]
        hard = hard[v_hard_n:]
        easy = easy[v_easy_n:]
        if len(v_pick) < vq:
            extra_pool = med + hard + easy
            need_v = vq - len(v_pick)
            v_extra = extra_pool[:need_v]
            v_extra_uids = {x["source_uid"] for x in v_extra}
            v_pick.extend(v_extra)
            med = [x for x in med if x["source_uid"] not in v_extra_uids]
            hard = [x for x in hard if x["source_uid"] not in v_extra_uids]
            easy = [x for x in easy if x["source_uid"] not in v_extra_uids]
        for x in v_pick:
            selected_val_uids[x["source_uid"]] = x

        # Reserve a small intentional easy anchor (5% of quota) on vstar/chart (3% on thinklite)
        easy_anchor_ratio = 0.05 if source in ("vstar", "chart") else 0.03
        easy_anchor = min(len(easy), int(round(target_n * easy_anchor_ratio)))
        need_non_easy = target_n - easy_anchor

        # On thinklite (no visual tool), cap pass==0 at 45% of quota unless medium is scarce
        if source == "thinklite_eureka":
            pick_med = med[:need_non_easy]
            rem = need_non_easy - len(pick_med)
            hard_cap = int(round(target_n * 0.45))
            pick_hard = hard[: min(rem, hard_cap)]
            rem -= len(pick_hard)
            pick_easy = easy[: min(len(easy), easy_anchor + rem)]
            rem2 = target_n - (len(pick_med) + len(pick_hard) + len(pick_easy))
            if rem2 > 0:
                pick_hard.extend(hard[len(pick_hard) : len(pick_hard) + rem2])
        else:
            # For visual tool splits (vstar / chart): medium FIRST, then direct-hard (zoom-in gold!), then easy anchor
            pick_med = med[:need_non_easy]
            rem = need_non_easy - len(pick_med)
            pick_hard = hard[:rem]
            rem -= len(pick_hard)
            pick_easy = easy[: min(len(easy), easy_anchor + rem)]

        picked = pick_med + pick_hard + pick_easy
        for x in picked:
            selected_train_uids[x["source_uid"]] = x
            after_hist[source][x["pass_count"]] += 1
            after_strata[source][x["stratum"]] += 1

        print(
            f"  [{source}] before={dict(sorted(before_hist[source].items()))} -> "
            f"10k_train({len(picked)})={dict(sorted(after_hist[source].items()))} | "
            f"strata={dict(after_strata[source])} | val={len(v_pick)}",
            flush=True,
        )

    # Materialize train 10k and val 300 from candidates_18k.parquet
    train_rows: List[Dict[str, Any]] = []
    val_rows: List[Dict[str, Any]] = []
    for batch in pf.iter_batches(batch_size=512):
        for r in batch.to_pylist():
            uid = str(r["source_uid"])
            if uid in selected_train_uids:
                sc = selected_train_uids[uid]
                r["base_pass_count"] = int(sc["pass_count"])
                r["base_pass_rate"] = float(sc["pass_rate"])
                train_rows.append(r)
            elif uid in selected_val_uids:
                sc = selected_val_uids[uid]
                r["base_pass_count"] = int(sc["pass_count"])
                r["base_pass_rate"] = float(sc["pass_rate"])
                val_rows.append(r)

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    # Stratified 1k smoke subset drawn from train_rows (470 / 300 / 230)
    smoke_quotas = {
        "vstar": int(round(args.smoke_size * args.final_vstar / max(1, sum(final_quotas.values())))),
        "chart": int(round(args.smoke_size * args.final_chart / max(1, sum(final_quotas.values())))),
        "thinklite_eureka": args.smoke_size,
    }
    smoke_quotas["thinklite_eureka"] = args.smoke_size - smoke_quotas["vstar"] - smoke_quotas["chart"]
    smoke_by_src: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for r in train_rows:
        smoke_by_src[r["data_source"]].append(r)
    smoke_rows: List[Dict[str, Any]] = []
    for src, q in smoke_quotas.items():
        smoke_rows.extend(smoke_by_src[src][:q])
    rng.shuffle(smoke_rows)

    train_out = out_dir / "rl_train_10k.parquet"
    smoke_out = out_dir / "rl_smoke_1k.parquet"
    val_out = out_dir / "rl_val_300.parquet"
    _write_rows_to_parquet(train_rows, train_out, row_group_size=500)
    _write_rows_to_parquet(smoke_rows, smoke_out, row_group_size=250)
    _write_rows_to_parquet(val_rows, val_out, row_group_size=300)

    # Save UID exclusion list for Phase 2 Cold-Start SFT (strict zero-overlap guarantee)
    uids_payload = {
        "rl_train_10k_uids": sorted(selected_train_uids.keys()),
        "rl_val_300_uids": sorted(selected_val_uids.keys()),
    }
    (out_dir / "selected_rl_10k_uids.json").write_text(
        json.dumps(uids_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    manifest = {
        "seed": args.seed,
        "rl_max_pixels": RL_MAX_PIXELS,
        "files": {
            "rl_train_10k": str(train_out),
            "rl_smoke_1k": str(smoke_out),
            "rl_val_300": str(val_out),
        },
        "counts": {
            "rl_train_10k": len(train_rows),
            "rl_smoke_1k": len(smoke_rows),
            "rl_val_300": len(val_rows),
        },
        "before_pass4_hist": {k: dict(sorted(v.items())) for k, v in before_hist.items()},
        "after_10k_pass4_hist": {k: dict(sorted(v.items())) for k, v in after_hist.items()},
        "after_10k_strata": {k: dict(v) for k, v in after_strata.items()},
    }
    (out_dir / "curation_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\n[Stage 3 DONE] Exported:\n  - {train_out} ({len(train_rows)} rows)\n  - {smoke_out} ({len(smoke_rows)} rows)\n  - {val_out} ({len(val_rows)} rows)", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Option B RL dataset curation for DeepEyes")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("stage1", help="CPU cleaning, dedup, and ~18k stratified candidate pool")
    p1.add_argument("--output-dir", type=str, default=str(CURATED_DIR))
    p1.add_argument("--seed", type=int, default=42)
    p1.add_argument("--cand-vstar", type=int, default=8500)
    p1.add_argument("--cand-chart", type=int, default=5500)
    p1.add_argument("--cand-thinklite", type=int, default=4000)
    p1.add_argument("--vstar-yesno-ratio", type=float, default=0.35)
    p1.add_argument("--min-edge", type=int, default=56)
    p1.add_argument("--max-aspect-ratio", type=float, default=20.0)
    p1.add_argument("--max-question-chars", type=int, default=1800)

    p2 = sub.add_parser("stage2", help="Offline Base Qwen2.5-VL-7B pass@4 difficulty filtering")
    p2.add_argument("--output-dir", type=str, default=str(CURATED_DIR))
    p2.add_argument("--model-url", type=str, default="http://127.0.0.1:8102/v1")
    p2.add_argument("--served-model-name", type=str, default=None)
    p2.add_argument("--judge-url", type=str, default=os.environ.get("LLM_AS_A_JUDGE_BASE", "http://127.0.0.1:18901/v1"))
    p2.add_argument("--disable-judge", action="store_true")
    p2.add_argument("--n-samples", type=int, default=4)
    p2.add_argument("--temperature", type=float, default=0.7)
    p2.add_argument("--top-p", type=float, default=0.9)
    p2.add_argument("--max-pixels", type=int, default=RL_MAX_PIXELS)
    p2.add_argument("--num-workers", type=int, default=24)
    p2.add_argument("--limit", type=int, default=0, help="Optional limit for quick smoke test")

    p3 = sub.add_parser("stage3", help="Export final 10k RL, 1k smoke, 300 val, and exclusion manifest")
    p3.add_argument("--output-dir", type=str, default=str(CURATED_DIR))
    p3.add_argument("--seed", type=int, default=42)
    p3.add_argument("--final-vstar", type=int, default=4700)
    p3.add_argument("--final-chart", type=int, default=3000)
    p3.add_argument("--final-thinklite", type=int, default=2300)
    p3.add_argument("--smoke-size", type=int, default=1000)
    p3.add_argument("--val-vstar", type=int, default=141)
    p3.add_argument("--val-chart", type=int, default=90)
    p3.add_argument("--val-thinklite", type=int, default=69)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.cmd == "stage1":
        run_stage1(args)
    elif args.cmd == "stage2":
        run_stage2(args)
    elif args.cmd == "stage3":
        run_stage3(args)


if __name__ == "__main__":
    main()
