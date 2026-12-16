#!/usr/bin/env python3
"""Phase 2 Cold-Start SFT Trajectory Generator (4.5k verified multi-tool + self-correction + no-tool).

Generates strictly train/RL/eval-disjoint trajectories in canonical ms-swift multimodal JSONL format:
  1. `zoom_in`           (~1,650): Precision single-tool zoom-in on hard vstar + chart MCQs (multi-scale).
  2. `rotate_1hop`       (~400)  : Rotated (90/180/270) image -> `rotate_image` -> direct verified answer.
  3. `rotate_zoom_2hop`  (~380)  : True stateful 2-hop chaining: rotated -> `rotate_image` -> `image_zoom_in_tool` -> answer.
  4. `enhance_crop`      (~580)  : Physically degraded dark/low-contrast/blurry PNG -> `enhance_crop` -> teacher verified on REAL enhanced output.
  5. `self_correction`   (~720)  : Counterfactual off-target crop -> real miss-crop observation + geometrically truthful directional reflection -> re-crop hit -> answer.
  6. `no_tool_direct`    (~670)  : Easy pass=4/4 high-res (1280-2048 visual tokens) direct answers without tools.
  7. `thinklite_math`    (~280)  : Step-by-step math reasoning with strict `<answer>\\boxed{...}</answer>`.

All trajectories are verified with `HybridVerifier` (Tier-1 CPU + remote 72B Judge), strictly enforce
Think-to-Answer MCQ option alignment, filter abstention shortcuts, and save pixel-exact pre-resized images
(`<= 2048*28*28`, multiples of 28) so SFT coordinates align 100% with Qwen2.5-VL.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pyarrow.parquet as pq
from openai import OpenAI
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2]))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.prompts import (
    SYSTEM_PROMPT_AGENT_MULTI,
    SYSTEM_PROMPT_AGENT_ZOOM,
    USER_PROMPT_AGENT_MULTI,
    USER_PROMPT_AGENT_ZOOM,
    format_options_block,
)
from src.tools.visual_tools import (
    DEFAULT_MIN_PIXELS,
    IMAGE_FACTOR,
    VisualToolExecutor,
    compute_bbox_iou,
    encode_pil_to_base64,
    parse_tool_call,
    smart_resize,
)
from src.verifiers.hybrid_verifier import HybridVerifier, extract_answer_tag, extract_boxed

RAW_DIR = PROJECT_ROOT / "data/train/DeepEyes-Datasets-47k/data"
SOURCE_FILES = {
    "vstar": RAW_DIR / "data_0.1.2_visual_toolbox_v2.parquet",
    "chart": RAW_DIR / "data_v0.8_visual_toolbox_v2.parquet",
    "thinklite_eureka": RAW_DIR / "data_thinklite_reasoning_acc.parquet",
}
RL_UIDS_JSON = PROJECT_ROOT / "data/train/curated/selected_rl_10k_uids.json"
EVAL_RESERVED_JSON = PROJECT_ROOT / "data/eval/eval_reserved_uids.json"
PASS4_JSONL = PROJECT_ROOT / "data/train/curated/candidates_18k_pass4.jsonl"

SFT_CROP_MAX_PIXELS = 512 * IMAGE_FACTOR * IMAGE_FACTOR      # 401,408
SFT_MAX_TRAIN_PIXELS = 2048 * IMAGE_FACTOR * IMAGE_FACTOR    # 1,605,632

THINKLITE_SYSTEM_PROMPT = (
    "You are a helpful assistant. A conversation between User and Assistant. "
    "The user asks a question, and the Assistant solves it. The assistant first thinks about "
    "the reasoning process in the mind and then provides the user with the answer. "
    "The reasoning process and answer are enclosed within <think></think>and <answer></answer>tags, "
    "respectively, i.e., <think>reasoning process here </think><answer>answer here </answer>."
)

ABSTAIN_RE = re.compile(
    r"(cannot be determined|not contain|does not show|not possible to determine|"
    r"unable to determine|not visible in the image|cannot determine|no visible)",
    re.IGNORECASE,
)
ORIENT_AMBIG_RE = re.compile(
    r"\b(left|right|above|below|top|bottom|upside|clockwise|counterclockwise|upper|lower)\b",
    re.IGNORECASE,
)

# Diverse, natural reasoning templates for rotate_image, enhance_crop, and self-correction
ROTATE_THINKS = {
    90: [
        "The image appears rotated 90 degrees counter-clockwise (sideways), which makes the text and details hard to read properly. I will rotate it 90 degrees clockwise to restore the upright orientation.",
        "Looking at the orientation of the visual content, the image is tilted 90 degrees counter-clockwise. Let me rotate it 90 degrees clockwise so it is upright.",
        "This image is sideways (rotated 270 degrees clockwise). Rotating it 90 degrees clockwise will orient it correctly for inspection.",
    ],
    180: [
        "The image is upside down (rotated 180 degrees), making the labels and visual details difficult to interpret accurately. I should rotate it 180 degrees clockwise to turn it right-side up.",
        "Observing the scene and text orientation, the image appears inverted by 180 degrees. Let me call rotate_image with 180 degrees to make it upright.",
        "The visual content is completely upside down. I will rotate the image by 180 degrees clockwise first so I can read it accurately.",
    ],
    270: [
        "The image is rotated 90 degrees clockwise (lying on its side), making text and fine details awkward to read. I will rotate it 270 degrees clockwise to bring it upright.",
        "Looking at the layout and text orientation, the image is turned 90 degrees clockwise. Let me rotate it 270 degrees clockwise to restore the normal upright view.",
        "The image appears sideways (90 degrees clockwise). Rotating it 270 degrees clockwise will put everything right-side up.",
    ],
}

ENHANCE_THINKS = {
    "brighten": [
        "The image is very dark and underexposed, making the target details hard to distinguish. I will crop the relevant region and apply brightness enhancement to inspect it clearly.",
        "Because the scene is heavily darkened, the target attributes are barely visible. Let me call enhance_crop with brighten mode on the target region to recover the details.",
        "The target area is obscured by low lighting. I should zoom in and brighten this region using enhance_crop so I can identify it accurately.",
    ],
    "clahe": [
        "The image appears hazy and washed out with very low contrast, making fine details difficult to read. I will use enhance_crop with clahe mode on the relevant region to restore contrast.",
        "Low contrast and haze obscure the details needed to answer the question. Let me enhance the target region with CLAHE contrast equalization.",
        "Because the visual contrast is extremely flat, I should crop and enhance the target area using clahe mode to make the details stand out clearly.",
    ],
    "sharpen": [
        "The image is noticeably blurry, making small edges and text hard to discern. I will use enhance_crop with sharpen mode on the relevant region to clarify the details.",
        "Defocus blur makes the target area unclear in the original view. Let me crop and sharpen that region using enhance_crop so I can inspect it reliably.",
        "The details around the target appear out of focus. Calling enhance_crop in sharpen mode on this area will help bring out the fine features.",
    ],
}

ENHANCE_FULL_THINKS = {
    "brighten": [
        "The entire image is very dark and underexposed, making it difficult to locate and read the relevant details. I will brighten the image first using enhance_crop with brighten mode.",
        "Because the whole scene is severely underexposed, let me apply enhance_crop in brighten mode to reveal the visual content clearly.",
    ],
    "clahe": [
        "The entire image is washed out with very low contrast. Let me apply enhance_crop in clahe mode to restore global contrast and legibility.",
        "Haze and flat contrast obscure the whole figure. I should enhance contrast with clahe mode first so I can read the details accurately.",
    ],
    "sharpen": [
        "The whole image looks blurry and out of focus. Let me apply enhance_crop in sharpen mode to sharpen the edges and text before answering.",
        "Because the image suffers from noticeable blur across the scene, I will sharpen it using enhance_crop first.",
    ],
}

SELF_CORR_TURN1_THINKS = [
    "To answer this accurately, I need a closer look at the relevant detail. Let me zoom in on a candidate region first.",
    "The target detail is quite small in the full image. I will start by zooming into the area where it appears to be located.",
    "Let me inspect the scene more closely by zooming into this region to check for the target.",
]

SELF_CORR_TURN2_TEMPLATES = [
    "Looking closely at this zoomed-in crop, it does not clearly contain the target needed for the question—my initial bounding box was off. Re-examining the full image, I should shift my focus {direction} and zoom in on the right region.",
    "That first crop missed the actual target and mostly shows surrounding area. Looking back at the original image, the relevant region is located {direction}; let me zoom in there instead.",
    "This cropped view does not show the detail I need to answer confidently. Adjusting my localization {direction} on the original image should capture the target clearly.",
]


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


def format_user_question(question: str, options: Optional[Dict[str, str]], suffix: str) -> str:
    if options:
        return f"<image>\nQuestion: {question}\nOptions: {format_options_block(options)}{suffix}"
    return f"<image>\nQuestion: {question}{suffix}"


def enforce_mcq_option_binding(raw_text: str, gt_letter: str, gt_text: str) -> Optional[str]:
    """Ensure clean <think>...</think> ending with explicit option binding + <answer>L. text</answer>."""
    think_matches = re.findall(r"<think>(.*?)</think>", raw_text, flags=re.DOTALL)
    think = think_matches[-1].strip() if think_matches else ""
    if not think:
        # Try text before <answer>
        before_ans = raw_text.split("<answer>")[0].strip()
        before_ans = re.sub(r"</?think>", "", before_ans).strip()
        think = before_ans
    if len(think) < 15:
        return None
    # Remove any stray tool_call or special tags inside think
    think = re.sub(r"<tool_call>.*?(</tool_call>|$)", "", think, flags=re.DOTALL).strip()
    think = think.replace("<|im_start|>", "").replace("<|im_end|>", "").strip()
    if len(think) < 15:
        return None

    canonical_ans = f"{gt_letter}. {gt_text}" if gt_text else gt_letter
    tail_check = think[-120:].lower()
    if f"{gt_letter.lower()}." not in tail_check and f"option {gt_letter.lower()}" not in tail_check:
        if not think.endswith((".", "!", "?")):
            think += "."
        think += f" Therefore, the correct answer is {canonical_ans}."
    return f"<think>{think}</think>\n<answer>{canonical_ans}</answer>"


def clean_open_final_turn(raw_text: str) -> Optional[Tuple[str, str]]:
    """Clean open-ended final turn into strict `<think>...</think>\\n<answer>...</answer>` and return (formatted, answer)."""
    ans = extract_answer_tag(raw_text).strip()
    if not ans or len(ans) > 500:
        return None
    think_matches = re.findall(r"<think>(.*?)</think>", raw_text, flags=re.DOTALL)
    think = think_matches[-1].strip() if think_matches else ""
    if not think:
        before_ans = re.sub(r"</?think>", "", raw_text.split("<answer>")[0]).strip()
        think = before_ans
    think = re.sub(r"<tool_call>.*?(</tool_call>|$)", "", think, flags=re.DOTALL).strip()
    think = think.replace("<|im_start|>", "").replace("<|im_end|>", "").strip()
    if len(think) < 15:
        return None
    return f"<think>{think}</think>\n<answer>{ans}</answer>", ans


def apply_random_degradation(img: Image.Image, deg_mode: str, rng: random.Random) -> Image.Image:
    """Apply randomized realistic dark / low-contrast / blur degradation for diverse SFT generalization."""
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


def make_off_target_bbox(
    good_box: Sequence[float],
    in_w: int,
    in_h: int,
    rng: random.Random,
) -> Optional[Tuple[List[int], str]]:
    """Construct a plausible off-target bbox with IoU < 0.10 and return (bad_box, truthful_shift_direction)."""
    gx1, gy1, gx2, gy2 = map(float, good_box)
    gw = max(28.0, gx2 - gx1)
    gh = max(28.0, gy2 - gy1)
    gcx = (gx1 + gx2) / 2.0
    gcy = (gy1 + gy2) / 2.0

    # Sample candidate shifted centers around the image with similar box dimensions
    bw = max(40.0, min(in_w * 0.45, gw * rng.uniform(0.85, 1.25)))
    bh = max(40.0, min(in_h * 0.45, gh * rng.uniform(0.85, 1.25)))

    for _ in range(30):
        # Prefer moderate offset (25% - 65% of image span) so it looks like a realistic initial guess
        bcx = rng.uniform(bw * 0.55, max(bw * 0.56, in_w - bw * 0.55))
        bcy = rng.uniform(bh * 0.55, max(bh * 0.56, in_h - bh * 0.55))
        bx1 = max(0, int(round(bcx - bw / 2.0)))
        by1 = max(0, int(round(bcy - bh / 2.0)))
        bx2 = min(in_w, int(round(bcx + bw / 2.0)))
        by2 = min(in_h, int(round(bcy + bh / 2.0)))
        if bx2 - bx1 < 36 or by2 - by1 < 36:
            continue
        iou = compute_bbox_iou([bx1, by1, bx2, by2], [gx1, gy1, gx2, gy2])
        if iou >= 0.08:
            continue
        dx = gcx - ((bx1 + bx2) / 2.0)
        dy = gcy - ((by1 + by2) / 2.0)
        parts = []
        if abs(dx) >= in_w * 0.08:
            parts.append("further to the right" if dx > 0 else "further to the left")
        if abs(dy) >= in_h * 0.08:
            parts.append("lower down" if dy > 0 else "higher up")
        if not parts:
            parts.append("to a different part of the image")
        direction = " and ".join(parts)
        return [bx1, by1, bx2, by2], direction
    return None


class MultiServerVLLMClient:
    """Thread-safe round-robin client pool across multiple local vLLM servers."""

    def __init__(self, urls: Sequence[str], api_key: str = "EMPTY", timeout: float = 90.0):
        self.urls = list(urls)
        self.api_key = api_key
        self.timeout = timeout
        self._lock = threading.Lock()
        self._counter = 0
        self._models: Dict[str, str] = {}
        self._tls = threading.local()
        for u in self.urls:
            c = OpenAI(base_url=u, api_key=api_key, timeout=timeout)
            m = c.models.list().data[0].id
            self._models[u] = m
            print(f"[TeacherPool] Connected {u} -> model={m}", flush=True)

    def _pick(self) -> Tuple[OpenAI, str]:
        with self._lock:
            u = self.urls[self._counter % len(self.urls)]
            self._counter += 1
        clients: Dict[str, OpenAI] = getattr(self._tls, "clients", None)
        if clients is None:
            clients = {}
            self._tls.clients = clients
        if u not in clients:
            clients[u] = OpenAI(base_url=u, api_key=self.api_key, timeout=self.timeout)
        return clients[u], self._models[u]

    def chat(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.2,
        max_tokens: int = 1024,
        stop: Optional[List[str]] = None,
    ) -> str:
        last_err = None
        for attempt in range(3):
            client, model_name = self._pick()
            kwargs: Dict[str, Any] = {
                "model": model_name,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if stop:
                kwargs["stop"] = stop
                kwargs["extra_body"] = {"include_stop_str_in_output": True}
            try:
                resp = client.chat.completions.create(**kwargs)
                return resp.choices[0].message.content or ""
            except Exception as exc:
                last_err = exc
                time.sleep(1.0 * (attempt + 1))
        raise RuntimeError(f"vLLM chat failed: {last_err}") from last_err


def load_excluded_uids() -> set[str]:
    sel = json.loads(RL_UIDS_JSON.read_text(encoding="utf-8"))
    excluded = set(sel.get("rl_train_10k_uids", [])) | set(sel.get("rl_val_300_uids", []))
    if EVAL_RESERVED_JSON.exists():
        ev = json.loads(EVAL_RESERVED_JSON.read_text(encoding="utf-8"))
        excluded |= set(ev.get("hr_ocr_rot_chart_source_uids", []))
    return excluded


def load_pass4_map() -> Dict[str, int]:
    out: Dict[str, int] = {}
    if PASS4_JSONL.exists():
        with PASS4_JSONL.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    out[str(r["source_uid"])] = int(r["pass_count"])
    return out


def collect_disjoint_pools(
    excluded_uids: set[str],
    pass4_map: Dict[str, int],
    rng: random.Random,
) -> Dict[str, List[Dict[str, Any]]]:
    """Stream raw parquets once and build clean disjoint candidate pools for all SFT categories."""
    pools: Dict[str, List[Dict[str, Any]]] = {
        "vstar_hard": [],
        "vstar_easy": [],
        "chart_hard": [],
        "chart_easy": [],
        "thinklite": [],
    }
    caps = {
        "vstar_hard": 4800,
        "vstar_easy": 750,
        "chart_hard": 4000,
        "chart_easy": 650,
        "thinklite": 900,
    }

    # --- 1. vstar ---
    pf_v = pq.ParquetFile(SOURCE_FILES["vstar"])
    v_hard_scored, v_hard_unscored, v_easy = [], [], []
    row_idx = 0
    for batch in pf_v.iter_batches(batch_size=256, columns=["extra_info", "reward_model", "images"]):
        for row in batch.to_pylist():
            uid = f"vstar::{row_idx}"
            row_idx += 1
            if uid in excluded_uids:
                continue
            ei = row.get("extra_info") or {}
            rm = row.get("reward_model") or {}
            q = str(ei.get("question", "")).strip()
            gt = str(rm.get("ground_truth", "")).strip()
            if not q or not gt or len(q) > 500:
                continue
            # Strongly limit negative Yes/No ("No, ...") to eliminate Exp-1's abstention shortcut!
            gt_low = gt.lower()
            is_yesno = gt_low.startswith(("yes", "no"))
            if is_yesno and gt_low.startswith("no"):
                continue  # Never teach negative abstention in SFT!
            imgs = row.get("images") or []
            if not imgs or not isinstance(imgs[0], dict) or not imgs[0].get("bytes"):
                continue
            im_bytes = imgs[0]["bytes"]
            try:
                im = Image.open(io.BytesIO(im_bytes))
                w, h = im.size
            except Exception:
                continue
            if min(w, h) < 224:
                continue
            rec = {
                "source_uid": uid,
                "data_source": "vstar",
                "question": q,
                "options": None,
                "answer_letter": None,
                "ground_truth": gt,
                "img_bytes": im_bytes,
                "ori_wh": (w, h),
                "orient_safe": not bool(ORIENT_AMBIG_RE.search(q)),
                "pass_count": pass4_map.get(uid, -1),
            }
            pc = rec["pass_count"]
            if pc == 4 and len(v_easy) < caps["vstar_easy"] * 2:
                v_easy.append(rec)
            elif pc in (0, 1, 2):
                v_hard_scored.append(rec)
            elif pc == -1 and len(v_hard_unscored) < caps["vstar_hard"] * 2:
                v_hard_unscored.append(rec)
        if len(v_hard_scored) >= caps["vstar_hard"] and len(v_easy) >= caps["vstar_easy"]:
            break
    rng.shuffle(v_hard_scored)
    rng.shuffle(v_hard_unscored)
    rng.shuffle(v_easy)
    pools["vstar_hard"] = (v_hard_scored + v_hard_unscored)[: caps["vstar_hard"]]
    pools["vstar_easy"] = v_easy[: caps["vstar_easy"]]

    # --- 2. chart (ArxivQA MCQs) ---
    pf_c = pq.ParquetFile(SOURCE_FILES["chart"])
    c_hard_scored, c_hard_unscored, c_easy = [], [], []
    row_idx = 0
    for batch in pf_c.iter_batches(batch_size=256, columns=["extra_info", "reward_model", "images"]):
        for row in batch.to_pylist():
            uid = f"chart::{row_idx}"
            row_idx += 1
            if uid in excluded_uids:
                continue
            ei = row.get("extra_info") or {}
            rm = row.get("reward_model") or {}
            gt = str(rm.get("ground_truth", "")).strip().upper()
            if gt not in ("A", "B", "C", "D"):
                continue
            parsed = parse_chart_question_options(str(ei.get("question", "")))
            if parsed is None:
                continue
            stem, opts = parsed
            imgs = row.get("images") or []
            if not imgs or not isinstance(imgs[0], dict) or not imgs[0].get("bytes"):
                continue
            im_bytes = imgs[0]["bytes"]
            try:
                im = Image.open(io.BytesIO(im_bytes))
                w, h = im.size
            except Exception:
                continue
            if min(w, h) < 350:
                continue
            rec = {
                "source_uid": uid,
                "data_source": "chart",
                "question": stem,
                "options": opts,
                "answer_letter": gt,
                "ground_truth": opts[gt],
                "img_bytes": im_bytes,
                "ori_wh": (w, h),
                "orient_safe": True,
                "pass_count": pass4_map.get(uid, -1),
            }
            pc = rec["pass_count"]
            if pc == 4 and len(c_easy) < caps["chart_easy"] * 2:
                c_easy.append(rec)
            elif pc in (0, 1, 2):
                c_hard_scored.append(rec)
            elif pc == -1 and len(c_hard_unscored) < caps["chart_hard"] * 2:
                c_hard_unscored.append(rec)
        if len(c_hard_scored) >= caps["chart_hard"] and len(c_easy) >= caps["chart_easy"]:
            break
    rng.shuffle(c_hard_scored)
    rng.shuffle(c_hard_unscored)
    rng.shuffle(c_easy)
    pools["chart_hard"] = (c_hard_scored + c_hard_unscored)[: caps["chart_hard"]]
    pools["chart_easy"] = c_easy[: caps["chart_easy"]]

    # --- 3. thinklite_eureka ---
    pf_t = pq.ParquetFile(SOURCE_FILES["thinklite_eureka"])
    t_pool = []
    row_idx = 0
    for batch in pf_t.iter_batches(batch_size=256, columns=["extra_info", "reward_model", "images"]):
        for row in batch.to_pylist():
            uid = f"thinklite_eureka::{row_idx}"
            row_idx += 1
            if uid in excluded_uids:
                continue
            ei = row.get("extra_info") or {}
            rm = row.get("reward_model") or {}
            q = str(ei.get("question", "")).strip()
            gt = str(rm.get("ground_truth", "")).strip()
            if not q or not gt or len(q) > 800:
                continue
            imgs = row.get("images") or []
            if not imgs or not isinstance(imgs[0], dict) or not imgs[0].get("bytes"):
                continue
            im_bytes = imgs[0]["bytes"]
            try:
                im = Image.open(io.BytesIO(im_bytes))
                w, h = im.size
            except Exception:
                continue
            if min(w, h) < 100:
                continue
            t_pool.append(
                {
                    "source_uid": uid,
                    "data_source": "thinklite_eureka",
                    "question": q,
                    "options": None,
                    "answer_letter": None,
                    "ground_truth": gt,
                    "img_bytes": im_bytes,
                    "ori_wh": (w, h),
                    "pass_count": pass4_map.get(uid, -1),
                }
            )
            if len(t_pool) >= caps["thinklite"] * 3:
                break
        if len(t_pool) >= caps["thinklite"] * 3:
            break
    # Prefer pass 1..4 so rejection sampling succeeds quickly
    t_pool.sort(key=lambda r: (0 if r["pass_count"] in (1, 2, 3, 4) else 1))
    pools["thinklite"] = t_pool[: caps["thinklite"]]

    print("Collected disjoint pools:", {k: len(v) for k, v in pools.items()}, flush=True)
    return pools


def run_teacher_zoom_rollout(
    sample: Dict[str, Any],
    teacher: MultiServerVLLMClient,
    verifier: HybridVerifier,
    target_max_pixels: int,
    temperature: float = 0.25,
) -> Optional[Dict[str, Any]]:
    """Run DeepEyes-7B teacher on upright image to get a verified high-precision 1-crop trajectory."""
    ori_img = Image.open(io.BytesIO(sample["img_bytes"])).convert("RGB")
    ori_w, ori_h = ori_img.size
    in_h, in_w = smart_resize(ori_h, ori_w, factor=IMAGE_FACTOR, min_pixels=DEFAULT_MIN_PIXELS, max_pixels=target_max_pixels)
    input_img = ori_img.resize((in_w, in_h), resample=Image.BICUBIC) if (in_w, in_h) != (ori_w, ori_h) else ori_img

    mime0, b64_0 = encode_pil_to_base64(input_img, fmt="JPEG", quality=93)
    if sample["options"]:
        user_txt_teacher = f"Question: {sample['question']}\nOptions: {format_options_block(sample['options'])}{USER_PROMPT_AGENT_ZOOM}"
    else:
        user_txt_teacher = f"Question: {sample['question']}{USER_PROMPT_AGENT_ZOOM}"

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_AGENT_ZOOM},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:{mime0};base64,{b64_0}"}},
                {"type": "text", "text": user_txt_teacher},
            ],
        },
    ]

    # Turn 1: get tool_call
    t1_raw = teacher.chat(messages, temperature=temperature, max_tokens=768, stop=["</tool_call>"])
    if "<tool_call>" not in t1_raw:
        return None
    if "</tool_call>" not in t1_raw:
        t1_raw = t1_raw + "</tool_call>"
    call = parse_tool_call(t1_raw)
    if call is None or call.get("name") not in ("image_zoom_in_tool", "zoom_in"):
        return None
    args = call.get("arguments") or {}
    bbox_raw = args.get("bbox_2d", args.get("bbox"))
    if not isinstance(bbox_raw, (list, tuple)) or len(bbox_raw) != 4:
        return None
    # Reject prompt example copy
    if [int(round(float(x))) for x in bbox_raw] == [10, 20, 100, 200]:
        return None

    executor = VisualToolExecutor(
        ori_image=ori_img,
        input_size=(in_w, in_h),
        allowed_tools=["image_zoom_in_tool"],
        min_pixels=DEFAULT_MIN_PIXELS,
        crop_max_pixels=SFT_CROP_MAX_PIXELS,
    )
    res = executor.execute({"name": "image_zoom_in_tool", "arguments": {"bbox_2d": bbox_raw, "label": args.get("label", "")}})
    if not res.success or res.image is None or res.native_bbox is None or res.input_bbox is None:
        return None

    # Area sanity check on native bbox
    nb = res.native_bbox
    area_ratio = ((nb[2] - nb[0]) * (nb[3] - nb[1])) / float(ori_w * ori_h)
    if area_ratio < 0.002 or area_ratio > 0.68:
        return None

    # Clean Turn 1 think + canonical tool call JSON
    think1_m = re.findall(r"<think>(.*?)</think>", t1_raw, flags=re.DOTALL)
    think1 = think1_m[-1].strip() if think1_m else re.sub(r"<tool_call>.*$", "", t1_raw, flags=re.DOTALL).strip()
    think1 = re.sub(r"</?think>", "", think1).strip()
    if len(think1) < 15:
        return None

    clean_bbox_int = [int(round(v)) for v in res.input_bbox]
    label_str = str(args.get("label") or "").strip()
    tool_args: Dict[str, Any] = {"bbox_2d": clean_bbox_int}
    if label_str and label_str.lower() != "the apple on the desk":
        tool_args["label"] = label_str
    clean_t1 = (
        f"<think>{think1}</think>\n<tool_call>\n"
        + json.dumps({"name": "image_zoom_in_tool", "arguments": tool_args}, ensure_ascii=False)
        + "\n</tool_call>"
    )

    # Turn 2: feed real HD crop back to teacher and get final answer
    crop_mime, crop_b64 = encode_pil_to_base64(res.image, fmt="PNG")
    messages.append({"role": "assistant", "content": clean_t1})
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "<tool_response>"},
                {"type": "image_url", "image_url": {"url": f"data:{crop_mime};base64,{crop_b64}"}},
                {"type": "text", "text": "\nNow provide your final reasoning inside <think>...</think> and final answer inside <answer>...</answer> without calling any more tools."},
                {"type": "text", "text": "</tool_response>"},
            ],
        }
    )
    t2_raw = teacher.chat(messages, temperature=0.1, max_tokens=768, stop=None)
    # Strip any trailing tool_call emitted by official DeepEyes-7B after </answer>
    if "</answer>" in t2_raw:
        t2_raw = t2_raw.split("</answer>")[0] + "</answer>"
    ans_extracted = extract_answer_tag(t2_raw)
    if not ans_extracted or ABSTAIN_RE.search(ans_extracted):
        return None

    # Verify correctness with HybridVerifier
    if sample["options"]:
        vr = verifier.verify_mcq(
            pred_answer=ans_extracted,
            answer_letter=sample["answer_letter"],
            choices=sample["options"],
            question=sample["question"],
        )
        if vr.score < 0.5:
            return None
        clean_t2 = enforce_mcq_option_binding(t2_raw, sample["answer_letter"], sample["ground_truth"])
        if clean_t2 is None:
            return None
    else:
        vr = verifier.verify_open_vqa(
            pred_answer=ans_extracted,
            ground_truth=sample["ground_truth"],
            question=sample["question"],
        )
        if vr.score < 0.5:
            return None
        cleaned = clean_open_final_turn(t2_raw)
        if cleaned is None:
            return None
        clean_t2, _ = cleaned

    return {
        "sample": sample,
        "ori_img": ori_img,
        "input_img": input_img,
        "in_wh": (in_w, in_h),
        "crop_img": res.image,
        "input_bbox": clean_bbox_int,
        "native_bbox": res.native_bbox,
        "label": label_str,
        "clean_t1": clean_t1,
        "clean_t2": clean_t2,
    }


def run_teacher_direct_answer(
    sample: Dict[str, Any],
    img: Image.Image,
    teacher: MultiServerVLLMClient,
    verifier: HybridVerifier,
    direct_hint: str = "",
) -> Optional[str]:
    """Ask teacher to answer directly (0-tool) given an image, verify accuracy, and return clean <think>+<answer>."""
    mime, b64 = encode_pil_to_base64(img, fmt="PNG")
    prompt_body = f"Question: {sample['question']}"
    if sample["options"]:
        prompt_body += f"\nOptions: {format_options_block(sample['options'])}"
    prompt_body += (
        f"\n{direct_hint}Reason concisely inside <think>...</think> and put your final answer inside <answer>...</answer>. "
        "If options are given, explicitly state the matching option letter and text before closing </think>."
    )
    messages = [
        {"role": "system", "content": "You are a helpful visual reasoning assistant."},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                {"type": "text", "text": prompt_body},
            ],
        },
    ]
    raw = teacher.chat(messages, temperature=0.15, max_tokens=768, stop=None)
    if "</answer>" in raw:
        raw = raw.split("</answer>")[0] + "</answer>"
    ans = extract_answer_tag(raw)
    if not ans or ABSTAIN_RE.search(ans):
        return None
    if sample["options"]:
        vr = verifier.verify_mcq(
            pred_answer=ans,
            answer_letter=sample["answer_letter"],
            choices=sample["options"],
            question=sample["question"],
        )
        if vr.score < 0.5:
            return None
        return enforce_mcq_option_binding(raw, sample["answer_letter"], sample["ground_truth"])
    vr = verifier.verify_open_vqa(
        pred_answer=ans,
        ground_truth=sample["ground_truth"],
        question=sample["question"],
    )
    if vr.score < 0.5:
        return None
    cleaned = clean_open_final_turn(raw)
    return cleaned[0] if cleaned else None


def save_sft_image(img: Image.Image, out_dir: Path, name: str, lossless: bool = False) -> str:
    ext = "png" if lossless else "jpg"
    p = out_dir / f"{name}.{ext}"
    if lossless:
        img.convert("RGB").save(p, format="PNG", compress_level=1)
    else:
        img.convert("RGB").save(p, format="JPEG", quality=93)
    return str(p)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Phase 2 Cold-Start SFT Dataset (~4.5k trajectories)")
    parser.add_argument("--teacher-urls", nargs="+", required=True, help="One or more local vLLM /v1 URLs")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data/train/sft_phase2")
    parser.add_argument("--num-workers", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-zoom", type=int, default=1650)
    parser.add_argument("--target-rotate-1hop", type=int, default=400)
    parser.add_argument("--target-rotate-2hop", type=int, default=380)
    parser.add_argument("--target-enhance", type=int, default=580)
    parser.add_argument("--target-self-corr", type=int, default=720)
    parser.add_argument("--target-no-tool", type=int, default=670)
    parser.add_argument("--target-thinklite", type=int, default=280)
    parser.add_argument("--val-size", type=int, default=200)
    args = parser.parse_args()

    t_start = time.perf_counter()
    rng = random.Random(args.seed)
    out_dir: Path = args.output_dir
    img_dir = out_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)

    excluded_uids = load_excluded_uids()
    pass4_map = load_pass4_map()
    pools = collect_disjoint_pools(excluded_uids, pass4_map, rng)

    teacher = MultiServerVLLMClient(args.teacher_urls)
    verifier = HybridVerifier(
        judge_base_url=os.environ.get("LLM_AS_A_JUDGE_BASE", "http://127.0.0.1:18901/v1"),
        judge_api_key=os.environ.get("LLM_AS_A_JUDGE_API_KEY", "EMPTY"),
        enable_llm_judge=True,
    )
    _, jm = verifier._get_client()
    print(f"[Verifier] Connected remote Judge: {jm}", flush=True)

    # Partition hard pools strictly disjointly across the 4 visual-tool categories!
    v_hard = pools["vstar_hard"]
    c_hard = pools["chart_hard"]

    # Partition slices (generous headroom for rejection sampling ~55-75% accept rate)
    # 1) zoom_in: 1800 vstar + 1250 chart -> target 1650
    # 2) self_correction: 750 vstar + 550 chart -> target 720
    # 3) enhance_crop: 650 vstar + 500 chart -> target 580
    # 4) rotate_2hop: 350 orient-safe vstar + 450 chart -> target 380
    # 5) rotate_1hop: 300 orient-safe vstar + 550 chart -> target 400
    v_orient_safe = [r for r in v_hard if r["orient_safe"]]
    v_orient_unsafe = [r for r in v_hard if not r["orient_safe"]]

    v_rot_2hop = v_orient_safe[:360]
    v_rot_1hop = v_orient_safe[360:700]
    v_rest = v_orient_safe[700:] + v_orient_unsafe
    rng.shuffle(v_rest)
    v_zoom = v_rest[:1900]
    v_sc = v_rest[1900:2750]
    v_enh = v_rest[2750:3550]

    c_rot_2hop = c_hard[:500]
    c_rot_1hop = c_hard[500:1150]
    c_zoom = c_hard[1150:2500]
    c_sc = c_hard[2500:3200]
    c_enh = c_hard[3200:3900]

    zoom_cands = v_zoom + c_zoom
    sc_cands = v_sc + c_sc
    enh_cands = v_enh + c_enh
    rot2_cands = v_rot_2hop + c_rot_2hop
    rot1_cands = v_rot_1hop + c_rot_1hop
    rng.shuffle(zoom_cands)
    rng.shuffle(sc_cands)
    rng.shuffle(enh_cands)
    rng.shuffle(rot2_cands)
    rng.shuffle(rot1_cands)

    all_records: List[Dict[str, Any]] = []
    rec_counter = 0
    counter_lock = threading.Lock()

    def next_id(prefix: str) -> str:
        nonlocal rec_counter
        with counter_lock:
            idx = rec_counter
            rec_counter += 1
        return f"{prefix}_{idx:05d}"

    def run_pool_to_target(name: str, cands: List[Dict[str, Any]], target: int, worker_fn) -> List[Dict[str, Any]]:
        collected: List[Dict[str, Any]] = []
        pbar = tqdm(total=target, desc=f"Gen {name}")
        idx = 0
        max_in_flight = args.num_workers * 2
        with ThreadPoolExecutor(max_workers=args.num_workers) as pool:
            in_flight = set()
            while len(collected) < target and (idx < len(cands) or in_flight):
                while idx < len(cands) and len(in_flight) < max_in_flight and len(collected) + len(in_flight) < target + max_in_flight:
                    in_flight.add(pool.submit(worker_fn, cands[idx], idx))
                    idx += 1
                if not in_flight:
                    break
                done = set()
                for fut in as_completed(in_flight):
                    done.add(fut)
                    res = fut.result()
                    if res is not None and len(collected) < target:
                        collected.append(res)
                        pbar.update(1)
                    if len(collected) >= target:
                        break
                in_flight -= done
        pbar.close()
        print(f"==> [{name}] collected {len(collected)}/{target} (tried ~{idx}/{len(cands)} candidates)", flush=True)
        return collected

    # =====================================================================
    # 1. Category 1: Precision single-tool `zoom_in` (~1,650)
    # =====================================================================
    zoom_scales = [768 * 784, 1024 * 784, 1280 * 784, 1600 * 784]

    def _gen_zoom(sample: Dict[str, Any], i: int) -> Optional[Dict[str, Any]]:
        mp = zoom_scales[i % len(zoom_scales)]
        roll = run_teacher_zoom_rollout(sample, teacher, verifier, target_max_pixels=mp, temperature=0.25)
        if roll is None:
            return None
        sid = next_id("zoom")
        p0 = save_sft_image(roll["input_img"], img_dir, f"{sid}_t0", lossless=False)
        p1 = save_sft_image(roll["crop_img"], img_dir, f"{sid}_t1", lossless=True)
        return {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_AGENT_MULTI},
                {"role": "user", "content": format_user_question(sample["question"], sample["options"], USER_PROMPT_AGENT_MULTI)},
                {"role": "assistant", "content": roll["clean_t1"]},
                {"role": "user", "content": "<tool_response><image>" + USER_PROMPT_AGENT_MULTI + "</tool_response>"},
                {"role": "assistant", "content": roll["clean_t2"]},
            ],
            "images": [p0, p1],
            "meta": {
                "category": "zoom_in",
                "source_uid": sample["source_uid"],
                "data_source": sample["data_source"],
                "input_wh": list(roll["in_wh"]),
            },
        }

    all_records.extend(run_pool_to_target("zoom_in", zoom_cands, args.target_zoom, _gen_zoom))

    # =====================================================================
    # 2. Category 2A: `rotate_1hop` (~400)
    # =====================================================================
    rot_angles = [90, 180, 270]
    rot_scales = [1024 * 784, 1280 * 784]

    def _gen_rot1(sample: Dict[str, Any], i: int) -> Optional[Dict[str, Any]]:
        local_rng = random.Random(args.seed + 10000 + i)
        ori_img = Image.open(io.BytesIO(sample["img_bytes"])).convert("RGB")
        applied_rot = rot_angles[i % 3]
        fix_angle = (360 - applied_rot) % 360

        rot_native = ori_img.rotate(-applied_rot, expand=True)
        mp = rot_scales[i % len(rot_scales)]
        in_h, in_w = smart_resize(rot_native.height, rot_native.width, factor=IMAGE_FACTOR, min_pixels=DEFAULT_MIN_PIXELS, max_pixels=mp)
        input_img = rot_native.resize((in_w, in_h), resample=Image.BICUBIC) if (in_w, in_h) != rot_native.size else rot_native

        executor = VisualToolExecutor(
            ori_image=rot_native,
            input_size=(in_w, in_h),
            allowed_tools=["image_zoom_in_tool", "rotate_image", "enhance_crop"],
            min_pixels=DEFAULT_MIN_PIXELS,
            crop_max_pixels=SFT_CROP_MAX_PIXELS,
            rotate_max_pixels=max(SFT_CROP_MAX_PIXELS, in_w * in_h),
        )
        res_rot = executor.execute({"name": "rotate_image", "arguments": {"angle": fix_angle}})
        if not res_rot.success or res_rot.image is None:
            return None

        # Verify teacher answers correctly by viewing the ACTUAL rotated upright output!
        t2_clean = run_teacher_direct_answer(
            sample,
            res_rot.image,
            teacher,
            verifier,
            direct_hint="The image has now been rotated upright. ",
        )
        if t2_clean is None:
            return None

        t1_think = local_rng.choice(ROTATE_THINKS[fix_angle])
        t1_clean = (
            f"<think>{t1_think}</think>\n<tool_call>\n"
            + json.dumps({"name": "rotate_image", "arguments": {"angle": fix_angle}})
            + "\n</tool_call>"
        )
        sid = next_id("rot1")
        p0 = save_sft_image(input_img, img_dir, f"{sid}_t0", lossless=False)
        p1 = save_sft_image(res_rot.image, img_dir, f"{sid}_t1", lossless=False)
        return {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_AGENT_MULTI},
                {"role": "user", "content": format_user_question(sample["question"], sample["options"], USER_PROMPT_AGENT_MULTI)},
                {"role": "assistant", "content": t1_clean},
                {"role": "user", "content": "<tool_response><image>" + USER_PROMPT_AGENT_MULTI + "</tool_response>"},
                {"role": "assistant", "content": t2_clean},
            ],
            "images": [p0, p1],
            "meta": {
                "category": "rotate_1hop",
                "source_uid": sample["source_uid"],
                "data_source": sample["data_source"],
                "applied_rot": applied_rot,
                "fix_angle": fix_angle,
            },
        }

    all_records.extend(run_pool_to_target("rotate_1hop", rot1_cands, args.target_rotate_1hop, _gen_rot1))

    # =====================================================================
    # 3. Category 2B: True stateful 2-hop `rotate_zoom_2hop` (~380)
    # =====================================================================
    def _gen_rot2(sample: Dict[str, Any], i: int) -> Optional[Dict[str, Any]]:
        local_rng = random.Random(args.seed + 20000 + i)
        mp = rot_scales[i % len(rot_scales)]
        roll = run_teacher_zoom_rollout(sample, teacher, verifier, target_max_pixels=mp, temperature=0.25)
        if roll is None:
            return None

        applied_rot = rot_angles[i % 3]
        fix_angle = (360 - applied_rot) % 360
        ori_img = roll["ori_img"]
        rot_native = ori_img.rotate(-applied_rot, expand=True)
        in_h, in_w = smart_resize(rot_native.height, rot_native.width, factor=IMAGE_FACTOR, min_pixels=DEFAULT_MIN_PIXELS, max_pixels=mp)
        input_img = rot_native.resize((in_w, in_h), resample=Image.BICUBIC) if (in_w, in_h) != rot_native.size else rot_native

        # Execute real stateful 2-hop chain: rotate_image(fix_angle) -> image_zoom_in_tool(bbox)
        executor = VisualToolExecutor(
            ori_image=rot_native,
            input_size=(in_w, in_h),
            allowed_tools=["image_zoom_in_tool", "rotate_image", "enhance_crop"],
            min_pixels=DEFAULT_MIN_PIXELS,
            crop_max_pixels=SFT_CROP_MAX_PIXELS,
            rotate_max_pixels=max(SFT_CROP_MAX_PIXELS, in_w * in_h),
        )
        res_rot = executor.execute({"name": "rotate_image", "arguments": {"angle": fix_angle}})
        if not res_rot.success or res_rot.image is None:
            return None

        # Map verified upright native bbox into exact rotated-output coordinate space (active_input_width, active_input_height)
        nb = roll["native_bbox"]
        sx = executor.active_input_width / float(ori_img.width)
        sy = executor.active_input_height / float(ori_img.height)
        mapped_box = [
            int(round(nb[0] * sx)),
            int(round(nb[1] * sy)),
            int(round(nb[2] * sx)),
            int(round(nb[3] * sy)),
        ]
        tool_args: Dict[str, Any] = {"bbox_2d": mapped_box}
        if roll["label"]:
            tool_args["label"] = roll["label"]
        res_zoom = executor.execute({"name": "image_zoom_in_tool", "arguments": tool_args})
        if not res_zoom.success or res_zoom.image is None:
            return None

        t1_think = local_rng.choice(ROTATE_THINKS[fix_angle])
        t1_clean = (
            f"<think>{t1_think}</think>\n<tool_call>\n"
            + json.dumps({"name": "rotate_image", "arguments": {"angle": fix_angle}})
            + "\n</tool_call>"
        )
        # Extract Turn-1 zoom think from roll["clean_t1"] and bridge naturally
        zoom_think_m = re.findall(r"<think>(.*?)</think>", roll["clean_t1"], flags=re.DOTALL)
        zoom_think = zoom_think_m[-1].strip() if zoom_think_m else "Now that the image is upright, let me zoom in on the target region to see the details clearly."
        t2_clean = (
            f"<think>Now that the image is upright, {zoom_think[0].lower() + zoom_think[1:] if len(zoom_think) > 1 else zoom_think}</think>\n<tool_call>\n"
            + json.dumps({"name": "image_zoom_in_tool", "arguments": tool_args}, ensure_ascii=False)
            + "\n</tool_call>"
        )

        sid = next_id("rot2")
        p0 = save_sft_image(input_img, img_dir, f"{sid}_t0", lossless=False)
        p1 = save_sft_image(res_rot.image, img_dir, f"{sid}_t1", lossless=False)
        p2 = save_sft_image(res_zoom.image, img_dir, f"{sid}_t2", lossless=True)
        return {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_AGENT_MULTI},
                {"role": "user", "content": format_user_question(sample["question"], sample["options"], USER_PROMPT_AGENT_MULTI)},
                {"role": "assistant", "content": t1_clean},
                {"role": "user", "content": "<tool_response><image>" + USER_PROMPT_AGENT_MULTI + "</tool_response>"},
                {"role": "assistant", "content": t2_clean},
                {"role": "user", "content": "<tool_response><image>" + USER_PROMPT_AGENT_MULTI + "</tool_response>"},
                {"role": "assistant", "content": roll["clean_t2"]},
            ],
            "images": [p0, p1, p2],
            "meta": {
                "category": "rotate_zoom_2hop",
                "source_uid": sample["source_uid"],
                "data_source": sample["data_source"],
                "applied_rot": applied_rot,
                "fix_angle": fix_angle,
            },
        }

    all_records.extend(run_pool_to_target("rotate_zoom_2hop", rot2_cands, args.target_rotate_2hop, _gen_rot2))

    # =====================================================================
    # 4. Category 3: Real degraded -> `enhance_crop` -> teacher verified on enhanced image (~580)
    # =====================================================================
    deg_cycle = [("dark", "brighten"), ("low_contrast", "clahe"), ("blur", "sharpen")]

    def _gen_enhance(sample: Dict[str, Any], i: int) -> Optional[Dict[str, Any]]:
        local_rng = random.Random(args.seed + 30000 + i)
        deg_mode, enh_mode = deg_cycle[i % 3]
        mp = zoom_scales[i % len(zoom_scales)]
        full_image_mode = (i % 4 == 0)  # 25% full-image enhance, 75% bbox enhance_crop

        ori_img = Image.open(io.BytesIO(sample["img_bytes"])).convert("RGB")
        ori_w, ori_h = ori_img.size
        in_h, in_w = smart_resize(ori_h, ori_w, factor=IMAGE_FACTOR, min_pixels=DEFAULT_MIN_PIXELS, max_pixels=mp)

        # If local bbox mode, locate target accurately on clean image via teacher first
        mapped_box = None
        if not full_image_mode:
            roll = run_teacher_zoom_rollout(sample, teacher, verifier, target_max_pixels=mp, temperature=0.2)
            if roll is None:
                return None
            mapped_box = roll["input_bbox"]
            in_w, in_h = roll["in_wh"]

        # Apply physical degradation to NATIVE image, save lossless PNG input
        deg_native = apply_random_degradation(ori_img, deg_mode=deg_mode, rng=local_rng)
        deg_input = deg_native.resize((in_w, in_h), resample=Image.BICUBIC) if (in_w, in_h) != (ori_w, ori_h) else deg_native

        executor = VisualToolExecutor(
            ori_image=deg_native,
            input_size=(in_w, in_h),
            allowed_tools=["image_zoom_in_tool", "rotate_image", "enhance_crop"],
            min_pixels=DEFAULT_MIN_PIXELS,
            crop_max_pixels=SFT_CROP_MAX_PIXELS,
            rotate_max_pixels=max(SFT_CROP_MAX_PIXELS, in_w * in_h),
        )
        tool_args: Dict[str, Any] = {"mode": enh_mode}
        if mapped_box is not None:
            tool_args["bbox_2d"] = mapped_box
        res_enh = executor.execute({"name": "enhance_crop", "arguments": tool_args})
        if not res_enh.success or res_enh.image is None:
            return None

        # CRITICAL: Verify teacher answers correctly by reading the REAL enhanced output!
        t2_clean = run_teacher_direct_answer(
            sample,
            res_enh.image,
            teacher,
            verifier,
            direct_hint="This image has been enhanced for clarity. ",
        )
        if t2_clean is None:
            return None

        t1_think = local_rng.choice(ENHANCE_FULL_THINKS[enh_mode] if mapped_box is None else ENHANCE_THINKS[enh_mode])
        t1_clean = (
            f"<think>{t1_think}</think>\n<tool_call>\n"
            + json.dumps({"name": "enhance_crop", "arguments": tool_args}, ensure_ascii=False)
            + "\n</tool_call>"
        )
        sid = next_id("enh")
        p0 = save_sft_image(deg_input, img_dir, f"{sid}_t0", lossless=True)
        p1 = save_sft_image(res_enh.image, img_dir, f"{sid}_t1", lossless=True)
        return {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_AGENT_MULTI},
                {"role": "user", "content": format_user_question(sample["question"], sample["options"], USER_PROMPT_AGENT_MULTI)},
                {"role": "assistant", "content": t1_clean},
                {"role": "user", "content": "<tool_response><image>" + USER_PROMPT_AGENT_MULTI + "</tool_response>"},
                {"role": "assistant", "content": t2_clean},
            ],
            "images": [p0, p1],
            "meta": {
                "category": "enhance_crop",
                "source_uid": sample["source_uid"],
                "data_source": sample["data_source"],
                "degradation": deg_mode,
                "enhance_mode": enh_mode,
                "full_image": mapped_box is None,
            },
        }

    all_records.extend(run_pool_to_target("enhance_crop", enh_cands, args.target_enhance, _gen_enhance))

    # =====================================================================
    # 5. Category 4: Counterfactual Self-Correction (Mis-Crop -> Reflect -> Re-Crop) (~720)
    # =====================================================================
    def _gen_self_corr(sample: Dict[str, Any], i: int) -> Optional[Dict[str, Any]]:
        local_rng = random.Random(args.seed + 40000 + i)
        mp = zoom_scales[i % len(zoom_scales)]
        roll = run_teacher_zoom_rollout(sample, teacher, verifier, target_max_pixels=mp, temperature=0.25)
        if roll is None:
            return None

        in_w, in_h = roll["in_wh"]
        miss = make_off_target_bbox(roll["input_bbox"], in_w, in_h, local_rng)
        if miss is None:
            return None
        bad_box, direction = miss

        executor = VisualToolExecutor(
            ori_image=roll["ori_img"],
            input_size=(in_w, in_h),
            allowed_tools=["image_zoom_in_tool"],
            min_pixels=DEFAULT_MIN_PIXELS,
            crop_max_pixels=SFT_CROP_MAX_PIXELS,
        )
        bad_args: Dict[str, Any] = {"bbox_2d": bad_box}
        good_args: Dict[str, Any] = {"bbox_2d": roll["input_bbox"]}
        if roll["label"]:
            bad_args["label"] = roll["label"]
            good_args["label"] = roll["label"]

        res_miss = executor.execute({"name": "image_zoom_in_tool", "arguments": bad_args})
        if not res_miss.success or res_miss.image is None:
            return None

        t1_think = local_rng.choice(SELF_CORR_TURN1_THINKS)
        t1_clean = (
            f"<think>{t1_think}</think>\n<tool_call>\n"
            + json.dumps({"name": "image_zoom_in_tool", "arguments": bad_args}, ensure_ascii=False)
            + "\n</tool_call>"
        )
        t2_think = local_rng.choice(SELF_CORR_TURN2_TEMPLATES).format(direction=direction)
        t2_clean = (
            f"<think>{t2_think}</think>\n<tool_call>\n"
            + json.dumps({"name": "image_zoom_in_tool", "arguments": good_args}, ensure_ascii=False)
            + "\n</tool_call>"
        )

        sid = next_id("sc")
        p0 = save_sft_image(roll["input_img"], img_dir, f"{sid}_t0", lossless=False)
        p1 = save_sft_image(res_miss.image, img_dir, f"{sid}_t1_miss", lossless=True)
        p2 = save_sft_image(roll["crop_img"], img_dir, f"{sid}_t2_hit", lossless=True)
        return {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_AGENT_MULTI},
                {"role": "user", "content": format_user_question(sample["question"], sample["options"], USER_PROMPT_AGENT_MULTI)},
                {"role": "assistant", "content": t1_clean},
                {"role": "user", "content": "<tool_response><image>" + USER_PROMPT_AGENT_MULTI + "</tool_response>"},
                {"role": "assistant", "content": t2_clean},
                {"role": "user", "content": "<tool_response><image>" + USER_PROMPT_AGENT_MULTI + "</tool_response>"},
                {"role": "assistant", "content": roll["clean_t2"]},
            ],
            "images": [p0, p1, p2],
            "meta": {
                "category": "self_correction",
                "source_uid": sample["source_uid"],
                "data_source": sample["data_source"],
                "shift_direction": direction,
            },
        }

    all_records.extend(run_pool_to_target("self_correction", sc_cands, args.target_self_corr, _gen_self_corr))

    # =====================================================================
    # 6. Category 5A: High-Res Easy `no_tool_direct` Negatives (~670)
    # =====================================================================
    easy_cands = pools["vstar_easy"][:420] + pools["chart_easy"][:420]
    rng.shuffle(easy_cands)
    high_res_scales = [1280 * 784, 1600 * 784, 2048 * 784]

    def _gen_no_tool(sample: Dict[str, Any], i: int) -> Optional[Dict[str, Any]]:
        ori_img = Image.open(io.BytesIO(sample["img_bytes"])).convert("RGB")
        mp = high_res_scales[i % len(high_res_scales)]
        in_h, in_w = smart_resize(ori_img.height, ori_img.width, factor=IMAGE_FACTOR, min_pixels=DEFAULT_MIN_PIXELS, max_pixels=mp)
        input_img = ori_img.resize((in_w, in_h), resample=Image.BICUBIC) if (in_w, in_h) != ori_img.size else ori_img

        clean_ans = run_teacher_direct_answer(
            sample,
            input_img,
            teacher,
            verifier,
            direct_hint="The relevant details are already clearly visible without zooming in. Briefly note why no tool is needed, then ",
        )
        if clean_ans is None:
            return None
        sid = next_id("notool")
        p0 = save_sft_image(input_img, img_dir, f"{sid}_t0", lossless=False)
        return {
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT_AGENT_MULTI},
                {"role": "user", "content": format_user_question(sample["question"], sample["options"], USER_PROMPT_AGENT_MULTI)},
                {"role": "assistant", "content": clean_ans},
            ],
            "images": [p0],
            "meta": {
                "category": "no_tool_direct",
                "source_uid": sample["source_uid"],
                "data_source": sample["data_source"],
                "input_wh": [in_w, in_h],
            },
        }

    all_records.extend(run_pool_to_target("no_tool_direct", easy_cands, args.target_no_tool, _gen_no_tool))

    # =====================================================================
    # 7. Category 5B: `thinklite_math` with strict \boxed{} (~280)
    # =====================================================================
    def _gen_math(sample: Dict[str, Any], i: int) -> Optional[Dict[str, Any]]:
        ori_img = Image.open(io.BytesIO(sample["img_bytes"])).convert("RGB")
        in_h, in_w = smart_resize(ori_img.height, ori_img.width, factor=IMAGE_FACTOR, min_pixels=DEFAULT_MIN_PIXELS, max_pixels=1024 * 784)
        input_img = ori_img.resize((in_w, in_h), resample=Image.BICUBIC) if (in_w, in_h) != ori_img.size else ori_img
        mime, b64 = encode_pil_to_base64(input_img, fmt="PNG")
        user_txt = (
            "You must put your answer inside <answer> </answer> tags, i.e., <answer> answer here </answer>. "
            "And your final answer will be extracted automatically by the \\boxed{} tag. Please reason step by step.\n"
            f"Question:\n{sample['question']}"
        )
        messages = [
            {"role": "system", "content": THINKLITE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                    {"type": "text", "text": user_txt},
                ],
            },
        ]
        raw = teacher.chat(messages, temperature=0.2, max_tokens=1024, stop=None)
        if "</answer>" in raw:
            raw = raw.split("</answer>")[0] + "</answer>"
        boxed = extract_boxed(raw)
        if not boxed:
            ans_tag = extract_answer_tag(raw)
            if ans_tag and len(ans_tag) <= 60:
                boxed = ans_tag
            else:
                return None
        vr = verifier.verify_math(pred_answer=boxed, ground_truth=sample["ground_truth"], question=sample["question"])
        if vr.score < 0.5:
            return None
        think_m = re.findall(r"<think>(.*?)</think>", raw, flags=re.DOTALL)
        think = think_m[-1].strip() if think_m else re.sub(r"</?think>", "", raw.split("<answer>")[0]).strip()
        if len(think) < 20:
            return None
        clean_resp = f"<think>{think}</think>\n<answer>\\boxed{{{boxed}}}</answer>"
        sid = next_id("math")
        p0 = save_sft_image(input_img, img_dir, f"{sid}_t0", lossless=False)
        return {
            "messages": [
                {"role": "system", "content": THINKLITE_SYSTEM_PROMPT},
                {"role": "user", "content": f"<image>\n{user_txt}"},
                {"role": "assistant", "content": clean_resp},
            ],
            "images": [p0],
            "meta": {
                "category": "thinklite_math",
                "source_uid": sample["source_uid"],
                "data_source": "thinklite_eureka",
            },
        }

    all_records.extend(run_pool_to_target("thinklite_math", pools["thinklite"], args.target_thinklite, _gen_math))

    # =====================================================================
    # 8. Strict Verification & Stratified Train/Val Export
    # =====================================================================
    seen_uids: set[str] = set()
    verified_records: List[Dict[str, Any]] = []
    for rec in all_records:
        uid = rec["meta"]["source_uid"]
        assert uid not in excluded_uids, f"LEAKAGE DETECTED: {uid}"
        if uid in seen_uids:
            continue
        # Verify <image> token count == len(images) and every image exists
        n_img_tags = sum(m["content"].count("<image>") for m in rec["messages"] if m["role"] == "user")
        assert n_img_tags == len(rec["images"]), f"Image tag mismatch: {n_img_tags} vs {len(rec['images'])}"
        for ip in rec["images"]:
            assert Path(ip).exists(), f"Missing image: {ip}"
        # Verify balanced tags and valid tool JSON
        for m in rec["messages"]:
            if m["role"] == "assistant":
                txt = m["content"]
                assert txt.count("<think>") == txt.count("</think>") >= 1, f"Bad think tags in {uid}"
                if "<tool_call>" in txt:
                    assert txt.count("<tool_call>") == txt.count("</tool_call>") == 1
                    assert parse_tool_call(txt) is not None, f"Invalid tool JSON in {uid}"
        seen_uids.add(uid)
        verified_records.append(rec)

    # Stratified split into val (val_size) and train (rest)
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for rec in verified_records:
        by_cat.setdefault(rec["meta"]["category"], []).append(rec)

    val_records, train_records = [], []
    total_n = len(verified_records)
    for cat, items in sorted(by_cat.items()):
        rng.shuffle(items)
        k_val = max(1, int(round(args.val_size * len(items) / max(total_n, 1))))
        val_records.extend(items[:k_val])
        train_records.extend(items[k_val:])
    rng.shuffle(train_records)
    rng.shuffle(val_records)

    train_path = out_dir / "sft_train.jsonl"
    val_path = out_dir / "sft_val.jsonl"
    for path, rows in ((train_path, train_records), (val_path, val_records)):
        with path.open("w", encoding="utf-8") as fout:
            for r in rows:
                # ms-swift expects clean {"messages": ..., "images": ...}
                fout.write(json.dumps({"messages": r["messages"], "images": r["images"]}, ensure_ascii=False) + "\n")

    # Save full metadata + manifest
    meta_path = out_dir / "sft_all_meta.jsonl"
    with meta_path.open("w", encoding="utf-8") as fout:
        for r in verified_records:
            fout.write(json.dumps(r["meta"], ensure_ascii=False) + "\n")

    manifest = {
        "seed": args.seed,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "total_verified": len(verified_records),
        "train_count": len(train_records),
        "val_count": len(val_records),
        "category_counts": dict(Counter(r["meta"]["category"] for r in verified_records)),
        "source_counts": dict(Counter(r["meta"]["data_source"] for r in verified_records)),
        "zero_overlap_with_rl_val_eval": True,
        "files": {
            "sft_train": str(train_path),
            "sft_val": str(val_path),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== PHASE 2 SFT DATA GENERATION COMPLETE ===", flush=True)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
