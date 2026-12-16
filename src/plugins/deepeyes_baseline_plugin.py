"""DeepEyes v1 Baseline (Control Line A / Exp-1) ms-swift GRPO Plugin.

Registers:
- ORM reward: `deepeyes_baseline_reward`
    * Exact DeepEyes v1 conditional reward formula:
      - VQA (`vstar`, `chart`): 0.8 * acc + 0.2 * format + 1.2 * tool (tool=1 iff acc>0.5 and >=1 valid crop)
      - Math/Reasoning (`thinklite_eureka`): 1.2 * acc + 0.4 * format
    * Powered by shared two-tier `HybridVerifier` (Tier-1 CPU rules/math_verify + Tier-2 remote 72B Judge)
      with ThreadPoolExecutor parallelism and structured JSONL telemetry logging.
- Multi-turn scheduler: `deepeyes_baseline_scheduler`
    * Single tool (`image_zoom_in_tool`) faithfully aligned with DeepEyes v1.
    * Fixes official `deepeyes_plugin.py` MAX_PIXELS coordinate mismatch by mirroring ms-swift's exact
      `rescale_image` + `smart_resize` pipeline to compute the model-seen input size, then back-projecting
      predicted `bbox_2d` onto the NATIVE full-resolution image via `VisualToolExecutor` for crisp HD crops
      capped at `RL_CROP_MAX_PIXELS` (default 384*28*28).
    * Disables tool execution cleanly for non-tool reasoning prompts (`thinklite_eureka`).
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2]))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from swift.rewards.orm import ORM, orms
from swift.rollout.multi_turn import MultiTurnScheduler, multi_turns
from swift.template.vision_utils import rescale_image

from src.tools.visual_tools import (
    DEFAULT_MIN_PIXELS,
    IMAGE_FACTOR,
    VisualToolExecutor,
    parse_tool_call,
    smart_resize,
)
from src.verifiers.hybrid_verifier import HybridVerifier, extract_answer_tag, extract_boxed

DEFAULT_RL_MAX_PIXELS = 768 * IMAGE_FACTOR * IMAGE_FACTOR      # 602,112
DEFAULT_RL_CROP_MAX_PIXELS = 384 * IMAGE_FACTOR * IMAGE_FACTOR  # 301,056

USER_PROMPT_V2 = (
    "\nThink first, call **image_zoom_in_tool** if needed, then answer. "
    "Format strictly as:  <think>...</think>  <tool_call>...</tool_call> (if tools needed)  <answer>...</answer> "
)


def load_pil_image(img: Any) -> Image.Image:
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, dict):
        if img.get("bytes") is not None:
            return Image.open(io.BytesIO(img["bytes"])).convert("RGB")
        if img.get("path"):
            return Image.open(img["path"]).convert("RGB")
    if isinstance(img, (bytes, bytearray, memoryview)):
        return Image.open(io.BytesIO(bytes(img))).convert("RGB")
    if isinstance(img, str):
        if os.path.exists(img):
            return Image.open(img).convert("RGB")
        b64 = img.split(",", 1)[1] if "," in img else img
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    if hasattr(img, "read"):
        return Image.open(img).convert("RGB")
    raise ValueError(f"Unsupported image input type: {type(img)}")


def compute_swift_seen_image_size(ori_width: int, ori_height: int, max_pixels: Optional[int]) -> Tuple[int, int]:
    """Mirror ms-swift BaseTemplate.rescale_image + Qwen2VLTemplate.fetch_image smart_resize exactly.

    Returns (seen_width, seen_height) as seen by Qwen2.5-VL when predicting bbox_2d coordinates.
    """
    w, h = int(ori_width), int(ori_height)
    if max_pixels is not None and max_pixels > 0 and w * h > max_pixels:
        ratio = w / h
        h_scaled = math.sqrt(max_pixels / ratio)
        w_scaled = h_scaled * ratio
        h = max(1, int(h_scaled))
        w = max(1, int(w_scaled))
    seen_h, seen_w = smart_resize(
        height=h,
        width=w,
        factor=IMAGE_FACTOR,
        min_pixels=DEFAULT_MIN_PIXELS,
        max_pixels=16384 * IMAGE_FACTOR * IMAGE_FACTOR,
    )
    return int(seen_w), int(seen_h)


def _count_user_images(messages: Any) -> int:
    if not isinstance(messages, list):
        return 1
    count = 0
    for msg in messages:
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, str):
                count += content.count("<image>")
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and part.get("type") in ("image", "image_url"):
                        count += 1
    return count


def _collect_full_assistant_text(completion: str, messages: Any) -> str:
    """Return full trajectory assistant text for tag-balance checking, falling back to completion."""
    if isinstance(messages, list):
        parts = [
            str(m.get("content", ""))
            for m in messages
            if isinstance(m, dict) and m.get("role") == "assistant" and isinstance(m.get("content"), str)
        ]
        if parts:
            return "\n".join(parts)
    return completion or ""


class DeepEyesBaselineReward(ORM):
    """DeepEyes v1 exact conditional reward powered by parallel two-tier HybridVerifier."""

    def __init__(self, args=None, **kwargs):
        super().__init__(args)
        judge_url = os.environ.get("LLM_AS_A_JUDGE_BASE", "http://127.0.0.1:18901/v1")
        judge_key = os.environ.get("LLM_AS_A_JUDGE_API_KEY", "EMPTY")
        judge_model = os.environ.get("LLM_AS_A_JUDGE_MODEL") or None
        disable_judge = os.environ.get("DEEPEYES_DISABLE_JUDGE", "0") == "1"
        self.num_workers = int(os.environ.get("DEEPEYES_REWARD_WORKERS", "16"))
        self.verifier = HybridVerifier(
            judge_base_url=judge_url,
            judge_api_key=judge_key,
            judge_model=judge_model,
            timeout=45.0,
            enable_llm_judge=not disable_judge,
        )
        if not disable_judge:
            # Eagerly resolve judge model name once on init before worker threads start
            _, jm = self.verifier._get_client()
            print(f"[DeepEyesBaselineReward] Connected HybridVerifier -> Judge '{jm}' @ {judge_url}", flush=True)

        self._telemetry_path = os.environ.get("DEEPEYES_REWARD_LOG_PATH", "")
        self._call_idx = 0
        self._lock = threading.Lock()
        self._rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))

    def _score_vqa(self, completion: str, ground_truth: str, question: str, messages: Any) -> Dict[str, Any]:
        text = completion or ""
        full_text = _collect_full_assistant_text(text, messages)

        is_format_error = False
        if full_text.count("<think>") != full_text.count("</think>"):
            is_format_error = True
        if full_text.count("<tool_call>") != full_text.count("</tool_call>"):
            is_format_error = True

        # Check final turn has properly closed <answer>...</answer> after </think>
        predict_no_think = text.split("</think>")[-1].strip() if "</think>" in text else text.strip()
        c_ans_1 = predict_no_think.count("<answer>")
        c_ans_2 = predict_no_think.count("</answer>")
        if c_ans_1 != c_ans_2 or c_ans_1 == 0:
            is_format_error = True

        answer_text = ""
        ans_matches = re.findall(r"<answer>(.*?)</answer>", predict_no_think, flags=re.DOTALL)
        if ans_matches:
            answer_text = ans_matches[-1].strip()
        else:
            answer_text = extract_answer_tag(text)

        if not answer_text or len(answer_text) >= 1000:
            acc_reward = 0.0
            tier = "empty" if not answer_text else "rule"
            if len(answer_text) >= 1000:
                is_format_error = True
        else:
            vr = self.verifier.verify_open_vqa(
                pred_answer=answer_text,
                ground_truth=ground_truth,
                question=question,
            )
            acc_reward = float(vr.score)
            tier = vr.tier

        num_images = _count_user_images(messages)
        num_valid_tool_calls = max(0, num_images - 1)
        tool_reward = 1.0 if (num_valid_tool_calls >= 1 and acc_reward > 0.5) else 0.0
        format_reward = -1.0 if is_format_error else 0.0
        total = 0.8 * acc_reward + 0.2 * format_reward + 1.2 * tool_reward

        return {
            "reward": float(total),
            "acc": acc_reward,
            "format_ok": 0.0 if is_format_error else 1.0,
            "tool_calls": num_valid_tool_calls,
            "tier": tier,
        }

    def _score_math(self, completion: str, ground_truth: str, question: str) -> Dict[str, Any]:
        text = completion or ""
        is_format_error = False
        if text.count("<think>") != text.count("</think>"):
            is_format_error = True

        predict_no_think = text.split("</think>")[-1].strip() if "</think>" in text else text.strip()
        boxed = extract_boxed(predict_no_think)
        boxed_count = predict_no_think.count("\\boxed{")
        if boxed is None or boxed_count == 0:
            acc_reward = 0.0
            tier = "empty"
            is_format_error = True
        else:
            if boxed_count > 1:
                is_format_error = True
            vr = self.verifier.verify_math(
                pred_answer=boxed,
                ground_truth=ground_truth,
                question=question,
            )
            acc_reward = float(vr.score)
            tier = vr.tier

        format_reward = -1.0 if is_format_error else 0.0
        total = 1.2 * acc_reward + 0.4 * format_reward
        return {
            "reward": float(total),
            "acc": acc_reward,
            "format_ok": 0.0 if is_format_error else 1.0,
            "tool_calls": 0,
            "tier": tier,
        }

    def __call__(
        self,
        completions: List[str],
        reward_model: List[Dict[str, Any]],
        extra_info: List[Dict[str, Any]],
        data_source: List[str],
        **kwargs: Any,
    ) -> List[float]:
        t0 = time.perf_counter()
        messages_list = kwargs.get("messages") or [None] * len(completions)
        trainer_state = kwargs.get("trainer_state")
        global_step = int(getattr(trainer_state, "global_step", -1)) if trainer_state is not None else -1

        def _score_idx(i: int) -> Tuple[int, str, Dict[str, Any]]:
            src = str(data_source[i])
            rm = reward_model[i] or {}
            ei = extra_info[i] or {}
            gt = str(rm.get("ground_truth", "")).strip()
            q = str(ei.get("question", "")).strip()
            comp = str(completions[i] or "")
            msgs = messages_list[i] if i < len(messages_list) else None

            if src in ("vstar", "chart"):
                res = self._score_vqa(comp, gt, q, msgs)
            elif src == "thinklite_eureka":
                res = self._score_math(comp, gt, q)
            else:
                res = self._score_vqa(comp, gt, q, msgs)
            return i, src, res

        n = len(completions)
        results: List[Optional[Tuple[str, Dict[str, Any]]]] = [None] * n
        workers = min(self.num_workers, max(1, n))
        if workers <= 1:
            for i in range(n):
                idx, src, res = _score_idx(i)
                results[idx] = (src, res)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for idx, src, res in pool.map(_score_idx, range(n)):
                    results[idx] = (src, res)

        rewards = [float(item[1]["reward"]) for item in results]  # type: ignore[index]

        # Log lightweight per-batch telemetry for curves (all ranks append to rank-tagged or shared file)
        if self._telemetry_path and n > 0:
            self._log_telemetry(global_step, results, time.perf_counter() - t0)  # type: ignore[arg-type]

        return rewards

    def _log_telemetry(
        self,
        global_step: int,
        results: List[Tuple[str, Dict[str, Any]]],
        elapsed_s: float,
    ) -> None:
        with self._lock:
            self._call_idx += 1
            call_idx = self._call_idx

        n = len(results)
        by_src_acc: Dict[str, List[float]] = {}
        vis_tool_calls: List[int] = []
        tier_counts: Dict[str, int] = {}
        for src, r in results:
            by_src_acc.setdefault(src, []).append(r["acc"])
            if src in ("vstar", "chart"):
                vis_tool_calls.append(int(r["tool_calls"]))
            t = r["tier"]
            tier_counts[t] = tier_counts.get(t, 0) + 1

        rec = {
            "ts": round(time.time(), 2),
            "rank": self._rank,
            "call_idx": call_idx,
            "global_step": global_step,
            "batch_size": n,
            "mean_reward": round(sum(r["reward"] for _, r in results) / n, 4),
            "overall_acc": round(sum(r["acc"] for _, r in results) / n, 4),
            "format_ok_rate": round(sum(r["format_ok"] for _, r in results) / n, 4),
            "per_source_acc": {s: round(sum(v) / len(v), 4) for s, v in sorted(by_src_acc.items())},
            "per_source_n": {s: len(v) for s, v in sorted(by_src_acc.items())},
            "visual_tool_call_rate": (
                round(sum(1 for c in vis_tool_calls if c > 0) / len(vis_tool_calls), 4)
                if vis_tool_calls
                else None
            ),
            "avg_visual_tool_calls": (
                round(sum(vis_tool_calls) / len(vis_tool_calls), 4) if vis_tool_calls else None
            ),
            "tier_counts": tier_counts,
            "elapsed_s": round(elapsed_s, 3),
        }
        try:
            log_path = Path(self._telemetry_path)
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._lock:
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass


orms["deepeyes_baseline_reward"] = DeepEyesBaselineReward


class VisualToolBoxBaselineScheduler(MultiTurnScheduler):
    """DeepEyes v1 single-tool (`image_zoom_in_tool`) scheduler with pixel-exact HD native cropping."""

    user_prompt = USER_PROMPT_V2

    def __init__(self, infer_engine=None, max_turns=None, *args, **kwargs):
        super().__init__(infer_engine, max_turns, *args, **kwargs)
        self.rl_max_pixels = int(os.environ.get("RL_MAX_PIXELS", os.environ.get("MAX_PIXELS", str(DEFAULT_RL_MAX_PIXELS))))
        self.rl_crop_max_pixels = int(os.environ.get("RL_CROP_MAX_PIXELS", str(DEFAULT_RL_CROP_MAX_PIXELS)))
        # Ensure template max_pixels is aligned if available
        tpl = self._template or getattr(self.infer_engine, "template", None)
        tpl_mp = getattr(tpl, "max_pixels", None)
        if tpl_mp is not None and int(tpl_mp) > 0:
            self.rl_max_pixels = int(tpl_mp)

    @staticmethod
    def _is_tool_enabled(infer_request) -> bool:
        data_dict = getattr(infer_request, "data_dict", None) or {}
        env_name = data_dict.get("env_name")
        if env_name is not None:
            return str(env_name).strip() == "visual_toolbox_v2"
        # Fallback: inspect system prompt for tool declaration
        for m in getattr(infer_request, "messages", []) or []:
            if isinstance(m, dict) and m.get("role") == "system":
                return "image_zoom_in_tool" in str(m.get("content", ""))
        return False

    def check_finished(self, infer_request, response_choice, current_turn: int) -> bool:
        if super().check_finished(infer_request, response_choice, current_turn):
            return True

        # Non-tool reasoning tasks (thinklite_eureka) always finish in 1 turn
        if not self._is_tool_enabled(infer_request):
            return True

        last_completion = str(response_choice.message.content or "")
        # Stop immediately once a final </answer> is emitted (prevents post-answer hallucinated tool loops)
        if "</answer>" in last_completion:
            return True

        # Continue only if a valid <tool_call> block was requested
        if "<tool_call>" in last_completion and "</tool_call>" in last_completion:
            return False

        return True

    def step(self, infer_request, response_choice, current_turn: int) -> Dict[str, Any]:
        completion = str(response_choice.message.content or "")
        cropped_img: Optional[Image.Image] = None
        rollout_infos: Dict[str, Any] = {}

        try:
            tool_call = parse_tool_call(completion)
            if tool_call is None:
                raise ValueError("Invalid JSON inside <tool_call>...</tool_call>")

            if not getattr(infer_request, "images", None):
                raise ValueError("No base image available in infer_request.images")

            ori_img = load_pil_image(infer_request.images[0])
            seen_w, seen_h = compute_swift_seen_image_size(
                ori_width=ori_img.width,
                ori_height=ori_img.height,
                max_pixels=self.rl_max_pixels,
            )
            executor = VisualToolExecutor(
                ori_image=ori_img,
                input_size=(seen_w, seen_h),
                allowed_tools=["image_zoom_in_tool"],
                min_pixels=DEFAULT_MIN_PIXELS,
                crop_max_pixels=self.rl_crop_max_pixels,
                min_crop_edge=28,
            )
            res = executor.execute(tool_call)
            if not res.success or res.image is None:
                raise ValueError(res.error or "Tool execution failed")

            cropped_img = res.image
            query = "<tool_response><image>" + self.user_prompt + "</tool_response>"
            rollout_infos["last_tool_status"] = "ok"
        except Exception as exc:
            query = f"Error: {exc}. Please adjust bbox_2d or provide your final answer inside <answer></answer>."
            rollout_infos["last_tool_status"] = f"error:{type(exc).__name__}"

        infer_request.messages.append({"role": "user", "content": query})
        if cropped_img is not None:
            infer_request.images.append(cropped_img)
        rollout_infos["images"] = infer_request.images
        return {"infer_request": infer_request, "rollout_infos": rollout_infos}


multi_turns["deepeyes_baseline_scheduler"] = VisualToolBoxBaselineScheduler
