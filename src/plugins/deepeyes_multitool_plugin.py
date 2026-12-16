"""Phase 3 Multi-Tool Agentic RL ms-swift Plugin (Exp-3 / Exp-4 / Exp-5).

Registers:
- Multi-turn scheduler: `deepeyes_multitool_scheduler`
    * Stateful 3-tool visual perception environment (`image_zoom_in_tool`, `rotate_image`,
      `enhance_crop`) backed by `VisualToolExecutor`.
    * Maintains per-trajectory canvas state (`active_image`, `active_input_width/height`,
      `cumulative_rotation_deg`) across turns so 2-hop / 3-hop chaining (`rotate -> zoom`,
      `rotate -> rotate`, `enhance(full) -> zoom`, `zoom -> zoom`) maps coordinates
      pixel-accurately onto the active native-resolution canvas.
    * Caps full-image `rotate_image` / full-image `enhance_crop` outputs to `RL_ROTATE_MAX_PIXELS`
      (default `RL_MAX_PIXELS = 768*28*28`) to prevent context overflow & coordinate drift.
    * Emits JSON-serializable `tool_trace` and `cumulative_rotation_deg` inside `rollout_infos`
      so downstream reward functions and telemetry have exact per-step tool ground truth.
- ORM reward (Exp-3 control): `deepeyes_multitool_binary_reward`
    * Faithful DeepEyes v1 binary conditional tool reward on the multi-tool environment:
      - Visual tasks (`vstar`, `chart`, clean/rotated/degraded):
        `0.8 * acc + 0.2 * format + 1.2 * I(acc > 0.5 and valid_tool_calls >= 1)`
      - Math/Reasoning (`thinklite_eureka`):
        `1.2 * acc + 0.4 * format`
    * Powered by parallel two-tier `HybridVerifier` (Tier-1 CPU rules/math_verify + Tier-2
      remote 72B Judge) with rich per-variant / per-tool / rotation-angle / enhance-mode JSONL telemetry.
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
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2]))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from swift.rewards.orm import ORM, orms
from swift.rollout.multi_turn import MultiTurnScheduler, multi_turns

from src.eval.prompts import USER_PROMPT_AGENT_MULTI
from src.tools.visual_tools import (
    DEFAULT_MIN_PIXELS,
    IMAGE_FACTOR,
    VisualToolExecutor,
    compute_bbox_iou,
    parse_tool_call,
    smart_resize,
)
from src.verifiers.hybrid_verifier import HybridVerifier, extract_answer_tag, extract_boxed

DEFAULT_RL_MAX_PIXELS = 768 * IMAGE_FACTOR * IMAGE_FACTOR      # 602,112
DEFAULT_RL_CROP_MAX_PIXELS = 384 * IMAGE_FACTOR * IMAGE_FACTOR  # 301,056
ALLOWED_MULTI_TOOLS = ("image_zoom_in_tool", "rotate_image", "enhance_crop")
MAX_ACTIVE_SESSIONS = 2048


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
    """Mirror ms-swift BaseTemplate.rescale_image + Qwen2VLTemplate smart_resize exactly."""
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


def _parse_trace_from_messages_fallback(messages: Any) -> List[Dict[str, Any]]:
    """Best-effort fallback tool trace parsed from assistant messages if rollout_infos lacks tool_trace."""
    if not isinstance(messages, list):
        return []
    trace: List[Dict[str, Any]] = []
    turn = 0
    cum_rot = 0
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        content = str(m.get("content", ""))
        if "<tool_call>" not in content:
            continue
        turn += 1
        tc = parse_tool_call(content)
        # Check whether the following user message returned an image observation
        next_has_img = False
        if i + 1 < len(messages) and isinstance(messages[i + 1], dict) and messages[i + 1].get("role") == "user":
            next_c = str(messages[i + 1].get("content", ""))
            next_has_img = "<image>" in next_c
        if tc is None:
            trace.append(
                {
                    "turn": turn,
                    "tool_name": "invalid_json",
                    "success": False,
                    "native_bbox": None,
                    "input_bbox": None,
                    "angle": None,
                    "mode": None,
                    "full_image_enhance": False,
                    "cumulative_rotation_deg": cum_rot,
                    "error": "invalid_json",
                }
            )
            continue
        name = str(tc.get("name", "")).strip()
        args = tc.get("arguments") if isinstance(tc.get("arguments"), dict) else {}
        angle_val = None
        if name == "rotate_image" and args.get("angle") is not None:
            try:
                angle_val = int(round(float(args["angle"]))) % 360
                if next_has_img:
                    cum_rot = (cum_rot + angle_val) % 360
            except Exception:
                angle_val = None
        mode_val = str(args.get("mode", "")).lower().strip() if name == "enhance_crop" else None
        trace.append(
            {
                "turn": turn,
                "tool_name": name,
                "success": bool(next_has_img),
                "native_bbox": None,
                "input_bbox": args.get("bbox_2d") if isinstance(args.get("bbox_2d"), list) else None,
                "angle": angle_val,
                "mode": mode_val or None,
                "full_image_enhance": bool(name == "enhance_crop" and args.get("bbox_2d") is None),
                "cumulative_rotation_deg": cum_rot,
                "error": None if next_has_img else "tool_error",
            }
        )
    return trace


def extract_tool_trace(rollout_info: Any, messages: Any) -> Tuple[List[Dict[str, Any]], int]:
    """Return (tool_trace, cumulative_rotation_deg) preferring authoritative rollout_infos."""
    if isinstance(rollout_info, dict) and isinstance(rollout_info.get("tool_trace"), list):
        trace = rollout_info["tool_trace"]
        cum_rot = int(rollout_info.get("cumulative_rotation_deg", 0)) % 360
        return trace, cum_rot
    trace = _parse_trace_from_messages_fallback(messages)
    cum_rot = int(trace[-1]["cumulative_rotation_deg"]) % 360 if trace else 0
    return trace, cum_rot


class VisualToolBoxMultiToolScheduler(MultiTurnScheduler):
    """Stateful 3-tool scheduler (`image_zoom_in_tool`, `rotate_image`, `enhance_crop`)."""

    user_prompt = USER_PROMPT_AGENT_MULTI

    def __init__(self, infer_engine=None, max_turns=None, *args, **kwargs):
        super().__init__(infer_engine, max_turns, *args, **kwargs)
        self.rl_max_pixels = int(
            os.environ.get("RL_MAX_PIXELS", os.environ.get("MAX_PIXELS", str(DEFAULT_RL_MAX_PIXELS)))
        )
        self.rl_crop_max_pixels = int(os.environ.get("RL_CROP_MAX_PIXELS", str(DEFAULT_RL_CROP_MAX_PIXELS)))
        self.rl_rotate_max_pixels = int(
            os.environ.get("RL_ROTATE_MAX_PIXELS", str(self.rl_max_pixels))
        )
        tpl = self._template or getattr(self.infer_engine, "template", None)
        tpl_mp = getattr(tpl, "max_pixels", None)
        if tpl_mp is not None and int(tpl_mp) > 0:
            self.rl_max_pixels = int(tpl_mp)
            if "RL_ROTATE_MAX_PIXELS" not in os.environ:
                self.rl_rotate_max_pixels = self.rl_max_pixels

        self._sessions: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._sessions_lock = threading.Lock()

    @staticmethod
    def _session_key(infer_request) -> str:
        uid = getattr(infer_request, "uuid", None)
        if uid:
            return str(uid)
        return f"obj_{id(infer_request)}"

    def _cleanup_session(self, infer_request) -> None:
        key = self._session_key(infer_request)
        with self._sessions_lock:
            self._sessions.pop(key, None)

    def _get_or_create_session(self, infer_request, current_turn: int) -> Dict[str, Any]:
        key = self._session_key(infer_request)
        with self._sessions_lock:
            # Turn 1 always starts fresh so reused UUIDs or retries never inherit stale canvas state
            if current_turn <= 1 or key not in self._sessions:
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
                    allowed_tools=ALLOWED_MULTI_TOOLS,
                    min_pixels=DEFAULT_MIN_PIXELS,
                    crop_max_pixels=self.rl_crop_max_pixels,
                    rotate_max_pixels=self.rl_rotate_max_pixels,
                    min_crop_edge=28,
                )
                session = {
                    "executor": executor,
                    "tool_trace": [],
                    "created_at": time.time(),
                }
                self._sessions[key] = session
                self._sessions.move_to_end(key)
                while len(self._sessions) > MAX_ACTIVE_SESSIONS:
                    self._sessions.popitem(last=False)
                return session
            self._sessions.move_to_end(key)
            return self._sessions[key]

    @staticmethod
    def _is_tool_enabled(infer_request) -> bool:
        data_dict = getattr(infer_request, "data_dict", None) or {}
        env_name = data_dict.get("env_name")
        if env_name is not None:
            return str(env_name).strip() in ("visual_toolbox_multi", "visual_toolbox_v2")
        for m in getattr(infer_request, "messages", []) or []:
            if isinstance(m, dict) and m.get("role") == "system":
                sys_text = str(m.get("content", ""))
                return ("image_zoom_in_tool" in sys_text) or ("rotate_image" in sys_text)
        return False

    def check_finished(self, infer_request, response_choice, current_turn: int) -> bool:
        if super().check_finished(infer_request, response_choice, current_turn):
            self._cleanup_session(infer_request)
            return True

        if not self._is_tool_enabled(infer_request):
            self._cleanup_session(infer_request)
            return True

        last_completion = str(response_choice.message.content or "")
        if "</answer>" in last_completion:
            self._cleanup_session(infer_request)
            return True

        if "<tool_call>" in last_completion and "</tool_call>" in last_completion:
            if self.max_turns and current_turn >= self.max_turns:
                self._cleanup_session(infer_request)
                return True
            return False

        self._cleanup_session(infer_request)
        return True

    def step(self, infer_request, response_choice, current_turn: int) -> Dict[str, Any]:
        completion = str(response_choice.message.content or "")
        returned_img: Optional[Image.Image] = None
        rollout_infos: Dict[str, Any] = {}
        session: Optional[Dict[str, Any]] = None

        try:
            session = self._get_or_create_session(infer_request, current_turn)
            executor: VisualToolExecutor = session["executor"]
            pre_in_w, pre_in_h = int(executor.active_input_width), int(executor.active_input_height)
            pre_act_w, pre_act_h = int(executor.active_width), int(executor.active_height)

            tool_call = parse_tool_call(completion)
            if tool_call is None:
                session["tool_trace"].append(
                    {
                        "turn": int(current_turn),
                        "tool_name": "invalid_json",
                        "success": False,
                        "native_bbox": None,
                        "input_bbox": None,
                        "active_size": [pre_act_w, pre_act_h],
                        "input_size": [pre_in_w, pre_in_h],
                        "angle": None,
                        "mode": None,
                        "full_image_enhance": False,
                        "cumulative_rotation_deg": int(executor.cumulative_rotation_deg),
                        "visual_tokens": 0,
                        "error": "Invalid JSON inside <tool_call>...</tool_call>",
                    }
                )
                raise ValueError("Invalid JSON inside <tool_call>...</tool_call>")

            raw_name = str(tool_call.get("name", "")).strip()
            raw_args = tool_call.get("arguments") if isinstance(tool_call.get("arguments"), dict) else {}
            req_angle = None
            if raw_name in ("rotate_image", "image_rotate_tool") and raw_args.get("angle") is not None:
                try:
                    req_angle = int(round(float(raw_args["angle"]))) % 360
                except Exception:
                    req_angle = None
            req_mode = (
                str(raw_args.get("mode", "")).lower().strip()
                if raw_name == "enhance_crop" and raw_args.get("mode") is not None
                else None
            )

            res = executor.execute(tool_call)
            trace_entry = {
                "turn": int(current_turn),
                "tool_name": str(res.tool_name or raw_name),
                "success": bool(res.success and res.image is not None),
                "native_bbox": [int(x) for x in res.native_bbox] if res.native_bbox is not None else None,
                "input_bbox": [round(float(x), 2) for x in res.input_bbox] if res.input_bbox is not None else None,
                "active_size": [int(pre_act_w), int(pre_act_h)],
                "input_size": [int(pre_in_w), int(pre_in_h)],
                "angle": req_angle,
                "mode": req_mode,
                "full_image_enhance": bool(raw_name == "enhance_crop" and res.native_bbox is None),
                "cumulative_rotation_deg": int(executor.cumulative_rotation_deg),
                "visual_tokens": int(res.visual_tokens),
                "error": str(res.error) if res.error else None,
            }
            session["tool_trace"].append(trace_entry)

            if not res.success or res.image is None:
                raise ValueError(res.error or "Tool execution failed")

            returned_img = res.image
            query = "<tool_response><image>" + self.user_prompt + "</tool_response>"
            rollout_infos["last_tool_status"] = "ok"
            rollout_infos["tool_trace"] = list(session["tool_trace"])
            rollout_infos["cumulative_rotation_deg"] = int(executor.cumulative_rotation_deg)
        except Exception as exc:
            query = (
                f"<tool_response>Error: {exc}. Please fix the tool arguments "
                "or provide your final answer inside <answer></answer>.</tool_response>"
            )
            rollout_infos["last_tool_status"] = f"error:{type(exc).__name__}"
            if session is not None:
                rollout_infos["tool_trace"] = list(session["tool_trace"])
                rollout_infos["cumulative_rotation_deg"] = int(session["executor"].cumulative_rotation_deg)

        infer_request.messages.append({"role": "user", "content": query})
        if returned_img is not None:
            infer_request.images.append(returned_img)
        rollout_infos["images"] = list(infer_request.images)
        return {"infer_request": infer_request, "rollout_infos": rollout_infos}


multi_turns["deepeyes_multitool_scheduler"] = VisualToolBoxMultiToolScheduler


class DeepEyesMultiToolBinaryReward(ORM):
    """Exp-3 Control Reward: exact DeepEyes v1 binary conditional reward on the multi-tool environment."""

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
            _, jm = self.verifier._get_client()
            print(f"[DeepEyesMultiToolBinaryReward] Connected HybridVerifier -> Judge '{jm}' @ {judge_url}", flush=True)

        self._telemetry_path = os.environ.get("DEEPEYES_REWARD_LOG_PATH", "")
        self._call_idx = 0
        self._lock = threading.Lock()
        self._rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))

    def _score_visual(
        self,
        completion: str,
        ground_truth: str,
        question: str,
        messages: Any,
        rollout_info: Any,
        extra_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        text = completion or ""
        full_text = _collect_full_assistant_text(text, messages)

        is_format_error = False
        if full_text.count("<think>") != full_text.count("</think>"):
            is_format_error = True
        if full_text.count("<tool_call>") != full_text.count("</tool_call>"):
            is_format_error = True

        predict_no_think = text.split("</think>")[-1].strip() if "</think>" in text else text.strip()
        c_ans_1 = predict_no_think.count("<answer>")
        c_ans_2 = predict_no_think.count("</answer>")
        if c_ans_1 != c_ans_2 or c_ans_1 == 0:
            is_format_error = True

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

        tool_trace, cum_rot = extract_tool_trace(rollout_info, messages)
        if tool_trace:
            num_valid_tool_calls = sum(1 for step in tool_trace if step.get("success"))
            num_invalid_tool_calls = sum(1 for step in tool_trace if not step.get("success"))
        else:
            num_images = _count_user_images(messages)
            num_valid_tool_calls = max(0, num_images - 1)
            num_invalid_tool_calls = 0

        # Exact DeepEyes v1 binary conditional reward formula (same weights as Exp-1)
        tool_reward = 1.0 if (num_valid_tool_calls >= 1 and acc_reward > 0.5) else 0.0
        format_reward = -1.0 if is_format_error else 0.0
        total = 0.8 * acc_reward + 0.2 * format_reward + 1.2 * tool_reward

        variant = str(extra_info.get("task_variant") or "clean")
        expected_fix = int(extra_info.get("expected_fix_angle") or 0) % 360
        expected_enh = str(extra_info.get("expected_enhance_mode") or "").strip().lower()

        rotate_angles = [
            int(step["angle"])
            for step in tool_trace
            if step.get("tool_name") == "rotate_image" and step.get("success") and step.get("angle") is not None
        ]
        enhance_modes = [
            str(step["mode"])
            for step in tool_trace
            if step.get("tool_name") == "enhance_crop" and step.get("success") and step.get("mode")
        ]
        tool_names = [
            str(step["tool_name"]) for step in tool_trace if step.get("success")
        ]

        return {
            "reward": float(total),
            "acc": acc_reward,
            "format_ok": 0.0 if is_format_error else 1.0,
            "tool_calls": num_valid_tool_calls,
            "invalid_calls": num_invalid_tool_calls,
            "tool_names": tool_names,
            "rotate_angles": rotate_angles,
            "enhance_modes": enhance_modes,
            "variant": variant,
            "orient_exact": (cum_rot == expected_fix) if variant == "rotated" else None,
            "enhance_mode_match": (expected_enh in enhance_modes) if (variant == "degraded" and expected_enh) else None,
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
            "invalid_calls": 0,
            "tool_names": [],
            "rotate_angles": [],
            "enhance_modes": [],
            "variant": "math",
            "orient_exact": None,
            "enhance_mode_match": None,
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
        rollout_infos_list = kwargs.get("rollout_infos") or [None] * len(completions)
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
            rinfo = rollout_infos_list[i] if i < len(rollout_infos_list) else None

            if src == "thinklite_eureka":
                res = self._score_math(comp, gt, q)
            else:
                res = self._score_visual(comp, gt, q, msgs, rinfo, ei)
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
        by_var_acc: Dict[str, List[float]] = {}
        vis_tool_calls: List[int] = []
        vis_invalid_calls = 0
        tool_counts: Counter = Counter()
        rot_angle_counts: Counter = Counter()
        enh_mode_counts: Counter = Counter()
        orient_exact_list: List[bool] = []
        enh_match_list: List[bool] = []
        tier_counts: Counter = Counter()

        for src, r in results:
            by_src_acc.setdefault(src, []).append(r["acc"])
            var = str(r["variant"])
            by_var_acc.setdefault(var, []).append(r["acc"])
            tier_counts[r["tier"]] += 1
            if src != "thinklite_eureka":
                vis_tool_calls.append(int(r["tool_calls"]))
                vis_invalid_calls += int(r["invalid_calls"])
                for tn in r["tool_names"]:
                    tool_counts[tn] += 1
                for ang in r["rotate_angles"]:
                    rot_angle_counts[str(ang)] += 1
                for md in r["enhance_modes"]:
                    enh_mode_counts[md] += 1
                if r["orient_exact"] is not None:
                    orient_exact_list.append(bool(r["orient_exact"]))
                if r["enhance_mode_match"] is not None:
                    enh_match_list.append(bool(r["enhance_mode_match"]))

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
            "per_variant_acc": {v: round(sum(a) / len(a), 4) for v, a in sorted(by_var_acc.items())},
            "per_variant_n": {v: len(a) for v, a in sorted(by_var_acc.items())},
            "visual_tool_call_rate": (
                round(sum(1 for c in vis_tool_calls if c > 0) / len(vis_tool_calls), 4) if vis_tool_calls else None
            ),
            "visual_2plus_turn_rate": (
                round(sum(1 for c in vis_tool_calls if c >= 2) / len(vis_tool_calls), 4) if vis_tool_calls else None
            ),
            "avg_visual_tool_calls": (
                round(sum(vis_tool_calls) / len(vis_tool_calls), 4) if vis_tool_calls else None
            ),
            "invalid_tool_calls": vis_invalid_calls,
            "tool_type_counts": dict(sorted(tool_counts.items())),
            "rotate_angle_counts": dict(sorted(rot_angle_counts.items())),
            "rotated_exact_orient_rate": (
                round(sum(orient_exact_list) / len(orient_exact_list), 4) if orient_exact_list else None
            ),
            "enhance_mode_counts": dict(sorted(enh_mode_counts.items())),
            "degraded_mode_match_rate": (
                round(sum(enh_match_list) / len(enh_match_list), 4) if enh_match_list else None
            ),
            "tier_counts": dict(sorted(tier_counts.items())),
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


orms["deepeyes_multitool_binary_reward"] = DeepEyesMultiToolBinaryReward


def _compute_crop_area_score(step: Dict[str, Any]) -> Tuple[float, bool]:
    """Return (smooth_area_score in [0, 1], is_bad_area) for one bbox crop step."""
    bbox = step.get("native_bbox")
    size = step.get("active_size")
    if bbox is None or not size or len(size) != 2 or size[0] <= 0 or size[1] <= 0:
        bbox = step.get("input_bbox")
        size = step.get("input_size")
    if bbox is None or not size or len(size) != 2 or size[0] <= 0 or size[1] <= 0:
        # Fallback when size metadata unavailable: neutral reasonable score
        return 0.8, False
    x1, y1, x2, y2 = [float(v) for v in bbox]
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    canvas_area = max(1.0, float(size[0]) * float(size[1]))
    ratio = (w * h) / canvas_area

    if ratio > 0.85 or ratio < 0.0005 or min(w, h) < 16.0:
        return 0.0, True
    if 0.002 <= ratio <= 0.70 and min(w, h) >= 24.0:
        return 1.0, False
    # Borderline region: smooth continuous score in (0.3, 0.9)
    if ratio < 0.002:
        s = max(0.0, min(1.0, (ratio - 0.0005) / (0.002 - 0.0005)))
    elif ratio > 0.70:
        s = max(0.0, min(1.0, (0.85 - ratio) / (0.85 - 0.70)))
    else:
        s = max(0.0, min(1.0, (min(w, h) - 16.0) / 8.0))
    return 0.3 + 0.6 * s, False


def _analyze_crop_geometry(valid_steps: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute crop area quality, consecutive duplicate pairs (IoU > 0.75), and smooth non-dup score."""
    crop_steps = [
        s for s in valid_steps
        if s.get("native_bbox") is not None or s.get("input_bbox") is not None
    ]
    if not crop_steps:
        return {
            "num_crops": 0,
            "mean_area_score": 1.0,
            "bad_area_count": 0,
            "dup_pairs": 0,
            "max_adj_iou": 0.0,
            "non_dup_score": 1.0,
        }

    area_scores: List[float] = []
    bad_area_count = 0
    for s in crop_steps:
        sc, is_bad = _compute_crop_area_score(s)
        area_scores.append(sc)
        if is_bad:
            bad_area_count += 1

    adj_ious: List[float] = []
    for prev_s, curr_s in zip(crop_steps[:-1], crop_steps[1:]):
        # Only compare crops executed on the same canvas orientation frame
        if int(prev_s.get("cumulative_rotation_deg", 0)) % 360 != int(curr_s.get("cumulative_rotation_deg", 0)) % 360:
            continue
        b1 = prev_s.get("native_bbox") or prev_s.get("input_bbox")
        b2 = curr_s.get("native_bbox") or curr_s.get("input_bbox")
        if b1 is not None and b2 is not None:
            adj_ious.append(compute_bbox_iou(b1, b2))

    dup_pairs = sum(1 for u in adj_ious if u > 0.75)
    max_adj_iou = max(adj_ious) if adj_ious else 0.0
    if max_adj_iou <= 0.50:
        non_dup_score = 1.0
    elif max_adj_iou >= 0.75:
        non_dup_score = 0.0
    else:
        non_dup_score = (0.75 - max_adj_iou) / 0.25

    return {
        "num_crops": len(crop_steps),
        "mean_area_score": float(sum(area_scores) / len(area_scores)),
        "bad_area_count": int(bad_area_count),
        "dup_pairs": int(dup_pairs),
        "max_adj_iou": float(max_adj_iou),
        "non_dup_score": float(non_dup_score),
    }


class DeepEyesMultiToolCompositeReward(DeepEyesMultiToolBinaryReward):
    """Exp-4 & Exp-5 Continuous Process + Efficiency Composite Reward with Misuse Hard Penalties.

    R(tau) = R_acc(tau) + R_format(tau)
             + I[R_acc > 0.5] * (R_eff(k) + R_proc(tau))
             - P_invalid(tau)

    Directly cures every Exp-3 binary-reward failure mode:
      1. Preserves adaptive 0-tool direct answering on easy/global FCP questions (1.65 vs 1.80 for 1-step crop).
      2. Exponential step-efficiency decay exp(-0.45*(k_eff - 1)) eliminates ritual 2-turn & 3-turn tool bloat
         while keeping genuine self-correction profitable when Turn-1 misses.
      3. Hard penalties for adjacent duplicate crops (IoU > 0.75), degenerate crop areas, malformed tool calls,
         false-positive `rotate_image` on upright images, wrong final orientation on rotated images, and
         max-turn non-convergence.
      4. Process verification rewards for exact orientation alignment (including 2-step rotation self-correction)
         and exact degradation-mode matching (`brighten`/`clahe`/`sharpen`).
    """

    STEP_DECAY_LAMBDA = 0.45
    MAX_INVALID_PENALTY = 0.80

    def __init__(self, args=None, **kwargs):
        super().__init__(args, **kwargs)
        self.max_turns = int(getattr(args, "max_turns", None) or os.environ.get("RL_MAX_TURNS", "4"))

    def _score_visual(
        self,
        completion: str,
        ground_truth: str,
        question: str,
        messages: Any,
        rollout_info: Any,
        extra_info: Dict[str, Any],
    ) -> Dict[str, Any]:
        text = completion or ""
        full_text = _collect_full_assistant_text(text, messages)

        is_format_error = False
        if full_text.count("<think>") != full_text.count("</think>"):
            is_format_error = True
        if full_text.count("<tool_call>") != full_text.count("</tool_call>"):
            is_format_error = True

        predict_no_think = text.split("</think>")[-1].strip() if "</think>" in text else text.strip()
        c_ans_1 = predict_no_think.count("<answer>")
        c_ans_2 = predict_no_think.count("</answer>")
        if c_ans_1 != c_ans_2 or c_ans_1 == 0:
            is_format_error = True

        ans_matches = re.findall(r"<answer>(.*?)</answer>", predict_no_think, flags=re.DOTALL)
        has_closed_answer_tag = bool(ans_matches) and bool(ans_matches[-1].strip())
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

        tool_trace, cum_rot = extract_tool_trace(rollout_info, messages)
        valid_steps = [s for s in tool_trace if s.get("success")]
        invalid_steps = [s for s in tool_trace if not s.get("success")]
        if tool_trace:
            k = len(valid_steps)
            num_invalid = len(invalid_steps)
        else:
            k = max(0, _count_user_images(messages) - 1)
            num_invalid = 0

        rot_steps = [s for s in valid_steps if s.get("tool_name") == "rotate_image"]
        enh_steps = [s for s in valid_steps if s.get("tool_name") == "enhance_crop"]
        geom = _analyze_crop_geometry(valid_steps)

        variant = str(extra_info.get("task_variant") or "clean")
        expected_fix = int(extra_info.get("expected_fix_angle") or 0) % 360
        expected_enh = str(extra_info.get("expected_enhance_mode") or "").strip().lower()

        rotate_angles = [
            int(s["angle"]) for s in rot_steps if s.get("angle") is not None
        ]
        enhance_modes = [
            str(s["mode"]).lower().strip() for s in enh_steps if s.get("mode")
        ]
        tool_names = [str(s["tool_name"]) for s in valid_steps]

        # 1. Hard invalid / misuse penalties (always applied, capped cleanly)
        p_invalid = 0.0
        p_invalid += 0.25 * num_invalid
        false_rot_count = len(rot_steps) if variant != "rotated" else 0
        if false_rot_count > 0:
            p_invalid += 0.40 * false_rot_count
        wrong_rot_final = (variant == "rotated" and len(rot_steps) > 0 and cum_rot != expected_fix)
        if wrong_rot_final:
            p_invalid += 0.35
        if geom["dup_pairs"] > 0:
            p_invalid += 0.35 * geom["dup_pairs"]
        if geom["bad_area_count"] > 0:
            p_invalid += 0.15 * geom["bad_area_count"]
        if variant == "clean" and len(enh_steps) > 0:
            p_invalid += 0.15 * len(enh_steps)

        num_turns = int(rollout_info.get("num_turns", 0)) if isinstance(rollout_info, dict) else 0
        hit_max_turn_no_ans = (not has_closed_answer_tag) and (num_turns >= self.max_turns or k >= self.max_turns - 1)
        if hit_max_turn_no_ans:
            p_invalid += 0.15
        p_invalid = min(self.MAX_INVALID_PENALTY, p_invalid)

        # 2. Continuous efficiency & process rewards (strictly gated on acc > 0.5)
        r_eff = 0.0
        r_proc = 0.0
        lam = self.STEP_DECAY_LAMBDA

        if acc_reward > 0.5:
            if variant == "clean":
                if k == 0:
                    # Protect adaptive direct answering on easy / global cross-object queries
                    r_eff = 0.65
                    r_proc = 0.0
                elif false_rot_count > 0:
                    # False rotation on clean image gets severely reduced efficiency & zero process credit
                    r_eff = 0.25 * math.exp(-lam * max(0, k - 1))
                    r_proc = 0.0
                else:
                    r_eff = 0.50 * math.exp(-lam * max(0, k - 1))
                    if geom["num_crops"] > 0:
                        r_proc = 0.30 * geom["mean_area_score"] * geom["non_dup_score"]
                    else:
                        r_proc = 0.0

            elif variant == "rotated":
                if k == 0:
                    r_eff = 0.25
                    r_proc = 0.0
                elif len(rot_steps) > 0 and cum_rot == expected_fix:
                    # Allow natural 2-hop `rotate(fix) -> zoom_in` without step-decay penalty
                    has_natural_2hop = (len(rot_steps) == 1 and geom["num_crops"] >= 1)
                    k_eff = max(1, k - (1 if has_natural_2hop else 0))
                    r_eff = 0.50 * math.exp(-lam * max(0, k_eff - 1))
                    orient_bonus = 0.45 if len(rot_steps) == 1 else 0.35
                    crop_bonus = (0.10 * geom["mean_area_score"] * geom["non_dup_score"]) if geom["num_crops"] > 0 else 0.10
                    r_proc = orient_bonus + crop_bonus
                elif len(rot_steps) > 0:
                    # Rotated to wrong final orientation (lucky guess): low efficiency, zero process, plus p_invalid
                    r_eff = 0.25 * math.exp(-lam * max(0, k - 1))
                    r_proc = 0.0
                else:
                    # Answered without rotating (e.g., direct zoom)
                    r_eff = 0.35 * math.exp(-lam * max(0, k - 1))
                    r_proc = 0.15 * geom["mean_area_score"] * geom["non_dup_score"] if geom["num_crops"] > 0 else 0.0

            elif variant == "degraded":
                if k == 0:
                    r_eff = 0.25
                    r_proc = 0.0
                else:
                    has_full_enh = any(s.get("full_image_enhance") for s in enh_steps)
                    has_natural_2hop = (has_full_enh and len(enh_steps) == 1 and geom["num_crops"] >= 1)
                    k_eff = max(1, k - (1 if has_natural_2hop else 0))
                    r_eff = 0.50 * math.exp(-lam * max(0, k_eff - 1))
                    if expected_enh and expected_enh in enhance_modes:
                        crop_q = (geom["mean_area_score"] * geom["non_dup_score"]) if geom["num_crops"] > 0 else 1.0
                        r_proc = 0.35 + 0.10 * crop_q
                    elif len(enh_steps) > 0:
                        r_proc = 0.15
                    else:
                        r_proc = 0.10 * geom["mean_area_score"] * geom["non_dup_score"] if geom["num_crops"] > 0 else 0.0
            else:
                r_eff = 0.50 * math.exp(-lam * max(0, k - 1)) if k >= 1 else 0.65
                r_proc = 0.30 * geom["mean_area_score"] * geom["non_dup_score"] if geom["num_crops"] > 0 else 0.0

        r_acc = 1.0 * acc_reward
        r_fmt = -0.35 if is_format_error else 0.0
        total = r_acc + r_fmt + r_eff + r_proc - p_invalid

        return {
            "reward": float(round(total, 6)),
            "acc": acc_reward,
            "format_ok": 0.0 if is_format_error else 1.0,
            "tool_calls": k,
            "invalid_calls": num_invalid,
            "tool_names": tool_names,
            "rotate_angles": rotate_angles,
            "enhance_modes": enhance_modes,
            "variant": variant,
            "orient_exact": (cum_rot == expected_fix) if variant == "rotated" else None,
            "enhance_mode_match": (expected_enh in enhance_modes) if (variant == "degraded" and expected_enh) else None,
            "tier": tier,
            "r_eff": float(r_eff),
            "r_proc": float(r_proc),
            "p_invalid": float(p_invalid),
            "dup_pairs": int(geom["dup_pairs"]),
            "false_rot": int(false_rot_count),
            "bad_area": int(geom["bad_area_count"]),
        }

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
        by_var_acc: Dict[str, List[float]] = {}
        vis_tool_calls: List[int] = []
        vis_invalid_calls = 0
        tool_counts: Counter = Counter()
        rot_angle_counts: Counter = Counter()
        enh_mode_counts: Counter = Counter()
        orient_exact_list: List[bool] = []
        enh_match_list: List[bool] = []
        tier_counts: Counter = Counter()
        r_effs: List[float] = []
        r_procs: List[float] = []
        p_invs: List[float] = []
        dup_trajs = 0
        false_rots = 0
        bad_areas = 0

        for src, r in results:
            by_src_acc.setdefault(src, []).append(r["acc"])
            var = str(r["variant"])
            by_var_acc.setdefault(var, []).append(r["acc"])
            tier_counts[r["tier"]] += 1
            if src != "thinklite_eureka":
                vis_tool_calls.append(int(r["tool_calls"]))
                vis_invalid_calls += int(r["invalid_calls"])
                r_effs.append(float(r.get("r_eff", 0.0)))
                r_procs.append(float(r.get("r_proc", 0.0)))
                p_invs.append(float(r.get("p_invalid", 0.0)))
                if int(r.get("dup_pairs", 0)) > 0:
                    dup_trajs += 1
                false_rots += int(r.get("false_rot", 0))
                bad_areas += int(r.get("bad_area", 0))
                for tn in r["tool_names"]:
                    tool_counts[tn] += 1
                for ang in r["rotate_angles"]:
                    rot_angle_counts[str(ang)] += 1
                for md in r["enhance_modes"]:
                    enh_mode_counts[md] += 1
                if r["orient_exact"] is not None:
                    orient_exact_list.append(bool(r["orient_exact"]))
                if r["enhance_mode_match"] is not None:
                    enh_match_list.append(bool(r["enhance_mode_match"]))

        nv = len(vis_tool_calls)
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
            "per_variant_acc": {v: round(sum(a) / len(a), 4) for v, a in sorted(by_var_acc.items())},
            "per_variant_n": {v: len(a) for v, a in sorted(by_var_acc.items())},
            "visual_tool_call_rate": (
                round(sum(1 for c in vis_tool_calls if c > 0) / nv, 4) if nv else None
            ),
            "visual_no_tool_rate": (
                round(sum(1 for c in vis_tool_calls if c == 0) / nv, 4) if nv else None
            ),
            "visual_2plus_turn_rate": (
                round(sum(1 for c in vis_tool_calls if c >= 2) / nv, 4) if nv else None
            ),
            "avg_visual_tool_calls": (
                round(sum(vis_tool_calls) / nv, 4) if nv else None
            ),
            "mean_r_eff": round(sum(r_effs) / nv, 4) if nv else None,
            "mean_r_proc": round(sum(r_procs) / nv, 4) if nv else None,
            "mean_p_invalid": round(sum(p_invs) / nv, 4) if nv else None,
            "dup_crop_traj_rate": round(dup_trajs / nv, 4) if nv else None,
            "false_rotate_calls": false_rots,
            "bad_area_boxes": bad_areas,
            "invalid_tool_calls": vis_invalid_calls,
            "tool_type_counts": dict(sorted(tool_counts.items())),
            "rotate_angle_counts": dict(sorted(rot_angle_counts.items())),
            "rotated_exact_orient_rate": (
                round(sum(orient_exact_list) / len(orient_exact_list), 4) if orient_exact_list else None
            ),
            "enhance_mode_counts": dict(sorted(enh_mode_counts.items())),
            "degraded_mode_match_rate": (
                round(sum(enh_match_list) / len(enh_match_list), 4) if enh_match_list else None
            ),
            "tier_counts": dict(sorted(tier_counts.items())),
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


orms["deepeyes_multitool_composite_reward"] = DeepEyesMultiToolCompositeReward
