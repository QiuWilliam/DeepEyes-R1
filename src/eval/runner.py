"""Multi-turn & Direct vLLM evaluation engine with bounded concurrency, resume support, and telemetry."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
from openai import OpenAI
from tqdm import tqdm

from src.eval.datasets import EvalSample, count_benchmark_samples, iter_benchmark_samples
from src.eval.metrics import compute_benchmark_metrics, load_jsonl
from src.eval.prompts import TOOLSET_TOOLS, build_initial_user_text, get_prompts
from src.tools.visual_tools import (
    DEFAULT_CROP_MAX_PIXELS,
    DEFAULT_MAX_PIXELS,
    DEFAULT_MIN_PIXELS,
    IMAGE_FACTOR,
    VisualToolExecutor,
    compute_max_iou,
    compute_visual_tokens,
    encode_pil_to_base64,
    parse_tool_call,
    rotate_bbox_xyxy,
    smart_resize,
)
from src.verifiers.hybrid_verifier import HybridVerifier, extract_answer_tag


@dataclass
class EvalConfig:
    model_api_url: str
    model_api_key: str = "EMPTY"
    served_model_name: Optional[str] = None
    mode: str = "agent"           # "direct" | "agent"
    toolset: str = "zoom_in"      # "zoom_in" | "multi_tool"
    max_turns: int = 5            # max tool-calling turns before final answer
    max_tokens: int = 2048        # max tokens per turn
    temperature: float = 0.0
    max_pixels: int = DEFAULT_MAX_PIXELS
    crop_max_pixels: int = DEFAULT_CROP_MAX_PIXELS
    min_pixels: int = DEFAULT_MIN_PIXELS
    num_workers: int = 8
    request_timeout: float = 180.0


def _is_local_url(url: str) -> bool:
    return any(h in url for h in ("127.0.0.1", "localhost", "::1", "192.168.", "10.", "172.16.", "172.17.", "172.18."))


class BenchmarkRunner:
    """Runs Direct or Multi-Turn Agent evaluation against an OpenAI-compatible vLLM endpoint."""

    def __init__(self, config: EvalConfig, verifier: HybridVerifier) -> None:
        self.cfg = config
        self.verifier = verifier
        self._thread_local = threading.local()
        self.model_name = config.served_model_name or self._detect_model_name()

    def _make_client(self) -> OpenAI:
        trust_env = not _is_local_url(self.cfg.model_api_url)
        http_client = httpx.Client(trust_env=trust_env, timeout=self.cfg.request_timeout)
        return OpenAI(
            api_key=self.cfg.model_api_key,
            base_url=self.cfg.model_api_url,
            http_client=http_client,
        )

    def _get_client(self) -> OpenAI:
        client = getattr(self._thread_local, "client", None)
        if client is None:
            client = self._make_client()
            self._thread_local.client = client
        return client

    def _detect_model_name(self) -> str:
        client = self._make_client()
        models = client.models.list()
        if not models.data:
            raise RuntimeError(f"No served models found at {self.cfg.model_api_url}")
        return models.data[0].id

    def _call_vllm(self, messages: List[Dict[str, Any]], stop: Optional[List[str]] = None) -> tuple[str, Optional[str]]:
        client = self._get_client()
        kwargs: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.cfg.temperature,
            "max_tokens": self.cfg.max_tokens,
        }
        if stop:
            kwargs["stop"] = stop
            kwargs["extra_body"] = {"include_stop_str_in_output": True}

        last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(**kwargs)
                choice = resp.choices[0]
                content = choice.message.content or ""
                finish_reason = choice.finish_reason
                return content, finish_reason
            except Exception as exc:
                last_err = exc
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"vLLM call failed after 3 attempts: {last_err}") from last_err

    def evaluate_sample(self, sample: EvalSample) -> Dict[str, Any]:
        t0 = time.perf_counter()
        ori_img = sample.load_image()
        ori_w, ori_h = ori_img.size

        # Resize initial image using Qwen2.5-VL smart_resize so we know exact pixel coordinates seen by the model
        in_h, in_w = smart_resize(
            height=ori_h,
            width=ori_w,
            factor=IMAGE_FACTOR,
            min_pixels=self.cfg.min_pixels,
            max_pixels=self.cfg.max_pixels,
        )
        if (in_w, in_h) != (ori_w, ori_h):
            input_img = ori_img.resize((in_w, in_h), resample=ori_img.Resampling.BICUBIC if hasattr(ori_img, "Resampling") else 3)
        else:
            input_img = ori_img

        init_mime, init_b64 = encode_pil_to_base64(input_img, fmt="JPEG", quality=92)
        total_visual_tokens = compute_visual_tokens(in_w, in_h)

        system_prompt, turn_suffix = get_prompts(mode=self.cfg.mode, toolset=self.cfg.toolset)
        user_text = build_initial_user_text(
            question=sample.question,
            options=sample.options,
            mode=self.cfg.mode,
            toolset=self.cfg.toolset,
        )

        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:{init_mime};base64,{init_b64}"}},
                    {"type": "text", "text": user_text},
                ],
            },
        ]
        # Clean log without giant base64 strings
        trajectory: List[Dict[str, Any]] = [
            {"role": "user", "text": user_text, "image_size": [in_w, in_h], "visual_tokens": total_visual_tokens}
        ]

        allowed_tools = TOOLSET_TOOLS.get(self.cfg.toolset, ["image_zoom_in_tool"])
        # Cap full-image rotate/enhance output at 6144 visual tokens (~4.8M px) so
        # initial 16K image + rotated/enhanced full image + 2K crop + text stays well under 32K!
        max_full_tool_pixels = 6144 * IMAGE_FACTOR * IMAGE_FACTOR
        executor = VisualToolExecutor(
            ori_image=ori_img,
            input_size=(in_w, in_h),
            allowed_tools=allowed_tools,
            min_pixels=self.cfg.min_pixels,
            crop_max_pixels=self.cfg.crop_max_pixels,
            rotate_max_pixels=min(max(self.cfg.crop_max_pixels, in_w * in_h), max_full_tool_pixels),
        )

        num_tool_calls = 0
        num_valid_tool_calls = 0
        num_invalid_tool_calls = 0
        tools_used: List[str] = []
        turn_ious: List[float] = []
        final_response = ""
        status = "success"

        try:
            if self.cfg.mode == "direct":
                final_response, _ = self._call_vllm(messages=messages, stop=None)
                trajectory.append({"role": "assistant", "text": final_response})
            else:
                # Multi-turn agent rollout: up to `max_turns` tool calls + 1 final answer turn
                for turn in range(self.cfg.max_turns + 1):
                    # On the last allowed turn, force final answer without stopping on tool_call
                    stop_seqs = ["</tool_call>"] if turn < self.cfg.max_turns else None
                    resp_text, _ = self._call_vllm(messages=messages, stop=stop_seqs)
                    final_response = resp_text

                    # Ensure closing tag if vLLM stopped right before/at </tool_call>
                    if "<tool_call>" in resp_text and "</tool_call>" not in resp_text and "</answer>" not in resp_text:
                        resp_text = resp_text + "</tool_call>"
                        final_response = resp_text

                    trajectory.append({"role": "assistant", "turn": turn, "text": resp_text})

                    if "</answer>" in resp_text:
                        break

                    if "<tool_call>" not in resp_text:
                        # Model finished without tool call (even if missing <answer> tags)
                        break

                    if turn >= self.cfg.max_turns:
                        status = "max_turns_reached"
                        break

                    num_tool_calls += 1
                    parsed_call = parse_tool_call(resp_text)
                    messages.append({"role": "assistant", "content": resp_text})

                    if parsed_call is None:
                        num_invalid_tool_calls += 1
                        err_msg = "Error: Invalid JSON inside <tool_call>...</tool_call>. Please check format or provide final <answer>...</answer>."
                        messages.append({"role": "user", "content": err_msg})
                        trajectory.append({"role": "tool_error", "turn": turn, "error": err_msg})
                        continue

                    exec_res = executor.execute(parsed_call)
                    if not exec_res.success or exec_res.image is None:
                        num_invalid_tool_calls += 1
                        err_msg = f"Error: {exec_res.error}. Please adjust arguments or provide final <answer>...</answer>."
                        messages.append({"role": "user", "content": err_msg})
                        trajectory.append(
                            {
                                "role": "tool_error",
                                "turn": turn,
                                "tool_name": exec_res.tool_name,
                                "error": exec_res.error,
                            }
                        )
                        continue

                    num_valid_tool_calls += 1
                    tools_used.append(exec_res.tool_name)
                    total_visual_tokens += exec_res.visual_tokens

                    iou_val = None
                    if exec_res.native_bbox is not None and sample.gt_bboxes:
                        eff_gt_boxes = [
                            rotate_bbox_xyxy(b, ori_w, ori_h, exec_res.rotation_deg)
                            for b in sample.gt_bboxes
                        ]
                        iou_val = compute_max_iou(exec_res.native_bbox, eff_gt_boxes)
                        if iou_val is not None:
                            turn_ious.append(round(iou_val, 4))

                    crop_mime, crop_b64 = encode_pil_to_base64(exec_res.image, fmt="PNG")
                    tool_user_content = [
                        {"type": "text", "text": "<tool_response>"},
                        {"type": "image_url", "image_url": {"url": f"data:{crop_mime};base64,{crop_b64}"}},
                        {"type": "text", "text": turn_suffix},
                        {"type": "text", "text": "</tool_response>"},
                    ]
                    messages.append({"role": "user", "content": tool_user_content})
                    trajectory.append(
                        {
                            "role": "tool_response",
                            "turn": turn,
                            "tool_name": exec_res.tool_name,
                            "input_bbox": exec_res.input_bbox,
                            "native_bbox": exec_res.native_bbox,
                            "output_size": [exec_res.image.width, exec_res.image.height],
                            "visual_tokens": exec_res.visual_tokens,
                            "iou": round(iou_val, 4) if iou_val is not None else None,
                        }
                    )
        except Exception as exc:
            status = f"error: {type(exc).__name__}: {exc}"

        pred_answer = extract_answer_tag(final_response)
        ver_res = self.verifier.verify_mcq(
            pred_answer=pred_answer,
            answer_letter=sample.answer_letter,
            choices=sample.options,
            question=sample.question,
        )

        latency_s = time.perf_counter() - t0
        return {
            "sample_id": sample.sample_id,
            "benchmark": sample.benchmark,
            "category": sample.category,
            "question": sample.question,
            "options": sample.options,
            "answer_letter": sample.answer_letter,
            "answer_text": sample.answer_text,
            "gt_bboxes": sample.gt_bboxes,
            "pred_answer": pred_answer,
            "raw_final_response": final_response,
            "acc": ver_res.score,
            "judge_tier": ver_res.tier,
            "judge_detail": ver_res.detail,
            "num_tool_calls": num_tool_calls,
            "num_valid_tool_calls": num_valid_tool_calls,
            "num_invalid_tool_calls": num_invalid_tool_calls,
            "tools_used": tools_used,
            "ori_size": [ori_w, ori_h],
            "input_size": [in_w, in_h],
            "visual_tokens": total_visual_tokens,
            "turn_ious": turn_ious,
            "max_iou": max(turn_ious) if turn_ious else None,
            "first_iou": turn_ious[0] if turn_ious else None,
            "last_iou": turn_ious[-1] if turn_ious else None,
            "latency_s": round(latency_s, 3),
            "status": status,
            "meta": sample.meta,
            "trajectory": trajectory,
        }

    def run_benchmark(
        self,
        benchmark: str,
        output_dir: Path,
        eval_root: Path,
        limit: Optional[int] = None,
        resume: bool = True,
        direct_baseline_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        bench_dir = output_dir / benchmark
        bench_dir.mkdir(parents=True, exist_ok=True)
        pred_path = bench_dir / "predictions.jsonl"
        summary_path = bench_dir / "summary.json"

        existing_records = load_jsonl(pred_path) if resume else []
        done_ids = {str(r["sample_id"]) for r in existing_records}
        if not resume and pred_path.exists():
            pred_path.unlink()

        total_expected = count_benchmark_samples(benchmark, eval_root=eval_root)
        if limit is not None:
            total_expected = min(total_expected, limit)

        print(
            f"\n==> [{benchmark}] model={self.model_name} mode={self.cfg.mode} "
            f"total={total_expected} already_done={len(done_ids)} workers={self.cfg.num_workers}",
            flush=True,
        )

        # Bounded streaming execution so 8K parquet images never accumulate in RAM
        max_in_flight = max(self.cfg.num_workers * 2, 8)
        records = list(existing_records)
        write_mode = "a" if (resume and pred_path.exists()) else "w"

        with pred_path.open(write_mode, encoding="utf-8") as fout:
            with ThreadPoolExecutor(max_workers=self.cfg.num_workers) as pool:
                in_flight: set[Future[Dict[str, Any]]] = set()
                pbar = tqdm(total=total_expected, initial=len(done_ids), desc=f"Eval {benchmark}")

                def drain_one(done_futs: set[Future[Dict[str, Any]]]) -> None:
                    for fut in done_futs:
                        rec = fut.result()
                        records.append(rec)
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()
                        pbar.update(1)

                for sample in iter_benchmark_samples(benchmark, eval_root=eval_root, limit=limit):
                    if sample.sample_id in done_ids:
                        continue
                    in_flight.add(pool.submit(self.evaluate_sample, sample))
                    if len(in_flight) >= max_in_flight:
                        done_batch: set[Future[Dict[str, Any]]] = set()
                        for fut in as_completed(in_flight):
                            done_batch.add(fut)
                            break
                        in_flight -= done_batch
                        drain_one(done_batch)

                for fut in as_completed(in_flight):
                    drain_one({fut})

                pbar.close()

        # Deduplicate by sample_id preserving latest if resumed across partial runs
        dedup_map = {str(r["sample_id"]): r for r in records}
        final_records = list(dedup_map.values())

        direct_records = load_jsonl(direct_baseline_path) if direct_baseline_path else None
        summary = compute_benchmark_metrics(final_records, direct_baseline_records=direct_records)
        summary["config"] = {
            "benchmark": benchmark,
            "model_name": self.model_name,
            "mode": self.cfg.mode,
            "toolset": self.cfg.toolset,
            "max_turns": self.cfg.max_turns,
            "max_pixels": self.cfg.max_pixels,
            "crop_max_pixels": self.cfg.crop_max_pixels,
            "temperature": self.cfg.temperature,
        }
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"==> [{benchmark} DONE] overall_acc={summary.get('overall_acc')}% | "
            f"per_cat={summary.get('per_category_acc')} | "
            f"avg_tool_calls={summary.get('avg_tool_calls')} | "
            f"avg_vis_tokens={summary.get('avg_visual_tokens')} | "
            f"rule_hit={summary.get('rule_hit_rate')}%",
            flush=True,
        )
        return summary
