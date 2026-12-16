#!/usr/bin/env python3
"""Unit & integration test suite for DeepEyes Baseline ms-swift GRPO plugin."""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
from types import SimpleNamespace
from pathlib import Path

from PIL import Image, ImageDraw

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(PROJECT_ROOT))

from swift.rewards.orm import orms
from swift.rollout.multi_turn import multi_turns
from swift.template.vision_utils import rescale_image
from qwen_vl_utils import fetch_image

# Importing plugin registers ORM & MultiTurnScheduler
import src.plugins.deepeyes_baseline_plugin as plugin


def test_coordinate_alignment() -> None:
    """Verify compute_swift_seen_image_size matches ms-swift rescale_image + qwen_vl_utils fetch_image."""
    max_pixels = 602112
    for w, h in [(2016, 1297), (2016, 2016), (4032, 3024), (500, 426), (1024, 768)]:
        img = Image.new("RGB", (w, h), color=(20, 20, 20))
        swift_img = fetch_image({"image": rescale_image(img, max_pixels)})
        seen_w, seen_h = plugin.compute_swift_seen_image_size(w, h, max_pixels)
        assert (seen_w, seen_h) == swift_img.size, (
            f"Mismatch for {(w, h)}: computed {(seen_w, seen_h)} vs actual {swift_img.size}"
        )
    print("[PASS] Coordinate alignment matches ms-swift rescale_image + fetch_image 100% exactly!")


def test_scheduler_multiturn_and_gating() -> None:
    sched_cls = multi_turns["deepeyes_baseline_scheduler"]
    sched = sched_cls(infer_engine=None, max_turns=4)

    # Create a 2000x1000 HD image with a distinct red square in native coords [1000, 400, 1400, 800]
    img = Image.new("RGB", (2000, 1000), color=(0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rectangle([1000, 400, 1400, 800], fill=(255, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    img_bytes = buf.getvalue()

    seen_w, seen_h = plugin.compute_swift_seen_image_size(2000, 1000, 602112)
    # Model predicts bbox in seen_w x seen_h coordinates corresponding to [1000..1400, 400..800]
    pred_bbox = [
        round(1000 * seen_w / 2000),
        round(400 * seen_h / 1000),
        round(1400 * seen_w / 2000),
        round(800 * seen_h / 1000),
    ]
    tc_text = f'<think>Zoom in on the red box.</think><tool_call>{{"name": "image_zoom_in_tool", "arguments": {{"bbox_2d": {pred_bbox}}}}}</tool_call>'

    req = SimpleNamespace(
        messages=[
            {"role": "system", "content": "You have image_zoom_in_tool"},
            {"role": "user", "content": "<image>\nWhat color is the square?"},
        ],
        images=[{"bytes": img_bytes, "path": None}],
        data_dict={"env_name": "visual_toolbox_v2"},
    )
    choice = SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=tc_text))

    # Turn 1: should NOT finish on tool_call
    assert sched.check_finished(req, choice, current_turn=1) is False

    # Execute crop step
    ret = sched.step(req, choice, current_turn=1)
    assert len(ret["infer_request"].images) == 2
    crop = ret["infer_request"].images[1]
    # Center pixel of cropped image MUST be pure red (verifies exact back-projection onto native 2000x1000!)
    r, g, b = crop.getpixel((crop.width // 2, crop.height // 2))
    assert r > 240 and g < 15 and b < 15, f"Expected pure red crop center, got {(r, g, b)}"
    assert "<tool_response><image>" in ret["infer_request"].messages[-1]["content"]

    # Turn 2: stops cleanly when </answer> is produced (even with trailing hallucinated <tool_call>)
    ans_choice = SimpleNamespace(
        finish_reason="stop",
        message=SimpleNamespace(content="<think>Red.</think><answer>red</answer><tool_call>{}</tool_call>"),
    )
    assert sched.check_finished(req, ans_choice, current_turn=2) is True

    # Non-tool thinklite_eureka MUST always finish on turn 1
    math_req = SimpleNamespace(
        messages=[{"role": "system", "content": "Solve math."}, {"role": "user", "content": "<image>\n1+1=?"}],
        images=[{"bytes": img_bytes, "path": None}],
        data_dict={"env_name": ""},
    )
    assert sched.check_finished(math_req, choice, current_turn=1) is True
    print("[PASS] Scheduler HD native crop back-projection, post-answer stop, and thinklite gating verified!")


def test_reward_formula_and_telemetry() -> None:
    with tempfile.TemporaryDirectory() as td:
        log_file = Path(td) / "reward_metrics.jsonl"
        os.environ["DEEPEYES_REWARD_LOG_PATH"] = str(log_file)
        os.environ.setdefault("DEEPEYES_DISABLE_JUDGE", "1")
        reward_fn = orms["deepeyes_baseline_reward"](args=None)

        # Case 1: chart right WITH tool call -> 0.8 + 0.0 + 1.2 = 2.0
        # Case 2: vstar right WITHOUT tool call -> 0.8 + 0.0 + 0.0 = 0.8
        # Case 3: vstar wrong + bad format -> 0.0 - 0.2 + 0.0 = -0.2
        # Case 4: thinklite math right -> 1.2 + 0.0 = 1.2
        # Case 5: thinklite math wrong -> 0.0
        completions = [
            "<think>Zoomed in, peak at 0.</think><answer>B</answer>",
            "<think>Clearly no.</think><answer>No</answer>",
            "<think>Maybe yes.<answer>Yes</answer>",
            "<think>10 - 14 = -4.</think><answer>\\boxed{-4}</answer>",
            "<think>10 - 14 = 5.</think><answer>\\boxed{5}</answer>",
        ]
        reward_models = [
            {"ground_truth": "B", "style": "model"},
            {"ground_truth": "No, the car is not on the left.", "style": "model"},
            {"ground_truth": "No, the car is not on the left.", "style": "model"},
            {"ground_truth": "-4", "style": "rule"},
            {"ground_truth": "-4", "style": "rule"},
        ]
        extra_infos = [
            {"question": "Pick A/B/C/D"},
            {"question": "Is the car on the left?"},
            {"question": "Is the car on the left?"},
            {"question": "What is the rate of change?"},
            {"question": "What is the rate of change?"},
        ]
        sources = ["chart", "vstar", "vstar", "thinklite_eureka", "thinklite_eureka"]
        messages = [
            [{"role": "user", "content": "<image>\nq"}, {"role": "assistant", "content": "<think>z</think><tool_call>{}</tool_call>"}, {"role": "user", "content": "<tool_response><image></tool_response>"}, {"role": "assistant", "content": completions[0]}],
            [{"role": "user", "content": "<image>\nq"}, {"role": "assistant", "content": completions[1]}],
            [{"role": "user", "content": "<image>\nq"}, {"role": "assistant", "content": completions[2]}],
            [{"role": "user", "content": "<image>\nq"}, {"role": "assistant", "content": completions[3]}],
            [{"role": "user", "content": "<image>\nq"}, {"role": "assistant", "content": completions[4]}],
        ]

        scores = reward_fn(
            completions=completions,
            reward_model=reward_models,
            extra_info=extra_infos,
            data_source=sources,
            messages=messages,
            trainer_state=SimpleNamespace(global_step=1),
        )
        expected = [2.0, 0.8, -0.2, 1.2, 0.0]
        for got, exp in zip(scores, expected):
            assert abs(got - exp) < 1e-6, f"Reward mismatch: got {scores}, expected {expected}"

        lines = [json.loads(l) for l in log_file.read_text().splitlines() if l.strip()]
        assert len(lines) == 1 and lines[0]["global_step"] == 1
        assert lines[0]["visual_tool_call_rate"] == round(1 / 3, 4)
        print(f"[PASS] Reward scores {scores} & JSONL telemetry verified! log={lines[0]}")


if __name__ == "__main__":
    test_coordinate_alignment()
    test_scheduler_multiturn_and_gating()
    test_reward_formula_and_telemetry()
    print("\nALL BASELINE PLUGIN TESTS PASSED!")
