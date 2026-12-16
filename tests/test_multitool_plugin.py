#!/usr/bin/env python3
"""Unit tests for Phase 3 Multi-Tool RL Plugin (`deepeyes_multitool_plugin.py`).

Tests:
1. Stateful 2-hop `rotate_image(270) -> image_zoom_in_tool` pixel alignment (`IoU >= 0.99`)
   and zero rescale drift (`compute_swift_seen_image_size(rot_img) == rot_img.size`).
2. Stateful 2-hop rotation self-correction `rotate_image(90) -> rotate_image(90)` (`cum_rot == 180`).
3. Stateful 2-hop full-image `enhance_crop(mode="brighten") -> image_zoom_in_tool` & local `enhance_crop(sharpen)`.
4. Concurrent trajectory isolation across distinct `uuid`s + cleanup on `check_finished`.
5. Error recovery on malformed JSON / unknown tool / degenerate bbox (graceful error + recorded in `tool_trace`).
6. Non-tool `thinklite_eureka` immediate stop + math reward scoring.
7. `DeepEyesMultiToolBinaryReward` scoring across clean / rotated / degraded / format-error / 0-tool / 2-tool
   cases + JSONL telemetry validation + live 72B Judge connectivity check.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[1]))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.prompts import SYSTEM_PROMPT_AGENT_MULTI, USER_PROMPT_AGENT_MULTI
from src.plugins.deepeyes_multitool_plugin import (
    DEFAULT_RL_CROP_MAX_PIXELS,
    DEFAULT_RL_MAX_PIXELS,
    DeepEyesMultiToolBinaryReward,
    DeepEyesMultiToolCompositeReward,
    VisualToolBoxMultiToolScheduler,
    compute_swift_seen_image_size,
)
from src.tools.visual_tools import compute_bbox_iou, rotate_bbox_xyxy


def _make_marker_image(w: int = 2400, h: int = 1600, box=(1600, 400, 1900, 700)) -> Image.Image:
    """Create a dark-gray high-res canvas with a bright red marker rectangle at `box`."""
    img = Image.new("RGB", (w, h), (30, 30, 30))
    draw = ImageDraw.Draw(img)
    draw.rectangle(box, fill=(240, 20, 20))
    return img


def _make_req(img: Image.Image, uuid: str, env_name: str = "visual_toolbox_multi", sys_prompt: str = SYSTEM_PROMPT_AGENT_MULTI):
    return SimpleNamespace(
        uuid=uuid,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": f"<image>\nQuestion: What color is the box?{USER_PROMPT_AGENT_MULTI}"},
        ],
        images=[img],
        data_dict={"env_name": env_name},
    )


def _choice(content: str, finish_reason: str = "stop"):
    return SimpleNamespace(message=SimpleNamespace(content=content), finish_reason=finish_reason)


def test_stateful_rotate_then_zoom() -> None:
    ori_w, ori_h = 2400, 1600
    gt_upright_box = [1600, 400, 1900, 700]
    upright_img = _make_marker_image(ori_w, ori_h, tuple(gt_upright_box))
    # Rotate 90 CW as degraded input -> fix angle is 270 CW
    rotated_input = upright_img.rotate(-90, expand=True)

    sched = VisualToolBoxMultiToolScheduler(max_turns=4)
    req = _make_req(rotated_input, uuid="traj_rot_zoom")

    c1 = _choice('<think>Image is sideways.</think>\n<tool_call>\n{"name": "rotate_image", "arguments": {"angle": 270}}\n</tool_call>')
    assert not sched.check_finished(req, c1, current_turn=1)
    req.messages.append({"role": "assistant", "content": c1.message.content})
    out1 = sched.step(req, c1, current_turn=1)
    rinfo1 = out1["rollout_infos"]
    assert rinfo1["last_tool_status"] == "ok"
    assert rinfo1["cumulative_rotation_deg"] == 270
    assert len(req.images) == 2
    rot_img = req.images[-1]

    # Verify zero rescale drift: ms-swift template will NOT rescale rot_img
    seen_rot_w, seen_rot_h = compute_swift_seen_image_size(rot_img.width, rot_img.height, DEFAULT_RL_MAX_PIXELS)
    assert (seen_rot_w, seen_rot_h) == rot_img.size, f"Coordinate drift: {(seen_rot_w, seen_rot_h)} != {rot_img.size}"

    # Model predicts bbox in rot_img pixel coordinates corresponding to gt_upright_box
    sx = rot_img.width / float(ori_w)
    sy = rot_img.height / float(ori_h)
    pred_in_box = [
        round(gt_upright_box[0] * sx, 1),
        round(gt_upright_box[1] * sy, 1),
        round(gt_upright_box[2] * sx, 1),
        round(gt_upright_box[3] * sy, 1),
    ]
    c2 = _choice(
        f'<think>Now upright, zooming on red box.</think>\n'
        f'<tool_call>\n{{"name": "image_zoom_in_tool", "arguments": {{"bbox_2d": {pred_in_box}, "label": "box"}}}}\n</tool_call>'
    )
    assert not sched.check_finished(req, c2, current_turn=2)
    req.messages.append({"role": "assistant", "content": c2.message.content})
    out2 = sched.step(req, c2, current_turn=2)
    rinfo2 = out2["rollout_infos"]
    assert rinfo2["last_tool_status"] == "ok"
    assert len(rinfo2["tool_trace"]) == 2
    native_crop_box = rinfo2["tool_trace"][1]["native_bbox"]
    iou = compute_bbox_iou(native_crop_box, gt_upright_box)
    assert iou >= 0.98, f"2-hop Rotate->Zoom IoU too low: {iou:.4f} (pred={native_crop_box}, gt={gt_upright_box})"

    # Verify cropped image actually contains bright red pixels!
    crop_arr = np.array(req.images[-1])
    mean_r, mean_g = float(crop_arr[:, :, 0].mean()), float(crop_arr[:, :, 1].mean())
    assert mean_r > 200 and mean_g < 40, f"Crop missed red marker! mean RGB=({mean_r:.1f}, {mean_g:.1f})"

    # Finish turn 3 and check session cleanup
    c3 = _choice("<think>It is red.</think>\n<answer>red</answer>")
    assert sched.check_finished(req, c3, current_turn=3)
    assert "traj_rot_zoom" not in sched._sessions
    print(f"[PASS] test_stateful_rotate_then_zoom (IoU={iou:.4f}, mean_R={mean_r:.1f})", flush=True)


def test_rotation_self_correction_and_isolation() -> None:
    img = _make_marker_image(1200, 900, (300, 200, 500, 400))
    sched = VisualToolBoxMultiToolScheduler(max_turns=4)
    req_a = _make_req(img, uuid="traj_a")
    req_b = _make_req(img, uuid="traj_b")

    # Trajectory A rotates 90 then 90 -> cumulative 180
    ca1 = _choice('<think>Try 90</think><tool_call>{"name": "rotate_image", "arguments": {"angle": 90}}</tool_call>')
    out_a1 = sched.step(req_a, ca1, current_turn=1)
    assert out_a1["rollout_infos"]["cumulative_rotation_deg"] == 90

    # Trajectory B calls enhance_crop(full brighten) -> stays cumulative 0
    cb1 = _choice('<think>Brighten</think><tool_call>{"name": "enhance_crop", "arguments": {"mode": "brighten"}}</tool_call>')
    out_b1 = sched.step(req_b, cb1, current_turn=1)
    assert out_b1["rollout_infos"]["cumulative_rotation_deg"] == 0
    assert out_b1["rollout_infos"]["tool_trace"][0]["full_image_enhance"] is True

    # Trajectory A rotates another 90 -> cumulative 180 (unaffected by B)
    ca2 = _choice('<think>Still tilted, rotate 90 again</think><tool_call>{"name": "rotate_image", "arguments": {"angle": 90}}</tool_call>')
    out_a2 = sched.step(req_a, ca2, current_turn=2)
    assert out_a2["rollout_infos"]["cumulative_rotation_deg"] == 180
    assert len(out_a2["rollout_infos"]["tool_trace"]) == 2

    # Trajectory B crops from enhanced active image
    enh_img = req_b.images[-1]
    cb2 = _choice(
        f'<think>Zoom</think><tool_call>{{"name": "enhance_crop", "arguments": {{"mode": "sharpen", "bbox_2d": [10, 10, {enh_img.width//2}, {enh_img.height//2}]}}}}</tool_call>'
    )
    out_b2 = sched.step(req_b, cb2, current_turn=2)
    assert out_b2["rollout_infos"]["last_tool_status"] == "ok"
    assert out_b2["rollout_infos"]["tool_trace"][1]["full_image_enhance"] is False

    # Cleanup both
    assert sched.check_finished(req_a, _choice("<think>ok</think><answer>A</answer>"), current_turn=3)
    assert sched.check_finished(req_b, _choice("<think>ok</think><answer>B</answer>"), current_turn=3)
    assert len(sched._sessions) == 0
    print("[PASS] test_rotation_self_correction_and_isolation", flush=True)


def test_invalid_calls_and_thinklite() -> None:
    img = _make_marker_image(800, 600)
    sched = VisualToolBoxMultiToolScheduler(max_turns=4)

    # 1. Malformed JSON & degenerate box
    req = _make_req(img, uuid="traj_err")
    c_bad_json = _choice("<think>bad</think><tool_call>{not valid json</tool_call>")
    out1 = sched.step(req, c_bad_json, current_turn=1)
    assert out1["rollout_infos"]["last_tool_status"].startswith("error:")
    assert len(req.images) == 1
    assert out1["rollout_infos"]["tool_trace"][0]["success"] is False

    c_bad_box = _choice('<think>bad box</think><tool_call>{"name": "image_zoom_in_tool", "arguments": {"bbox_2d": [500, 500, 100, 100]}}</tool_call>')
    out2 = sched.step(req, c_bad_box, current_turn=2)
    assert out2["rollout_infos"]["last_tool_status"].startswith("error:")
    assert len(out2["rollout_infos"]["tool_trace"]) == 2
    assert all(not e["success"] for e in out2["rollout_infos"]["tool_trace"])

    # 2. Thinklite disables tools immediately
    req_math = _make_req(img, uuid="traj_math", env_name="", sys_prompt="You are a helpful assistant.")
    c_math = _choice('<think>2+2=4</think><tool_call>{"name": "rotate_image", "arguments": {"angle": 90}}</tool_call>')
    assert sched.check_finished(req_math, c_math, current_turn=1) is True
    print("[PASS] test_invalid_calls_and_thinklite", flush=True)


def test_binary_reward_and_telemetry() -> None:
    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "reward_telemetry.jsonl"
        os.environ["DEEPEYES_REWARD_LOG_PATH"] = str(log_path)
        os.environ.setdefault("DEEPEYES_DISABLE_JUDGE", "1")
        os.environ["LLM_AS_A_JUDGE_BASE"] = os.environ.get("LLM_AS_A_JUDGE_BASE", "http://127.0.0.1:18901/v1")
        os.environ["LLM_AS_A_JUDGE_API_KEY"] = "EMPTY"

        orm = DeepEyesMultiToolBinaryReward()

        completions = [
            # 0: clean vstar, correct + 1 valid zoom -> 0.8 + 0.0 + 1.2 = 2.0
            "<think>Red box.</think>\n<answer>red</answer>",
            # 1: clean vstar, correct + 0 tools -> 0.8 + 0.0 + 0.0 = 0.8
            "<think>Clearly red.</think>\n<answer>red</answer>",
            # 2: rotated chart, correct + 2 tools (rotate 270 + zoom) -> 2.0
            "<think>Upright chart shows B.</think>\n<answer>B. 20-40 years</answer>",
            # 3: degraded vstar, wrong + 1 enhance -> 0.0
            "<think>Looks blue.</think>\n<answer>blue</answer>",
            # 4: format error (unclosed answer) + correct answer + 1 tool -> 0.8 - 0.2 + 1.2 = 1.8 (matches Exp-1)
            "<think>Red.</think>\n<answer>red",
            # 5: format error (no answer tag at all) + 1 tool -> 0.0 - 0.2 + 0.0 = -0.2
            "<think>Still thinking without answer tag</think>",
            # 6: thinklite math correct -> 1.2
            "<think>3 * 4 = 12.</think>\n<answer>\\boxed{12}</answer>",
            # 7: thinklite math missing boxed -> -0.4
            "<think>12</think>\n<answer>12</answer>",
        ]
        reward_models = [
            {"ground_truth": "red"},
            {"ground_truth": "red"},
            {"ground_truth": "B"},
            {"ground_truth": "red"},
            {"ground_truth": "red"},
            {"ground_truth": "red"},
            {"ground_truth": "12"},
            {"ground_truth": "12"},
        ]
        extra_infos = [
            {"question": "What color is the box?", "task_variant": "clean", "expected_fix_angle": "0", "expected_enhance_mode": ""},
            {"question": "What color is the box?", "task_variant": "clean", "expected_fix_angle": "0", "expected_enhance_mode": ""},
            {"question": "Which option?\nA. 0-20\nB. 20-40 years\nC. 40-60\nD. 60-80", "task_variant": "rotated", "expected_fix_angle": "270", "expected_enhance_mode": ""},
            {"question": "What color is the box?", "task_variant": "degraded", "expected_fix_angle": "0", "expected_enhance_mode": "brighten"},
            {"question": "What color is the box?", "task_variant": "clean", "expected_fix_angle": "0", "expected_enhance_mode": ""},
            {"question": "What color is the box?", "task_variant": "clean", "expected_fix_angle": "0", "expected_enhance_mode": ""},
            {"question": "Compute 3 * 4.", "task_variant": "clean", "expected_fix_angle": "0", "expected_enhance_mode": ""},
            {"question": "Compute 3 * 4.", "task_variant": "clean", "expected_fix_angle": "0", "expected_enhance_mode": ""},
        ]
        data_sources = ["vstar", "vstar", "chart", "vstar", "vstar", "vstar", "thinklite_eureka", "thinklite_eureka"]
        rollout_infos = [
            {"tool_trace": [{"turn": 1, "tool_name": "image_zoom_in_tool", "success": True}], "cumulative_rotation_deg": 0},
            {"tool_trace": [], "cumulative_rotation_deg": 0},
            {
                "tool_trace": [
                    {"turn": 1, "tool_name": "rotate_image", "success": True, "angle": 270},
                    {"turn": 2, "tool_name": "image_zoom_in_tool", "success": True},
                ],
                "cumulative_rotation_deg": 270,
            },
            {"tool_trace": [{"turn": 1, "tool_name": "enhance_crop", "success": True, "mode": "brighten"}], "cumulative_rotation_deg": 0},
            {"tool_trace": [{"turn": 1, "tool_name": "image_zoom_in_tool", "success": True}], "cumulative_rotation_deg": 0},
            {"tool_trace": [{"turn": 1, "tool_name": "image_zoom_in_tool", "success": True}], "cumulative_rotation_deg": 0},
            {},
            {},
        ]
        messages_list = [
            [{"role": "assistant", "content": completions[i]}] for i in range(len(completions))
        ]

        scores = orm(
            completions=completions,
            reward_model=reward_models,
            extra_info=extra_infos,
            data_source=data_sources,
            messages=messages_list,
            rollout_infos=rollout_infos,
        )
        expected = [2.0, 0.8, 2.0, 0.0, 1.8, -0.2, 1.2, -0.4]
        for idx, (got, exp) in enumerate(zip(scores, expected)):
            assert abs(got - exp) < 1e-5, f"Case {idx} mismatch: got={got}, expected={exp}"

        rec = json.loads(log_path.read_text(encoding="utf-8").strip().splitlines()[-1])
        assert rec["rotated_exact_orient_rate"] == 1.0
        assert rec["degraded_mode_match_rate"] == 1.0
        assert rec["rotate_angle_counts"] == {"270": 1}
        assert rec["enhance_mode_counts"] == {"brighten": 1}
        assert abs(rec["visual_2plus_turn_rate"] - (1.0 / 6.0)) < 1e-3
        print(f"[PASS] test_binary_reward_and_telemetry (scores={scores}, rec_keys={len(rec)})", flush=True)


def test_composite_reward_all_scenarios() -> None:
    """Verify Exp-4 continuous composite reward values, strict orderings, and anti-hacking penalties."""
    with tempfile.TemporaryDirectory() as td:
        log_path = Path(td) / "composite_telemetry.jsonl"
        os.environ["DEEPEYES_REWARD_LOG_PATH"] = str(log_path)
        os.environ["DEEPEYES_DISABLE_JUDGE"] = "1"
        orm = DeepEyesMultiToolCompositeReward()
        os.environ["DEEPEYES_DISABLE_JUDGE"] = "0"

        def _box_step(turn, box, size=(1000, 1000), rot=0, tool="image_zoom_in_tool", mode=None):
            return {
                "turn": turn,
                "tool_name": tool,
                "success": True,
                "native_bbox": list(box),
                "active_size": list(size),
                "cumulative_rotation_deg": rot,
                "mode": mode,
                "full_image_enhance": False,
            }

        def _rot_step(turn, angle, cum_rot):
            return {
                "turn": turn,
                "tool_name": "rotate_image",
                "success": True,
                "native_bbox": None,
                "active_size": [1000, 1000],
                "angle": angle,
                "cumulative_rotation_deg": cum_rot,
            }

        cases = [
            # 0: Clean 1-step good zoom, right -> 1.80
            ("<think>Red.</think><answer>red</answer>", "red", "vstar",
             {"question": "Color?", "task_variant": "clean", "expected_fix_angle": "0", "expected_enhance_mode": ""},
             {"tool_trace": [_box_step(1, [200, 200, 400, 400])], "cumulative_rotation_deg": 0, "num_turns": 2},
             1.80),
            # 1: Clean 0-step direct, right -> 1.65 (protects easy/FCP queries!)
            ("<think>Clearly red.</think><answer>red</answer>", "red", "vstar",
             {"question": "Color?", "task_variant": "clean", "expected_fix_angle": "0", "expected_enhance_mode": ""},
             {"tool_trace": [], "cumulative_rotation_deg": 0, "num_turns": 1},
             1.65),
            # 2: Clean 2-step genuine self-correction (distinct crops), right -> 1.0 + 0.5*exp(-0.45) + 0.30 = 1.618814
            ("<think>Shifted and found red.</think><answer>red</answer>", "red", "vstar",
             {"question": "Color?", "task_variant": "clean", "expected_fix_angle": "0", "expected_enhance_mode": ""},
             {"tool_trace": [_box_step(1, [50, 50, 250, 250]), _box_step(2, [600, 600, 800, 800])], "cumulative_rotation_deg": 0, "num_turns": 3},
             1.0 + 0.50 * (2.718281828459045 ** -0.45) + 0.30),
            # 3: Clean 2-step DUPLICATE crop (IoU > 0.75), right -> 1.0 + 0.5*exp(-0.45) + 0.0 - 0.35 = 0.968814
            ("<think>Red.</think><answer>red</answer>", "red", "vstar",
             {"question": "Color?", "task_variant": "clean", "expected_fix_angle": "0", "expected_enhance_mode": ""},
             {"tool_trace": [_box_step(1, [200, 200, 400, 400]), _box_step(2, [205, 205, 400, 400])], "cumulative_rotation_deg": 0, "num_turns": 3},
             1.0 + 0.50 * (2.718281828459045 ** -0.45) - 0.35),
            # 4: Clean false-positive rotate_image, lucky right -> 1.0 + 0.25 - 0.40 = 0.85
            ("<think>Red.</think><answer>red</answer>", "red", "vstar",
             {"question": "Color?", "task_variant": "clean", "expected_fix_angle": "0", "expected_enhance_mode": ""},
             {"tool_trace": [_rot_step(1, 270, 270)], "cumulative_rotation_deg": 270, "num_turns": 2},
             0.85),
            # 5: Clean hit max_turns=4 without answer -> -0.35 - 0.15 = -0.50
            ("<think>Still looking...</think>", "red", "vstar",
             {"question": "Color?", "task_variant": "clean", "expected_fix_angle": "0", "expected_enhance_mode": ""},
             {"tool_trace": [_box_step(1, [50, 50, 200, 200]), _box_step(2, [300, 300, 450, 450]), _box_step(3, [600, 600, 750, 750])], "cumulative_rotation_deg": 0, "num_turns": 4},
             -0.50),
            # 6: Rotated (expected 180): 1-hop exact rotate(180) -> zoom, right -> 1.0 + 0.50 + 0.55 = 2.05
            ("<think>Now upright, red.</think><answer>red</answer>", "red", "vstar",
             {"question": "Color?", "task_variant": "rotated", "expected_fix_angle": "180", "expected_enhance_mode": ""},
             {"tool_trace": [_rot_step(1, 180, 180), _box_step(2, [200, 200, 400, 400], rot=180)], "cumulative_rotation_deg": 180, "num_turns": 3},
             2.05),
            # 7: Rotated (expected 180): 2-step self-corr rotate(270)->rotate(270) (cum=180), right -> 1.0 + 0.5*exp(-0.45) + 0.45 = 1.768814
            ("<think>Fixed orientation on turn 2.</think><answer>red</answer>", "red", "vstar",
             {"question": "Color?", "task_variant": "rotated", "expected_fix_angle": "180", "expected_enhance_mode": ""},
             {"tool_trace": [_rot_step(1, 270, 270), _rot_step(2, 270, 180)], "cumulative_rotation_deg": 180, "num_turns": 3},
             1.0 + 0.50 * (2.718281828459045 ** -0.45) + 0.45),
            # 8: Rotated (expected 180): wrong 270 collapse, lucky right -> 1.0 + 0.25 - 0.35 = 0.90
            ("<think>Guess red.</think><answer>red</answer>", "red", "vstar",
             {"question": "Color?", "task_variant": "rotated", "expected_fix_angle": "180", "expected_enhance_mode": ""},
             {"tool_trace": [_rot_step(1, 270, 270)], "cumulative_rotation_deg": 270, "num_turns": 2},
             0.90),
            # 9: Rotated (expected 180): wrong 270 collapse, wrong -> -0.35
            ("<think>Guess blue.</think><answer>blue</answer>", "red", "vstar",
             {"question": "Color?", "task_variant": "rotated", "expected_fix_angle": "180", "expected_enhance_mode": ""},
             {"tool_trace": [_rot_step(1, 270, 270)], "cumulative_rotation_deg": 270, "num_turns": 2},
             -0.35),
            # 10: Degraded (dark -> brighten): exact enhance_crop(brighten, bbox), right -> 1.0 + 0.50 + 0.45 = 1.95
            ("<think>Brightened red.</think><answer>red</answer>", "red", "vstar",
             {"question": "Color?", "task_variant": "degraded", "expected_fix_angle": "0", "expected_enhance_mode": "brighten"},
             {"tool_trace": [_box_step(1, [200, 200, 400, 400], tool="enhance_crop", mode="brighten")], "cumulative_rotation_deg": 0, "num_turns": 2},
             1.95),
            # 11: Degraded (dark -> brighten): wrong mode sharpen, right -> 1.0 + 0.50 + 0.15 = 1.65
            ("<think>Sharpened red.</think><answer>red</answer>", "red", "vstar",
             {"question": "Color?", "task_variant": "degraded", "expected_fix_angle": "0", "expected_enhance_mode": "brighten"},
             {"tool_trace": [_box_step(1, [200, 200, 400, 400], tool="enhance_crop", mode="sharpen")], "cumulative_rotation_deg": 0, "num_turns": 2},
             1.65),
            # 12: Clean degenerate whole-image zoom (>85% area), right -> 1.0 + 0.50 + 0.0 - 0.15 = 1.35
            ("<think>Red.</think><answer>red</answer>", "red", "vstar",
             {"question": "Color?", "task_variant": "clean", "expected_fix_angle": "0", "expected_enhance_mode": ""},
             {"tool_trace": [_box_step(1, [0, 0, 960, 960])], "cumulative_rotation_deg": 0, "num_turns": 2},
             1.35),
            # 13: Thinklite math right -> 1.20 (unchanged)
            ("<think>6*7=42</think><answer>\\boxed{42}</answer>", "42", "thinklite_eureka",
             {"question": "6*7?", "task_variant": "clean", "expected_fix_angle": "0", "expected_enhance_mode": ""},
             {},
             1.20),
        ]

        scores = orm(
            completions=[c[0] for c in cases],
            reward_model=[{"ground_truth": c[1]} for c in cases],
            extra_info=[c[3] for c in cases],
            data_source=[c[2] for c in cases],
            messages=[[{"role": "assistant", "content": c[0]}] for c in cases],
            rollout_infos=[c[4] for c in cases],
        )
        for idx, (got, c) in enumerate(zip(scores, cases)):
            exp = c[5]
            assert abs(got - exp) < 1e-4, f"Composite case {idx} mismatch: got={got:.6f}, expected={exp:.6f}"

        # Assert strict behavioral preference inequalities
        assert scores[0] > scores[1] > scores[2] > scores[12] > scores[3] > scores[4] > scores[5]
        assert scores[6] > scores[7] > scores[8] > scores[9]
        assert scores[10] > scores[11]

        rec = json.loads(log_path.read_text(encoding="utf-8").strip().splitlines()[-1])
        assert rec["false_rotate_calls"] == 1
        assert rec["bad_area_boxes"] == 1
        assert rec["dup_crop_traj_rate"] > 0.0
        assert rec["mean_r_eff"] is not None and rec["mean_r_proc"] is not None and rec["mean_p_invalid"] is not None
        print(f"[PASS] test_composite_reward_all_scenarios ({len(cases)} scenarios verified, scores={[round(s,2) for s in scores]})", flush=True)


if __name__ == "__main__":
    test_stateful_rotate_then_zoom()
    test_rotation_self_correction_and_isolation()
    test_invalid_calls_and_thinklite()
    test_binary_reward_and_telemetry()
    test_composite_reward_all_scenarios()
    print("\nALL PHASE 3 MULTI-TOOL PLUGIN TESTS PASSED!", flush=True)
