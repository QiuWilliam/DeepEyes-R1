#!/usr/bin/env python3
"""Unit & integration test suite for src/{eval,tools,verifiers}."""

from __future__ import annotations

import argparse
import sys
import os
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(PROJECT_ROOT))

from src.eval.datasets import count_benchmark_samples, iter_benchmark_samples
from src.eval.metrics import compute_benchmark_metrics
from src.tools.visual_tools import (
    VisualToolExecutor,
    compute_bbox_iou,
    compute_visual_tokens,
    parse_tool_call,
    smart_resize,
)
from src.verifiers.hybrid_verifier import HybridVerifier, extract_answer_tag


def test_datasets() -> None:
    from src.eval.datasets import DEFAULT_EVAL_ROOT
    if not (DEFAULT_EVAL_ROOT / "vstar_bench" / "test_questions.jsonl").exists():
        print(f"[SKIP] Eval datasets not downloaded at {DEFAULT_EVAL_ROOT}; skipping dataset loader check.")
        return
    assert count_benchmark_samples("vstar") == 191
    assert count_benchmark_samples("hr_bench_4k") == 800
    assert count_benchmark_samples("hr_bench_8k") == 800

    # Verify ALL 191 V* Bench rows parse cleanly with valid labels, options, images, and COCO bboxes
    vstar_samples = list(iter_benchmark_samples("vstar"))
    assert len(vstar_samples) == 191
    with_bbox = 0
    for s in vstar_samples:
        assert s.question, f"Empty question: {s.sample_id}"
        assert s.options, f"Empty options: {s.sample_id}"
        assert s.answer_letter in s.options, f"Label {s.answer_letter} not in {s.options} for {s.sample_id}"
        if s.gt_bboxes:
            with_bbox += 1
            for b in s.gt_bboxes:
                assert b[2] > b[0] and b[3] > b[1], f"Invalid converted xyxy bbox {b} in {s.sample_id}"
    img0 = vstar_samples[0].load_image()
    assert img0.width > 0 and img0.height > 0
    print(f"[PASS] V* Bench loader: 191/191 valid ({with_bbox} with GT bboxes), sample0={img0.size}")

    # Verify HR-Bench 4K and 8K streaming decode
    for split in ("hr_bench_4k", "hr_bench_8k"):
        samples = list(iter_benchmark_samples(split, limit=3))
        assert len(samples) == 3
        for s in samples:
            assert s.answer_letter in s.options
            im = s.load_image()
            assert im.width >= 1000 and im.height >= 1000
        print(f"[PASS] {split} loader: streamed 3 samples OK, sample0={samples[0].load_image().size}")


def test_tools_and_coords() -> None:
    # Simulate an 8K image (4992 x 7680) downscaled by smart_resize
    ori_w, ori_h = 4992, 7680
    in_h, in_w = smart_resize(ori_h, ori_w)
    assert in_h % 28 == 0 and in_w % 28 == 0
    assert in_h * in_w <= 16384 * 28 * 28
    assert compute_visual_tokens(in_w, in_h) == (in_w // 28) * (in_h // 28)

    # Create synthetic image & test back-projection from input space -> native space
    img = Image.new("RGB", (ori_w, ori_h), color=(40, 80, 120))
    exe = VisualToolExecutor(
        ori_image=img,
        input_size=(in_w, in_h),
        allowed_tools=["image_zoom_in_tool", "rotate_image", "enhance_crop", "draw_grid"],
    )
    # Request exact center half in input coordinates -> should map back to exact center half of native 4992x7680
    res = exe.execute(
        {
            "name": "image_zoom_in_tool",
            "arguments": {"bbox_2d": [in_w * 0.25, in_h * 0.25, in_w * 0.75, in_h * 0.75]},
        }
    )
    assert res.success and res.image is not None and res.native_bbox is not None
    expected_native = [ori_w * 0.25, ori_h * 0.25, ori_w * 0.75, ori_h * 0.75]
    iou = compute_bbox_iou(res.native_bbox, expected_native)
    assert iou > 0.99, f"Expected near-1.0 back-projection IoU, got {iou}"

    # Invalid box rejection
    bad = exe.execute({"name": "image_zoom_in_tool", "arguments": {"bbox_2d": [500, 500, 100, 100]}})
    assert not bad.success

    # Multi-tool smoke check (rotate, enhance, grid)
    assert exe.execute({"name": "rotate_image", "arguments": {"angle": 90}}).success
    assert exe.execute({"name": "enhance_crop", "arguments": {"bbox_2d": [10, 10, 200, 200], "mode": "clahe"}}).success
    assert exe.execute({"name": "draw_grid", "arguments": {"grid_size": 4}}).success

    # Safe tool call parsing (valid, stop-truncated without </tool_call>, broken)
    c1 = parse_tool_call('<think>x</think><tool_call>{"name": "image_zoom_in_tool", "arguments": {"bbox_2d": [1,2,3,4]}}</tool_call>')
    assert c1 and c1["name"] == "image_zoom_in_tool"
    c2 = parse_tool_call('<think>x</think><tool_call>{"name": "image_zoom_in_tool", "arguments": {"bbox_2d": [1,2,3,4]}}')
    assert c2 and c2["arguments"]["bbox_2d"] == [1, 2, 3, 4]
    assert parse_tool_call("no tool call here") is None
    print(f"[PASS] VisualToolExecutor & 8K coord back-projection (IoU={iou:.4f}) & multi-tool smoke checks")


def test_verifier(test_live_judge: bool = False) -> None:
    assert extract_answer_tag("<think>foo</think><answer> B </answer>") == "B"

    ver = HybridVerifier(enable_llm_judge=test_live_judge)
    choices = {"A": "rubber", "B": "cotton", "C": "kevlar", "D": "leather"}

    # Tier-1 MCQ checks — specifically verifying the official HR-Bench substring bug is FIXED!
    r1 = ver.verify_mcq("A", "A", choices, "What is the material?")
    assert r1.score == 1.0 and r1.tier == "rule"

    r2 = ver.verify_mcq("Answer: B", "A", choices, "What is the material?")
    assert r2.score == 0.0 and r2.tier == "rule", f"Bug! 'Answer: B' must NOT match A! got {r2}"

    r3 = ver.verify_mcq("(C)", "C", choices, "What is the material?")
    assert r3.score == 1.0 and r3.tier == "rule"

    r4 = ver.verify_mcq("\\boxed{D}", "D", choices, "What is the material?")
    assert r4.score == 1.0 and r4.tier == "rule"

    r5 = ver.verify_mcq("rubber", "A", choices, "What is the material?")
    assert r5.score == 1.0 and r5.tier == "rule"

    # Math verify Tier 1
    m1 = ver.verify_math("\\boxed{\\frac{2}{4}}", "0.5", "Compute 2/4.")
    assert m1.score == 1.0 and m1.tier == "math_verify"

    print("[PASS] HybridVerifier Tier-1 rules & math_verify (substring false-positive fixed)")

    if test_live_judge:
        j1 = ver.verify_mcq(
            "Looking closely at the zoomed image, the glove is clearly made of rubber.",
            "A",
            choices,
            "What is the material of the glove?",
        )
        assert j1.score == 1.0 and j1.tier == "llm_judge", f"Expected live judge 1.0, got {j1}"

        j2 = ver.verify_mcq(
            "Looking closely at the zoomed image, the glove appears to be made of leather.",
            "A",
            choices,
            "What is the material of the glove?",
        )
        assert j2.score == 0.0 and j2.tier == "llm_judge", f"Expected live judge 0.0, got {j2}"
        print(f"[PASS] HybridVerifier Tier-2 live 72B Judge: pos={j1}, neg={j2}")


def test_metrics() -> None:
    direct = [
        {"sample_id": "1", "category": "direct_attributes", "acc": 1.0, "num_tool_calls": 0, "visual_tokens": 500, "judge_tier": "rule", "status": "success"},
        {"sample_id": "2", "category": "relative_position", "acc": 0.0, "num_tool_calls": 0, "visual_tokens": 500, "judge_tier": "rule", "status": "success"},
    ]
    agent = [
        {
            "sample_id": "1", "category": "direct_attributes", "acc": 0.0,
            "num_tool_calls": 2, "num_valid_tool_calls": 2, "num_invalid_tool_calls": 0,
            "tools_used": ["image_zoom_in_tool", "image_zoom_in_tool"], "visual_tokens": 1200,
            "turn_ious": [0.75, 0.12], "max_iou": 0.75, "first_iou": 0.75, "last_iou": 0.12,
            "latency_s": 1.5, "judge_tier": "rule", "status": "success",
        },
        {
            "sample_id": "2", "category": "relative_position", "acc": 1.0,
            "num_tool_calls": 1, "num_valid_tool_calls": 1, "num_invalid_tool_calls": 0,
            "tools_used": ["image_zoom_in_tool"], "visual_tokens": 800,
            "turn_ious": [0.65], "max_iou": 0.65, "first_iou": 0.65, "last_iou": 0.65,
            "latency_s": 1.0, "judge_tier": "llm_judge", "status": "success",
        },
    ]
    m = compute_benchmark_metrics(agent, direct_baseline_records=direct)
    assert m["overall_acc"] == 50.0
    assert m["grounding"]["iou_drop_drift_count"] == 1
    assert m["direct_comparison"]["tool_induced_regression_count"] == 1
    assert m["direct_comparison"]["tool_gain_count"] == 1
    print("[PASS] Metrics & Grounding Drift calculation verified")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live-judge", action="store_true", help="Also test live 72B Judge at 127.0.0.1:18901")
    args = parser.parse_args()

    test_datasets()
    test_tools_and_coords()
    test_verifier(test_live_judge=args.live_judge)
    test_metrics()
    print("\nALL EVAL FRAMEWORK TESTS PASSED!")


if __name__ == "__main__":
    main()
