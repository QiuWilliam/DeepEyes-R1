#!/usr/bin/env python3
"""Verify Phase 2 SFT dataset integrity + ms-swift multi-turn assistant-only loss masking."""

from __future__ import annotations

import json
import sys
from collections import Counter
import os
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(PROJECT_ROOT))

from swift.dataset import load_dataset
from swift.template import get_template
from swift.model import get_processor


def main() -> None:
    sft_dir = PROJECT_ROOT / "data/train/sft_phase2"
    train_path = sft_dir / "sft_train.jsonl"
    val_path = sft_dir / "sft_val.jsonl"
    manifest = json.loads((sft_dir / "manifest.json").read_text(encoding="utf-8"))
    print("Manifest:", json.dumps(manifest, indent=2, ensure_ascii=False))

    # 1. Verify ms-swift load_dataset parses all rows cleanly
    train_ds, _ = load_dataset([str(train_path)], split_dataset_ratio=0.0)
    val_ds, _ = load_dataset([str(val_path)], split_dataset_ratio=0.0)
    print(f"[PASS] ms-swift load_dataset: train={len(train_ds)}, val={len(val_ds)}")

    # 2. Verify assistant-only loss masking across 1-turn, 2-turn, and 3-turn multi-image samples!
    processor = get_processor(str(Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2])) / "models/Qwen2.5-VL-7B-Instruct"))
    tokenizer = processor.tokenizer
    template = get_template(
        processor,
        max_length=8192,
        max_pixels=1605632,
        loss_scale="default",
    )
    template.set_mode("train")

    checked = Counter()
    max_seq = 0
    for i in range(min(300, len(train_ds))):
        row = train_ds[i]
        n_imgs = len(row["images"])
        if checked[n_imgs] >= 5 and len(checked) >= 3:
            continue
        enc = template.encode(row)
        ids = enc["input_ids"]
        labels = enc["labels"]
        assert len(ids) == len(labels)
        max_seq = max(max_seq, len(ids))

        # Check ALL image_pad tokens are masked (-100) AND assistant tokens are unmasked!
        img_pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
        img_pad_positions = [j for j, tid in enumerate(ids) if tid == img_pad_id]
        assert len(img_pad_positions) > 0, f"Row {i} has 0 <|image_pad|> tokens!"
        unmasked_img = [j for j in img_pad_positions if labels[j] != -100]
        assert not unmasked_img, f"CRITICAL BUG: {len(unmasked_img)} image tokens unmasked in row {i}!"

        n_asst_tokens = sum(1 for lb in labels if lb != -100)
        assert n_asst_tokens > 20, f"Row {i} has too few unmasked assistant tokens: {n_asst_tokens}"

        # Decode unmasked segments to confirm ONLY assistant text is trained on
        unmasked_ids = [tid for tid, lb in zip(ids, labels) if lb != -100]
        dec_unmasked = tokenizer.decode(unmasked_ids, skip_special_tokens=False)
        assert "<tool_response>" not in dec_unmasked, f"BUG: <tool_response> unmasked in row {i}!"
        assert "<think>" in dec_unmasked and "<answer>" in dec_unmasked, f"Missing tags in unmasked row {i}"
        checked[n_imgs] += 1

    print(f"[PASS] Multi-turn assistant-only loss masking verified across image counts {dict(checked)} (max_seq_len={max_seq})")
    print("ALL PHASE 2 SFT DATASET CHECKS PASSED!")


if __name__ == "__main__":
    main()
