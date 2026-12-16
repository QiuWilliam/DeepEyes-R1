"""Unified benchmark dataset loaders for Route A evaluation (V* Bench, HR-Bench 4K/8K, HR-OCR-Rot, LowLight-Blur)."""

from __future__ import annotations

import base64
import io
import json
import re
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional

import pyarrow.parquet as pq
from PIL import Image


DEFAULT_EVAL_ROOT = Path(os.environ.get("DATA_ROOT", Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2])) / "data")) / "eval"


@dataclass
class EvalSample:
    sample_id: str
    benchmark: str
    category: str
    question: str
    options: Dict[str, str]
    answer_letter: str
    answer_text: str
    load_image: Callable[[], Image.Image]
    gt_bboxes: List[List[float]] = field(default_factory=list)  # [[x1, y1, x2, y2], ...] in native image coords
    meta: Dict[str, object] = field(default_factory=dict)


def _decode_b64_pil(b64_str: str) -> Image.Image:
    raw = base64.b64decode(b64_str)
    img = Image.open(io.BytesIO(raw))
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def _open_path_pil(path: Path) -> Image.Image:
    with Image.open(path) as img:
        return img.convert("RGB")


def _parse_vstar_jsonl_text(text: str) -> tuple[str, Dict[str, str]]:
    """Parse V* Bench test_questions.jsonl `text` into (question, {'A': ..., 'B': ...})."""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    q_lines: List[str] = []
    options: Dict[str, str] = {}
    for ln in lines:
        if ln.lower().startswith("answer with the option"):
            continue
        m = re.match(r"^\(([A-F])\)\s*(.+)$", ln)
        if m:
            options[m.group(1).upper()] = m.group(2).strip()
        elif not options:
            q_lines.append(ln)
    return " ".join(q_lines).strip(), options


def _coco_xywh_to_xyxy(box: List[float]) -> List[float]:
    x, y, w, h = [float(v) for v in box]
    return [x, y, x + w, y + h]


def count_benchmark_samples(benchmark: str, eval_root: Path = DEFAULT_EVAL_ROOT) -> int:
    if benchmark == "vstar":
        jsonl_path = eval_root / "vstar_bench" / "test_questions.jsonl"
        return sum(1 for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip())
    if benchmark in ("hr_bench_4k", "hr_bench_8k"):
        pq_path = eval_root / "HR-Bench" / f"{benchmark}.parquet"
        return pq.ParquetFile(pq_path).metadata.num_rows
    if benchmark in ("hr_ocr_rot", "lowlight_blur"):
        jsonl_path = eval_root / benchmark / "questions.jsonl"
        return sum(1 for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip())
    raise ValueError(f"Unsupported benchmark: {benchmark!r}")


def iter_vstar_samples(eval_root: Path = DEFAULT_EVAL_ROOT, limit: Optional[int] = None) -> Iterator[EvalSample]:
    """Yield V* Bench samples using balanced test_questions.jsonl + COCO gt bboxes from per-image JSON."""
    vstar_dir = eval_root / "vstar_bench"
    jsonl_path = vstar_dir / "test_questions.jsonl"
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Missing V* Bench questions file: {jsonl_path}")

    yielded = 0
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line_idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            img_rel = row["image"]
            img_path = vstar_dir / img_rel
            question, options = _parse_vstar_jsonl_text(row["text"])
            answer_letter = str(row["label"]).strip().upper()
            answer_text = options.get(answer_letter, "")

            # Attach COCO ground-truth bbox(es) [x, y, w, h] -> [x1, y1, x2, y2] for Grounding IoU evaluation
            gt_bboxes: List[List[float]] = []
            target_objects: List[str] = []
            anno_path = img_path.with_suffix(".json")
            if anno_path.exists():
                anno = json.loads(anno_path.read_text(encoding="utf-8"))
                raw_boxes = anno.get("bbox") or []
                for b in raw_boxes:
                    if isinstance(b, (list, tuple)) and len(b) == 4:
                        gt_bboxes.append(_coco_xywh_to_xyxy(list(b)))
                target_objects = anno.get("target_object") or []

            qid = str(row.get("question_id", line_idx))
            yield EvalSample(
                sample_id=f"vstar_{qid}",
                benchmark="vstar",
                category=str(row.get("category", "unknown")),
                question=question,
                options=options,
                answer_letter=answer_letter,
                answer_text=answer_text,
                load_image=lambda p=img_path: _open_path_pil(p),
                gt_bboxes=gt_bboxes,
                meta={"image": img_rel, "target_object": target_objects},
            )
            yielded += 1
            if limit is not None and yielded >= limit:
                break


def iter_hrbench_samples(
    split: str,
    eval_root: Path = DEFAULT_EVAL_ROOT,
    limit: Optional[int] = None,
    batch_size: int = 16,
) -> Iterator[EvalSample]:
    """Stream HR-Bench 4K or 8K samples directly from parquet with low peak memory."""
    if split not in ("hr_bench_4k", "hr_bench_8k"):
        raise ValueError(f"Expected 'hr_bench_4k' or 'hr_bench_8k', got {split!r}")
    pq_path = eval_root / "HR-Bench" / f"{split}.parquet"
    if not pq_path.exists():
        raise FileNotFoundError(f"Missing HR-Bench parquet: {pq_path}")

    pf = pq.ParquetFile(pq_path)
    yielded = 0
    for batch in pf.iter_batches(batch_size=batch_size):
        for row in batch.to_pylist():
            options = {
                "A": str(row["A"]).strip(),
                "B": str(row["B"]).strip(),
                "C": str(row["C"]).strip(),
                "D": str(row["D"]).strip(),
            }
            answer_letter = str(row["answer"]).strip().upper()
            answer_text = options.get(answer_letter, "")
            b64_img = row["image"]
            idx = row["index"]
            yield EvalSample(
                sample_id=f"{split}_{idx}",
                benchmark=split,
                category=str(row.get("category", "unknown")),
                question=str(row["question"]).strip(),
                options=options,
                answer_letter=answer_letter,
                answer_text=answer_text,
                load_image=lambda s=b64_img: _decode_b64_pil(s),
                gt_bboxes=[],
                meta={"index": idx, "cycle_category": row.get("cycle_category")},
            )
            yielded += 1
            if limit is not None and yielded >= limit:
                return


def iter_custom_jsonl_samples(
    benchmark: str,
    eval_root: Path = DEFAULT_EVAL_ROOT,
    limit: Optional[int] = None,
) -> Iterator[EvalSample]:
    """Yield samples from custom standardized JSONL benchmarks (`hr_ocr_rot`, `lowlight_blur`)."""
    bench_dir = eval_root / benchmark
    jsonl_path = bench_dir / "questions.jsonl"
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Missing {benchmark} questions file: {jsonl_path}")

    yielded = 0
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            img_path = bench_dir / row["image"]
            yield EvalSample(
                sample_id=str(row["sample_id"]),
                benchmark=benchmark,
                category=str(row.get("category", "unknown")),
                question=str(row["question"]).strip(),
                options={str(k).upper(): str(v).strip() for k, v in (row.get("options") or {}).items()},
                answer_letter=str(row["answer_letter"]).strip().upper(),
                answer_text=str(row.get("answer_text", "")).strip(),
                load_image=lambda p=img_path: _open_path_pil(p),
                gt_bboxes=[list(map(float, b)) for b in (row.get("gt_bboxes") or [])],
                meta=dict(row.get("meta") or {}),
            )
            yielded += 1
            if limit is not None and yielded >= limit:
                break


def iter_benchmark_samples(
    benchmark: str,
    eval_root: Path = DEFAULT_EVAL_ROOT,
    limit: Optional[int] = None,
) -> Iterator[EvalSample]:
    if benchmark == "vstar":
        return iter_vstar_samples(eval_root=eval_root, limit=limit)
    if benchmark in ("hr_bench_4k", "hr_bench_8k"):
        return iter_hrbench_samples(split=benchmark, eval_root=eval_root, limit=limit)
    if benchmark in ("hr_ocr_rot", "lowlight_blur"):
        return iter_custom_jsonl_samples(benchmark=benchmark, eval_root=eval_root, limit=limit)
    raise ValueError(f"Unsupported benchmark: {benchmark!r}")
