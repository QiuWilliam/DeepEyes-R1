#!/usr/bin/env python3
"""Comprehensive integrity check for all models, training datasets, and eval benchmarks."""

import base64
import io
import json
from collections import Counter
import os
from pathlib import Path

import pyarrow.parquet as pq
import safetensors
from PIL import Image
from transformers import AutoConfig, AutoProcessor

ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[2]))


def check_models() -> bool:
    print("=" * 70)
    print(f"1. MODELS CHECK ({ROOT / 'models'})")
    print("=" * 70)
    ok = True
    expected_models = [
        "Qwen2.5-VL-7B-Instruct",
        "Qwen2.5-VL-3B-Instruct",
        "DeepEyes-7B",
    ]
    for name in expected_models:
        mdir = ROOT / "models" / name
        if not mdir.exists():
            print(f"[MISSING] {mdir}")
            ok = False
            continue

        incomplete = list(mdir.rglob("*.incomplete"))
        if incomplete:
            print(f"[FAIL] {name}: found incomplete files: {incomplete}")
            ok = False
            continue

        idx_path = mdir / "model.safetensors.index.json"
        if not idx_path.exists():
            print(f"[FAIL] {name}: missing model.safetensors.index.json")
            ok = False
            continue

        weight_map = json.loads(idx_path.read_text())["weight_map"]
        shards = sorted(set(weight_map.values()))
        missing_shards = [s for s in shards if not (mdir / s).exists()]
        if missing_shards:
            print(f"[FAIL] {name}: missing shards: {missing_shards}")
            ok = False
            continue

        actual_keys = set()
        total_bytes = 0
        for s in shards:
            sp = mdir / s
            total_bytes += sp.stat().st_size
            with safetensors.safe_open(sp, framework="pt", device="cpu") as f:
                actual_keys.update(f.keys())

        expected_keys = set(weight_map.keys())
        missing_keys = expected_keys - actual_keys
        if missing_keys:
            print(f"[FAIL] {name}: {len(missing_keys)} tensor keys missing from shards!")
            ok = False
            continue

        cfg = AutoConfig.from_pretrained(mdir, local_files_only=True)
        proc = AutoProcessor.from_pretrained(mdir, local_files_only=True)
        print(
            f"[OK] {name:<24} | {len(shards)} shards | {len(actual_keys)}/{len(expected_keys)} tensors | "
            f"{total_bytes / 1024**3:.2f} GiB | arch={cfg.architectures[0]} | vocab={len(proc.tokenizer)}"
        )
    return ok


def _try_decode_image(obj) -> tuple[int, int] | None:
    try:
        if isinstance(obj, dict) and "bytes" in obj and obj["bytes"]:
            img = Image.open(io.BytesIO(obj["bytes"]))
            return img.size
        if isinstance(obj, bytes):
            img = Image.open(io.BytesIO(obj))
            return img.size
        if isinstance(obj, str):
            raw = base64.b64decode(obj.split(",", 1)[-1])
            img = Image.open(io.BytesIO(raw))
            return img.size
    except Exception:
        return None
    return None


def check_train_datasets() -> bool:
    print("\n" + "=" * 70)
    print(f"2. TRAINING DATASET CHECK ({ROOT / 'data/train/DeepEyes-Datasets-47k'})")
    print("=" * 70)
    ok = True
    tdir = ROOT / "data" / "train" / "DeepEyes-Datasets-47k"
    if not tdir.exists():
        print(f"[MISSING] {tdir}")
        return False

    incomplete = list(tdir.rglob("*.incomplete"))
    if incomplete:
        print(f"[FAIL] Incomplete files found: {incomplete}")
        ok = False

    parquets = sorted(tdir.rglob("*.parquet"))
    if not parquets:
        print(f"[FAIL] No parquet files found in {tdir}")
        return False

    total_rows = 0
    total_size = 0
    for p in parquets:
        pf = pq.ParquetFile(p)
        nrows = pf.metadata.num_rows
        fsize = p.stat().st_size
        total_rows += nrows
        total_size += fsize
        cols = pf.schema_arrow.names

        # Read lightweight columns + first row to verify schema & image decode
        ds_counts = {}
        if "data_source" in cols:
            tbl = pq.read_table(p, columns=["data_source"])
            ds_counts = dict(Counter(tbl.column("data_source").to_pylist()))

        first_batch = next(pf.iter_batches(batch_size=2))
        sample_row = first_batch.to_pylist()[0]
        img_status = "no-images-col"
        if "images" in sample_row and sample_row["images"]:
            first_img = sample_row["images"][0]
            sz = _try_decode_image(first_img)
            img_status = f"decoded OK ({sz[0]}x{sz[1]})" if sz else "DECODE FAILED!"
            if not sz:
                ok = False

        print(f"[OK] {p.relative_to(tdir)} | {nrows:,} rows | {fsize / 1024**3:.2f} GiB")
        print(f"     columns: {cols}")
        print(f"     data_source: {ds_counts} | sample image: {img_status}")
        if "reward_model" in sample_row:
            print(f"     sample reward_model: {str(sample_row['reward_model'])[:120]}")
        if "env_name" in sample_row:
            print(f"     sample env_name: {sample_row['env_name']}")

    print(f"--> Total training rows: {total_rows:,} | Total parquet size: {total_size / 1024**3:.2f} GiB")
    return ok


def check_eval_datasets() -> bool:
    print("\n" + "=" * 70)
    print(f"3. EVAL DATASETS CHECK ({ROOT / 'data/eval'})")
    print("=" * 70)
    ok = True

    # V* Bench
    vdir = ROOT / "data" / "eval" / "vstar_bench"
    vq = vdir / "test_questions.jsonl"
    if not vq.exists():
        print(f"[MISSING] {vq}")
        ok = False
    else:
        rows = [json.loads(line) for line in vq.read_text().splitlines() if line.strip()]
        cats = Counter(r.get("category", "unknown") for r in rows)
        missing_imgs = []
        broken_imgs = []
        for idx, r in enumerate(rows):
            img_rel = r.get("image")
            img_path = vdir / img_rel if img_rel else None
            if not img_path or not img_path.exists():
                missing_imgs.append(img_rel)
            elif idx < 5:
                try:
                    with Image.open(img_path) as im:
                        im.verify()
                except Exception:
                    broken_imgs.append(img_rel)
        if missing_imgs or broken_imgs:
            print(f"[FAIL] vstar_bench: missing={len(missing_imgs)}, broken={len(broken_imgs)}")
            ok = False
        else:
            print(f"[OK] vstar_bench | {len(rows)} questions | categories={dict(cats)} | all {len(rows)} images present")

    # HR-Bench
    hdir = ROOT / "data" / "eval" / "HR-Bench"
    for split in ["hr_bench_4k.parquet", "hr_bench_8k.parquet"]:
        hp = hdir / split
        if not hp.exists():
            print(f"[MISSING] {hp}")
            ok = False
            continue
        pf = pq.ParquetFile(hp)
        nrows = pf.metadata.num_rows
        cols = pf.schema_arrow.names
        sample = next(pf.iter_batches(batch_size=1)).to_pylist()[0]
        img_sz = _try_decode_image(sample.get("image")) if "image" in sample else None
        img_msg = f"decoded OK ({img_sz[0]}x{img_sz[1]})" if img_sz else "DECODE FAILED!"
        if not img_sz:
            ok = False
        print(
            f"[OK] HR-Bench/{split:<20} | {nrows} rows | {hp.stat().st_size / 1024**3:.2f} GiB | "
            f"cols={cols} | sample image: {img_msg}"
        )

    return ok


def main() -> None:
    m_ok = check_models()
    t_ok = check_train_datasets()
    e_ok = check_eval_datasets()
    print("\n" + "=" * 70)
    print(f"SUMMARY: models={'PASS' if m_ok else 'FAIL'} | train={'PASS' if t_ok else 'FAIL'} | eval={'PASS' if e_ok else 'FAIL'}")
    print("=" * 70)
    if not (m_ok and t_ok and e_ok):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
