#!/usr/bin/env python3
"""Download and tokenize ungated multi-domain datasets (Wikipedia EN + FineMath-4plus)
into strictly disjoint uint32 numpy memmap bins for InfiCoScale training.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer


def _download_or_reuse(repo_id: str, filename: str, raw_dir: Path) -> Path:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    local_root = raw_dir / repo_id.replace("/", "__")
    local_path = local_root / filename
    if local_path.exists() and local_path.stat().st_size > 1_000_000:
        print(f"[REUSE] {local_path} ({local_path.stat().st_size / 1e6:.1f} MB)", flush=True)
        return local_path
    raw_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"Downloading {repo_id} :: {filename} via {os.environ['HF_ENDPOINT']}...", flush=True)
    path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        local_dir=str(local_root),
    )
    dt = time.perf_counter() - t0
    sz_mb = Path(path).stat().st_size / 1e6
    print(f"Downloaded {path} ({sz_mb:.1f} MB) in {dt:.1f}s", flush=True)
    return Path(path)


def _iter_parquet_texts(parquet_paths: list[Path], text_col: str = "text", batch_size: int = 512):
    for p in parquet_paths:
        pf = pq.ParquetFile(p)
        cols = pf.schema_arrow.names
        col_name = text_col if text_col in cols else cols[0]
        print(f"Reading {p.name} (rows={pf.metadata.num_rows:,}, col={col_name!r})", flush=True)
        for rg_idx in range(pf.num_row_groups):
            table = pf.read_row_group(rg_idx, columns=[col_name])
            col = table.column(col_name).to_pylist()
            buf: list[str] = []
            for s in col:
                if s and isinstance(s, str):
                    s = s.strip()
                    if len(s) >= 40:
                        buf.append(s)
                        if len(buf) >= batch_size:
                            yield buf
                            buf = []
            if buf:
                yield buf


def _tokenize_domain(
    name: str,
    repo_id: str,
    shards: list[str],
    train_target: int,
    val_target: int,
    out_dir: Path,
    raw_dir: Path,
    tokenizer,
    eos_id: int,
    vocab_size: int,
    text_col: str = "text",
    batch_size: int = 512,
) -> None:
    if (out_dir / "meta.json").exists() and (out_dir / "train.bin").exists() and (out_dir / "val.bin").exists():
        meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
        if (
            meta.get("dtype") == "uint32"
            and meta.get("train_tokens") == train_target
            and meta.get("val_tokens") == val_target
            and (out_dir / "train.bin").stat().st_size == train_target * 4
            and (out_dir / "val.bin").stat().st_size == val_target * 4
        ):
            print(f"[SKIP] {name}: {out_dir} already complete.", flush=True)
            return

    out_dir.mkdir(parents=True, exist_ok=True)
    train_bin = out_dir / "train.bin"
    val_bin = out_dir / "val.bin"

    # Download first shard; download additional shards only if needed
    downloaded: list[Path] = [_download_or_reuse(repo_id, shards[0], raw_dir)]
    used_shards: list[str] = [shards[0]]

    train_mm = np.memmap(train_bin, dtype=np.uint32, mode="w+", shape=(train_target,))
    val_mm = np.memmap(val_bin, dtype=np.uint32, mode="w+", shape=(val_target,))

    t0 = time.perf_counter()
    train_pos = 0
    val_pos = 0
    train_docs = 0
    val_docs = 0
    last_log = 0

    def _consume_path(p: Path) -> None:
        nonlocal train_pos, val_pos, train_docs, val_docs, last_log
        for batch in _iter_parquet_texts([p], text_col=text_col, batch_size=batch_size):
            if train_pos >= train_target and val_pos >= val_target:
                return
            enc = tokenizer(batch, add_special_tokens=False, return_attention_mask=False, return_token_type_ids=False)
            for ids in enc["input_ids"]:
                if not ids:
                    continue
                arr = ids + [eos_id]
                if train_pos < train_target:
                    rem = train_target - train_pos
                    if len(arr) <= rem:
                        train_mm[train_pos : train_pos + len(arr)] = np.asarray(arr, dtype=np.uint32)
                        train_pos += len(arr)
                    else:
                        train_mm[train_pos:train_target] = np.asarray(arr[:rem], dtype=np.uint32)
                        train_pos = train_target
                    train_docs += 1
                    if train_pos - last_log >= 5_000_000 or train_pos == train_target:
                        last_log = train_pos
                        dt = time.perf_counter() - t0
                        print(
                            f"  [{name} train] {train_pos:>10,}/{train_target:,} "
                            f"({train_docs:,} docs, {train_pos / max(dt, 1e-6) / 1e3:.1f} ktok/s)",
                            flush=True,
                        )
                elif val_pos < val_target:
                    rem = val_target - val_pos
                    if len(arr) <= rem:
                        val_mm[val_pos : val_pos + len(arr)] = np.asarray(arr, dtype=np.uint32)
                        val_pos += len(arr)
                    else:
                        val_mm[val_pos:val_target] = np.asarray(arr[:rem], dtype=np.uint32)
                        val_pos = val_target
                    val_docs += 1
                else:
                    return

    _consume_path(downloaded[0])
    shard_idx = 1
    while (train_pos < train_target or val_pos < val_target) and shard_idx < len(shards):
        p = _download_or_reuse(repo_id, shards[shard_idx], raw_dir)
        used_shards.append(shards[shard_idx])
        _consume_path(p)
        shard_idx += 1

    train_mm.flush()
    val_mm.flush()
    del train_mm, val_mm

    if train_pos < train_target or val_pos < val_target:
        raise RuntimeError(
            f"[{name}] Insufficient tokens: train={train_pos:,}/{train_target:,}, val={val_pos:,}/{val_target:,}"
        )

    dt = time.perf_counter() - t0
    meta = {
        "dataset": name,
        "repo_id": repo_id,
        "shards": used_shards,
        "split": "disjoint_sequential_docs",
        "dtype": "uint32",
        "vocab_size": vocab_size,
        "eos_token_id": eos_id,
        "train_tokens": int(train_pos),
        "val_tokens": int(val_pos),
        "train_docs": int(train_docs),
        "val_docs": int(val_docs),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[{name}] DONE in {dt:.1f}s -> {out_dir}", flush=True)
    for split in ("train", "val"):
        mm = np.memmap(out_dir / f"{split}.bin", dtype=np.uint32, mode="r")
        print(f"  Sample {name} {split}[:64]: {tokenizer.decode(mm[:64].tolist(), skip_special_tokens=False)[:180]!r}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", type=str, default="/workspace/infix-v1-train/data/raw")
    p.add_argument("--data-root", type=str, default="/workspace/infix-v1-train/data")
    p.add_argument("--tokenizer-dir", type=str, default="/workspace/infix-v1-base-meta")
    p.add_argument("--batch-size", type=int, default=512)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    data_root = Path(args.data_root)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    eos_id = int(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 1)
    vocab_size = int(len(tokenizer))
    print(f"Loaded tokenizer from {args.tokenizer_dir} (vocab={vocab_size}, eos_id={eos_id})", flush=True)

    _tokenize_domain(
        name="wikipedia-en",
        repo_id="wikimedia/wikipedia",
        shards=[
            "20231101.en/train-00000-of-00041.parquet",
            "20231101.en/train-00001-of-00041.parquet",
        ],
        train_target=40_000_000,
        val_target=2_097_152,
        out_dir=data_root / "wikipedia-en-40m",
        raw_dir=raw_dir,
        tokenizer=tokenizer,
        eos_id=eos_id,
        vocab_size=vocab_size,
        text_col="text",
        batch_size=args.batch_size,
    )

    _tokenize_domain(
        name="finemath-4plus",
        repo_id="HuggingFaceTB/finemath",
        shards=[
            "finemath-4plus/train-00000-of-00064.parquet",
            "finemath-4plus/train-00001-of-00064.parquet",
        ],
        train_target=35_000_000,
        val_target=2_097_152,
        out_dir=data_root / "finemath-4plus-35m",
        raw_dir=raw_dir,
        tokenizer=tokenizer,
        eos_id=eos_id,
        vocab_size=vocab_size,
        text_col="text",
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
