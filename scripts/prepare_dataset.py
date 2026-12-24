#!/usr/bin/env python3
"""Download and tokenize a real pretraining dataset into uint32 numpy memmap bins.

IMPORTANT: InfiX-V1 has vocab_size=129280 (> 65535), so tokens MUST be stored as uint32.
Supports:
  - fineweb-edu: HuggingFaceFW/fineweb-edu sample/10BT/000_00000.parquet (strictly disjoint docs)
  - wikitext-103: Salesforce/wikitext wikitext-103-raw-v1 train + validation parquets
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["fineweb-edu", "wikitext-103"], default="fineweb-edu")
    p.add_argument("--train-tokens", type=int, default=35_000_000)
    p.add_argument("--val-tokens", type=int, default=1_048_576)
    p.add_argument("--out-dir", type=str, default="/workspace/infix-v1-train/data/fineweb-edu")
    p.add_argument("--raw-dir", type=str, default="/workspace/infix-v1-train/data/raw")
    p.add_argument("--tokenizer-dir", type=str, default="/workspace/infix-v1-base-meta")
    p.add_argument("--batch-size", type=int, default=512)
    return p.parse_args()


def _download_file(repo_id: str, filename: str, raw_dir: Path) -> Path:
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    raw_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"Downloading {repo_id} :: {filename} via {os.environ['HF_ENDPOINT']}...", flush=True)
    path = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        local_dir=str(raw_dir / repo_id.replace("/", "__")),
    )
    dt = time.perf_counter() - t0
    sz_mb = Path(path).stat().st_size / 1e6
    print(f"Downloaded {path} ({sz_mb:.1f} MB) in {dt:.1f}s", flush=True)
    return Path(path)


def _iter_parquet_texts(parquet_path: Path, text_col: str = "text", batch_size: int = 512):
    pf = pq.ParquetFile(parquet_path)
    for rg_idx in range(pf.num_row_groups):
        table = pf.read_row_group(rg_idx, columns=[text_col])
        col = table.column(text_col).to_pylist()
        buf: list[str] = []
        for s in col:
            if s and isinstance(s, str):
                s = s.strip()
                if len(s) >= 20:
                    buf.append(s)
                    if len(buf) >= batch_size:
                        yield buf
                        buf = []
        if buf:
            yield buf


def _tokenize_into_bins(
    tokenizer,
    train_texts_iter,
    val_texts_iter,
    train_target: int,
    val_target: int,
    out_dir: Path,
    eos_id: int,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_bin = out_dir / "train.bin"
    val_bin = out_dir / "val.bin"

    train_mm = np.memmap(train_bin, dtype=np.uint32, mode="w+", shape=(train_target,))
    val_mm = np.memmap(val_bin, dtype=np.uint32, mode="w+", shape=(val_target,))

    t0 = time.perf_counter()
    train_pos = 0
    val_pos = 0
    train_docs = 0
    val_docs = 0
    disjoint_same_iter = val_texts_iter is None

    def _fill_from_batch(batch_texts, target_mm, pos, cap):
        enc = tokenizer(batch_texts, add_special_tokens=False)["input_ids"]
        docs_used = 0
        overflow_ids: list[int] = []
        for ids in enc:
            if not ids:
                continue
            arr = ids + [eos_id]
            if pos >= cap:
                overflow_ids.extend(arr)
                continue
            remaining = cap - pos
            if len(arr) <= remaining:
                target_mm[pos : pos + len(arr)] = np.asarray(arr, dtype=np.uint32)
                pos += len(arr)
            else:
                target_mm[pos:cap] = np.asarray(arr[:remaining], dtype=np.uint32)
                pos = cap
                # Skip partial doc from val to keep strict document separation
            docs_used += 1
        return pos, docs_used, overflow_ids

    last_log = 0
    for batch in train_texts_iter:
        if train_pos < train_target:
            train_pos, d, _ = _fill_from_batch(batch, train_mm, train_pos, train_target)
            train_docs += d
            if train_pos - last_log >= 5_000_000 or train_pos == train_target:
                last_log = train_pos
                dt = time.perf_counter() - t0
                print(
                    f"  [train] {train_pos:>10,}/{train_target:,} tokens "
                    f"({train_docs:,} docs, {train_pos / max(dt, 1e-6) / 1e3:.1f} ktok/s)",
                    flush=True,
                )
        elif disjoint_same_iter and val_pos < val_target:
            val_pos, d, _ = _fill_from_batch(batch, val_mm, val_pos, val_target)
            val_docs += d
        else:
            break

    if not disjoint_same_iter:
        for batch in val_texts_iter:
            if val_pos >= val_target:
                break
            val_pos, d, _ = _fill_from_batch(batch, val_mm, val_pos, val_target)
            val_docs += d

    train_mm.flush()
    val_mm.flush()
    del train_mm, val_mm

    if train_pos < train_target:
        raise RuntimeError(f"Insufficient train tokens: got {train_pos:,} < requested {train_target:,}")
    if val_pos < val_target:
        raise RuntimeError(f"Insufficient val tokens: got {val_pos:,} < requested {val_target:,}")

    dt = time.perf_counter() - t0
    print(f"Tokenization complete in {dt:.1f}s (train={train_pos:,}, val={val_pos:,})", flush=True)
    return {
        "train_tokens": int(train_pos),
        "val_tokens": int(val_pos),
        "train_docs": int(train_docs),
        "val_docs": int(val_docs),
    }


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    raw_dir = Path(args.raw_dir)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    eos_id = int(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 1)
    vocab_size = int(len(tokenizer))
    print(f"Loaded tokenizer from {args.tokenizer_dir} (vocab={vocab_size}, eos_id={eos_id})", flush=True)

    if args.dataset == "fineweb-edu":
        repo_id = "HuggingFaceFW/fineweb-edu"
        shard = "sample/10BT/000_00000.parquet"
        p = _download_file(repo_id, shard, raw_dir)
        counts = _tokenize_into_bins(
            tokenizer,
            _iter_parquet_texts(p, "text", args.batch_size),
            None,
            args.train_tokens,
            args.val_tokens,
            out_dir,
            eos_id,
        )
        source_info = {"repo_id": repo_id, "shards": [shard], "split": "disjoint_sequential_docs"}
    else:
        repo_id = "Salesforce/wikitext"
        tr0 = _download_file(repo_id, "wikitext-103-raw-v1/train-00000-of-00002.parquet", raw_dir)
        tr1 = _download_file(repo_id, "wikitext-103-raw-v1/train-00001-of-00002.parquet", raw_dir)
        va = _download_file(repo_id, "wikitext-103-raw-v1/validation-00000-of-00001.parquet", raw_dir)

        def _chain():
            yield from _iter_parquet_texts(tr0, "text", args.batch_size)
            yield from _iter_parquet_texts(tr1, "text", args.batch_size)

        counts = _tokenize_into_bins(
            tokenizer,
            _chain(),
            _iter_parquet_texts(va, "text", args.batch_size),
            args.train_tokens,
            args.val_tokens,
            out_dir,
            eos_id,
        )
        source_info = {
            "repo_id": repo_id,
            "shards": [
                "wikitext-103-raw-v1/train-00000-of-00002.parquet",
                "wikitext-103-raw-v1/train-00001-of-00002.parquet",
                "wikitext-103-raw-v1/validation-00000-of-00001.parquet",
            ],
            "split": "official_train_val",
        }

    meta = {
        "dataset": args.dataset,
        **source_info,
        "dtype": "uint32",
        "vocab_size": vocab_size,
        "eos_token_id": eos_id,
        **counts,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print("Saved meta.json:", json.dumps(meta, indent=2), flush=True)

    # Sanity decode check
    for name in ("train", "val"):
        mm = np.memmap(out_dir / f"{name}.bin", dtype=np.uint32, mode="r")
        sample_ids = mm[:64].tolist()
        print(f"Sample {name}[:64]: {tokenizer.decode(sample_ids, skip_special_tokens=False)[:200]!r}", flush=True)


if __name__ == "__main__":
    main()
