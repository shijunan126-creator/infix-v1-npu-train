#!/usr/bin/env python3
"""Streaming multi-domain parquet downloader & pure-Rust parallel uint32 shard producer.

Uses `tokenizers.Tokenizer.from_file(...)` directly with native Rust Rayon threading
(zero multiprocessing.Pool, zero fork, zero transformers/torch/triton imports).
Strictly skips shard index 0 on all 3 domains so the existing val.bin sets
(fineweb-edu-120m/val.bin, wikipedia-en-40m/val.bin, finemath-4plus-35m/val.bin)
remain 100% disjoint from training data.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Optional

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

SHARD_TOKENS_DEFAULT = 67_108_864  # 64M uint32 tokens = 256 MB
DOMAINS = ("web", "knowledge", "math")
ALL_DOMAINS = ("web", "knowledge", "math", "zh", "code")

DOMAIN_SPECS = {
    "web": {
        "repo_id": "HuggingFaceFW/fineweb-edu",
        "prefix": "sample/10BT/",
        "fallback_repo_id": None,
        "fallback_prefix": "sample/100BT/",
        "fallback_skip_count": 14,
        "fallback_text_col": "text",
        "text_col": "text",
        "default_target_tokens": 8_700_000_000,
    },
    "knowledge": {
        "repo_id": "wikimedia/wikipedia",
        "prefix": "20231101.en/train-",
        "fallback_repo_id": "HuggingFaceTB/smollm-corpus",
        "fallback_prefix": "cosmopedia-v2/train-",
        "fallback_skip_count": 1,
        "fallback_text_col": "text",
        "text_col": "text",
        "default_target_tokens": 3_650_000_000,
    },
    "math": {
        "repo_id": "HuggingFaceTB/finemath",
        "prefix": "finemath-4plus/train-",
        "fallback_repo_id": None,
        "fallback_prefix": None,
        "fallback_skip_count": 0,
        "fallback_text_col": "text",
        "text_col": "text",
        "default_target_tokens": 3_600_000_000,
    },
    "zh": {
        "repo_id": "opencsg/Fineweb-Edu-Chinese-V2.1",
        "prefix": "4_5/",
        "fallback_repo_id": None,
        "fallback_prefix": "3_4/",
        "fallback_skip_count": 1,
        "fallback_text_col": "text",
        "text_col": "text",
        "default_target_tokens": 1_000_000_000,
    },
    "code": {
        "repo_id": "nick007x/github-code-2025",
        "prefix": "above-2-stars/train_",
        "fallback_repo_id": "OpenCoder-LLM/opc-fineweb-code-corpus",
        "fallback_prefix": "data/train-",
        "fallback_skip_count": 1,
        "fallback_text_col": "text",
        "text_col": "content",
        "default_target_tokens": 800_000_000,
    },
}

# Scheduling picks the domain with the lowest buffered runway fraction relative to
# `targets` (8.70B : 3.65B : 3.60B, matching 55:23:22) because parquet sizes differ
# ~5.5x across domains (~725M tok/file on web vs ~127-148M tok/file on knowledge/math).
MAX_DOC_CHARS = 200_000
MAX_BATCH_CHARS = 4_000_000


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _load_eos_id(tokenizer_dir: Path) -> int:
    cfg_path = tokenizer_dir / "tokenizer_config.json"
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            eos_tok = cfg.get("eos_token")
            if isinstance(eos_tok, dict):
                eos_tok = eos_tok.get("content")
            if isinstance(eos_tok, str):
                tok_json = json.loads((tokenizer_dir / "tokenizer.json").read_text(encoding="utf-8"))
                for entry in tok_json.get("added_tokens", []):
                    if entry.get("content") == eos_tok:
                        return int(entry["id"])
        except Exception:
            pass
    return 1


def _tokenize_batch_rust(tok, texts: list[str], eos_id: int) -> tuple[bytes, int]:
    encs = tok.encode_batch(texts, add_special_tokens=False)
    chunks: list[np.ndarray] = []
    docs = 0
    for enc in encs:
        ids = enc.ids
        if not ids:
            continue
        arr = np.empty(len(ids) + 1, dtype=np.uint32)
        arr[:-1] = ids
        arr[-1] = eos_id
        chunks.append(arr)
        docs += 1
    if not chunks:
        return b"", 0
    return np.concatenate(chunks).tobytes(), docs


def _list_domain_shards_with_val0(domain: str) -> tuple[list[dict], Optional[dict]]:
    """Return (train_shard_entries, val0_entry). Strictly skips shard index 0 on primary."""
    spec = DOMAIN_SPECS[domain]
    api = HfApi(endpoint=os.environ.get("HF_ENDPOINT", "https://hf-mirror.com"))
    primary_repo = spec["repo_id"]
    files = api.list_repo_files(primary_repo, repo_type="dataset")
    primary = sorted(f for f in files if f.startswith(spec["prefix"]) and f.endswith(".parquet"))
    val0_entry = (
        {"repo_id": primary_repo, "filename": primary[0], "text_col": spec["text_col"]}
        if primary
        else None
    )
    # Strictly skip shard index 0 so val.bin sets stay 100% disjoint!
    entries = [
        {"repo_id": primary_repo, "filename": f, "text_col": spec["text_col"]}
        for f in primary[1:]
    ]
    fb_prefix = spec.get("fallback_prefix")
    if fb_prefix:
        fb_repo = spec.get("fallback_repo_id") or primary_repo
        fb_col = spec.get("fallback_text_col") or spec["text_col"]
        fb_files = files if fb_repo == primary_repo else api.list_repo_files(fb_repo, repo_type="dataset")
        fb = sorted(f for f in fb_files if f.startswith(fb_prefix) and f.endswith(".parquet"))
        skip_n = int(spec.get("fallback_skip_count", 0))
        entries.extend(
            {"repo_id": fb_repo, "filename": f, "text_col": fb_col}
            for f in fb[skip_n:]
        )
    if not entries:
        raise RuntimeError(f"No parquet shards found for domain={domain} in {primary_repo}")
    return entries, val0_entry


def _list_domain_shards(domain: str) -> list[dict]:
    entries, _ = _list_domain_shards_with_val0(domain)
    return entries


def _normalize_shard_entry(domain: str, entry) -> tuple[str, str, str]:
    spec = DOMAIN_SPECS[domain]
    if isinstance(entry, dict):
        return (
            str(entry.get("repo_id") or spec["repo_id"]),
            str(entry["filename"]),
            str(entry.get("text_col") or spec["text_col"]),
        )
    return spec["repo_id"], str(entry), spec["text_col"]


def _download_or_reuse_parquet(domain: str, filename: str, raw_dir: Path, max_retries: int = 8, repo_id: Optional[str] = None) -> Path:
    repo_id = repo_id or DOMAIN_SPECS[domain]["repo_id"]
    local_root = raw_dir / repo_id.replace("/", "__")
    local_path = local_root / filename
    if local_path.exists() and local_path.stat().st_size > 1_000_000:
        sz_mb = local_path.stat().st_size / (1024**2)
        print(f"[REUSE] {domain} :: {filename} ({sz_mb:.1f} MiB)", flush=True)
        return local_path

    local_root.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, max_retries + 1):
        try:
            t0 = time.perf_counter()
            print(f"[DL] {domain} :: {filename} (attempt {attempt}/{max_retries})", flush=True)
            path = hf_hub_download(
                repo_id=repo_id,
                filename=filename,
                repo_type="dataset",
                local_dir=str(local_root),
            )
            dt = time.perf_counter() - t0
            sz_mb = Path(path).stat().st_size / (1024**2)
            print(f"[DL OK] {domain} :: {filename} ({sz_mb:.1f} MiB in {dt:.1f}s, {sz_mb / max(dt, 1e-3):.1f} MiB/s)", flush=True)
            return Path(path)
        except Exception as e:
            wait = min(60, 5 * attempt)
            print(f"[DL WARN] {domain} :: {filename} failed: {e}; retrying in {wait}s", flush=True)
            if attempt == max_retries:
                raise
            time.sleep(wait)
    raise RuntimeError("unreachable")


def _cleanup_parquet_file(path: Path, raw_dir: Path) -> None:
    try:
        real_path = path.resolve()
        if path.is_symlink():
            path.unlink(missing_ok=True)
        if real_path.exists() and str(real_path).startswith(str(raw_dir.resolve())):
            real_path.unlink(missing_ok=True)
        if path.exists():
            path.unlink(missing_ok=True)
    except Exception as e:
        print(f"[CLEAN WARN] Failed to delete {path}: {e}", flush=True)


def _try_reclaim_consumed_shards(out_root: Path, committed_file: Path, min_free_gb: float, active_domains: tuple[str, ...] = DOMAINS) -> float:
    free_gb = shutil.disk_usage(out_root).free / (1024**3)
    if free_gb >= min_free_gb or not committed_file.exists():
        return free_gb
    try:
        cur = json.loads(committed_file.read_text(encoding="utf-8"))
        domains_cur = cur.get("domains", {})
    except Exception as e:
        print(f"[DISK WARN] Cannot read {committed_file}: {e}", flush=True)
        return free_gb

    reclaimed = 0
    for d in active_domains:
        info = domains_cur.get(d)
        if not info:
            continue
        safe_before = int(info.get("shard_idx", 0)) - 1
        if safe_before <= 0:
            continue
        d_dir = out_root / d
        for s_path in sorted(d_dir.glob("shard_*.bin")):
            try:
                s_idx = int(s_path.stem.split("_")[1])
            except Exception:
                continue
            if s_idx < safe_before:
                sz = s_path.stat().st_size
                s_path.unlink(missing_ok=True)
                s_path.with_suffix(".json").unlink(missing_ok=True)
                reclaimed += sz
                if shutil.disk_usage(out_root).free / (1024**3) >= min_free_gb + 5.0:
                    break
    if reclaimed > 0:
        print(f"[DISK] Reclaimed {reclaimed / (1024**3):.2f} GiB of consumed shards", flush=True)
    return shutil.disk_usage(out_root).free / (1024**3)


def _wait_for_disk(out_root: Path, committed_file: Path, min_free_gb: float, active_domains: tuple[str, ...] = DOMAINS) -> None:
    while True:
        free_gb = _try_reclaim_consumed_shards(out_root, committed_file, min_free_gb, active_domains)
        if free_gb >= min_free_gb:
            return
        print(f"[DISK WAIT] Only {free_gb:.1f} GiB free (< {min_free_gb:.1f} GiB). Sleeping 30s...", flush=True)
        time.sleep(30.0)


def _iter_rowgroup_batches(parquet_path: Path, text_col: str, batch_size: int = 512):
    pf = pq.ParquetFile(parquet_path)
    cols = pf.schema_arrow.names
    col_name = text_col if text_col in cols else cols[0]
    for rg_idx in range(pf.num_row_groups):
        table = pf.read_row_group(rg_idx, columns=[col_name])
        col = table.column(col_name).to_pylist()
        buf: list[str] = []
        buf_chars = 0
        for s in col:
            if not s or not isinstance(s, str):
                continue
            s = s.strip()
            if len(s) < 40:
                continue
            # Split pathological giant docs into bounded chunks to cap Rust memory
            for off in range(0, len(s), MAX_DOC_CHARS):
                piece = s[off : off + MAX_DOC_CHARS]
                if len(piece) < 40:
                    continue
                if buf and (len(buf) >= batch_size or buf_chars + len(piece) > MAX_BATCH_CHARS):
                    yield buf
                    buf = []
                    buf_chars = 0
                buf.append(piece)
                buf_chars += len(piece)
        if buf:
            yield buf


class DomainShardWriter:
    def __init__(self, domain: str, out_dir: Path, shard_tokens: int, target_tokens: int, state: dict) -> None:
        self.domain = domain
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.shard_tokens = int(shard_tokens)
        self.target_tokens = int(target_tokens)
        self.state = state

        self.shard_idx = int(state["shard_idx"])
        self.total_tokens = int(state["total_tokens"])
        self.total_docs = int(state["total_docs"])
        self.done = bool(state.get("done", False))

        self.buf_tmp_path = self.out_dir / ".partial_buf.bin"
        self.buf_tokens = 0
        self.buf_docs = 0
        self.buf_fp = None
        if self.buf_tmp_path.exists():
            sz = self.buf_tmp_path.stat().st_size
            self.buf_tokens = sz // 4
            if sz % 4 != 0:
                with self.buf_tmp_path.open("r+b") as f:
                    f.truncate(self.buf_tokens * 4)
            self.buf_fp = self.buf_tmp_path.open("ab")
        elif not self.done:
            self.buf_fp = self.buf_tmp_path.open("wb")

    def _sync_state(self) -> None:
        self.state["shard_idx"] = self.shard_idx
        self.state["total_tokens"] = self.total_tokens
        self.state["total_docs"] = self.total_docs
        self.state["buf_tokens"] = self.buf_tokens
        self.state["done"] = self.done

    def _commit_current_shard(self, exact_tokens: int) -> None:
        assert self.buf_fp is not None
        self.buf_fp.flush()
        os.fsync(self.buf_fp.fileno())
        self.buf_fp.close()
        self.buf_fp = None

        final_bin = self.out_dir / f"shard_{self.shard_idx:05d}.bin"
        tmp_bin = final_bin.with_name(final_bin.name + ".tmp")
        os.replace(self.buf_tmp_path, tmp_bin)
        os.replace(tmp_bin, final_bin)

        sidecar = {
            "domain": self.domain,
            "shard_idx": self.shard_idx,
            "tokens": int(exact_tokens),
            "docs": int(self.buf_docs),
            "dtype": "uint32",
            "bytes": int(exact_tokens * 4),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        _atomic_write_json(final_bin.with_suffix(".json"), sidecar)
        print(
            f"[SHARD] {self.domain} shard_{self.shard_idx:05d}.bin "
            f"({exact_tokens/1e6:.2f}M tok, total={self.total_tokens/1e9:.3f}B/{self.target_tokens/1e9:.3f}B)",
            flush=True,
        )
        self.shard_idx += 1
        self.buf_tokens = 0
        self.buf_docs = 0
        self._sync_state()

    def write_chunk(self, data: bytes, docs: int) -> int:
        if not data or self.done:
            return 0
        if self.buf_fp is None:
            self.buf_fp = self.buf_tmp_path.open("ab")

        emitted = 0
        arr = memoryview(data)
        n_tok = len(data) // 4
        off_tok = 0
        self.buf_docs += docs
        self.total_docs += docs

        while off_tok < n_tok and not self.done:
            if self.total_tokens >= self.target_tokens:
                break
            rem_shard = self.shard_tokens - self.buf_tokens
            rem_target = self.target_tokens - self.total_tokens
            take = min(n_tok - off_tok, rem_shard, rem_target)
            byte_start = off_tok * 4
            byte_end = (off_tok + take) * 4
            self.buf_fp.write(arr[byte_start:byte_end])
            self.buf_tokens += take
            self.total_tokens += take
            off_tok += take

            if self.buf_tokens >= self.shard_tokens:
                self._commit_current_shard(self.buf_tokens)
                emitted += 1
                if self.total_tokens < self.target_tokens:
                    self.buf_fp = self.buf_tmp_path.open("wb")
            elif self.total_tokens >= self.target_tokens:
                self.finalize("target_reached")
                emitted += 1
                break

        self._sync_state()
        return emitted

    def finalize(self, reason: str) -> None:
        if self.done:
            return
        if self.buf_fp is not None and self.buf_tokens > 0:
            self._commit_current_shard(self.buf_tokens)
        elif self.buf_fp is not None:
            self.buf_fp.close()
            self.buf_fp = None
            if self.buf_tmp_path.exists():
                self.buf_tmp_path.unlink(missing_ok=True)
        self.done = True
        self._sync_state()
        _atomic_write_json(
            self.out_dir / "DONE.json",
            {
                "domain": self.domain,
                "reason": reason,
                "total_tokens": int(self.total_tokens),
                "total_docs": int(self.total_docs),
                "num_shards": int(self.shard_idx),
                "shard_tokens_full": int(self.shard_tokens),
                "dtype": "uint32",
                "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            },
        )
        print(f"[DOMAIN DONE] {self.domain}: {self.total_tokens/1e9:.3f}B tokens, {self.shard_idx} shards ({reason})", flush=True)


def _parse_counts(spec: str) -> dict[str, int]:
    out: dict[str, int] = {}
    if not spec:
        return out
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        k, v = part.split(":")
        out[k.strip()] = int(v.strip())
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-root", type=str, default="/workspace/infix-v1-train/data_15b")
    p.add_argument("--raw-dir", type=str, default="/workspace/infix-v1-train/data_15b_raw")
    p.add_argument("--tokenizer-dir", type=str, default="/workspace/infix-v1-base-meta")
    p.add_argument("--committed-cursors", type=str, default="/workspace/infix-v1-train/runs/pretrain_15b/committed_cursors.json")
    p.add_argument("--domains", type=str, default="web,knowledge,math")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--shard-tokens", type=int, default=SHARD_TOKENS_DEFAULT)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--min-free-gb", type=float, default=25.0)
    p.add_argument("--bootstrap-counts", type=str, default="")
    p.add_argument("--bootstrap-only", action="store_true")
    p.add_argument("--skip-parquets", type=str, default="", help="e.g. web:14,knowledge:37,math:26 (applied on fresh domain state)")
    p.add_argument("--build-val-dir", type=str, default="", help="Optional val output root for shard-0 val.bin builds")
    p.add_argument("--build-val-domains", type=str, default="", help="Comma-separated domains whose shard 0 to tokenize into val.bin")
    p.add_argument("--val-tokens", type=int, default=20_000_000)
    p.add_argument("--target-web", type=int, default=DOMAIN_SPECS["web"]["default_target_tokens"])
    p.add_argument("--target-knowledge", type=int, default=DOMAIN_SPECS["knowledge"]["default_target_tokens"])
    p.add_argument("--target-math", type=int, default=DOMAIN_SPECS["math"]["default_target_tokens"])
    p.add_argument("--target-zh", type=int, default=DOMAIN_SPECS["zh"]["default_target_tokens"])
    p.add_argument("--target-code", type=int, default=DOMAIN_SPECS["code"]["default_target_tokens"])
    return p.parse_args()


def _parse_domains(spec: str) -> tuple[str, ...]:
    doms = tuple(d.strip() for d in spec.split(",") if d.strip())
    for d in doms:
        if d not in DOMAIN_SPECS:
            raise ValueError(f"Unknown domain {d!r}; valid: {list(DOMAIN_SPECS.keys())}")
    return doms


def _build_val_from_shard0(
    domain: str,
    val0_entry: dict,
    val_dir: Path,
    tok,
    eos_id: int,
    raw_dir: Path,
    val_tokens: int,
    batch_size: int,
) -> None:
    out_bin = val_dir / domain / "val.bin"
    if out_bin.exists() and out_bin.stat().st_size >= 4 * min(val_tokens, 1_000_000):
        print(f"[VAL SKIP] {domain}: {out_bin} already exists ({out_bin.stat().st_size // 4:,} tok)", flush=True)
        return
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    repo_id, pq_name, text_col = _normalize_shard_entry(domain, val0_entry)
    print(f"[VAL BUILD] {domain} from shard-0 {repo_id} :: {pq_name} (target={val_tokens:,} tok)", flush=True)
    pq_path = _download_or_reuse_parquet(domain, pq_name, raw_dir, repo_id=repo_id)
    tmp_bin = out_bin.with_name("val.bin.tmp")
    written = 0
    docs_total = 0
    t0 = time.perf_counter()
    with tmp_bin.open("wb") as fp:
        for batch in _iter_rowgroup_batches(pq_path, text_col, batch_size):
            data, docs = _tokenize_batch_rust(tok, batch, eos_id)
            if not data:
                continue
            n_tok = len(data) // 4
            take = min(n_tok, val_tokens - written)
            if take > 0:
                fp.write(memoryview(data)[: take * 4])
                written += take
                docs_total += docs
            if written >= val_tokens:
                break
        fp.flush()
        os.fsync(fp.fileno())
    os.replace(tmp_bin, out_bin)
    _atomic_write_json(
        out_bin.with_suffix(".json"),
        {
            "domain": domain,
            "source_repo": repo_id,
            "source_parquet": pq_name,
            "tokens": int(written),
            "docs": int(docs_total),
            "dtype": "uint32",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )
    _cleanup_parquet_file(pq_path, raw_dir)
    dt = time.perf_counter() - t0
    print(f"[VAL DONE] {domain}: {written:,} tok ({docs_total:,} docs) in {dt:.1f}s -> {out_bin}", flush=True)


def _read_consumed_tokens(committed_file: Path, active_domains: tuple[str, ...] = DOMAINS) -> dict[str, int]:
    consumed = {d: 0 for d in active_domains}
    if not committed_file.exists():
        return consumed
    try:
        cur = json.loads(committed_file.read_text(encoding="utf-8"))
        domains_cur = cur.get("domains", {})
        for d in active_domains:
            info = domains_cur.get(d)
            if isinstance(info, dict):
                consumed[d] = int(info.get("tokens_consumed", 0))
    except Exception:
        pass
    return consumed


def main() -> None:
    args = parse_args()
    active_domains = _parse_domains(args.domains)
    val_build_domains = _parse_domains(args.build_val_domains) if args.build_val_domains.strip() else ()
    skip_parquets = _parse_counts(args.skip_parquets)

    # Configure pure-Rust Rayon thread pool BEFORE importing tokenizers!
    os.environ["TOKENIZERS_PARALLELISM"] = "true"
    os.environ["RAYON_NUM_THREADS"] = str(max(1, int(args.workers)))
    from tokenizers import Tokenizer

    tok_dir = Path(args.tokenizer_dir)
    tok = Tokenizer.from_file(str(tok_dir / "tokenizer.json"))
    eos_id = _load_eos_id(tok_dir)

    out_root = Path(args.out_root)
    raw_dir = Path(args.raw_dir)
    committed_file = Path(args.committed_cursors)
    out_root.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    state_path = out_root / "producer_state.json"

    targets = {
        "web": int(args.target_web),
        "knowledge": int(args.target_knowledge),
        "math": int(args.target_math),
        "zh": int(args.target_zh),
        "code": int(args.target_code),
    }

    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        print(f"[RESUME] Loaded producer state from {state_path}", flush=True)
    else:
        state = {"domains": {}, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    val0_map: dict[str, Optional[dict]] = {}
    for d in active_domains:
        if d not in state["domains"]:
            shards, val0_entry = _list_domain_shards_with_val0(d)
            val0_map[d] = val0_entry
            skip_n = int(skip_parquets.get(d, 0))
            first_repo, first_pq, _ = _normalize_shard_entry(d, shards[min(skip_n, len(shards) - 1)])
            print(
                f"[LIST] {d}: {len(shards)} parquet shards (shard 0 strictly skipped! "
                f"next_idx={skip_n}, first={first_repo}::{first_pq})",
                flush=True,
            )
            state["domains"][d] = {
                "repo_id": DOMAIN_SPECS[d]["repo_id"],
                "shard_list": shards,
                "next_parquet_idx": skip_n,
                "processed_parquets": [],
                "shard_idx": 0,
                "total_tokens": 0,
                "total_docs": 0,
                "buf_tokens": 0,
                "done": False,
            }
    _atomic_write_json(state_path, state)

    if args.build_val_dir and val_build_domains:
        val_dir = Path(args.build_val_dir)
        for d in val_build_domains:
            v0 = val0_map.get(d)
            if v0 is None:
                _, v0 = _list_domain_shards_with_val0(d)
            if v0 is not None:
                _build_val_from_shard0(d, v0, val_dir, tok, eos_id, raw_dir, int(args.val_tokens), int(args.batch_size))

    writers = {
        d: DomainShardWriter(d, out_root / d, args.shard_tokens, targets[d], state["domains"][d])
        for d in active_domains
    }

    bootstrap_counts = _parse_counts(args.bootstrap_counts)
    in_bootstrap = bool(args.bootstrap_only)

    def _domain_needs_more(d: str) -> bool:
        if writers[d].done:
            return False
        if in_bootstrap and d in bootstrap_counts:
            return writers[d].shard_idx < bootstrap_counts[d]
        return True

    def _any_needs_more() -> bool:
        return any(_domain_needs_more(d) for d in active_domains)

    if not _any_needs_more():
        print("[SKIP] All requested targets/bootstrap counts already satisfied.", flush=True)
        return

    targets_b = {d: round(targets[d] / 1e9, 3) for d in active_domains}
    print(
        f"[START] domains={list(active_domains)} pure-Rust RAYON_NUM_THREADS={args.workers} eos_id={eos_id} "
        f"shard_tokens={args.shard_tokens:,} bootstrap_only={args.bootstrap_only} "
        f"bootstrap={bootstrap_counts} targets={targets_b} (B)",
        flush=True,
    )

    t_global = time.perf_counter()
    tokens_this_run = 0

    while _any_needs_more():
        cands = [d for d in active_domains if _domain_needs_more(d)]
        if not cands:
            break
        if in_bootstrap:
            chosen = min(cands, key=lambda d: writers[d].shard_idx / max(1, bootstrap_counts.get(d, 1)))
        else:
            consumed = _read_consumed_tokens(committed_file, active_domains)

            def _sched_key(dom: str) -> tuple[float, float]:
                committed_tok = writers[dom].shard_idx * args.shard_tokens
                runway_frac = (committed_tok - consumed[dom]) / float(max(1, targets[dom]))
                prog_frac = writers[dom].total_tokens / float(max(1, targets[dom]))
                return (runway_frac, prog_frac)

            chosen = min(cands, key=_sched_key)
            sched_summary = " ".join(
                f"{dom}:buf={(writers[dom].shard_idx * args.shard_tokens - consumed[dom])/1e6:.0f}M"
                f"({(writers[dom].shard_idx * args.shard_tokens - consumed[dom])/max(1, targets[dom])*100:.1f}%)"
                for dom in active_domains
            )
            print(f"[SCHED] pick={chosen} | {sched_summary}", flush=True)

        d = chosen
        ds = state["domains"][d]
        w = writers[d]
        next_pq_idx = int(ds["next_parquet_idx"])
        shard_list = ds["shard_list"]
        if next_pq_idx >= len(shard_list):
            w.finalize("all_parquets_exhausted")
            _atomic_write_json(state_path, state)
            continue

        _wait_for_disk(out_root, committed_file, args.min_free_gb, active_domains)
        repo_id, pq_name, text_col = _normalize_shard_entry(d, shard_list[next_pq_idx])
        pq_path = _download_or_reuse_parquet(d, pq_name, raw_dir, repo_id=repo_id)
        t0 = time.perf_counter()
        pq_tok_before = w.total_tokens

        for batch in _iter_rowgroup_batches(pq_path, text_col, args.batch_size):
            data, docs = _tokenize_batch_rust(tok, batch, eos_id)
            if not data:
                continue
            emitted = w.write_chunk(data, docs)
            if emitted > 0:
                _atomic_write_json(state_path, state)
            if w.done:
                break

        pq_tok_added = w.total_tokens - pq_tok_before
        tokens_this_run += pq_tok_added
        dt = time.perf_counter() - t0
        dt_all = time.perf_counter() - t_global
        print(
            f"[PQ DONE] {d} :: {repo_id}/{pq_name} | +{pq_tok_added/1e6:.1f}M tok in {dt:.1f}s "
            f"({pq_tok_added/max(dt,1e-3)/1e6:.2f}M tok/s) | total_run={tokens_this_run/1e9:.3f}B "
            f"({tokens_this_run/max(dt_all,1e-3)/1e6:.2f}M tok/s avg) | "
            f"free={shutil.disk_usage(out_root).free/(1024**3):.1f} GiB",
            flush=True,
        )

        _cleanup_parquet_file(pq_path, raw_dir)
        ds["processed_parquets"].append(f"{repo_id}/{pq_name}" if repo_id != DOMAIN_SPECS[d]["repo_id"] else pq_name)
        ds["next_parquet_idx"] = next_pq_idx + 1
        _atomic_write_json(state_path, state)

    for leftover in raw_dir.rglob("*.parquet"):
        leftover.unlink(missing_ok=True)
    dt_all = time.perf_counter() - t_global
    print(
        f"[ALL DONE] produced={tokens_this_run/1e9:.3f}B tok in {dt_all/60:.2f}m | "
        + " | ".join(f"{d}={writers[d].total_tokens/1e9:.3f}B ({writers[d].shard_idx} shards, done={writers[d].done})" for d in active_domains),
        flush=True,
    )


if __name__ == "__main__":
    main()
