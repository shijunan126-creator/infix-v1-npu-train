#!/usr/bin/env python3
"""Production single-NPU 15.44B-token Chinchilla pretraining script for InfiX-V1 md (1.03B).

Key features:
  - Static 10L md (1.033B total / 768.6M non-embed / 131.6M active)
  - Exact 58,880 steps x 262,144 tok/step (seq=2048, mbs=16, ga=8) = 15.435B tokens
  - Streaming 3-domain uint32 shard reader (FineWeb-Edu 55% / Wikipedia-EN 23% / FineMath-4+ 22%)
    with dynamic weight renormalization if a domain reaches DONE.json
  - Pre-allocated pinned host ring buffer + async H2D stream (zero per-step pin alloc)
  - WSD schedule: 1,000 warmup -> stable 5.0e-4 through step 52,992 (90%) -> cosine decay to 2.5e-5
  - Live precision switch: MXFP8-Full (steps 1..52,992) -> Pure BF16 cooldown (52,993..58,880)
  - All validation evals force Pure BF16 on strictly disjoint shard-0 val.bin sets
  - Atomic rolling checkpoints (ckpt_latest.pt / ckpt_prev.pt) + standalone HF BF16 exports
  - Qualitative greedy text-generation probes at each milestone checkpoint
  - Graceful SIGTERM/SIGINT checkpointing and bit-exact --resume auto
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch_npu  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from infix_v1 import InfixV1ForCausalLM, cast_infix_model_dtype, count_infix_params  # noqa: E402
from infix_v1.curriculum import DOMAINS  # noqa: E402
from infix_v1.fast_npu import (  # noqa: E402
    FastBF16MasterMuon,
    FastNPUConfig,
    GLOBAL_MX_CACHE,
    extract_qkv_sizes_map,
    patch_infix_fast_npu,
    save_hf_checkpoint,
)
from infix_v1.growth import build_stage_config, verify_fp32_guard  # noqa: E402

GENERATION_PROBES = [
    ("essay", "The development of scientific reasoning during the Renaissance transformed human civilization because"),
    ("wiki", "Mount Everest is Earth's highest mountain above sea level, located in the"),
    ("math", "Problem: A train travels at 60 miles per hour for 2.5 hours. How far does it travel? Solution:"),
    ("code", "def binary_search(arr, target):\n    left, right = 0, len(arr) - 1\n"),
]


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class StreamingMultiDomainPrefetcher:
    """Thread-fed, pinned-ring, async-H2D streaming multi-domain shard sampler."""

    def __init__(
        self,
        data_root: str | Path,
        seq_len: int,
        mbs: int,
        base_weights: tuple[float, ...],
        device: torch.device,
        committed_cursors_path: Optional[Path] = None,
        queue_depth: int = 6,
        initial_state: Optional[dict] = None,
        extra_future_tokens: int = 0,
        domains: tuple[str, ...] = DOMAINS,
    ) -> None:
        self.data_root = Path(data_root)
        self.domains = tuple(domains)
        self.seq_len = int(seq_len)
        self.extra_future_tokens = int(extra_future_tokens)
        self.stride = self.seq_len + 1 + self.extra_future_tokens  # pre-shifted (x, y1[, y2...])
        self.mbs = int(mbs)
        self.base_weights = tuple(float(w) for w in base_weights)
        assert len(self.base_weights) == len(self.domains), (
            f"weights len {len(self.base_weights)} != domains len {len(self.domains)}"
        )
        self.device = device
        self.committed_cursors_path = committed_cursors_path
        self.queue_depth = int(queue_depth)

        self.h2d_stream = torch.npu.Stream(device=device)
        self._ring = [
            torch.empty((self.mbs, self.stride), dtype=torch.int64, pin_memory=True)
            for _ in range(self.queue_depth + 4)
        ]
        self._ring_i = 0

        # Active producer state (owned by background thread)
        if initial_state is not None:
            self.shard_idx = {d: int(initial_state["shard_idx"].get(d, 0)) for d in self.domains}
            self.offset_tok = {d: int(initial_state["offset_tok"].get(d, 0)) for d in self.domains}
            self.tokens_consumed = {d: int(initial_state["tokens_consumed"].get(d, 0)) for d in self.domains}
            self.deficit = {d: float(initial_state["deficit"].get(d, 0.0)) for d in self.domains}
            self.exhausted = {d: bool(initial_state["exhausted"].get(d, False)) for d in self.domains}
        else:
            self.shard_idx = {d: 0 for d in self.domains}
            self.offset_tok = {d: 0 for d in self.domains}
            self.tokens_consumed = {d: 0 for d in self.domains}
            self.deficit = {d: 0.0 for d in self.domains}
            self.exhausted = {d: False for d in self.domains}

        # Exact committed state (updated on main thread upon batch consumption)
        self.committed_state = self._snapshot_state()

        # Memmap cache for current shard per domain (keep current + peek next)
        self._mm_cache: dict[tuple[str, int], np.memmap] = {}
        self._done_meta: dict[str, Optional[dict]] = {d: None for d in self.domains}

        self._q: queue.Queue = queue.Queue(maxsize=self.queue_depth)
        self._stop_ev = threading.Event()
        self._err: Optional[BaseException] = None
        self._thread: Optional[threading.Thread] = None

    def _snapshot_state(self) -> dict:
        return {
            "shard_idx": dict(self.shard_idx),
            "offset_tok": dict(self.offset_tok),
            "tokens_consumed": dict(self.tokens_consumed),
            "deficit": dict(self.deficit),
            "exhausted": dict(self.exhausted),
        }

    def _shard_path(self, d: str, idx: int) -> Path:
        return self.data_root / d / f"shard_{idx:05d}.bin"

    def _check_done_meta(self, d: str) -> Optional[dict]:
        if self._done_meta[d] is not None:
            return self._done_meta[d]
        dp = self.data_root / d / "DONE.json"
        if dp.exists():
            try:
                self._done_meta[d] = json.loads(dp.read_text(encoding="utf-8"))
            except Exception:
                return None
        return self._done_meta[d]

    def _open_shard(self, d: str, idx: int, wait_if_missing: bool = True) -> Optional[np.memmap]:
        key = (d, idx)
        if key in self._mm_cache:
            return self._mm_cache[key]
        p = self._shard_path(d, idx)
        warned_at = 0.0
        while not p.exists():
            dm = self._check_done_meta(d)
            if dm is not None and idx >= int(dm["num_shards"]):
                return None
            if not wait_if_missing or self._stop_ev.is_set():
                return None
            now = time.monotonic()
            if now - warned_at >= 10.0:
                print(f"[DATA WAIT] Waiting for {p} to be produced...", flush=True)
                warned_at = now
            time.sleep(0.5)
        mm = np.memmap(p, dtype=np.uint32, mode="r")
        self._mm_cache[key] = mm
        # Evict old cached memmaps > 2 shards behind current cursor
        cur = self.shard_idx[d]
        stale = [k for k in self._mm_cache if k[0] == d and k[1] < cur - 1]
        for k in stale:
            del self._mm_cache[k]
        return mm

    def _active_weights(self) -> list[float]:
        ws = [0.0 if self.exhausted[d] else self.base_weights[i] for i, d in enumerate(self.domains)]
        tot = sum(ws)
        if tot <= 0.0:
            raise RuntimeError(f"All {len(self.domains)} training domains are exhausted before total_steps completed!")
        return [w / tot for w in ws]

    def _read_sequence(self, d: str) -> Optional[np.ndarray]:
        """Read seq_len+1 consecutive uint32 tokens across shard boundaries; advance by seq_len."""
        need = self.stride
        s_idx = self.shard_idx[d]
        off = self.offset_tok[d]
        mm = self._open_shard(d, s_idx, wait_if_missing=True)
        if mm is None:
            return None

        # Fast path: contiguous inside current shard
        if off + need <= len(mm):
            out = mm[off : off + need].astype(np.int64, copy=True)
            off += self.seq_len
            if off >= len(mm):
                off -= len(mm)
                s_idx += 1
            self.shard_idx[d] = s_idx
            self.offset_tok[d] = off
            self.tokens_consumed[d] += self.seq_len
            return out

        # Boundary-stitch path: combine tail of s_idx with head of s_idx+1
        parts: list[np.ndarray] = []
        rem = need
        tmp_s = s_idx
        tmp_o = off
        while rem > 0:
            cur_mm = self._open_shard(d, tmp_s, wait_if_missing=True)
            if cur_mm is None:
                return None
            avail = len(cur_mm) - tmp_o
            take = min(rem, avail)
            if take > 0:
                parts.append(cur_mm[tmp_o : tmp_o + take].astype(np.int64, copy=True))
                rem -= take
            if rem > 0:
                tmp_s += 1
                tmp_o = 0

        # Advance cursor by exactly self.seq_len (not self.stride, so last token overlaps as next x[0])
        adv = self.seq_len
        while adv > 0:
            cur_mm = self._open_shard(d, s_idx, wait_if_missing=False)
            if cur_mm is None:
                break
            avail = len(cur_mm) - off
            if adv < avail:
                off += adv
                adv = 0
            else:
                adv -= avail
                s_idx += 1
                off = 0

        self.shard_idx[d] = s_idx
        self.offset_tok[d] = off
        self.tokens_consumed[d] += self.seq_len
        return np.concatenate(parts, axis=0)

    def _produce_one(self) -> tuple[torch.Tensor, torch.npu.Event, dict]:
        batch_np = np.empty((self.mbs, self.stride), dtype=np.int64)
        for i in range(self.mbs):
            while True:
                norm_w = self._active_weights()
                for idx, d in enumerate(self.domains):
                    if not self.exhausted[d]:
                        self.deficit[d] += norm_w[idx]
                chosen = max((d for d in self.domains if not self.exhausted[d]), key=lambda d: self.deficit[d])
                self.deficit[chosen] -= 1.0

                seq = self._read_sequence(chosen)
                if seq is None:
                    self.exhausted[chosen] = True
                    self.deficit[chosen] = 0.0
                    print(
                        f"[DOMAIN_DONE] {chosen} exhausted at {self.tokens_consumed[chosen]/1e9:.3f}B tokens; "
                        f"renormalizing remaining domains!",
                        flush=True,
                    )
                    continue
                batch_np[i] = seq
                break

        pinned = self._ring[self._ring_i % len(self._ring)]
        self._ring_i += 1
        pinned.copy_(torch.from_numpy(batch_np))
        with torch.npu.stream(self.h2d_stream):
            gpu_t = pinned.to(self.device, non_blocking=True)
            ev = torch.npu.Event()
            ev.record(self.h2d_stream)
        return gpu_t, ev, self._snapshot_state()

    def _worker_loop(self) -> None:
        try:
            while not self._stop_ev.is_set():
                item = self._produce_one()
                while not self._stop_ev.is_set():
                    try:
                        self._q.put(item, timeout=0.5)
                        break
                    except queue.Full:
                        continue
        except BaseException as e:
            self._err = e

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_ev.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        while True:
            if self._err is not None:
                raise RuntimeError(f"Prefetcher background thread failed: {self._err}") from self._err
            try:
                gpu_t, ev, snap = self._q.get(timeout=1.0)
                break
            except queue.Empty:
                continue
        torch.npu.current_stream(self.device).wait_event(ev)
        self.committed_state = snap
        if self.extra_future_tokens == 0:
            return gpu_t[:, :-1].contiguous(), gpu_t[:, 1:].contiguous()
        S = self.seq_len
        return (
            gpu_t[:, :S].contiguous(),
            gpu_t[:, 1 : S + 1].contiguous(),
            gpu_t[:, 2 : S + 2].contiguous(),
        )

    def write_committed_cursors(self) -> None:
        if self.committed_cursors_path is None:
            return
        payload = {
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "domains": {
                d: {
                    "shard_idx": int(self.committed_state["shard_idx"][d]),
                    "offset_tok": int(self.committed_state["offset_tok"][d]),
                    "tokens_consumed": int(self.committed_state["tokens_consumed"][d]),
                    "exhausted": bool(self.committed_state["exhausted"][d]),
                }
                for d in self.domains
            },
        }
        _atomic_write_json(self.committed_cursors_path, payload)


@torch.no_grad()
def eval_multidomain_bf16(
    model: nn.Module,
    val_bins: dict[str, np.ndarray],
    seq_len: int,
    eval_mbs: int,
    eval_batches: int,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate all disjoint val.bin sets in Pure BF16 for apples-to-apples comparisons."""
    cfg = model._fast_npu_cfg
    saved = (cfg.use_mxfp8_linear, cfg.use_mxfp8_lm_head)
    cfg.use_mxfp8_linear = False
    cfg.use_mxfp8_lm_head = False
    GLOBAL_MX_CACHE.clear()
    was_training = model.training
    model.eval()
    stride = seq_len + 1
    chunk = eval_mbs * stride
    out: dict[str, float] = {}
    keys = list(val_bins.keys())
    try:
        for d in keys:
            vb = val_bins[d]
            n_b = min(eval_batches, len(vb) // chunk)
            tot = 0.0
            for b in range(n_b):
                arr = vb[b * chunk : (b + 1) * chunk].astype(np.int64, copy=True)
                t = torch.from_numpy(arr).view(eval_mbs, stride).to(device, non_blocking=True)
                res = model(input_ids=t[:, :-1].contiguous(), labels=t[:, 1:].contiguous(), use_cache=False)
                tot += float(res.loss.float().item())
            out[d] = tot / max(1, n_b)
        out["composite"] = sum(out[d] for d in keys) / max(1, len(keys))
        if all(d in out for d in ("web", "knowledge", "math")):
            out["composite3"] = (out["web"] + out["knowledge"] + out["math"]) / 3.0
    finally:
        if was_training:
            model.train()
        cfg.use_mxfp8_linear, cfg.use_mxfp8_lm_head = saved
        GLOBAL_MX_CACHE.clear()
    return out


@torch.no_grad()
def run_generation_probes(
    model: nn.Module,
    tokenizer,
    device: torch.device,
    step: int,
    tokens_seen: int,
    max_new_tokens: int = 64,
    out_jsonl: Optional[Path] = None,
) -> list[dict]:
    """Fast greedy BF16 decoding probes (no KV cache needed for 64 tokens on 1.03B)."""
    cfg = model._fast_npu_cfg
    saved = (cfg.use_mxfp8_linear, cfg.use_mxfp8_lm_head)
    cfg.use_mxfp8_linear = False
    cfg.use_mxfp8_lm_head = False
    GLOBAL_MX_CACHE.clear()
    was_training = model.training
    model.eval()
    results = []
    try:
        for tag, prompt in GENERATION_PROBES:
            ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(device)
            cur = ids.clone()
            for _ in range(max_new_tokens):
                out = model(input_ids=cur, use_cache=False, logits_to_keep=1)
                next_id = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                cur = torch.cat([cur, next_id], dim=1)
                if int(next_id.item()) == int(tokenizer.eos_token_id or 1):
                    break
            gen_text = tokenizer.decode(cur[0, ids.shape[1] :].tolist(), skip_special_tokens=True)
            rec = {
                "step": int(step),
                "tokens_seen": int(tokens_seen),
                "tag": tag,
                "prompt": prompt,
                "completion": gen_text,
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            results.append(rec)
            if out_jsonl is not None:
                with out_jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    finally:
        if was_training:
            model.train()
        cfg.use_mxfp8_linear, cfg.use_mxfp8_lm_head = saved
        GLOBAL_MX_CACHE.clear()
    return results


def _collect_non_grad_state(model: nn.Module) -> dict[str, torch.Tensor]:
    out = {}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            out[name] = p.detach().cpu().clone()
    return out


def _restore_non_grad_state(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    params = dict(model.named_parameters())
    for name, t in state.items():
        if name in params:
            params[name].data.copy_(t.to(device=params[name].device, dtype=params[name].dtype))


def save_rolling_checkpoint(
    ckpt_dir: Path,
    step: int,
    tokens_seen: int,
    wall_train_s: float,
    best_val_loss: float,
    model: nn.Module,
    opt: FastBF16MasterMuon,
    sampler_state: dict,
    eval_history: list[dict],
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest = ckpt_dir / "ckpt_latest.pt"
    prev = ckpt_dir / "ckpt_prev.pt"
    tmp = ckpt_dir / "ckpt_latest.pt.tmp"

    payload = {
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "wall_train_s": float(wall_train_s),
        "best_val_loss": float(best_val_loss),
        "non_grad_params": _collect_non_grad_state(model),
        "optimizer_state": opt.state_dict(),
        "sampler_state": sampler_state,
        "rng_cpu": torch.get_rng_state(),
        "rng_npu": torch.npu.get_rng_state() if hasattr(torch.npu, "get_rng_state") else None,
        "eval_history": eval_history,
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    t0 = time.perf_counter()
    torch.save(payload, str(tmp))
    if latest.exists():
        if prev.exists():
            prev.unlink(missing_ok=True)
        os.replace(latest, prev)
    os.replace(tmp, latest)
    dt = time.perf_counter() - t0
    sz_gb = latest.stat().st_size / (1024**3)
    print(f"[CKPT] Saved {latest.name} (step={step}, {sz_gb:.2f} GiB in {dt:.1f}s)", flush=True)
    return latest


def load_resume_checkpoint(ckpt_dir: Path, resume_arg: str) -> Optional[dict]:
    if not resume_arg or resume_arg == "none":
        return None
    if resume_arg == "auto":
        candidates = [ckpt_dir / "ckpt_latest.pt", ckpt_dir / "ckpt_prev.pt"]
    else:
        candidates = [Path(resume_arg)]
    for c in candidates:
        if c.exists():
            try:
                print(f"[RESUME] Loading checkpoint {c} ...", flush=True)
                obj = torch.load(str(c), map_location="cpu", weights_only=False)
                return obj
            except Exception as e:
                print(f"[RESUME WARN] Failed loading {c}: {e}", flush=True)
    return None


def compute_schedule(step: int, total_steps: int, warmup_steps: int, cooldown_start_step: int, lr_max: float, lr_min: float, gamma_base: float):
    """Pure function of step so resume is strictly invariant."""
    if step <= warmup_steps:
        lr = lr_max * (step / max(1, warmup_steps))
        use_mxfp8 = True
        gamma = gamma_base
    elif step <= cooldown_start_step:
        lr = lr_max
        use_mxfp8 = True
        gamma = gamma_base
    else:
        prog = (step - cooldown_start_step) / max(1, total_steps - cooldown_start_step)
        prog = min(1.0, max(0.0, prog))
        lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        use_mxfp8 = False
        gamma = 0.0
    return lr, use_mxfp8, gamma


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="md")
    p.add_argument("--run-dir", type=str, default="/workspace/infix-v1-train/runs/pretrain_15b")
    p.add_argument("--data-root", type=str, default="/workspace/infix-v1-train/data_15b")
    p.add_argument("--tokenizer-dir", type=str, default="/workspace/infix-v1-base-meta")
    p.add_argument("--val-web", type=str, default="/workspace/infix-v1-train/data/fineweb-edu-120m/val.bin")
    p.add_argument("--val-knowledge", type=str, default="/workspace/infix-v1-train/data/wikipedia-en-40m/val.bin")
    p.add_argument("--val-math", type=str, default="/workspace/infix-v1-train/data/finemath-4plus-35m/val.bin")
    p.add_argument("--weights", type=str, default="0.55,0.23,0.22")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--mbs", type=int, default=16)
    p.add_argument("--ga", type=int, default=8)
    p.add_argument("--total-steps", type=int, default=58880)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--cooldown-start-step", type=int, default=52992)
    p.add_argument("--lr-max", type=float, default=3.7e-4)
    p.add_argument("--lr-min", type=float, default=2.0e-5)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--router-bias-gamma", type=float, default=0.001)
    p.add_argument("--z-loss-weight", type=float, default=1e-4)
    p.add_argument("--mxfp8-lm-head", action="store_true")
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--eval-interval", type=int, default=960)
    p.add_argument("--eval-batches", type=int, default=64)
    p.add_argument("--eval-mbs", type=int, default=4)
    p.add_argument("--ckpt-interval", type=int, default=3840)
    p.add_argument("--log-every", type=int, default=64)
    p.add_argument("--sync-every", type=int, default=16)
    p.add_argument("--stop-after-step", type=int, default=0)
    p.add_argument("--no-probes", action="store_true")
    p.add_argument("--resume", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir)
    ckpt_dir = run_dir / "ckpts"
    hf_dir = run_dir / "hf_ckpts"
    metrics_path = run_dir / "metrics.jsonl"
    samples_path = run_dir / "samples.jsonl"
    cursors_path = run_dir / "committed_cursors.json"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    hf_dir.mkdir(parents=True, exist_ok=True)

    weights = tuple(float(x.strip()) for x in args.weights.split(","))
    assert len(weights) == 3, f"Expected 3 weights, got {weights}"
    tok_per_step = args.mbs * args.seq_len * args.ga

    device = torch.device("npu:0")
    torch.manual_seed(args.seed)
    torch.npu.manual_seed_all(args.seed)

    # Graceful termination handler
    stop_flag = {"requested": False, "sig": None}

    def _on_signal(signum, frame):
        print(f"\n[SIGNAL] Caught signal {signum}; will checkpoint & exit cleanly after current step...", flush=True)
        stop_flag["requested"] = True
        stop_flag["sig"] = signum

    signal.signal(signal.SIGTERM, _on_signal)
    signal.signal(signal.SIGINT, _on_signal)

    # Build model
    cfg = build_stage_config(
        args.preset, num_layers=10, n_routed_experts=64,
        num_experts_per_tok=4, attn_implementation="npu_fusion_attention",
    )
    model = InfixV1ForCausalLM(cfg)
    cast_infix_model_dtype(model, torch.bfloat16)
    verify_fp32_guard(model)
    p_stats = count_infix_params(model)
    model.to(device)

    fast_cfg = FastNPUConfig(
        use_triton_cswiglu=True,
        preshift_labels=True,
        use_mxfp8_linear=True,
        use_mxfp8_lm_head=bool(args.mxfp8_lm_head),
        use_mxfp8_moe=False,
        z_loss_weight=float(args.z_loss_weight),
    )
    patch_infix_fast_npu(model, fast_cfg)
    opt = FastBF16MasterMuon(
        model.named_parameters(),
        lr=args.lr_max,
        momentum=0.95,
        ns_steps=5,
        weight_decay=args.weight_decay,
        bf16_buf=True,
        qkv_sizes_map=extract_qkv_sizes_map(model),
    )
    moe_layers = [l.moe for l in model.model.layers if getattr(l, "is_moe_layer", False)]
    attn_layers = [l.self_attn for l in model.model.layers]

    val_bins = {
        "web": np.fromfile(args.val_web, dtype=np.uint32),
        "knowledge": np.fromfile(args.val_knowledge, dtype=np.uint32),
        "math": np.fromfile(args.val_math, dtype=np.uint32),
    }

    tokenizer = None
    if not args.no_probes:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir)

    # Resume check
    resumed = load_resume_checkpoint(ckpt_dir, args.resume)
    start_step = 0
    tokens_seen = 0
    wall_train_s = 0.0
    best_val_loss = float("inf")
    eval_history: list[dict] = []
    sampler_init_state = None
    if resumed is not None:
        start_step = int(resumed["step"])
        tokens_seen = int(resumed["tokens_seen"])
        wall_train_s = float(resumed["wall_train_s"])
        best_val_loss = float(resumed["best_val_loss"])
        eval_history = list(resumed.get("eval_history", []))
        sampler_init_state = resumed["sampler_state"]
        opt.load_state_dict(resumed["optimizer_state"])
        _restore_non_grad_state(model, resumed["non_grad_params"])
        verify_fp32_guard(model)
        if resumed.get("rng_cpu") is not None:
            torch.set_rng_state(resumed["rng_cpu"])
        if resumed.get("rng_npu") is not None and hasattr(torch.npu, "set_rng_state"):
            torch.npu.set_rng_state(resumed["rng_npu"])
        del resumed
        torch.npu.empty_cache()
        print(
            f"[RESUME OK] step={start_step:,}/{args.total_steps:,} tok={tokens_seen/1e9:.3f}B "
            f"wall={wall_train_s/3600:.2f}h best_val={best_val_loss:.5f}",
            flush=True,
        )
    else:
        print(
            f"[FRESH START] preset={args.preset} N_act={p_stats['active_non_embed']/1e6:.2f}M "
            f"N_tot={p_stats['non_embed']/1e6:.2f}M N_all={p_stats['total']/1e6:.2f}M | "
            f"steps={args.total_steps:,} tok_per_step={tok_per_step:,} total_tok={args.total_steps*tok_per_step/1e9:.3f}B | "
            f"weights={weights} lr={args.lr_max:.2e}->{args.lr_min:.2e} cooldown@{args.cooldown_start_step:,}",
            flush=True,
        )

    sampler = StreamingMultiDomainPrefetcher(
        data_root=args.data_root,
        seq_len=args.seq_len,
        mbs=args.mbs,
        base_weights=weights,
        device=device,
        committed_cursors_path=cursors_path,
        queue_depth=6,
        initial_state=sampler_init_state,
    )
    sampler.start()
    sampler.write_committed_cursors()

    def emit(rec: dict) -> None:
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def do_eval(tag: str, step_i: int) -> dict:
        nonlocal best_val_loss
        torch.npu.synchronize(device)
        t0 = time.perf_counter()
        losses = eval_multidomain_bf16(model, val_bins, args.seq_len, args.eval_mbs, args.eval_batches, device)
        torch.npu.synchronize(device)
        dt = time.perf_counter() - t0
        if losses["composite"] < best_val_loss:
            best_val_loss = losses["composite"]
        rec = {
            "type": "eval",
            "tag": tag,
            "step": int(step_i),
            "tokens_seen": int(tokens_seen),
            "tokens_by_domain": dict(sampler.committed_state["tokens_consumed"]),
            "val_web": float(losses["web"]),
            "val_knowledge": float(losses["knowledge"]),
            "val_math": float(losses["math"]),
            "val_loss": float(losses["composite"]),
            "val_ppl": float(math.exp(min(losses["composite"], 50.0))),
            "best_val_loss": float(best_val_loss),
            "wall_train_s": float(wall_train_s),
            "eval_s": float(dt),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        eval_history.append(rec)
        emit(rec)
        print(
            f"[EVAL:{tag}] step={step_i:05d} tok={tokens_seen/1e9:6.3f}B | "
            f"web={losses['web']:.4f} know={losses['knowledge']:.4f} math={losses['math']:.4f} "
            f"comp={losses['composite']:.5f} (ppl={rec['val_ppl']:.2f}) best={best_val_loss:.5f} ({dt:.1f}s)",
            flush=True,
        )
        return rec

    def do_checkpoint_and_export(step_i: int, tag: str, export_hf: bool = True) -> None:
        torch.npu.synchronize(device)
        sampler.write_committed_cursors()
        save_rolling_checkpoint(
            ckpt_dir, step_i, tokens_seen, wall_train_s, best_val_loss,
            model, opt, sampler.committed_state, eval_history,
        )
        if export_hf:
            tok_b = tokens_seen / 1e9
            out_hf = hf_dir / f"step_{step_i:06d}_{tok_b:.2f}B"
            t0 = time.perf_counter()
            save_hf_checkpoint(
                model,
                preset=args.preset,
                out_dir=out_hf,
                repo_root=REPO_ROOT,
                tokenizer_src=args.tokenizer_dir,
                extra_meta={
                    "tag": tag,
                    "step": int(step_i),
                    "tokens_seen": int(tokens_seen),
                    "tokens_by_domain": dict(sampler.committed_state["tokens_consumed"]),
                    "best_val_loss": float(best_val_loss),
                    "wall_train_s": float(wall_train_s),
                    "z_loss_weight": float(args.z_loss_weight),
                    "precision_mode": (
                        "mxfp8_full"
                        if (fast_cfg.use_mxfp8_linear and fast_cfg.use_mxfp8_lm_head)
                        else ("mxfp8_hid" if fast_cfg.use_mxfp8_linear else "bf16")
                    ),
                },
            )
            print(f"[HF EXPORT] {out_hf} ({time.perf_counter() - t0:.1f}s)", flush=True)
            if tokenizer is not None:
                probes = run_generation_probes(model, tokenizer, device, step_i, tokens_seen, out_jsonl=samples_path)
                print(f"[PROBE] step={step_i} saved {len(probes)} generations to {samples_path.name}", flush=True)

    # Initial eval on fresh run
    if start_step == 0:
        do_eval("step0", 0)

    model.train()
    torch.npu.reset_peak_memory_stats(device)
    prev_mxfp8: Optional[bool] = None
    win_start_t = time.perf_counter()
    win_start_step = start_step
    last_loss_val = float("nan")
    last_gnorm_val = float("nan")
    last_step_done = start_step

    try:
        for step in range(start_step + 1, args.total_steps + 1):
            last_step_done = step
            lr, use_mxfp8, gamma = compute_schedule(
                step, args.total_steps, args.warmup_steps,
                args.cooldown_start_step, args.lr_max, args.lr_min, args.router_bias_gamma,
            )
            if prev_mxfp8 is None or use_mxfp8 != prev_mxfp8:
                fast_cfg.use_mxfp8_linear = use_mxfp8
                fast_cfg.use_mxfp8_lm_head = use_mxfp8 and bool(args.mxfp8_lm_head)
                GLOBAL_MX_CACHE.clear()
                if prev_mxfp8 is not None:
                    on_label = "MXFP8-Full" if args.mxfp8_lm_head else "MXFP8-Hidden"
                    mode_from = on_label if prev_mxfp8 else "Pure BF16"
                    mode_to = on_label if use_mxfp8 else "Pure BF16"
                    print(f"[PRECISION_SWITCH] step={step} {mode_from} -> {mode_to} (gamma={gamma})", flush=True)
                prev_mxfp8 = use_mxfp8

            opt.set_lr(lr)
            opt.zero_grad()
            GLOBAL_MX_CACHE.clear()

            need_sync_log = (step % args.sync_every == 0) or (step % args.log_every == 0) or (step == start_step + 1) or (step == args.total_steps)
            ce_acc = torch.zeros((), dtype=torch.float32, device=device)
            zloss_acc = torch.zeros((), dtype=torch.float32, device=device)
            step_counts = [torch.zeros(m.num_experts, dtype=torch.float32, device=device) for m in moe_layers]

            for _ in range(args.ga):
                x, y = sampler.next_batch()
                out = model(input_ids=x, labels=y, use_cache=False)
                loss = out.loss / args.ga
                ce_mb = getattr(model, "_last_ce_loss", None)
                ce_acc.add_((ce_mb if ce_mb is not None else out.loss.detach().float()) / args.ga)
                zl_mb = getattr(model, "_last_z_loss", None)
                if zl_mb is not None:
                    zloss_acc.add_(zl_mb / args.ga)
                loss.backward()
                for i, m in enumerate(moe_layers):
                    if m.last_expert_counts is not None:
                        step_counts[i].add_(m.last_expert_counts.float())

            gnorm_t = opt.clip_grad_norm_(args.max_grad_norm)
            opt.step()

            if gamma > 0.0:
                with torch.no_grad():
                    for m, c in zip(moe_layers, step_counts):
                        m.router_bias.add_(gamma * torch.sign(c.mean() - c))

            tokens_seen += tok_per_step

            if need_sync_log:
                torch.npu.synchronize(device)
                now_t = time.perf_counter()
                last_loss_val = float(ce_acc.item())
                last_zloss_val = float(zloss_acc.item())
                lse_rms = math.sqrt(max(0.0, last_zloss_val / args.z_loss_weight)) if args.z_loss_weight > 0.0 else 0.0
                last_gnorm_val = float(gnorm_t.item())
                if not math.isfinite(last_loss_val) or not math.isfinite(last_zloss_val) or not math.isfinite(last_gnorm_val):
                    raise RuntimeError(
                        f"Non-finite value at step {step}: loss={last_loss_val}, z_loss={last_zloss_val}, gnorm={last_gnorm_val}"
                    )

                if step % args.log_every == 0 or step == start_step + 1 or step == args.total_steps:
                    dt_win = now_t - win_start_t
                    steps_win = max(1, step - win_start_step)
                    wall_train_s += dt_win
                    tps = (steps_win * tok_per_step) / max(dt_win, 1e-6)
                    step_ms = (dt_win * 1000.0) / steps_win
                    win_start_t = now_t
                    win_start_step = step

                    peak_hbm = torch.npu.max_memory_allocated(device) / (1024**3)
                    mr = sum(float((c.max() / c.mean().clamp_min(1e-6)).item()) for c in step_counts) / len(step_counts)
                    sink_abs = sum(float(a.softmax_offset.abs().mean().item()) for a in attn_layers if a.softmax_offset is not None) / len(attn_layers)
                    lm_std = float(model.lm_head.weight.detach().float().std().item())
                    nm_mean = float(model.model.norm.weight.detach().float().mean().item())
                    rem_tok = max(0, (args.total_steps - step) * tok_per_step)
                    eta_h = rem_tok / max(tps, 1.0) / 3600.0
                    pmode = (
                        "mxfp8_full"
                        if (use_mxfp8 and args.mxfp8_lm_head)
                        else ("mxfp8_hid" if use_mxfp8 else "bf16")
                    )

                    rec = {
                        "type": "train",
                        "step": int(step),
                        "tokens_seen": int(tokens_seen),
                        "tokens_by_domain": dict(sampler.committed_state["tokens_consumed"]),
                        "lr": float(lr),
                        "precision_mode": pmode,
                        "gamma": float(gamma),
                        "train_loss": float(last_loss_val),
                        "z_loss": float(last_zloss_val),
                        "lse_rms": float(lse_rms),
                        "grad_norm": float(last_gnorm_val),
                        "step_ms": float(step_ms),
                        "tok_per_s": float(tps),
                        "peak_hbm_gb": float(peak_hbm),
                        "moe_max_mean": float(mr),
                        "sink_abs_mean": float(sink_abs),
                        "lm_head_std": float(lm_std),
                        "final_norm_mean": float(nm_mean),
                        "wall_train_s": float(wall_train_s),
                        "eta_hours": float(eta_h),
                    }
                    emit(rec)
                    sampler.write_committed_cursors()
                    print(
                        f"step={step:05d}/{args.total_steps} tok={tokens_seen/1e9:6.3f}B [{pmode:10s}] | "
                        f"loss={last_loss_val:.4f} lse={lse_rms:.2f} gnorm={last_gnorm_val:.3f} lr={lr:.2e} | "
                        f"tps={tps:9,.0f} ({step_ms:6.1f}ms) hbm={peak_hbm:.2f}G | "
                        f"moe={mr:.2f} sink={sink_abs:.4f} lm={lm_std:.4f} nm={nm_mean:.2f} | eta={eta_h:.1f}h",
                        flush=True,
                    )

            # Eval triggers
            is_pre_cooldown = (step == args.cooldown_start_step)
            is_final = (step == args.total_steps)
            is_eval = is_pre_cooldown or is_final or (args.eval_interval > 0 and step % args.eval_interval == 0)
            if is_eval:
                tag = "final" if is_final else ("pre_cooldown" if is_pre_cooldown else "periodic")
                do_eval(tag, step)
                # Reset window timer so eval time does not pollute tok/s
                win_start_t = time.perf_counter()
                win_start_step = step

            # Checkpoint / HF export triggers
            is_ckpt = is_pre_cooldown or is_final or (args.ckpt_interval > 0 and step % args.ckpt_interval == 0)
            if is_ckpt:
                tag = "final" if is_final else ("pre_cooldown" if is_pre_cooldown else "milestone")
                do_checkpoint_and_export(step, tag, export_hf=True)
                verify_fp32_guard(model)
                win_start_t = time.perf_counter()
                win_start_step = step

            if stop_flag["requested"] or (args.stop_after_step > 0 and step >= args.stop_after_step):
                reason = f"signal_{stop_flag['sig']}" if stop_flag["requested"] else f"stop_after_{args.stop_after_step}"
                print(f"[STOP] Graceful stop ({reason}) at step={step}. Saving checkpoint...", flush=True)
                if not is_ckpt:
                    do_checkpoint_and_export(step, reason, export_hf=False)
                break

        if start_step < args.total_steps and not stop_flag["requested"]:
            verify_fp32_guard(model)
            if last_step_done == args.total_steps:
                print(f"[COMPLETE] Finished {args.total_steps:,} steps ({tokens_seen/1e9:.3f}B tokens) in {wall_train_s/3600:.2f}h!", flush=True)
    finally:
        sampler.stop()


if __name__ == "__main__":
    main()
