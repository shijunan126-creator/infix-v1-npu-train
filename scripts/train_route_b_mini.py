#!/usr/bin/env python3
"""Production Route B trainer for InfiX-V1 mini (1.965B / 243.4M act) grand_max.

Two phases:
  --phase a3_s1_s3  : 2-die HCCL explicit-bucketed DDP on Ascend 910_9362 (A3).
                      Runs 6L InfiGrow stages S1 -> G1(topk 2->4) -> S2 -> G2(E 32->64) -> S3
                      in Pure BF16 with verified A3 flags (fast_engram + deferred_rms).
                      Uses RankStridedMultiDomainPrefetcher (Rank 0: even shards, Rank 1: odd)
                      for strictly disjoint single-epoch reading. Exports s3_handoff_*.pt
                      for seamless handoff to A5.
  --phase a5_s4     : Single-card Ascend 950PR (A5) trainer.
                      Supports --init-from-s3 <path> (loads S3 strict=True + engram_canon_lut,
                      runs G3 grow_depth_stack_patched 6L->10L), MXFP8-Hidden during stable
                      training, Pure-BF16 cooldown when --decay-ratio > 0, and exact --resume auto.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch_npu  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from infix_v1 import InfixV1ForCausalLM, cast_infix_model_dtype  # noqa: E402
from infix_v1.arch_variants import (  # noqa: E402
    ArchConfig,
    apply_arch_variants,
    collect_arch_telemetry,
    count_arch_params,
    grow_depth_stack_patched,
    grow_experts_patched,
    set_arch_telemetry_enabled,
    verify_arch_fp32_guard,
)
from infix_v1.curriculum import DOMAINS  # noqa: E402
from infix_v1.fast_npu import (  # noqa: E402
    FastBF16MasterMuon,
    FastNPUConfig,
    GLOBAL_MX_CACHE,
    extract_qkv_sizes_map,
    patch_infix_fast_npu,
)
from infix_v1.growth import build_stage_config, grow_topk  # noqa: E402
from scripts.train_long_npu import (  # noqa: E402
    StreamingMultiDomainPrefetcher,
    eval_multidomain_bf16,
)

# Verified per-device fast flags from results_route_b_verify/a3_unit.json & a5_unit.json
A3_FAST_FLAGS = {
    "fast_engram": True,
    "fast_engram_bf16_gate": True,
    "fast_engram_mxfp8": False,
    "fast_mhc_sinkhorn": False,  # hung bishengir-compile on triton 3.2.0 / 910_9362
    "fast_mhc_mixin": False,     # 0.22x slower on 910_9362
    "fast_mhc_mixout": False,    # 0.28x slower on 910_9362
    "fast_mhc_deferred_rms": True,  # 3.49x faster on 910_9362
}

A5_FAST_FLAGS = {
    "fast_engram": True,
    "fast_engram_bf16_gate": True,
    "fast_engram_mxfp8": True,
    "fast_mhc_sinkhorn": False,  # kept False for strict sharp-b_res precision safety
    "fast_mhc_mixin": True,      # 2.98x faster on 950PR
    "fast_mhc_mixout": True,     # 1.55x faster on 950PR
    "fast_mhc_deferred_rms": True,  # 8.42x faster on 950PR
}


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    t0 = time.perf_counter()
    torch.save(payload, str(tmp))
    os.replace(tmp, path)
    return time.perf_counter() - t0


def _extract_engram_lut(model: nn.Module) -> tuple[Optional[torch.Tensor], Optional[int]]:
    eng_mods = getattr(model.model, "engram_modules", None)
    if not eng_mods:
        return None, None
    first_eng = next(iter(eng_mods.values()))
    lut = first_eng.canon_lut.detach().cpu().clone()
    uniq = getattr(model, "_engram_n_canon", None)
    return lut, int(uniq) if uniq is not None else None


def _manifest_of_state_dict(sd: dict[str, torch.Tensor]) -> dict[str, dict[str, Any]]:
    return {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in sorted(sd.items())}


class RankStridedMultiDomainPrefetcher(StreamingMultiDomainPrefetcher):
    """Multi-rank disjoint shard reader: rank r reads shard_r, shard_{r+W}, shard_{r+2W}, ..."""

    def __init__(
        self,
        *args,
        rank: int = 0,
        world_size: int = 1,
        **kwargs,
    ) -> None:
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        doms = tuple(kwargs.get("domains", DOMAINS))
        if kwargs.get("initial_state") is None and self.world_size > 1:
            kwargs["initial_state"] = {
                "shard_idx": {d: self.rank for d in doms},
                "offset_tok": {d: 0 for d in doms},
                "tokens_consumed": {d: 0 for d in doms},
                "deficit": {d: 0.0 for d in doms},
                "exhausted": {d: False for d in doms},
            }
        super().__init__(*args, **kwargs)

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
            if now - warned_at >= 15.0:
                print(f"[DATA WAIT r={self.rank}] Waiting for {p}...", flush=True)
                warned_at = now
            time.sleep(1.0)
        mm = np.memmap(p, dtype=np.uint32, mode="r")
        self._mm_cache[key] = mm
        cur = self.shard_idx[d]
        stale = [k for k in self._mm_cache if k[0] == d and k[1] < cur - self.world_size]
        for k in stale:
            del self._mm_cache[k]
        return mm

    def _read_sequence(self, d: str) -> Optional[np.ndarray]:
        """Read stride tokens within rank's strided shard sequence (step += world_size)."""
        need = self.stride
        s_idx = self.shard_idx[d]
        off = self.offset_tok[d]
        mm = self._open_shard(d, s_idx, wait_if_missing=True)
        if mm is None:
            return None

        if off + need <= len(mm):
            out = mm[off : off + need].astype(np.int64, copy=True)
            off += self.seq_len
            if off >= len(mm):
                off -= len(mm)
                s_idx += self.world_size
            self.shard_idx[d] = s_idx
            self.offset_tok[d] = off
            self.tokens_consumed[d] += self.seq_len
            return out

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
                tmp_s += self.world_size
                tmp_o = 0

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
                s_idx += self.world_size
                off = 0

        self.shard_idx[d] = s_idx
        self.offset_tok[d] = off
        self.tokens_consumed[d] += self.seq_len
        return np.concatenate(parts, axis=0)


@torch.no_grad()
def _allreduce_grads_bucketed(model: nn.Module, world_size: int, bucket_mb: int = 64) -> None:
    """Deterministic post-accumulation bucketed gradient AllReduce across all ranks."""
    if world_size <= 1:
        return
    by_dtype: dict[torch.dtype, list[torch.nn.Parameter]] = {}
    for p in model.parameters():
        if not p.requires_grad:
            continue
        by_dtype.setdefault(p.dtype, []).append(p)

    inv_ws = 1.0 / float(world_size)
    for dtype in sorted(by_dtype.keys(), key=str):
        plist = by_dtype[dtype]
        elem_bytes = torch.tensor([], dtype=dtype).element_size()
        max_elems = max(1, (bucket_mb * 1024 * 1024) // elem_bytes)
        bucket: list[torch.nn.Parameter] = []
        bucket_elems = 0

        def _flush(b: list[torch.nn.Parameter]) -> None:
            if not b:
                return
            total = sum(p.numel() for p in b)
            flat = torch.empty(total, dtype=dtype, device=b[0].device)
            off = 0
            for p in b:
                n = p.numel()
                if p.grad is not None:
                    flat[off : off + n].copy_(p.grad.reshape(-1))
                else:
                    flat[off : off + n].zero_()
                off += n
            dist.all_reduce(flat, op=dist.ReduceOp.SUM)
            flat.mul_(inv_ws)
            off = 0
            for p in b:
                n = p.numel()
                if p.grad is None:
                    p.grad = flat[off : off + n].view_as(p).clone()
                else:
                    p.grad.copy_(flat[off : off + n].view_as(p))
                off += n

        for p in plist:
            n = p.numel()
            if bucket and bucket_elems + n > max_elems:
                _flush(bucket)
                bucket = []
                bucket_elems = 0
            bucket.append(p)
            bucket_elems += n
        _flush(bucket)


def _compute_wsd_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    lr_max: float,
    lr_min: float,
    rewarm_points: list[tuple[int, int, float]],
) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return lr_max * (step / warmup_steps)
    for bound_step, rw_len, start_frac in rewarm_points:
        if bound_step < step <= bound_step + rw_len:
            local = step - bound_step
            start = start_frac * lr_max
            return start + (lr_max - start) * (local / max(1, rw_len))
    decay_start = total_steps - decay_steps
    if decay_steps > 0 and step > decay_start:
        prog = min(1.0, max(0.0, (step - decay_start) / max(1, decay_steps)))
        return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
    return lr_max


def _build_mini_stage(
    num_layers: int,
    n_routed: int,
    top_k: int,
    use_mxfp8_hid: bool,
    fast_flags: dict[str, bool],
    device: torch.device,
    tokenizer_dir: Optional[str],
    seed: int,
    z_loss_weight: float,
    canon_lut_override: Optional[torch.Tensor] = None,
    canon_unique_override: Optional[int] = None,
    use_mxfp8_moe: bool = False,
    use_mxfp8_lm_head: bool = False,
    scale_alg: int = 0,
    lm_head_chunk_tokens: int = 0,
    lm_head_two_gemm_dw: bool = True,
) -> tuple[InfixV1ForCausalLM, FastNPUConfig, ArchConfig]:
    torch.manual_seed(seed)
    torch.npu.manual_seed_all(seed)
    cfg = build_stage_config(
        "mini",
        num_layers=num_layers,
        n_routed_experts=n_routed,
        num_experts_per_tok=top_k,
        attn_implementation="npu_fusion_attention",
    )
    model = InfixV1ForCausalLM(cfg)
    cast_infix_model_dtype(model, torch.bfloat16)
    model.to(device)
    fast_cfg = FastNPUConfig(
        use_triton_cswiglu=True,
        preshift_labels=True,
        use_mxfp8_linear=bool(use_mxfp8_hid),
        use_mxfp8_lm_head=bool(use_mxfp8_lm_head),
        use_mxfp8_moe=bool(use_mxfp8_moe),
        z_loss_weight=float(z_loss_weight),
        scale_alg=int(scale_alg),
        lm_head_chunk_tokens=int(lm_head_chunk_tokens),
        lm_head_two_gemm_dw=bool(lm_head_two_gemm_dw),
    )
    patch_infix_fast_npu(model, fast_cfg)
    acfg = ArchConfig(
        use_mhc=True,
        mhc_n=4,
        mhc_sinkhorn_iters=10,
        use_engram=True,
        engram_lr_mult=3.0,
        gated_attn_mode="headwise",
        use_canon=True,
        canon_kernel=4,
        use_value_res=True,
        **fast_flags,
    )
    apply_arch_variants(
        model,
        acfg,
        tokenizer_dir=tokenizer_dir,
        canon_lut_override=canon_lut_override,
        canon_unique_override=canon_unique_override,
    )
    verify_arch_fp32_guard(model)
    return model, fast_cfg, acfg


def _load_resume_ckpt(ckpt_dir: Path, resume_arg: str) -> Optional[dict]:
    if not resume_arg or resume_arg == "none":
        return None
    if resume_arg == "auto":
        cands = [ckpt_dir / "ckpt_latest.pt", ckpt_dir / "ckpt_prev.pt"]
    else:
        cands = [Path(resume_arg)]
    for c in cands:
        if c.exists():
            try:
                print(f"[RESUME] Loading {c} ...", flush=True)
                return torch.load(str(c), map_location="cpu", weights_only=False)
            except Exception as e:
                print(f"[RESUME WARN] Failed loading {c}: {e}", flush=True)
    return None


def _save_rolling_ckpt(
    ckpt_dir: Path,
    payload: dict[str, Any],
) -> tuple[Path, float, float]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    latest = ckpt_dir / "ckpt_latest.pt"
    prev = ckpt_dir / "ckpt_prev.pt"
    tmp = ckpt_dir / "ckpt_latest.pt.tmp"
    t0 = time.perf_counter()
    torch.save(payload, str(tmp))
    if latest.exists():
        if prev.exists():
            prev.unlink(missing_ok=True)
        os.replace(latest, prev)
    os.replace(tmp, latest)
    dt = time.perf_counter() - t0
    sz_gb = latest.stat().st_size / (1024 ** 3)
    return latest, sz_gb, dt


def _write_global_cursors(
    cursors_path: Path,
    states_per_rank: list[dict],
    domains: tuple[str, ...] = DOMAINS,
) -> None:
    payload = {
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "domains": {
            d: {
                "shard_idx": int(min(s["shard_idx"][d] for s in states_per_rank)),
                "offset_tok": int(min(s["offset_tok"][d] for s in states_per_rank)),
                "tokens_consumed": int(sum(s["tokens_consumed"][d] for s in states_per_rank)),
                "exhausted": bool(all(s["exhausted"][d] for s in states_per_rank)),
            }
            for d in domains
        },
    }
    _atomic_write_json(cursors_path, payload)


def _parse_domains(spec: str) -> tuple[str, ...]:
    return tuple(d.strip() for d in spec.split(",") if d.strip())


def _load_val_bins(args: argparse.Namespace, active_domains: tuple[str, ...]) -> dict[str, np.ndarray]:
    path_map = {
        "web": args.val_web,
        "knowledge": args.val_knowledge,
        "math": args.val_math,
        "zh": args.val_zh,
        "code": args.val_code,
    }
    out: dict[str, np.ndarray] = {}
    for d in active_domains:
        vp = path_map.get(d, "")
        if not vp:
            raise ValueError(f"Missing --val-{d} argument for active domain {d!r}")
        out[d] = np.fromfile(vp, dtype=np.uint32)
    return out


def _format_eval_losses(losses: dict[str, float], active_domains: tuple[str, ...]) -> str:
    abbr = {"web": "web", "knowledge": "know", "math": "math", "zh": "zh", "code": "code"}
    parts = [f"{abbr.get(d, d)}={losses[d]:.4f}" for d in active_domains]
    if "composite3" in losses and len(active_domains) > 3:
        parts.append(f"comp3={losses['composite3']:.5f}")
    return " ".join(parts)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["a3_s1_s3", "a3_s3_ext", "a5_s4"], required=True)
    p.add_argument("--run-dir", type=str, required=True)
    p.add_argument("--data-root", type=str, required=True)
    p.add_argument("--domains", type=str, default="web,knowledge,math")
    p.add_argument("--val-web", type=str, required=True)
    p.add_argument("--val-knowledge", type=str, required=True)
    p.add_argument("--val-math", type=str, required=True)
    p.add_argument("--val-zh", type=str, default="")
    p.add_argument("--val-code", type=str, default="")
    p.add_argument("--tokenizer-dir", type=str, required=True)
    p.add_argument("--weights", type=str, default="0.55,0.23,0.22")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--mbs", type=int, default=4)
    p.add_argument("--ga", type=int, default=16)
    # A3 Baton 1 stage steps (262,144 global tok/step on 2-die m4g16 -> 7.000B tokens)
    p.add_argument("--s1-steps", type=int, default=8576)
    p.add_argument("--s2-steps", type=int, default=7248)
    p.add_argument("--s3-steps", type=int, default=10880)
    # A3 Baton 1b S3 continuation steps (e.g. 9600 steps ~= 2.52B tokens ~= 17.0h on A3)
    p.add_argument("--s3-ext-steps", type=int, default=9600)
    # A5 Baton 2/3 total steps
    p.add_argument("--s4-steps", type=int, default=73000)
    p.add_argument("--init-from-s3", type=str, default="")
    p.add_argument("--use-mxfp8-hid", action="store_true")
    p.add_argument("--use-mxfp8-moe", action="store_true")
    p.add_argument("--use-mxfp8-lm-head", action="store_true")
    p.add_argument("--scale-alg", type=int, default=0)
    p.add_argument("--lm-head-chunk-tokens", type=int, default=0)
    p.add_argument("--lm-head-one-gemm-dw", action="store_true")
    p.add_argument("--fast-mhc-sinkhorn", action="store_true")
    p.add_argument("--fast-mhc-tilelang", action="store_true")
    p.add_argument("--fast-canon-tilelang", action="store_true")
    p.add_argument("--fast-engram-tilelang", action="store_true")
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--decay-ratio", type=float, default=0.0)
    p.add_argument("--lr-max", type=float, default=3.0e-4)
    p.add_argument("--lr-min", type=float, default=1.5e-5)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--z-loss-weight", type=float, default=1e-4)
    p.add_argument("--router-bias-gamma", type=float, default=0.002)
    p.add_argument("--noise-scale", type=float, default=0.01)
    p.add_argument("--eval-interval", type=int, default=1024)
    p.add_argument("--eval-batches", type=int, default=64)
    p.add_argument("--eval-mbs", type=int, default=2)
    p.add_argument("--ckpt-interval", type=int, default=512)
    p.add_argument("--log-every", type=int, default=16)
    p.add_argument("--sync-every", type=int, default=8)
    p.add_argument("--stop-after-step", type=int, default=0)
    p.add_argument("--resume", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _export_s3_handoff(
    handoff_dir: Path,
    tag: str,
    model: nn.Module,
    acfg: ArchConfig,
    step: int,
    tokens_seen: int,
    active_flops: float,
    states_per_rank: list[dict],
) -> None:
    sd_cpu = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    lut_cpu, lut_uniq = _extract_engram_lut(model)
    payload = {
        "model": sd_cpu,
        "arch_cfg": acfg.__dict__,
        "stage": "S3",
        "preset": "mini",
        "step": int(step),
        "tokens_seen": int(tokens_seen),
        "active_flops": float(active_flops),
        "engram_canon_lut": lut_cpu,
        "engram_n_canon": lut_uniq,
        "sampler_states_per_rank": states_per_rank,
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out_p = handoff_dir / f"s3_handoff_{tag}.pt"
    dt = _atomic_torch_save(out_p, payload)
    sz_gb = out_p.stat().st_size / (1024 ** 3)
    _atomic_write_json(handoff_dir / "s3_manifest.json", _manifest_of_state_dict(sd_cpu))
    print(f"[HANDOFF] Saved {out_p.name} ({sz_gb:.2f} GiB in {dt:.1f}s)", flush=True)


def run_a3_s1_s3(args: argparse.Namespace) -> None:
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device(f"npu:{local_rank}")
    torch.npu.set_device(device)
    if world_size > 1:
        dist.init_process_group(backend="hccl", init_method="env://")

    run_dir = Path(args.run_dir)
    ckpt_dir = run_dir / "ckpts"
    handoff_dir = run_dir / "handoff"
    metrics_path = run_dir / "metrics.jsonl"
    cursors_path = run_dir / "committed_cursors.json"
    if rank == 0:
        for d in (run_dir, ckpt_dir, handoff_dir):
            d.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    stop_flag = {"requested": False, "sig": None}

    def _on_sig(signum, frame):
        if rank == 0:
            print(f"\n[SIGNAL] Caught {signum}; will checkpoint cleanly after current step...", flush=True)
        stop_flag["requested"] = True
        stop_flag["sig"] = int(signum)

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    active_domains = _parse_domains(args.domains)
    weights = tuple(float(x.strip()) for x in args.weights.split(","))
    assert len(weights) == len(active_domains), f"weights len {len(weights)} != domains len {len(active_domains)}"
    global_tok_per_step = args.mbs * args.seq_len * args.ga * world_size

    stages = [
        {"stage_id": 1, "num_layers": 6, "n_routed": 32, "top_k": 2, "steps": args.s1_steps,
         "start_step": 1, "end_step": args.s1_steps, "rw_len": 0, "rw_frac": 0.0},
        {"stage_id": 2, "num_layers": 6, "n_routed": 32, "top_k": 4, "steps": args.s2_steps,
         "start_step": args.s1_steps + 1, "end_step": args.s1_steps + args.s2_steps, "rw_len": 64, "rw_frac": 0.10},
        {"stage_id": 3, "num_layers": 6, "n_routed": 64, "top_k": 4, "steps": args.s3_steps,
         "start_step": args.s1_steps + args.s2_steps + 1,
         "end_step": args.s1_steps + args.s2_steps + args.s3_steps, "rw_len": 64, "rw_frac": 0.10},
    ]
    total_steps = stages[-1]["end_step"]
    decay_steps = int(round(total_steps * args.decay_ratio)) if args.decay_ratio > 0 else 0
    rewarm_points = [
        (stages[i - 1]["end_step"], stages[i]["rw_len"], stages[i]["rw_frac"])
        for i in range(1, len(stages))
        if stages[i]["rw_len"] > 0
    ]
    stage_end_set = {s["end_step"]: s["stage_id"] for s in stages[:-1]}

    resumed = _load_resume_ckpt(ckpt_dir, args.resume)
    if resumed is not None:
        start_step = int(resumed["step"])
        cur_stage_idx = int(resumed["stage_idx"])
        tokens_seen = int(resumed["tokens_seen"])
        active_flops = float(resumed["active_flops"])
        wall_train_s = float(resumed["wall_train_s"])
        best_val_loss = float(resumed["best_val_loss"])
        eval_history = list(resumed.get("eval_history", []))
        lut_ov = resumed.get("engram_canon_lut")
        uniq_ov = resumed.get("engram_n_canon")
        per_rank_states = resumed.get("sampler_states_per_rank", [])
        init_sampler_state = per_rank_states[rank] if rank < len(per_rank_states) else None
        tok_dir_init = None if lut_ov is not None else args.tokenizer_dir
    else:
        start_step = 0
        cur_stage_idx = 0
        tokens_seen = 0
        active_flops = 0.0
        wall_train_s = 0.0
        best_val_loss = float("inf")
        eval_history = []
        lut_ov = None
        uniq_ov = None
        init_sampler_state = None
        tok_dir_init = args.tokenizer_dir

    s_init = stages[cur_stage_idx]
    model, fast_cfg, acfg = _build_mini_stage(
        num_layers=s_init["num_layers"],
        n_routed=s_init["n_routed"],
        top_k=s_init["top_k"],
        use_mxfp8_hid=False,
        fast_flags=A3_FAST_FLAGS,
        device=device,
        tokenizer_dir=tok_dir_init,
        seed=args.seed,
        z_loss_weight=args.z_loss_weight,
        canon_lut_override=lut_ov,
        canon_unique_override=uniq_ov,
    )

    if resumed is not None:
        model.load_state_dict(resumed["model"], strict=True)
        verify_arch_fp32_guard(model)

    if world_size > 1:
        with torch.no_grad():
            for p in model.parameters():
                dist.broadcast(p.data, src=0)
            for b in model.buffers():
                dist.broadcast(b.data, src=0)

    opt = FastBF16MasterMuon(
        model.named_parameters(),
        lr=args.lr_max,
        momentum=0.95,
        ns_steps=5,
        weight_decay=args.weight_decay,
        bf16_buf=True,
        engram_lr_mult=3.0,
        qkv_sizes_map=extract_qkv_sizes_map(model),
    )

    moe_layers = [l.moe for l in model.model.layers if getattr(l, "is_moe_layer", False)]
    attn_layers = [l.self_attn for l in model.model.layers]
    ema_counts = [torch.zeros(m.num_experts, dtype=torch.float32, device=device) for m in moe_layers]

    if resumed is not None:
        opt.load_state_dict(resumed["optimizer_state"])
        saved_ema = resumed.get("ema_counts")
        if saved_ema is not None and len(saved_ema) == len(ema_counts):
            for i, e in enumerate(saved_ema):
                if tuple(e.shape) == tuple(ema_counts[i].shape):
                    ema_counts[i].copy_(e.to(device=device, dtype=torch.float32))
                elif rank == 0:
                    print(f"[RESUME] Skipping stale ema_counts[{i}] shape={tuple(e.shape)} != {tuple(ema_counts[i].shape)}", flush=True)
        del resumed
        torch.npu.empty_cache()

    def _gather_sampler_states(samp: RankStridedMultiDomainPrefetcher) -> list[dict]:
        st = samp._snapshot_state() if not samp._thread else dict(samp.committed_state)
        if world_size <= 1:
            return [st]
        out: list[Any] = [None] * world_size
        dist.all_gather_object(out, st)
        return out

    val_bins = None
    if rank == 0:
        val_bins = _load_val_bins(args, active_domains)

    sampler = RankStridedMultiDomainPrefetcher(
        data_root=args.data_root,
        seq_len=args.seq_len,
        mbs=args.mbs,
        base_weights=weights,
        device=device,
        committed_cursors_path=None,
        queue_depth=4,
        initial_state=init_sampler_state,
        domains=active_domains,
        rank=rank,
        world_size=world_size,
    )
    sampler.start()

    init_states = _gather_sampler_states(sampler)
    if rank == 0:
        _write_global_cursors(cursors_path, init_states, domains=active_domains)
        p_stats = count_arch_params(model)
        print(
            f"[A3_START] step={start_step}/{total_steps} stage=S{s_init['stage_id']} "
            f"ws={world_size} gtok/step={global_tok_per_step:,} total_tok={total_steps*global_tok_per_step/1e9:.3f}B | "
            f"N_tot={p_stats['total_params']/1e6:.1f}M N_act={p_stats['active_non_embed']/1e6:.2f}M | "
            f"lr={args.lr_max:.2e} decay={args.decay_ratio} flags={A3_FAST_FLAGS}",
            flush=True,
        )

    def emit(rec: dict[str, Any]) -> None:
        if rank == 0:
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

    def do_eval(tag: str, step_i: int, cur_stage: dict) -> None:
        nonlocal best_val_loss
        if world_size > 1:
            dist.barrier()
        if rank == 0 and val_bins is not None:
            set_arch_telemetry_enabled(model, False)
            torch.npu.synchronize(device)
            t0 = time.perf_counter()
            losses = eval_multidomain_bf16(model, val_bins, args.seq_len, args.eval_mbs, args.eval_batches, device)
            torch.npu.synchronize(device)
            dt = time.perf_counter() - t0
            if losses["composite"] < best_val_loss:
                best_val_loss = losses["composite"]
            rec = {
                "type": "eval",
                "phase": "a3_s1_s3",
                "tag": tag,
                "stage": cur_stage["stage_id"],
                "step": int(step_i),
                "tokens_seen": int(tokens_seen),
                "active_flops": float(active_flops),
                **{f"val_{d}": float(losses[d]) for d in active_domains},
                "val_loss": float(losses["composite"]),
                "val_loss3": float(losses.get("composite3", losses["composite"])),
                "val_ppl": float(math.exp(min(losses["composite"], 50.0))),
                "best_val_loss": float(best_val_loss),
                "wall_train_s": float(wall_train_s),
                "eval_s": float(dt),
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            eval_history.append(rec)
            emit(rec)
            print(
                f"[EVAL:{tag}] step={step_i:05d} S{cur_stage['stage_id']} tok={tokens_seen/1e9:5.3f}B | "
                f"{_format_eval_losses(losses, active_domains)} "
                f"comp={losses['composite']:.5f} (ppl={rec['val_ppl']:.2f}) ({dt:.1f}s)",
                flush=True,
            )
        if world_size > 1:
            dist.barrier()

    def do_save(step_i: int, cur_stage: dict, export_handoff: bool = False, handoff_tag: str = "latest") -> None:
        torch.npu.synchronize(device)
        states_all = _gather_sampler_states(sampler)
        if rank == 0:
            _write_global_cursors(cursors_path, states_all, domains=active_domains)
            lut_cpu, lut_uniq = _extract_engram_lut(model)
            payload = {
                "step": int(step_i),
                "stage_idx": int(cur_stage_idx),
                "stage_id": int(cur_stage["stage_id"]),
                "tokens_seen": int(tokens_seen),
                "active_flops": float(active_flops),
                "wall_train_s": float(wall_train_s),
                "best_val_loss": float(best_val_loss),
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer_state": opt.state_dict(),
                "ema_counts": [e.detach().cpu() for e in ema_counts],
                "sampler_states_per_rank": states_all,
                "eval_history": eval_history,
                "engram_canon_lut": lut_cpu,
                "engram_n_canon": lut_uniq,
                "arch_cfg": acfg.__dict__,
                "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            p_ck, sz_gb, dt = _save_rolling_ckpt(ckpt_dir, payload)
            print(f"[CKPT] Saved {p_ck.name} (step={step_i}, S{cur_stage['stage_id']}, {sz_gb:.2f} GiB in {dt:.1f}s)", flush=True)
            if export_handoff and cur_stage["stage_id"] == 3:
                _export_s3_handoff(handoff_dir, handoff_tag, model, acfg, step_i, tokens_seen, active_flops, states_all)
        if world_size > 1:
            dist.barrier()

    if start_step == 0:
        do_eval("step0", 0, stages[cur_stage_idx])

    model.train()
    torch.npu.reset_peak_memory_stats(device)
    win_start_t = time.perf_counter()
    win_start_step = start_step
    last_step_done = start_step

    try:
        for step in range(start_step + 1, total_steps + 1):
            last_step_done = step
            cur_stage = stages[cur_stage_idx]
            lr = _compute_wsd_lr(
                step, total_steps, args.warmup_steps, decay_steps,
                args.lr_max, args.lr_min, rewarm_points,
            )
            gamma = float(args.router_bias_gamma)
            opt.set_lr(lr)
            opt.zero_grad()
            GLOBAL_MX_CACHE.clear()

            want_tel = (step % args.log_every == 0) or (step == start_step + 1) or (step == total_steps)
            set_arch_telemetry_enabled(model, want_tel)
            need_sync = (
                (step % args.sync_every == 0)
                or (step % args.log_every == 0)
                or (step == start_step + 1)
                or (step in stage_end_set)
                or (args.eval_interval > 0 and step % args.eval_interval == 0)
                or (args.ckpt_interval > 0 and step % args.ckpt_interval == 0)
                or (step == total_steps)
            )

            ce_acc = torch.zeros((), dtype=torch.float32, device=device)
            zl_acc = torch.zeros((), dtype=torch.float32, device=device)
            step_counts = [torch.zeros(m.num_experts, dtype=torch.float32, device=device) for m in moe_layers]

            for _ in range(args.ga):
                x, y = sampler.next_batch()
                out = model(input_ids=x, labels=y, use_cache=False)
                loss = out.loss / args.ga
                ce_mb = getattr(model, "_last_ce_loss", None)
                ce_acc.add_((ce_mb if ce_mb is not None else out.loss.detach().float()) / args.ga)
                zl_mb = getattr(model, "_last_z_loss", None)
                if zl_mb is not None:
                    zl_acc.add_(zl_mb / args.ga)
                loss.backward()
                for i, m in enumerate(moe_layers):
                    if m.last_expert_counts is not None:
                        step_counts[i].add_(m.last_expert_counts.float())

            _allreduce_grads_bucketed(model, world_size, bucket_mb=64)
            gnorm_t = opt.clip_grad_norm_(args.max_grad_norm)
            opt.step()

            for i, c in enumerate(step_counts):
                if world_size > 1:
                    dist.all_reduce(c, op=dist.ReduceOp.SUM)
                if cur_stage["stage_id"] == 2:
                    ema_counts[i].mul_(0.99).add_(c, alpha=0.01)
                if gamma > 0.0:
                    with torch.no_grad():
                        moe_layers[i].router_bias.add_(gamma * torch.sign(c.mean() - c))

            tokens_seen += global_tok_per_step
            # Exact active non-embed params cached per stage
            n_act_stage = count_arch_params(model)["active_non_embed"] if (step == start_step + 1) else cur_stage.get("_n_act", 151966844)
            cur_stage["_n_act"] = n_act_stage
            active_flops += 6.0 * float(n_act_stage) * float(global_tok_per_step)

            if need_sync:
                if world_size > 1:
                    dist.all_reduce(ce_acc, op=dist.ReduceOp.SUM)
                    dist.all_reduce(zl_acc, op=dist.ReduceOp.SUM)
                    ce_acc.mul_(1.0 / float(world_size))
                    zl_acc.mul_(1.0 / float(world_size))
                torch.npu.synchronize(device)
                now_t = time.perf_counter()
                lv = float(ce_acc.item())
                zv = float(zl_acc.item())
                gv = float(gnorm_t.item())
                lse_rms = math.sqrt(max(0.0, zv / args.z_loss_weight)) if args.z_loss_weight > 0.0 else 0.0
                if not math.isfinite(lv) or not math.isfinite(zv) or not math.isfinite(gv):
                    raise RuntimeError(f"Non-finite at step {step}: loss={lv} z={zv} g={gv}")

                if step % args.log_every == 0 or step == start_step + 1 or step == total_steps:
                    dt_win = now_t - win_start_t
                    sw = max(1, step - win_start_step)
                    wall_train_s += dt_win
                    tps = (sw * global_tok_per_step) / max(dt_win, 1e-6)
                    step_ms = (dt_win * 1000.0) / sw
                    win_start_t = now_t
                    win_start_step = step

                    pk_hbm = torch.npu.max_memory_allocated(device) / (1024 ** 3)
                    mr = sum(float((c.max() / c.mean().clamp_min(1e-6)).item()) for c in step_counts) / max(1, len(step_counts))
                    arch_tel = collect_arch_telemetry(model)
                    eta_h = ((total_steps - step) * step_ms) / 3_600_000.0

                    states_all = _gather_sampler_states(sampler)
                    if rank == 0:
                        _write_global_cursors(cursors_path, states_all, domains=active_domains)
                    rec = {
                        "type": "train",
                        "phase": "a3_s1_s3",
                        "stage": cur_stage["stage_id"],
                        "step": int(step),
                        "tokens_seen": int(tokens_seen),
                        "active_flops": float(active_flops),
                        "lr": float(lr),
                        "train_loss": lv,
                        "z_loss": zv,
                        "lse_rms": lse_rms,
                        "grad_norm": gv,
                        "step_ms": step_ms,
                        "tok_per_s": tps,
                        "peak_hbm_gb": pk_hbm,
                        "moe_max_mean": mr,
                        "wall_train_s": wall_train_s,
                        "eta_hours": eta_h,
                        **arch_tel,
                    }
                    emit(rec)
                    if rank == 0:
                        extra = ""
                        if "mhc_diag_mean" in arch_tel:
                            extra += f" mhc_d={arch_tel['mhc_diag_mean']:.3f}/e={arch_tel['mhc_sk_err_max']:.1e}"
                        if "engram_gate_mean" in arch_tel:
                            extra += f" eng_g={arch_tel['engram_gate_mean']:.3f}"
                        print(
                            f"[A3:S{cur_stage['stage_id']}] step={step:05d}/{total_steps} tok={tokens_seen/1e9:5.3f}B | "
                            f"loss={lv:.4f} lse={lse_rms:.2f} g={gv:.3f} lr={lr:.2e} | "
                            f"tps={tps:7,.0f} ({step_ms:5.0f}ms) hbm={pk_hbm:.1f}G moe={mr:.2f}{extra} | eta={eta_h:.1f}h",
                            flush=True,
                        )

            # Eval
            if (args.eval_interval > 0 and step % args.eval_interval == 0) or step == total_steps:
                tag = "final" if step == total_steps else "periodic"
                do_eval(tag, step, cur_stage)
                win_start_t = time.perf_counter()
                win_start_step = step

            # Stage growth (G1: topk 2->4, G2: E 32->64)
            if step in stage_end_set:
                next_stage = stages[cur_stage_idx + 1]
                prev_stage = cur_stage
                if rank == 0:
                    print(f"[GROWTH] S{prev_stage['stage_id']} -> S{next_stage['stage_id']} at step={step}", flush=True)
                do_eval(f"pre_g{prev_stage['stage_id']}", step, prev_stage)
                if prev_stage["stage_id"] == 1:
                    grow_topk(model, next_stage["top_k"])
                    ema_counts = [torch.zeros(m.num_experts, dtype=torch.float32, device=device) for m in moe_layers]
                elif prev_stage["stage_id"] == 2:
                    grow_experts_patched(
                        model, opt, next_stage["n_routed"], ema_counts,
                        noise_scale=args.noise_scale, seed=args.seed + step,
                    )
                    ema_counts = [torch.zeros(m.num_experts, dtype=torch.float32, device=device) for m in moe_layers]
                    if world_size > 1:
                        with torch.no_grad():
                            for p in model.parameters():
                                dist.broadcast(p.data, src=0)
                cur_stage_idx += 1
                do_eval(f"post_g{prev_stage['stage_id']}", step, stages[cur_stage_idx])
                do_save(step, stages[cur_stage_idx], export_handoff=(stages[cur_stage_idx]["stage_id"] == 3), handoff_tag="latest")
                win_start_t = time.perf_counter()
                win_start_step = step

            # Periodic checkpoint (+ S3 handoff export)
            is_final = (step == total_steps)
            if (args.ckpt_interval > 0 and step % args.ckpt_interval == 0) or is_final:
                do_save(
                    step, stages[cur_stage_idx],
                    export_handoff=(stages[cur_stage_idx]["stage_id"] == 3),
                    handoff_tag=("final" if is_final else "latest"),
                )
                win_start_t = time.perf_counter()
                win_start_step = step

            # Synchronized stop check
            stop_int = torch.tensor([1 if (stop_flag["requested"] or (args.stop_after_step > 0 and step >= args.stop_after_step)) else 0], dtype=torch.int32, device=device)
            if world_size > 1:
                dist.all_reduce(stop_int, op=dist.ReduceOp.MAX)
            if int(stop_int.item()) > 0:
                if rank == 0:
                    print(f"[STOP] Graceful stop at step={step}. Saving checkpoint...", flush=True)
                do_save(step, stages[cur_stage_idx], export_handoff=(stages[cur_stage_idx]["stage_id"] == 3), handoff_tag="latest")
                break

        if last_step_done == total_steps and not stop_flag["requested"] and rank == 0:
            print(f"[COMPLETE:A3] Finished {total_steps:,} steps ({tokens_seen/1e9:.3f}B tokens) in {wall_train_s/3600:.2f}h!", flush=True)
    finally:
        sampler.stop()
        if world_size > 1:
            dist.destroy_process_group()


def run_a3_s3_ext(args: argparse.Namespace) -> None:
    """2-die A3 HCCL DDP continuation of Stage S3 (6L / 64E / top-4) from s3_handoff_*.pt."""
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device(f"npu:{local_rank}")
    torch.npu.set_device(device)
    if world_size > 1:
        dist.init_process_group(backend="hccl", init_method="env://")

    run_dir = Path(args.run_dir)
    ckpt_dir = run_dir / "ckpts"
    handoff_dir = run_dir / "handoff"
    metrics_path = run_dir / "metrics.jsonl"
    cursors_path = run_dir / "committed_cursors.json"
    if rank == 0:
        for d in (run_dir, ckpt_dir, handoff_dir):
            d.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    stop_flag = {"requested": False, "sig": None}

    def _on_sig(signum, frame):
        if rank == 0:
            print(f"\n[SIGNAL] Caught {signum}; will checkpoint cleanly after current step...", flush=True)
        stop_flag["requested"] = True
        stop_flag["sig"] = int(signum)

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    active_domains = _parse_domains(args.domains)
    weights = tuple(float(x.strip()) for x in args.weights.split(","))
    assert len(weights) == len(active_domains), f"weights len {len(weights)} != domains len {len(active_domains)}"
    global_tok_per_step = args.mbs * args.seq_len * args.ga * world_size
    total_steps = int(args.s3_ext_steps)
    decay_steps = int(round(total_steps * args.decay_ratio)) if args.decay_ratio > 0 else 0
    rewarm_pts = [(0, int(args.warmup_steps), 0.05)] if args.warmup_steps > 0 else []

    resumed = _load_resume_ckpt(ckpt_dir, args.resume)
    if resumed is not None:
        start_step = int(resumed["step"])
        tokens_seen = int(resumed["tokens_seen"])
        active_flops = float(resumed["active_flops"])
        wall_train_s = float(resumed["wall_train_s"])
        best_val_loss = float(resumed["best_val_loss"])
        eval_history = list(resumed.get("eval_history", []))
        lut_ov = resumed.get("engram_canon_lut")
        uniq_ov = resumed.get("engram_n_canon")
        per_rank_states = resumed.get("sampler_states_per_rank", [])
        init_sampler_state = per_rank_states[rank] if rank < len(per_rank_states) else None
        tok_dir_init = None if lut_ov is not None else args.tokenizer_dir
        init_sd = resumed["model"]
        init_opt_sd = resumed["optimizer_state"]
        del resumed
    else:
        assert args.init_from_s3, "--init-from-s3 is required for a fresh a3_s3_ext run"
        handoff = torch.load(args.init_from_s3, map_location="cpu", weights_only=False)
        start_step = 0
        tokens_seen = int(handoff.get("tokens_seen", 0))
        active_flops = float(handoff.get("active_flops", 0.0))
        wall_train_s = 0.0
        best_val_loss = float("inf")
        eval_history = []
        lut_ov = handoff.get("engram_canon_lut")
        uniq_ov = handoff.get("engram_n_canon")
        init_sampler_state = None
        tok_dir_init = None if lut_ov is not None else args.tokenizer_dir
        init_sd = handoff["model"]
        init_opt_sd = None
        del handoff

    model, fast_cfg, acfg = _build_mini_stage(
        num_layers=6,
        n_routed=64,
        top_k=4,
        use_mxfp8_hid=False,
        fast_flags=A3_FAST_FLAGS,
        device=device,
        tokenizer_dir=tok_dir_init,
        seed=args.seed,
        z_loss_weight=args.z_loss_weight,
        canon_lut_override=lut_ov,
        canon_unique_override=uniq_ov,
    )
    model.load_state_dict(init_sd, strict=True)
    del init_sd
    verify_arch_fp32_guard(model)

    if world_size > 1:
        with torch.no_grad():
            for p in model.parameters():
                dist.broadcast(p.data, src=0)
            for b in model.buffers():
                dist.broadcast(b.data, src=0)

    opt = FastBF16MasterMuon(
        model.named_parameters(),
        lr=args.lr_max,
        momentum=0.95,
        ns_steps=5,
        weight_decay=args.weight_decay,
        bf16_buf=True,
        engram_lr_mult=3.0,
        qkv_sizes_map=extract_qkv_sizes_map(model),
    )
    if init_opt_sd is not None:
        opt.load_state_dict(init_opt_sd)
        del init_opt_sd
    torch.npu.empty_cache()

    moe_layers = [l.moe for l in model.model.layers if getattr(l, "is_moe_layer", False)]
    n_act = count_arch_params(model)["active_non_embed"]

    def _gather_sampler_states(samp: RankStridedMultiDomainPrefetcher) -> list[dict]:
        st = samp._snapshot_state() if not samp._thread else dict(samp.committed_state)
        if world_size <= 1:
            return [st]
        out: list[Any] = [None] * world_size
        dist.all_gather_object(out, st)
        return out

    val_bins = _load_val_bins(args, active_domains) if rank == 0 else None
    sampler = RankStridedMultiDomainPrefetcher(
        data_root=args.data_root,
        seq_len=args.seq_len,
        mbs=args.mbs,
        base_weights=weights,
        device=device,
        committed_cursors_path=None,
        queue_depth=4,
        initial_state=init_sampler_state,
        domains=active_domains,
        rank=rank,
        world_size=world_size,
    )
    sampler.start()

    init_states = _gather_sampler_states(sampler)
    if rank == 0:
        _write_global_cursors(cursors_path, init_states, domains=active_domains)
        p_stats = count_arch_params(model)
        print(
            f"[A3_EXT_START] step={start_step}/{total_steps} tokens_seen={tokens_seen/1e9:.3f}B "
            f"domains={list(active_domains)} weights={list(weights)} ws={world_size} "
            f"gtok/step={global_tok_per_step:,} add_tok={total_steps*global_tok_per_step/1e9:.3f}B | "
            f"N_tot={p_stats['total_params']/1e6:.1f}M N_act={n_act/1e6:.2f}M | "
            f"lr={args.lr_max:.2e} warmup={args.warmup_steps} decay={args.decay_ratio}",
            flush=True,
        )

    def emit(rec: dict[str, Any]) -> None:
        if rank == 0:
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

    def do_eval(tag: str, step_i: int) -> None:
        nonlocal best_val_loss
        if world_size > 1:
            dist.barrier()
        if rank == 0 and val_bins is not None:
            set_arch_telemetry_enabled(model, False)
            torch.npu.synchronize(device)
            t0 = time.perf_counter()
            losses = eval_multidomain_bf16(model, val_bins, args.seq_len, args.eval_mbs, args.eval_batches, device)
            torch.npu.synchronize(device)
            dt = time.perf_counter() - t0
            best_val_loss = min(best_val_loss, losses["composite"])
            rec = {
                "type": "eval",
                "phase": "a3_s3_ext",
                "tag": tag,
                "stage": 3,
                "step": int(step_i),
                "tokens_seen": int(tokens_seen),
                "active_flops": float(active_flops),
                **{f"val_{d}": float(losses[d]) for d in active_domains},
                "val_loss": float(losses["composite"]),
                "val_loss3": float(losses.get("composite3", losses["composite"])),
                "val_ppl": float(math.exp(min(losses["composite"], 50.0))),
                "best_val_loss": float(best_val_loss),
                "wall_train_s": float(wall_train_s),
                "eval_s": float(dt),
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            eval_history.append(rec)
            emit(rec)
            print(
                f"[EVAL:{tag}] step={step_i:05d} S3_EXT tok={tokens_seen/1e9:5.3f}B | "
                f"{_format_eval_losses(losses, active_domains)} "
                f"comp={losses['composite']:.5f} (ppl={rec['val_ppl']:.2f}) ({dt:.1f}s)",
                flush=True,
            )
        if world_size > 1:
            dist.barrier()

    def do_save(step_i: int, handoff_tag: str = "latest") -> None:
        torch.npu.synchronize(device)
        states_all = _gather_sampler_states(sampler)
        if rank == 0:
            _write_global_cursors(cursors_path, states_all, domains=active_domains)
            lut_cpu, lut_uniq = _extract_engram_lut(model)
            payload = {
                "step": int(step_i),
                "stage_idx": 2,
                "stage_id": 3,
                "tokens_seen": int(tokens_seen),
                "active_flops": float(active_flops),
                "wall_train_s": float(wall_train_s),
                "best_val_loss": float(best_val_loss),
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer_state": opt.state_dict(),
                "sampler_states_per_rank": states_all,
                "eval_history": eval_history,
                "engram_canon_lut": lut_cpu,
                "engram_n_canon": lut_uniq,
                "arch_cfg": acfg.__dict__,
                "domains": list(active_domains),
                "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            }
            p_ck, sz_gb, dt = _save_rolling_ckpt(ckpt_dir, payload)
            print(f"[CKPT] Saved {p_ck.name} (step={step_i}, S3_EXT, {sz_gb:.2f} GiB in {dt:.1f}s)", flush=True)
            _export_s3_handoff(handoff_dir, handoff_tag, model, acfg, step_i, tokens_seen, active_flops, states_all)
        if world_size > 1:
            dist.barrier()

    if start_step == 0:
        do_eval("init_s3_ext", 0)

    model.train()
    torch.npu.reset_peak_memory_stats(device)
    win_start_t = time.perf_counter()
    win_start_step = start_step
    last_step_done = start_step

    try:
        for step in range(start_step + 1, total_steps + 1):
            last_step_done = step
            lr = _compute_wsd_lr(
                step, total_steps, 0, decay_steps,
                args.lr_max, args.lr_min, rewarm_pts,
            )
            gamma = float(args.router_bias_gamma)
            opt.set_lr(lr)
            opt.zero_grad()
            GLOBAL_MX_CACHE.clear()

            want_tel = (step % args.log_every == 0) or (step == start_step + 1) or (step == total_steps)
            set_arch_telemetry_enabled(model, want_tel)
            need_sync = (
                (step % args.sync_every == 0)
                or (step % args.log_every == 0)
                or (step == start_step + 1)
                or (args.eval_interval > 0 and step % args.eval_interval == 0)
                or (args.ckpt_interval > 0 and step % args.ckpt_interval == 0)
                or (step == total_steps)
            )

            ce_acc = torch.zeros((), dtype=torch.float32, device=device)
            zl_acc = torch.zeros((), dtype=torch.float32, device=device)
            step_counts = [torch.zeros(m.num_experts, dtype=torch.float32, device=device) for m in moe_layers]

            for _ in range(args.ga):
                x, y = sampler.next_batch()
                out = model(input_ids=x, labels=y, use_cache=False)
                loss = out.loss / args.ga
                ce_mb = getattr(model, "_last_ce_loss", None)
                ce_acc.add_((ce_mb if ce_mb is not None else out.loss.detach().float()) / args.ga)
                zl_mb = getattr(model, "_last_z_loss", None)
                if zl_mb is not None:
                    zl_acc.add_(zl_mb / args.ga)
                loss.backward()
                for i, m in enumerate(moe_layers):
                    if m.last_expert_counts is not None:
                        step_counts[i].add_(m.last_expert_counts.float())

            _allreduce_grads_bucketed(model, world_size, bucket_mb=64)
            gnorm_t = opt.clip_grad_norm_(args.max_grad_norm)
            opt.step()

            for i, c in enumerate(step_counts):
                if world_size > 1:
                    dist.all_reduce(c, op=dist.ReduceOp.SUM)
                if gamma > 0.0:
                    with torch.no_grad():
                        moe_layers[i].router_bias.add_(gamma * torch.sign(c.mean() - c))

            tokens_seen += global_tok_per_step
            active_flops += 6.0 * float(n_act) * float(global_tok_per_step)

            if need_sync:
                if world_size > 1:
                    dist.all_reduce(ce_acc, op=dist.ReduceOp.SUM)
                    dist.all_reduce(zl_acc, op=dist.ReduceOp.SUM)
                    ce_acc.mul_(1.0 / float(world_size))
                    zl_acc.mul_(1.0 / float(world_size))
                torch.npu.synchronize(device)
                now_t = time.perf_counter()
                lv = float(ce_acc.item())
                zv = float(zl_acc.item())
                gv = float(gnorm_t.item())
                lse_rms = math.sqrt(max(0.0, zv / args.z_loss_weight)) if args.z_loss_weight > 0.0 else 0.0
                if not math.isfinite(lv) or not math.isfinite(zv) or not math.isfinite(gv):
                    raise RuntimeError(f"Non-finite at step {step}: loss={lv} z={zv} g={gv}")

                if step % args.log_every == 0 or step == start_step + 1 or step == total_steps:
                    dt_win = now_t - win_start_t
                    sw = max(1, step - win_start_step)
                    wall_train_s += dt_win
                    tps = (sw * global_tok_per_step) / max(dt_win, 1e-6)
                    step_ms = (dt_win * 1000.0) / sw
                    win_start_t = now_t
                    win_start_step = step

                    pk_hbm = torch.npu.max_memory_allocated(device) / (1024 ** 3)
                    mr = sum(float((c.max() / c.mean().clamp_min(1e-6)).item()) for c in step_counts) / max(1, len(step_counts))
                    arch_tel = collect_arch_telemetry(model)
                    eta_h = ((total_steps - step) * step_ms) / 3_600_000.0

                    states_all = _gather_sampler_states(sampler)
                    if rank == 0:
                        _write_global_cursors(cursors_path, states_all, domains=active_domains)
                    rec = {
                        "type": "train",
                        "phase": "a3_s3_ext",
                        "stage": 3,
                        "step": int(step),
                        "tokens_seen": int(tokens_seen),
                        "active_flops": float(active_flops),
                        "lr": float(lr),
                        "train_loss": lv,
                        "z_loss": zv,
                        "lse_rms": lse_rms,
                        "grad_norm": gv,
                        "step_ms": step_ms,
                        "tok_per_s": tps,
                        "peak_hbm_gb": pk_hbm,
                        "moe_max_mean": mr,
                        "wall_train_s": wall_train_s,
                        "eta_hours": eta_h,
                        **arch_tel,
                    }
                    emit(rec)
                    if rank == 0:
                        extra = ""
                        if "mhc_diag_mean" in arch_tel:
                            extra += f" mhc_d={arch_tel['mhc_diag_mean']:.3f}/e={arch_tel['mhc_sk_err_max']:.1e}"
                        if "engram_gate_mean" in arch_tel:
                            extra += f" eng_g={arch_tel['engram_gate_mean']:.3f}"
                        print(
                            f"[A3:S3_EXT] step={step:05d}/{total_steps} tok={tokens_seen/1e9:5.3f}B | "
                            f"loss={lv:.4f} lse={lse_rms:.2f} g={gv:.3f} lr={lr:.2e} | "
                            f"tps={tps:7,.0f} ({step_ms:5.0f}ms) hbm={pk_hbm:.1f}G moe={mr:.2f}{extra} | eta={eta_h:.1f}h",
                            flush=True,
                        )

            if (args.eval_interval > 0 and step % args.eval_interval == 0) or step == total_steps:
                do_eval("final" if step == total_steps else "periodic", step)
                win_start_t = time.perf_counter()
                win_start_step = step

            is_final = (step == total_steps)
            if (args.ckpt_interval > 0 and step % args.ckpt_interval == 0) or is_final:
                do_save(step, handoff_tag=("final" if is_final else "latest"))
                win_start_t = time.perf_counter()
                win_start_step = step

            stop_int = torch.tensor(
                [1 if (stop_flag["requested"] or (args.stop_after_step > 0 and step >= args.stop_after_step)) else 0],
                dtype=torch.int32, device=device,
            )
            if world_size > 1:
                dist.all_reduce(stop_int, op=dist.ReduceOp.MAX)
            if int(stop_int.item()) > 0:
                if rank == 0:
                    print(f"[STOP] Graceful stop at step={step}. Saving checkpoint...", flush=True)
                do_save(step, handoff_tag="latest")
                break

        if last_step_done == total_steps and not stop_flag["requested"] and rank == 0:
            print(f"[COMPLETE:A3_EXT] Finished {total_steps:,} steps ({tokens_seen/1e9:.3f}B tokens) in {wall_train_s/3600:.2f}h!", flush=True)
    finally:
        sampler.stop()
        if world_size > 1:
            dist.destroy_process_group()


def run_a5_s4(args: argparse.Namespace) -> None:
    """Single-card A5 Baton 2/3: loads S3 handoff -> G3(6L->10L) -> S4 + optional cooldown."""
    device = torch.device("npu:0")
    torch.npu.set_device(device)
    run_dir = Path(args.run_dir)
    ckpt_dir = run_dir / "ckpts"
    metrics_path = run_dir / "metrics.jsonl"
    cursors_path = run_dir / "committed_cursors.json"
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    stop_flag = {"requested": False, "sig": None}

    def _on_sig(signum, frame):
        print(f"\n[SIGNAL] Caught {signum}; will checkpoint cleanly after current step...", flush=True)
        stop_flag["requested"] = True
        stop_flag["sig"] = int(signum)

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    active_domains = _parse_domains(args.domains)
    weights = tuple(float(x.strip()) for x in args.weights.split(","))
    assert len(weights) == len(active_domains), f"weights len {len(weights)} != domains len {len(active_domains)}"
    tok_per_step = args.mbs * args.seq_len * args.ga
    total_steps = int(args.s4_steps)
    decay_steps = int(round(total_steps * args.decay_ratio)) if args.decay_ratio > 0 else 0
    cooldown_start = total_steps - decay_steps
    a5_flags = dict(A5_FAST_FLAGS)
    a5_flags["fast_engram_mxfp8"] = bool(args.use_mxfp8_hid)
    a5_flags["fast_mhc_sinkhorn"] = bool(args.fast_mhc_sinkhorn)
    a5_flags["fast_mhc_tilelang"] = bool(args.fast_mhc_tilelang)
    a5_flags["fast_canon_tilelang"] = bool(args.fast_canon_tilelang)
    a5_flags["fast_engram_tilelang"] = bool(args.fast_engram_tilelang)

    resumed = _load_resume_ckpt(ckpt_dir, args.resume)
    if resumed is not None:
        start_step = int(resumed["step"])
        tokens_seen = int(resumed["tokens_seen"])
        active_flops = float(resumed["active_flops"])
        wall_train_s = float(resumed["wall_train_s"])
        best_val_loss = float(resumed["best_val_loss"])
        eval_history = list(resumed.get("eval_history", []))
        lut_ov = resumed.get("engram_canon_lut")
        uniq_ov = resumed.get("engram_n_canon")
        init_sampler_state = resumed.get("sampler_state")

        model, fast_cfg, acfg = _build_mini_stage(
            10, 64, 4, bool(args.use_mxfp8_hid), a5_flags, device,
            tokenizer_dir=None if lut_ov is not None else args.tokenizer_dir,
            seed=args.seed, z_loss_weight=args.z_loss_weight,
            canon_lut_override=lut_ov, canon_unique_override=uniq_ov,
            use_mxfp8_moe=bool(args.use_mxfp8_moe),
            use_mxfp8_lm_head=bool(args.use_mxfp8_lm_head),
            scale_alg=int(args.scale_alg),
            lm_head_chunk_tokens=int(args.lm_head_chunk_tokens),
            lm_head_two_gemm_dw=not bool(args.lm_head_one_gemm_dw),
        )
        model.load_state_dict(resumed["model"], strict=True)
        opt = FastBF16MasterMuon(
            model.named_parameters(), lr=args.lr_max, momentum=0.95, ns_steps=5,
            weight_decay=args.weight_decay, bf16_buf=True, engram_lr_mult=3.0,
            qkv_sizes_map=extract_qkv_sizes_map(model),
        )
        opt.load_state_dict(resumed["optimizer_state"])
        del resumed
        torch.npu.empty_cache()
    else:
        assert args.init_from_s3, "--init-from-s3 is required for a fresh a5_s4 run"
        handoff = torch.load(args.init_from_s3, map_location="cpu", weights_only=False)
        lut_ov = handoff.get("engram_canon_lut")
        uniq_ov = handoff.get("engram_n_canon")
        start_step = 0
        tokens_seen = int(handoff.get("tokens_seen", 0))
        active_flops = float(handoff.get("active_flops", 0.0))
        wall_train_s = 0.0
        best_val_loss = float("inf")
        eval_history = []
        init_sampler_state = None

        model_s3, fast_cfg, acfg = _build_mini_stage(
            6, 64, 4, bool(args.use_mxfp8_hid), a5_flags, device,
            tokenizer_dir=None if lut_ov is not None else args.tokenizer_dir,
            seed=args.seed, z_loss_weight=args.z_loss_weight,
            canon_lut_override=lut_ov, canon_unique_override=uniq_ov,
            use_mxfp8_moe=bool(args.use_mxfp8_moe),
            use_mxfp8_lm_head=bool(args.use_mxfp8_lm_head),
            scale_alg=int(args.scale_alg),
            lm_head_chunk_tokens=int(args.lm_head_chunk_tokens),
            lm_head_two_gemm_dw=not bool(args.lm_head_one_gemm_dw),
        )
        model_s3.load_state_dict(handoff["model"], strict=True)
        del handoff
        opt_s3 = FastBF16MasterMuon(
            model_s3.named_parameters(), lr=args.lr_max, momentum=0.95, ns_steps=5,
            weight_decay=args.weight_decay, bf16_buf=True, engram_lr_mult=3.0,
            qkv_sizes_map=extract_qkv_sizes_map(model_s3),
        )
        t_cfg = build_stage_config("mini", num_layers=10, n_routed_experts=64, num_experts_per_tok=4, attn_implementation="npu_fusion_attention")
        model, opt, g3_ev = grow_depth_stack_patched(model_s3, opt_s3, t_cfg, fast_cfg, acfg, device)
        print(f"[G3 DONE] 6L->10L in {g3_ev['growth_wall_s']:.2f}s", flush=True)

    moe_layers = [l.moe for l in model.model.layers if getattr(l, "is_moe_layer", False)]
    val_bins = _load_val_bins(args, active_domains)
    sampler = StreamingMultiDomainPrefetcher(
        data_root=args.data_root, seq_len=args.seq_len, mbs=args.mbs,
        base_weights=weights, device=device, committed_cursors_path=cursors_path,
        queue_depth=6, initial_state=init_sampler_state, domains=active_domains,
    )
    sampler.start()
    n_act = count_arch_params(model)["active_non_embed"]
    rewarm_pts = [(0, min(200, args.warmup_steps), 0.10)] if start_step == 0 else []

    def emit(rec: dict[str, Any]) -> None:
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    def do_eval(tag: str, step_i: int) -> None:
        nonlocal best_val_loss
        losses = eval_multidomain_bf16(model, val_bins, args.seq_len, args.eval_mbs, args.eval_batches, device)
        best_val_loss = min(best_val_loss, losses["composite"])
        rec = {
            "type": "eval", "phase": "a5_s4", "tag": tag, "step": int(step_i),
            "tokens_seen": int(tokens_seen),
            **{f"val_{d}": float(losses[d]) for d in active_domains},
            "val_loss": float(losses["composite"]),
            "val_loss3": float(losses.get("composite3", losses["composite"])),
            "val_ppl": float(math.exp(min(losses["composite"], 50.0))),
            "best_val_loss": float(best_val_loss), "wall_train_s": float(wall_train_s),
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        eval_history.append(rec)
        emit(rec)
        print(
            f"[EVAL:{tag}] step={step_i:05d} tok={tokens_seen/1e9:5.3f}B | "
            f"{_format_eval_losses(losses, active_domains)} comp={losses['composite']:.5f} (ppl={rec['val_ppl']:.2f})",
            flush=True,
        )

    def do_save(step_i: int) -> None:
        torch.npu.synchronize(device)
        sampler.write_committed_cursors()
        lut_cpu, lut_uniq = _extract_engram_lut(model)
        payload = {
            "step": int(step_i), "tokens_seen": int(tokens_seen),
            "active_flops": float(active_flops), "wall_train_s": float(wall_train_s),
            "best_val_loss": float(best_val_loss),
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer_state": opt.state_dict(),
            "sampler_state": dict(sampler.committed_state),
            "eval_history": eval_history,
            "engram_canon_lut": lut_cpu, "engram_n_canon": lut_uniq,
            "arch_cfg": acfg.__dict__,
            "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        p_ck, sz_gb, dt = _save_rolling_ckpt(ckpt_dir, payload)
        print(f"[CKPT] Saved {p_ck.name} (step={step_i}, {sz_gb:.2f} GiB in {dt:.1f}s)", flush=True)

    if start_step == 0:
        do_eval("post_g3_init", 0)

    model.train()
    win_start_t = time.perf_counter()
    win_start_step = start_step
    try:
        for step in range(start_step + 1, total_steps + 1):
            in_cooldown = (decay_steps > 0 and step > cooldown_start)
            use_mx_hid = bool(args.use_mxfp8_hid) and not in_cooldown
            use_mx_moe = bool(args.use_mxfp8_moe) and not in_cooldown
            use_mx_lm = bool(args.use_mxfp8_lm_head) and not in_cooldown
            if (
                fast_cfg.use_mxfp8_linear != use_mx_hid
                or fast_cfg.use_mxfp8_moe != use_mx_moe
                or fast_cfg.use_mxfp8_lm_head != use_mx_lm
            ):
                fast_cfg.use_mxfp8_linear = use_mx_hid
                fast_cfg.use_mxfp8_moe = use_mx_moe
                fast_cfg.use_mxfp8_lm_head = use_mx_lm
                eng_mods = getattr(model.model, "engram_modules", None)
                if eng_mods is not None:
                    for eng in eng_mods.values():
                        eng.use_mxfp8_proj = use_mx_hid
                GLOBAL_MX_CACHE.clear()
                print(
                    f"[PRECISION] step={step} use_mxfp8_linear={use_mx_hid} "
                    f"use_mxfp8_moe={use_mx_moe} use_mxfp8_lm_head={use_mx_lm}",
                    flush=True,
                )
            lr = _compute_wsd_lr(step, total_steps, 0, decay_steps, args.lr_max, args.lr_min, rewarm_pts)
            gamma = 0.0 if in_cooldown else float(args.router_bias_gamma)
            opt.set_lr(lr)
            opt.zero_grad()
            GLOBAL_MX_CACHE.clear()
            ce_acc = torch.zeros((), dtype=torch.float32, device=device)
            zl_acc = torch.zeros((), dtype=torch.float32, device=device)
            step_counts = [torch.zeros(m.num_experts, dtype=torch.float32, device=device) for m in moe_layers]
            for _ in range(args.ga):
                x, y = sampler.next_batch()
                out = model(input_ids=x, labels=y, use_cache=False)
                (out.loss / args.ga).backward()
                ce_acc.add_(getattr(model, "_last_ce_loss", out.loss.detach().float()) / args.ga)
                zl_mb = getattr(model, "_last_z_loss", None)
                if zl_mb is not None:
                    zl_acc.add_(zl_mb / args.ga)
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
            active_flops += 6.0 * float(n_act) * float(tok_per_step)

            if step % args.log_every == 0 or step == start_step + 1 or step == total_steps:
                torch.npu.synchronize(device)
                now_t = time.perf_counter()
                dt_win = now_t - win_start_t
                sw = max(1, step - win_start_step)
                wall_train_s += dt_win
                tps = (sw * tok_per_step) / max(dt_win, 1e-6)
                win_start_t = now_t
                win_start_step = step
                lv, zv, gv = float(ce_acc.item()), float(zl_acc.item()), float(gnorm_t.item())
                lse_rms = math.sqrt(max(0.0, zv / args.z_loss_weight)) if args.z_loss_weight > 0.0 else 0.0
                if not math.isfinite(lv) or not math.isfinite(gv):
                    raise RuntimeError(f"Non-finite at step {step}: loss={lv} g={gv}")
                mr = sum(float((c.max() / c.mean().clamp_min(1e-6)).item()) for c in step_counts) / max(1, len(step_counts))
                pk = torch.npu.max_memory_allocated(device) / (1024 ** 3)
                eta_h = ((total_steps - step) * (dt_win / sw)) / 3600.0
                sampler.write_committed_cursors()
                emit({
                    "type": "train", "phase": "a5_s4", "step": int(step), "tokens_seen": int(tokens_seen),
                    "lr": float(lr), "train_loss": lv, "lse_rms": lse_rms, "grad_norm": gv,
                    "tok_per_s": tps, "peak_hbm_gb": pk, "moe_max_mean": mr, "wall_train_s": wall_train_s,
                })
                print(f"[A5:S4] step={step:05d}/{total_steps} tok={tokens_seen/1e9:5.3f}B | loss={lv:.4f} lse={lse_rms:.2f} g={gv:.3f} lr={lr:.2e} | tps={tps:7,.0f} hbm={pk:.1f}G moe={mr:.2f} | eta={eta_h:.1f}h", flush=True)

            if (args.eval_interval > 0 and step % args.eval_interval == 0) or step == cooldown_start or step == total_steps:
                do_eval("final" if step == total_steps else ("pre_cooldown" if step == cooldown_start else "periodic"), step)
                win_start_t = time.perf_counter()
                win_start_step = step
            if (args.ckpt_interval > 0 and step % args.ckpt_interval == 0) or step == total_steps:
                do_save(step)
                win_start_t = time.perf_counter()
                win_start_step = step
            if stop_flag["requested"] or (args.stop_after_step > 0 and step >= args.stop_after_step):
                print(f"[STOP] Graceful stop at step={step}", flush=True)
                do_save(step)
                break
    finally:
        sampler.stop()


def main() -> None:
    args = parse_args()
    if args.phase == "a3_s1_s3":
        run_a3_s1_s3(args)
    elif args.phase == "a3_s3_ext":
        run_a3_s3_ext(args)
    else:
        run_a5_s4(args)


if __name__ == "__main__":
    main()
