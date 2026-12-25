#!/usr/bin/env python3
"""Real 100-step FineWeb-Edu convergence parity validation (Baseline vs Opt BF16 vs MXFP8)."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch_npu

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from infix_v1 import InfixV1ForCausalLM, cast_infix_model_dtype  # noqa: E402
from infix_v1.fast_npu import (  # noqa: E402
    FastBF16MasterMuon,
    FastNPUConfig,
    GLOBAL_MX_CACHE,
    PinnedRAMPrefetcher,
    extract_qkv_sizes_map,
    patch_infix_fast_npu,
)
from infix_v1.growth import build_stage_config, verify_fp32_guard  # noqa: E402
from infix_v1.muon import BF16MasterMuon  # noqa: E402


@torch.no_grad()
def eval_val(model, val_bin: np.ndarray, seq_len: int, eval_mbs: int, eval_batches: int, device: torch.device, preshift: bool) -> float:
    was_train = model.training
    model.eval()
    stride = seq_len + (1 if preshift else 0)
    chunk = eval_mbs * stride
    n_b = min(eval_batches, len(val_bin) // chunk)
    tot = 0.0
    for b in range(n_b):
        arr = val_bin[b * chunk : (b + 1) * chunk].astype(np.int64, copy=True)
        t = torch.from_numpy(arr).view(eval_mbs, stride).to(device, non_blocking=True)
        if preshift:
            out = model(input_ids=t[:, :-1].contiguous(), labels=t[:, 1:].contiguous(), use_cache=False)
        else:
            out = model(input_ids=t, labels=t, use_cache=False)
        tot += float(out.loss.float().item())
    if was_train:
        model.train()
    return tot / n_b


def run_one(mode: str, args: argparse.Namespace) -> dict:
    device = torch.device("npu:0")
    torch.npu.empty_cache()
    torch.manual_seed(args.seed)
    torch.npu.manual_seed_all(args.seed)

    cfg = build_stage_config(
        args.preset, num_layers=10, n_routed_experts=64,
        num_experts_per_tok=4, attn_implementation="npu_fusion_attention",
    )
    model = InfixV1ForCausalLM(cfg)
    cast_infix_model_dtype(model, torch.bfloat16)
    verify_fp32_guard(model)
    model.to(device)

    is_fast = mode != "baseline_bf16"
    preshift = is_fast
    if mode == "baseline_bf16":
        mbs, ga = 4, 16
        opt = BF16MasterMuon(model.named_parameters(), lr=args.lr, momentum=0.95, ns_steps=5, weight_decay=0.1)
    elif mode == "opt_bf16":
        mbs, ga = args.opt_mbs, args.tok_per_step // (args.opt_mbs * args.seq_len)
        patch_infix_fast_npu(model, FastNPUConfig(
            use_triton_cswiglu=True, preshift_labels=True,
            use_mxfp8_linear=False, use_mxfp8_lm_head=False, use_mxfp8_moe=False,
        ))
        opt = FastBF16MasterMuon(
            model.named_parameters(), lr=args.lr, momentum=0.95, ns_steps=5,
            weight_decay=0.1, bf16_buf=True, qkv_sizes_map=extract_qkv_sizes_map(model),
        )
    elif mode == "opt_mxfp8_hidden":
        mbs, ga = args.opt_mbs, args.tok_per_step // (args.opt_mbs * args.seq_len)
        patch_infix_fast_npu(model, FastNPUConfig(
            use_triton_cswiglu=True, preshift_labels=True,
            use_mxfp8_linear=True, use_mxfp8_lm_head=False, use_mxfp8_moe=False,
        ))
        opt = FastBF16MasterMuon(
            model.named_parameters(), lr=args.lr, momentum=0.95, ns_steps=5,
            weight_decay=0.1, bf16_buf=True, qkv_sizes_map=extract_qkv_sizes_map(model),
        )
    elif mode == "opt_mxfp8_full":
        mbs, ga = args.opt_mbs, args.tok_per_step // (args.opt_mbs * args.seq_len)
        patch_infix_fast_npu(model, FastNPUConfig(
            use_triton_cswiglu=True, preshift_labels=True,
            use_mxfp8_linear=True, use_mxfp8_lm_head=True, use_mxfp8_moe=False,
        ))
        opt = FastBF16MasterMuon(
            model.named_parameters(), lr=args.lr, momentum=0.95, ns_steps=5,
            weight_decay=0.1, bf16_buf=True, qkv_sizes_map=extract_qkv_sizes_map(model),
        )
    else:
        raise ValueError(mode)

    assert mbs * args.seq_len * ga == args.tok_per_step
    model.train()
    moe_layers = [l.moe for l in model.model.layers if getattr(l, "is_moe_layer", False)]

    # Exact identical real-data token order across all 4 modes!
    raw_train = np.fromfile(args.train_bin, dtype=np.uint32)
    raw_val = np.fromfile(args.val_bin, dtype=np.uint32)
    # Build contiguous step windows of size tok_per_step (non-overlapping 2048-token sequences)
    # Note: for preshift mode, sample position [p : p+seq_len+1] using the exact same sequence starts p
    # so the exact same input tokens are fed!
    train_pos = 0

    def get_microbatch_pair():
        nonlocal train_pos
        xs, ys = [], []
        for _ in range(mbs):
            s = raw_train[train_pos : train_pos + args.seq_len + 1].astype(np.int64, copy=True)
            train_pos += args.seq_len
            xs.append(s[:-1])
            ys.append(s[1:])
        x_t = torch.from_numpy(np.stack(xs, axis=0))
        y_t = torch.from_numpy(np.stack(ys, axis=0))
        return x_t, y_t

    # Preload entire 100-step slice into Host RAM once!
    step_batches = []
    if is_fast:
        for _ in range(args.steps):
            mbs_list = []
            for _ in range(ga):
                x_t, y_t = get_microbatch_pair()
                mbs_list.append((x_t.pin_memory(), y_t.pin_memory()))
            step_batches.append(mbs_list)
        h2d_s = torch.npu.Stream(device=device)
    else:
        for _ in range(args.steps):
            mbs_list = []
            for _ in range(ga):
                x_t, y_t = get_microbatch_pair()
                mbs_list.append((x_t, y_t))
            step_batches.append(mbs_list)

    eval_points = set(range(0, args.steps + 1, args.eval_every))
    eval_points.add(args.steps)
    eval_history = []
    train_losses = []
    moe_ratios = []
    steady_tps = []

    torch.npu.reset_peak_memory_stats(device)
    lr_max = args.lr
    lr_min = lr_max * 0.1
    warmup_steps = max(1, int(args.steps * 0.1))
    gamma = 0.003

    v0 = eval_val(model, raw_val, args.seq_len, 2, args.eval_batches, device, preshift)
    eval_history.append({"step": 0, "tokens_seen": 0, "val_loss": v0, "val_ppl": math.exp(min(v0, 50.0))})
    print(f"[{mode:18s}] step=  0 | val_loss={v0:.5f} (ppl={math.exp(min(v0,50)):.2f})", flush=True)

    wall_train = 0.0
    for step in range(1, args.steps + 1):
        if step <= warmup_steps:
            lr = lr_max * (step / warmup_steps)
        else:
            prog = (step - warmup_steps) / max(1, args.steps - warmup_steps)
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        opt.set_lr(lr)
        opt.zero_grad()
        GLOBAL_MX_CACHE.clear()

        torch.npu.synchronize(device)
        t0 = time.perf_counter()
        loss_acc = torch.zeros((), dtype=torch.float32, device=device)
        step_counts = [torch.zeros(m.num_experts, dtype=torch.float32, device=device) for m in moe_layers]

        for x_cpu, y_cpu in step_batches[step - 1]:
            if is_fast:
                x = x_cpu.to(device, non_blocking=True)
                y = y_cpu.to(device, non_blocking=True)
                out = model(input_ids=x, labels=y, use_cache=False)
            else:
                x = x_cpu.to(device, non_blocking=True)
                # baseline shifts inside loss_function -> feed x (labels=x)
                out = model(input_ids=x, labels=x, use_cache=False)
            loss = out.loss / ga
            loss_acc.add_(loss.detach().float())
            loss.backward()
            for i, m in enumerate(moe_layers):
                if m.last_expert_counts is not None:
                    step_counts[i].add_(m.last_expert_counts.float())

        opt.clip_grad_norm_(1.0)
        opt.step()
        with torch.no_grad():
            for m, c in zip(moe_layers, step_counts):
                m.router_bias.add_(gamma * torch.sign(c.mean() - c))
        torch.npu.synchronize(device)
        dt = time.perf_counter() - t0
        wall_train += dt
        sl = float(loss_acc.item())
        if not math.isfinite(sl):
            raise RuntimeError(f"Non-finite loss in {mode} at step {step}: {sl}")
        train_losses.append(sl)
        if step >= 3:
            steady_tps.append(args.tok_per_step / dt)
        mr = sum(float((c.max() / c.mean().clamp_min(1e-6)).item()) for c in step_counts) / len(step_counts)
        moe_ratios.append(mr)

        if step in eval_points:
            vl = eval_val(model, raw_val, args.seq_len, 2, args.eval_batches, device, preshift)
            eval_history.append({
                "step": step,
                "tokens_seen": step * args.tok_per_step,
                "val_loss": vl,
                "val_ppl": math.exp(min(vl, 50.0)),
                "train_loss": sl,
                "moe_max_mean": mr,
                "tok_per_s": sum(steady_tps[-10:]) / max(1, len(steady_tps[-10:])),
            })
            print(f"[{mode:18s}] step={step:3d} | val_loss={vl:.5f} (ppl={math.exp(min(vl,50)):.2f}) | tr={sl:.4f} | moe={mr:.2f} | tps={eval_history[-1]['tok_per_s']:,.0f}", flush=True)

    verify_fp32_guard(model)
    peak_hbm = torch.npu.max_memory_allocated(device) / (1024**3)
    avg_tps = sum(steady_tps) / max(1, len(steady_tps))
    return {
        "mode": mode,
        "mbs": mbs,
        "ga": ga,
        "seq_len": args.seq_len,
        "tok_per_step": args.tok_per_step,
        "steps": args.steps,
        "tokens_seen": args.steps * args.tok_per_step,
        "final_val_loss": eval_history[-1]["val_loss"],
        "final_val_ppl": eval_history[-1]["val_ppl"],
        "moe_max_mean_final": moe_ratios[-1],
        "peak_hbm_gb": peak_hbm,
        "steady_tok_per_s": avg_tps,
        "wall_train_s": wall_train,
        "fp32_guard_ok": True,
        "eval_history": eval_history,
        "train_losses": train_losses,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="md")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--tok-per-step", type=int, default=131072)
    p.add_argument("--opt-mbs", type=int, default=16)
    p.add_argument("--steps", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--eval-batches", type=int, default=64)
    p.add_argument("--lr", type=float, default=3.7e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-bin", default="/workspace/infix-v1-train/data/fineweb-edu-120m/train.bin")
    p.add_argument("--val-bin", default="/workspace/infix-v1-train/data/fineweb-edu-120m/val.bin")
    p.add_argument("--modes", nargs="+", default=["baseline_bf16", "opt_bf16", "opt_mxfp8_hidden", "opt_mxfp8_full"])
    p.add_argument("--out-json", default="/workspace/infix-v1-train/results_speed/parity_validation.json")
    args = p.parse_args()

    out = {"config": vars(args), "runs": {}}
    for m in args.modes:
        out["runs"][m] = run_one(m, args)
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("\n=== 100-STEP FINEWEB-EDU CONVERGENCE PARITY SUMMARY ===")
    base_vl = out["runs"].get("baseline_bf16", {}).get("final_val_loss")
    for m, r in out["runs"].items():
        d = (r["final_val_loss"] - base_vl) if base_vl is not None else 0.0
        print(f"  {m:18s} | {r['steady_tok_per_s']:9,.0f} tok/s | val={r['final_val_loss']:.5f} (d={d:+.5f}) | ppl={r['final_val_ppl']:.2f} | hbm={r['peak_hbm_gb']:.2f}G | moe={r['moe_max_mean_final']:.2f} | wall={r['wall_train_s']:.1f}s")


if __name__ == "__main__":
    main()
