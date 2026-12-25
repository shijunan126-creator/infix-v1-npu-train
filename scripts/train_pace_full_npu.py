#!/usr/bin/env python3
"""Complete PACE (InfiGrow + Muon + WSD + InfiCoScale + Dynamic BS Ramp-up) trainer."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch_npu  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from infix_v1 import (  # noqa: E402
    InfixV1ForCausalLM,
    cast_infix_model_dtype,
    count_infix_params,
)
from infix_v1.curriculum import (  # noqa: E402
    DOMAINS,
    INFICOSCALE_PHASES,
    STATIC_GLOBAL_WEIGHTS,
    MultiDomainDeficitSampler,
)
from infix_v1.growth import (  # noqa: E402
    build_stage_config,
    grow_depth_stack,
    grow_experts,
    grow_topk,
    verify_fp32_guard,
)
from infix_v1.muon import BF16MasterMuon  # noqa: E402
from infix_v1.presets import PRESET_ORDER, get_preset  # noqa: E402


def build_schedule_segments(schedule: str, smoke: bool = False) -> list[dict]:
    """Return ordered training segments with exact token bounds, ga, lr_scale, gamma, and mix."""
    if smoke:
        # 24 ga=8-equiv steps = 192 micro-batches = 1,572,864 tokens covering G1, G2, G3 & ga 2->4->8->16
        # Seg 1: 4*8=32 mbs (ga=2 -> 16 steps)   end=262,144
        # Seg 2: 4*8=32 mbs (ga=4 ->  8 steps)   end=524,288
        # Seg 3: 4*8=32 mbs (ga=4 ->  8 steps)   end=786,432
        # Seg 4a: 6*8=48 mbs (ga=8 -> 6 steps)   end=1,179,648
        # Seg 4b: 6*8=48 mbs (ga=16 -> 3 steps)  end=1,572,864
        if schedule == "inficoscale_bsramp":
            return [
                {"name": "s1_6L_E32_k2",  "end_tok": 262_144,   "stage": 1, "ga": 2,  "lr_scale": 0.50,   "rw_steps": 4, "rw_start": 0.0,  "gamma": 0.0015, "weights": (0.85, 0.10, 0.05)},
                {"name": "s2_6L_E32_k4",  "end_tok": 524_288,   "stage": 2, "ga": 4,  "lr_scale": 0.7071, "rw_steps": 2, "rw_start": 0.1,  "gamma": 0.0020, "weights": (0.65, 0.25, 0.10)},
                {"name": "s3_6L_E64_k4",  "end_tok": 786_432,   "stage": 3, "ga": 4,  "lr_scale": 0.7071, "rw_steps": 2, "rw_start": 0.1,  "gamma": 0.0020, "weights": (0.45, 0.40, 0.15)},
                {"name": "s4a_10L_E64_k4","end_tok": 1_179_648, "stage": 4, "ga": 8,  "lr_scale": 1.00,   "rw_steps": 2, "rw_start": 0.05, "gamma": 0.0030, "weights": (0.50, 0.25, 0.25)},
                {"name": "s4b_10L_anneal","end_tok": 1_572_864, "stage": 4, "ga": 16, "lr_scale": 1.25,   "rw_steps": 1, "rw_start": 0.80, "gamma": 0.0040, "weights": (0.45, 0.25, 0.30)},
            ]
        w_fn = (lambda p: STATIC_GLOBAL_WEIGHTS) if schedule == "static_mix" else (lambda p: p)
        return [
            {"name": "s1_6L_E32_k2",  "end_tok": 262_144,   "stage": 1, "ga": 8, "lr_scale": 1.0, "rw_steps": 2, "rw_start": 0.0,  "gamma": 0.003, "weights": w_fn((0.85, 0.10, 0.05))},
            {"name": "s2_6L_E32_k4",  "end_tok": 524_288,   "stage": 2, "ga": 8, "lr_scale": 1.0, "rw_steps": 2, "rw_start": 0.1,  "gamma": 0.003, "weights": w_fn((0.65, 0.25, 0.10))},
            {"name": "s3_6L_E64_k4",  "end_tok": 786_432,   "stage": 3, "ga": 8, "lr_scale": 1.0, "rw_steps": 2, "rw_start": 0.1,  "gamma": 0.003, "weights": w_fn((0.45, 0.40, 0.15))},
            {"name": "s4a_10L_E64_k4","end_tok": 1_179_648, "stage": 4, "ga": 8, "lr_scale": 1.0, "rw_steps": 2, "rw_start": 0.05, "gamma": 0.003, "weights": w_fn((0.50, 0.25, 0.25))},
            {"name": "s4b_10L_anneal","end_tok": 1_572_864, "stage": 4, "ga": 8, "lr_scale": 1.0, "rw_steps": 0, "rw_start": 1.0,  "gamma": 0.003, "weights": w_fn((0.45, 0.25, 0.30))},
        ]

    # Full 119,537,664-token exact Iso-FLOPs schedule (C_act = 7.9427e16)
    if schedule == "static_mix":
        return [
            {"name": "s1_6L_E32_k2",  "end_tok": 15_728_640,  "stage": 1, "ga": 8, "lr_scale": 1.0, "rw_steps": 77, "rw_start": 0.0,  "gamma": 0.003, "weights": STATIC_GLOBAL_WEIGHTS},
            {"name": "s2_6L_E32_k4",  "end_tok": 28_311_552,  "stage": 2, "ga": 8, "lr_scale": 1.0, "rw_steps": 24, "rw_start": 0.1,  "gamma": 0.003, "weights": STATIC_GLOBAL_WEIGHTS},
            {"name": "s3_6L_E64_k4",  "end_tok": 44_040_192,  "stage": 3, "ga": 8, "lr_scale": 1.0, "rw_steps": 32, "rw_start": 0.1,  "gamma": 0.003, "weights": STATIC_GLOBAL_WEIGHTS},
            {"name": "s4_10L_E64_k4", "end_tok": 119_537_664, "stage": 4, "ga": 8, "lr_scale": 1.0, "rw_steps": 96, "rw_start": 0.05, "gamma": 0.003, "weights": STATIC_GLOBAL_WEIGHTS},
        ]
    if schedule == "inficoscale":
        return [
            {"name": "phase1_web",     "end_tok": 15_728_640,  "stage": 1, "ga": 8, "lr_scale": 1.0, "rw_steps": 77, "rw_start": 0.0,  "gamma": 0.003, "weights": INFICOSCALE_PHASES[0]["weights"]},
            {"name": "phase2_width_k", "end_tok": 28_311_552,  "stage": 2, "ga": 8, "lr_scale": 1.0, "rw_steps": 24, "rw_start": 0.1,  "gamma": 0.003, "weights": INFICOSCALE_PHASES[1]["weights"]},
            {"name": "phase3_width_e", "end_tok": 44_040_192,  "stage": 3, "ga": 8, "lr_scale": 1.0, "rw_steps": 32, "rw_start": 0.1,  "gamma": 0.003, "weights": INFICOSCALE_PHASES[2]["weights"]},
            {"name": "phase4a_depth",  "end_tok": 100_663_296, "stage": 4, "ga": 8, "lr_scale": 1.0, "rw_steps": 96, "rw_start": 0.05, "gamma": 0.003, "weights": INFICOSCALE_PHASES[3]["weights"]},
            {"name": "phase4b_anneal", "end_tok": 119_537_664, "stage": 4, "ga": 8, "lr_scale": 1.0, "rw_steps": 0,  "rw_start": 1.0,  "gamma": 0.003, "weights": INFICOSCALE_PHASES[4]["weights"]},
        ]
    # inficoscale_bsramp: dynamic batch ramp ga 2->4->4->8->16 aligned with InfiCoScale + InfiGrow
    return [
        {"name": "phase1_web_ga2",     "end_tok": 15_728_640,  "stage": 1, "ga": 2,  "lr_scale": 0.50,   "rw_steps": 192, "rw_start": 0.0,  "gamma": 0.0015, "weights": INFICOSCALE_PHASES[0]["weights"]},
        {"name": "phase2_width_k_ga4", "end_tok": 28_311_552,  "stage": 2, "ga": 4,  "lr_scale": 0.7071, "rw_steps": 48,  "rw_start": 0.1,  "gamma": 0.0020, "weights": INFICOSCALE_PHASES[1]["weights"]},
        {"name": "phase3_width_e_ga4", "end_tok": 44_040_192,  "stage": 3, "ga": 4,  "lr_scale": 0.7071, "rw_steps": 64,  "rw_start": 0.1,  "gamma": 0.0020, "weights": INFICOSCALE_PHASES[2]["weights"]},
        {"name": "phase4a_depth_ga8",  "end_tok": 81_788_928,  "stage": 4, "ga": 8,  "lr_scale": 1.00,   "rw_steps": 96,  "rw_start": 0.05, "gamma": 0.0030, "weights": INFICOSCALE_PHASES[3]["weights"]},
        {"name": "phase4b_depth_ga16", "end_tok": 100_663_296, "stage": 4, "ga": 16, "lr_scale": 1.25,   "rw_steps": 16,  "rw_start": 0.80, "gamma": 0.0040, "weights": INFICOSCALE_PHASES[3]["weights"]},
        {"name": "phase4c_anneal_ga16","end_tok": 119_537_664, "stage": 4, "ga": 16, "lr_scale": 1.25,   "rw_steps": 0,   "rw_start": 1.0,  "gamma": 0.0040, "weights": INFICOSCALE_PHASES[4]["weights"]},
    ]


@torch.no_grad()
def eval_multidomain(
    model,
    sampler: MultiDomainDeficitSampler,
    seq_len: int,
    eval_mbs: int,
    eval_batches: int,
    device: torch.device,
) -> dict[str, float]:
    was_training = model.training
    model.eval()
    chunk_size = eval_mbs * seq_len
    out_losses: dict[str, float] = {}
    for d in DOMAINS:
        vtok = sampler.val_bins[d]
        max_batches = min(eval_batches, len(vtok) // chunk_size)
        if max_batches <= 0:
            raise ValueError(f"val bin {d} too small")
        tot = 0.0
        for b in range(max_batches):
            arr = vtok[b * chunk_size : (b + 1) * chunk_size].astype(np.int64, copy=True)
            input_ids = torch.from_numpy(arr).view(eval_mbs, seq_len).to(device, non_blocking=True)
            out = model(input_ids=input_ids, labels=input_ids, use_cache=False)
            tot += float(out.loss.item())
        out_losses[d] = tot / max_batches
    out_losses["composite"] = sum(out_losses[d] for d in DOMAINS) / len(DOMAINS)
    if was_training:
        model.train()
    return out_losses


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--schedule", choices=["static_mix", "inficoscale", "inficoscale_bsramp"], required=True)
    p.add_argument("--preset", choices=PRESET_ORDER, default="md")
    p.add_argument("--web-dir", type=str, default="/workspace/infix-v1-train/data/fineweb-edu-120m")
    p.add_argument("--knowledge-dir", type=str, default="/workspace/infix-v1-train/data/wikipedia-en-40m")
    p.add_argument("--math-dir", type=str, default="/workspace/infix-v1-train/data/finemath-4plus-35m")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--decay-ratio", type=float, default=0.10)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--noise-scale", type=float, default=0.01)
    p.add_argument("--muon-momentum", type=float, default=0.95)
    p.add_argument("--muon-ns-steps", type=int, default=5)
    p.add_argument("--eval-every-tokens", type=int, default=6_291_456)
    p.add_argument("--eval-batches", type=int, default=64)
    p.add_argument("--eval-mbs", type=int, default=2)
    p.add_argument("--log-every-tokens", type=int, default=2_097_152)
    p.add_argument("--attn-impl", type=str, default="npu_fusion_attention")
    p.add_argument("--log-jsonl", type=str, default="")
    p.add_argument("--summary-json", type=str, default="")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    torch.npu.manual_seed_all(args.seed)
    device = torch.device("npu:0")

    preset_cfg = get_preset(args.preset)
    lr_base = args.lr if args.lr is not None else float(preset_cfg["default_lr"])
    lr_min = lr_base * args.min_lr_ratio

    segments = build_schedule_segments(args.schedule, smoke=args.smoke)
    total_tokens = segments[-1]["end_tok"]
    decay_start_tok = int(round(total_tokens * (1.0 - args.decay_ratio)))
    mbs_tokens = args.micro_batch_size * args.seq_len

    label_map = {
        "static_mix": f"{args.preset}_pace_static_mix",
        "inficoscale": f"{args.preset}_pace_inficoscale",
        "inficoscale_bsramp": f"{args.preset}_pace_full_bsramp",
    }
    label = label_map[args.schedule]

    sampler = MultiDomainDeficitSampler(
        {"web": args.web_dir, "knowledge": args.knowledge_dir, "math": args.math_dir},
        seq_len=args.seq_len,
    )
    print(
        f"Run [{label}] total_tok={total_tokens:,} decay_start_tok={decay_start_tok:,} "
        f"lr_base={lr_base:.2e} lr_min={lr_min:.2e} segments={len(segments)} smoke={args.smoke}",
        flush=True,
    )

    cfg = build_stage_config(
        args.preset,
        num_layers=6,
        n_routed_experts=32,
        num_experts_per_tok=2,
        attn_implementation=args.attn_impl,
    )
    model = InfixV1ForCausalLM(cfg)
    cast_infix_model_dtype(model, torch.bfloat16)
    verify_fp32_guard(model)
    model.to(device)
    model.train()

    optimizer = BF16MasterMuon(
        model.named_parameters(),
        lr=lr_base,
        momentum=args.muon_momentum,
        ns_steps=args.muon_ns_steps,
        nesterov=True,
        lr_mult=1.0,
        weight_decay=args.weight_decay,
    )

    def _refresh_layers():
        moe_l = [layer.moe for layer in model.model.layers if getattr(layer, "is_moe_layer", False)]
        attn_l = [layer.self_attn for layer in model.model.layers]
        p_stats = count_infix_params(model)
        return moe_l, attn_l, p_stats

    moe_layers, attn_layers, param_stats = _refresh_layers()
    print(f"Initial params [{label}]: N_act={param_stats['active_non_embed']/1e6:.2f}M N_tot={param_stats['non_embed']/1e6:.2f}M", flush=True)

    log_fp = None
    if args.log_jsonl:
        lp = Path(args.log_jsonl)
        lp.parent.mkdir(parents=True, exist_ok=True)
        log_fp = lp.open("w", encoding="utf-8")

    def emit(rec: dict) -> None:
        if log_fp is not None:
            log_fp.write(json.dumps(rec) + "\n")
            log_fp.flush()

    torch.npu.reset_peak_memory_stats(device)
    eval_history: list[dict] = []
    growth_events: list[dict] = []
    train_losses: list[float] = []
    steady_tok_rates: list[float] = []
    moe_ratios_all: list[float] = []
    sink_means_all: list[float] = []
    stage2_expert_counts: list[torch.Tensor] | None = None

    tokens_seen = 0
    step = 0
    cum_flops_act = 0.0
    cum_flops_tot = 0.0
    wall_train_s = 0.0
    next_eval_tok = args.eval_every_tokens
    next_log_tok = args.log_every_tokens
    wall_t0 = time.perf_counter()

    def do_eval(tag: str, seg_info: dict) -> dict:
        torch.npu.synchronize(device)
        et0 = time.perf_counter()
        losses = eval_multidomain(model, sampler, args.seq_len, args.eval_mbs, args.eval_batches, device)
        torch.npu.synchronize(device)
        edt = time.perf_counter() - et0
        rec = {
            "type": "eval",
            "tag": tag,
            "run": label,
            "schedule": args.schedule,
            "segment": seg_info["name"],
            "stage": seg_info["stage"],
            "ga": seg_info["ga"],
            "tokens_per_step": seg_info["ga"] * mbs_tokens,
            "step": step,
            "tokens_seen": tokens_seen,
            "tokens_by_domain": dict(sampler.tokens_consumed),
            "flops_act": float(cum_flops_act),
            "flops_tot": float(cum_flops_tot),
            "wall_train_s": float(wall_train_s),
            "val_web": float(losses["web"]),
            "val_knowledge": float(losses["knowledge"]),
            "val_math": float(losses["math"]),
            "val_loss": float(losses["composite"]),
            "val_ppl": float(math.exp(min(losses["composite"], 50.0))),
            "eval_s": float(edt),
            "moe_max_mean": moe_ratios_all[-1] if moe_ratios_all else None,
            "sink_abs_mean": sink_means_all[-1] if sink_means_all else 0.0,
        }
        eval_history.append(rec)
        emit(rec)
        print(
            f"[EVAL:{tag}] {label} st={seg_info['stage']} ga={seg_info['ga']:2d} step={step:04d} "
            f"tok={tokens_seen/1e6:6.2f}M C_act={cum_flops_act:.3e} | "
            f"web={losses['web']:.4f} know={losses['knowledge']:.4f} math={losses['math']:.4f} "
            f"comp={losses['composite']:.5f} (ppl={rec['val_ppl']:.2f}) wall={wall_train_s:.1f}s ({edt:.1f}s)",
            flush=True,
        )
        return rec

    do_eval("step0", segments[0])

    prev_stage = 1
    for seg in segments:
        seg_start_tok = tokens_seen
        seg_end_tok = seg["end_tok"]
        ga = int(seg["ga"])
        tok_per_step = ga * mbs_tokens
        seg_target_lr = lr_base * float(seg["lr_scale"])
        rw_steps = int(seg["rw_steps"])
        rw_start_lr = seg_target_lr * float(seg["rw_start"])
        gamma = float(seg["gamma"])
        weights = tuple(seg["weights"])

        assert (seg_end_tok - seg_start_tok) % tok_per_step == 0, (
            f"Segment {seg['name']} tokens {seg_end_tok - seg_start_tok} not divisible by {tok_per_step}"
        )
        seg_steps = (seg_end_tok - seg_start_tok) // tok_per_step

        # Reset deficit slightly? Keep running deficit across phases for smooth transitions within phase
        sampler.reset_deficit()

        print(
            f"\n--- SEGMENT {seg['name']}: stage={seg['stage']} ga={ga} ({tok_per_step:,} tok/step) "
            f"steps={seg_steps} lr_target={seg_target_lr:.2e} gamma={gamma} weights={tuple(round(w,3) for w in weights)} ---",
            flush=True,
        )

        for local_step in range(1, seg_steps + 1):
            step += 1
            next_tok = tokens_seen + tok_per_step

            # LR schedule: segment re-warmup -> stable -> final 10% token cosine decay
            if rw_steps > 0 and local_step <= rw_steps:
                lr = rw_start_lr + (seg_target_lr - rw_start_lr) * (local_step / rw_steps)
            elif next_tok > decay_start_tok:
                progress = (next_tok - decay_start_tok) / max(1, total_tokens - decay_start_tok)
                progress = min(1.0, max(0.0, progress))
                lr = lr_min + 0.5 * (seg_target_lr - lr_min) * (1.0 + math.cos(math.pi * progress))
            else:
                lr = seg_target_lr

            optimizer.set_lr(lr)
            optimizer.zero_grad()

            step_expert_counts = [
                torch.zeros(m.num_experts, dtype=torch.float32, device=device) for m in moe_layers
            ]

            torch.npu.synchronize(device)
            t0 = time.perf_counter()
            step_loss = 0.0

            for _ in range(ga):
                arr = sampler.sample_micro_batch(args.micro_batch_size, weights)
                input_ids = torch.from_numpy(arr).to(device, non_blocking=True)
                outputs = model(input_ids=input_ids, labels=input_ids, use_cache=False)
                loss = outputs.loss / ga
                step_loss += float(loss.item())
                loss.backward()
                for i, m in enumerate(moe_layers):
                    if m.last_expert_counts is not None:
                        step_expert_counts[i].add_(m.last_expert_counts.float())

            grad_norm = optimizer.clip_grad_norm_(args.max_grad_norm)
            optimizer.step()

            imbalance_ratios = []
            with torch.no_grad():
                for i, (m, counts) in enumerate(zip(moe_layers, step_expert_counts)):
                    mean_c = counts.mean()
                    if mean_c.item() > 0:
                        imbalance_ratios.append((counts.max() / mean_c).item())
                    if gamma > 0.0:
                        m.router_bias.add_(gamma * torch.sign(mean_c - counts))
                    if seg["stage"] == 2:
                        if stage2_expert_counts is None:
                            stage2_expert_counts = [
                                torch.zeros(mm.num_experts, dtype=torch.float32, device=device) for mm in moe_layers
                            ]
                        stage2_expert_counts[i].add_(counts)

            torch.npu.synchronize(device)
            dt = time.perf_counter() - t0
            wall_train_s += dt
            tokens_seen = next_tok
            tok_per_s = tok_per_step / max(dt, 1e-9)
            peak_hbm_gb = torch.npu.max_memory_allocated(device) / (1024**3)
            moe_max_mean = sum(imbalance_ratios) / max(1, len(imbalance_ratios))
            sink_abs_mean = sum(
                a.softmax_offset.abs().mean().item() for a in attn_layers if a.softmax_offset is not None
            ) / max(1, len(attn_layers))

            n_act = float(param_stats["active_non_embed"])
            n_tot = float(param_stats["non_embed"])
            cum_flops_act += 6.0 * n_act * tok_per_step
            cum_flops_tot += 6.0 * n_tot * tok_per_step

            if not math.isfinite(step_loss) or not math.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite value at step {step}: loss={step_loss}, gnorm={grad_norm}")

            train_losses.append(step_loss)
            if step >= 2:
                steady_tok_rates.append(tok_per_s)
            moe_ratios_all.append(moe_max_mean)
            sink_means_all.append(sink_abs_mean)

            emit({
                "type": "train",
                "run": label,
                "schedule": args.schedule,
                "segment": seg["name"],
                "stage": seg["stage"],
                "ga": ga,
                "tokens_per_step": tok_per_step,
                "step": step,
                "tokens_seen": tokens_seen,
                "flops_act": float(cum_flops_act),
                "flops_tot": float(cum_flops_tot),
                "wall_train_s": float(wall_train_s),
                "train_loss": step_loss,
                "grad_norm": grad_norm,
                "lr": lr,
                "step_ms": dt * 1000.0,
                "tok_per_s": tok_per_s,
                "peak_hbm_gb": peak_hbm_gb,
                "moe_max_mean": moe_max_mean,
                "sink_abs_mean": sink_abs_mean,
            })

            if step == 1 or tokens_seen >= next_log_tok or tokens_seen == total_tokens:
                while next_log_tok <= tokens_seen:
                    next_log_tok += args.log_every_tokens
                print(
                    f"st={seg['stage']} ga={ga:2d} step={step:04d} tok={tokens_seen/1e6:6.2f}M | "
                    f"loss={step_loss:.4f} | gnorm={grad_norm:.3f} | lr={lr:.2e} | "
                    f"tps={tok_per_s:.0f} | hbm={peak_hbm_gb:.2f}G | moe={moe_max_mean:.2f} | sink={sink_abs_mean:.5f}",
                    flush=True,
                )

            is_stage_end = local_step == seg_steps and seg["stage"] in (1, 2, 3)
            if not is_stage_end and tokens_seen >= next_eval_tok and tokens_seen < total_tokens:
                while next_eval_tok <= tokens_seen:
                    next_eval_tok += args.eval_every_tokens
                do_eval("periodic", seg)

        # InfiGrow transitions at end of stages 1, 2, 3
        if seg["stage"] in (1, 2, 3):
            while next_eval_tok <= tokens_seen:
                next_eval_tok += args.eval_every_tokens
            g_idx = int(seg["stage"])
            n_act_before = int(param_stats["active_non_embed"])
            n_tot_before = int(param_stats["non_embed"])
            pre_ev = do_eval(f"pre_growth_{g_idx}", seg)

            if g_idx == 1:
                info = grow_topk(model, new_top_k=4)
                moe_layers, attn_layers, param_stats = _refresh_layers()
            elif g_idx == 2:
                assert stage2_expert_counts is not None
                info = grow_experts(
                    model, optimizer, new_num_experts=64,
                    expert_usage_counts=stage2_expert_counts,
                    noise_scale=args.noise_scale, seed=args.seed,
                )
                stage2_expert_counts = None
                moe_layers, attn_layers, param_stats = _refresh_layers()
            else:
                target_cfg = build_stage_config(
                    args.preset, num_layers=10, n_routed_experts=64,
                    num_experts_per_tok=4, attn_implementation=args.attn_impl,
                )
                model, optimizer, info = grow_depth_stack(model, optimizer, target_cfg, device)
                moe_layers, attn_layers, param_stats = _refresh_layers()

            verify_fp32_guard(model)
            wall_train_s += float(info["growth_wall_s"])
            post_ev = do_eval(f"post_growth_{g_idx}", seg)
            event = {
                "growth_idx": g_idx,
                "step": step,
                "tokens_seen": tokens_seen,
                "cum_flops_act": float(cum_flops_act),
                "n_act_before": n_act_before,
                "n_act_after": int(param_stats["active_non_embed"]),
                "n_tot_before": n_tot_before,
                "n_tot_after": int(param_stats["non_embed"]),
                "pre_val_loss": float(pre_ev["val_loss"]),
                "post_val_loss": float(post_ev["val_loss"]),
                "delta_val_loss": float(post_ev["val_loss"] - pre_ev["val_loss"]),
                "fp32_guard_ok": True,
                **info,
            }
            growth_events.append(event)
            emit({"type": "growth", **event})
            print(
                f"[GROWTH {g_idx} OK] {info['op']} | tok={tokens_seen/1e6:.2f}M | "
                f"comp {pre_ev['val_loss']:.5f}->{post_ev['val_loss']:.5f} (d={event['delta_val_loss']:+.5f}) | "
                f"wall={info['growth_wall_s']:.2f}s | [DTYPE CHECK OK]",
                flush=True,
            )
            prev_stage = g_idx + 1

    final_ev = do_eval("final", segments[-1])
    wall_s = time.perf_counter() - wall_t0
    peak_hbm_gb = torch.npu.max_memory_allocated(device) / (1024**3)
    steady_tps = sum(steady_tok_rates) / max(1, len(steady_tok_rates)) if steady_tok_rates else 0.0

    summary = {
        "run": label,
        "schedule": args.schedule,
        "preset": args.preset,
        "optimizer": "muon",
        "params": param_stats,
        "config": {
            "seq_len": args.seq_len,
            "micro_batch_size": args.micro_batch_size,
            "total_steps": step,
            "tokens_seen": tokens_seen,
            "tokens_by_domain": dict(sampler.tokens_consumed),
            "domain_shares": sampler.domain_shares(),
            "lr_base": lr_base,
            "lr_min": lr_min,
            "decay_ratio": args.decay_ratio,
            "weight_decay": args.weight_decay,
            "noise_scale": args.noise_scale,
            "muon_momentum": args.muon_momentum,
            "muon_ns_steps": args.muon_ns_steps,
            "segments": segments,
            "smoke": args.smoke,
            "seed": args.seed,
        },
        "flops_act": float(cum_flops_act),
        "flops_tot": float(cum_flops_tot),
        "final_val_web": float(final_ev["val_web"]),
        "final_val_knowledge": float(final_ev["val_knowledge"]),
        "final_val_math": float(final_ev["val_math"]),
        "final_val_loss": float(final_ev["val_loss"]),
        "final_val_ppl": float(final_ev["val_ppl"]),
        "moe_max_mean_final": moe_ratios_all[-1],
        "moe_max_mean_max": max(moe_ratios_all),
        "sink_abs_mean_final": sink_means_all[-1],
        "peak_hbm_gb": peak_hbm_gb,
        "steady_tok_per_s": steady_tps,
        "wall_train_seconds": wall_train_s,
        "wall_seconds": wall_s,
        "growth_events": growth_events,
        "eval_history": eval_history,
    }

    if args.summary_json:
        sp = Path(args.summary_json)
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if log_fp is not None:
        log_fp.close()

    print(
        f"SUMMARY [{label}]: comp={final_ev['val_loss']:.5f} (ppl={final_ev['val_ppl']:.2f}) | "
        f"web={final_ev['val_web']:.4f} know={final_ev['val_knowledge']:.4f} math={final_ev['val_math']:.4f} | "
        f"C_act={cum_flops_act:.4e} | hbm={peak_hbm_gb:.2f}G | moe={moe_ratios_all[-1]:.2f} | "
        f"wall={wall_train_s/60:.2f}m | shares={ {k: round(v, 4) for k, v in sampler.domain_shares().items()} }",
        flush=True,
    )


if __name__ == "__main__":
    main()
