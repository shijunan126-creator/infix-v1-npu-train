#!/usr/bin/env python3
"""Dual-die Iso-FLOPs & Iso-Wall-Clock architecture ablation trainer for InfiX-V1 on Ascend 910C.

Supports strict Iso-FLOPs comparison (C_act = 6 * N_act_eff * D) across any combination of:
  - Baseline (static 10L InfiX-V1 MoE)
  - --use-mhc (DeepSeek Manifold-Constrained Hyper-Connections, n=4 Sinkhorn-Knopp)
  - --use-engram (DeepSeek Conditional N-gram Memory, canonical NFKC LUT, gated Conv1d)
  - --loop-mode {none, iso_r2, grow_r1_to_r2} (Iso-FLOPs weight-shared recurrent depth)
  - --use-infigrow (4-stage progressive growth on patched fast_npu + FastBF16MasterMuon)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch_npu  # noqa: F401

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from infix_v1 import InfixV1ForCausalLM, cast_infix_model_dtype  # noqa: E402
from infix_v1.arch_variants import (  # noqa: E402
    ArchConfig,
    apply_arch_variants,
    cast_arch_variants_dtype,
    collect_arch_telemetry,
    count_arch_params,
    grow_depth_stack_patched,
    grow_experts_patched,
    set_arch_telemetry_enabled,
    set_loop_repeats,
    verify_arch_fp32_guard,
)
from infix_v1.fast_npu import (  # noqa: E402
    FastBF16MasterMuon,
    FastNPUConfig,
    GLOBAL_MX_CACHE,
    extract_qkv_sizes_map,
    patch_infix_fast_npu,
)
from infix_v1.growth import build_stage_config, grow_topk  # noqa: E402

# Reuse battle-tested streaming sampler, eval, and probe helpers from train_long_npu
from scripts.train_long_npu import (  # noqa: E402
    StreamingMultiDomainPrefetcher,
    eval_multidomain_bf16,
    run_generation_probes,
)


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _compute_n_act_for_stage(
    preset: str,
    num_layers: int,
    n_routed: int,
    top_k: int,
    arch_cfg: ArchConfig,
    loop_r: int = 1,
) -> int:
    """Exact CPU-free active non-embed param count matching count_arch_params()."""
    from infix_v1.presets import build_infix_config_dict, _make_layer_types

    d = build_infix_config_dict(preset)
    H = d["hidden_size"]
    I_dense = d["intermediate_size"]
    I_moe = d["moe_intermediate_size"]
    I_shared = d["shared_expert_intermediate_size"]
    ltypes = _make_layer_types(num_layers)
    first_k = d["first_k_dense_replace"]

    seen_vres_kinds: set[str] = set()

    def _one_layer(idx: int) -> int:
        is_swa = ltypes[idx] == "sliding_attention"
        n_q = d["swa_num_attention_heads"] if is_swa else d["num_attention_heads"]
        n_kv = d["swa_num_key_value_heads"] if is_swa else d["num_key_value_heads"]
        hd = d["swa_head_dim"] if is_swa else d["head_dim"]
        vhd = d["swa_v_head_dim"] if is_swa else d["v_head_dim"]
        attn_p = H * (n_q * hd + n_kv * hd + n_kv * vhd + n_q * vhd) + 2 * hd + n_q
        if arch_cfg.gated_attn_mode == "headwise":
            attn_p += H * n_q
        elif arch_cfg.gated_attn_mode == "elementwise":
            attn_p += H * n_q * vhd
        if arch_cfg.use_value_res:
            vk = "swa" if is_swa else "full"
            if vk not in seen_vres_kinds:
                seen_vres_kinds.add(vk)
            else:
                attn_p += n_kv
        norm_p = 2 * H
        extra_p = 0
        if arch_cfg.use_mhc:
            n = arch_cfg.mhc_n
            # phi + 3 alpha + b_pre + b_post + b_res per sublayer (x2)
            extra_p += 2 * ((n * H) * (2 * n + n * n) + 3 + 2 * n + n * n)
        if arch_cfg.use_attnres:
            # attn_res_attn (skip on idx==0) + attn_res_ffn
            extra_p += (2 * H if idx >= 1 else 0) + 2 * H
        if arch_cfg.use_canon:
            extra_p += 2 * H * arch_cfg.canon_kernel
        if idx < first_k:
            mlp_p = 3 * H * I_dense
            return attn_p + norm_p + extra_p + mlp_p
        gate_p = H * n_routed + n_routed
        routed_act = (3 * H * I_moe) * top_k
        shared_p = 3 * H * I_shared
        return attn_p + norm_p + extra_p + gate_p + routed_act + shared_p

    if arch_cfg.loop_mode == "none":
        eff_phys = list(range(num_layers))
    else:
        c0, c1 = arch_cfg.loop_core_start, arch_cfg.loop_core_end
        eff_phys = list(range(c0)) + list(range(c0, c1)) * loop_r + list(range(c1, num_layers))

    layers_act = sum(_one_layer(i) for i in eff_phys)
    attnres_final_p = (2 * H) if arch_cfg.use_attnres else 0
    engram_act = 0
    if arch_cfg.use_engram:
        n_sites = len(arch_cfg.engram_layers)
        d_e = (arch_cfg.engram_heads_2g + arch_cfg.engram_heads_3g) * arch_cfg.engram_head_dim
        mhc_n = arch_cfg.mhc_n if arch_cfg.use_mhc else 1
        engram_act = n_sites * (d_e * mhc_n * H + d_e * H + 3 * H + H * arch_cfg.engram_conv_kernel)
    mtp_act = 0
    if arch_cfg.use_mtp:
        n_q, n_kv = d["num_attention_heads"], d["num_key_value_heads"]
        hd, vhd = d["head_dim"], d["v_head_dim"]
        mtp_attn = H * (n_q * hd + n_kv * hd + n_kv * vhd + n_q * vhd) + 2 * hd + n_q
        mtp_act = (3 * H) + (2 * H * H) + mtp_attn + (2 * H) + (3 * H * I_dense)
    return int(layers_act + H + attnres_final_p + engram_act + mtp_act)


def compute_wsd_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    decay_steps: int,
    lr_max: float,
    lr_min: float,
    rewarm_points: list[tuple[int, int, float]],
) -> float:
    """WSD schedule with optional post-growth cosine/linear rewarmups."""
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--arm-name", type=str, required=True)
    p.add_argument("--preset", type=str, default="s10")
    p.add_argument("--run-dir", type=str, required=True)
    p.add_argument("--data-root", type=str, default="/mnt/workspace/infix-v1-data/shards")
    p.add_argument("--val-web", type=str, default="/mnt/workspace/infix-v1-data/val/web/val.bin")
    p.add_argument("--val-knowledge", type=str, default="/mnt/workspace/infix-v1-data/val/knowledge/val.bin")
    p.add_argument("--val-math", type=str, default="/mnt/workspace/infix-v1-data/val/math/val.bin")
    p.add_argument("--tokenizer-dir", type=str, default="/mnt/workspace/infix-v1-base-meta")
    p.add_argument("--weights", type=str, default="0.55,0.23,0.22")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--mbs", type=int, default=8)
    p.add_argument("--ga", type=int, default=4)
    p.add_argument("--baseline-steps", type=int, default=7680)
    p.add_argument("--override-steps", type=int, default=0, help="Debug smoke-test override only")
    p.add_argument("--lr-max", type=float, default=4.2e-4)
    p.add_argument("--lr-min", type=float, default=2.0e-5)
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument("--decay-ratio", type=float, default=0.10)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--z-loss-weight", type=float, default=1e-4)
    p.add_argument("--router-bias-gamma", type=float, default=0.002)
    p.add_argument("--noise-scale", type=float, default=0.01)

    # Architecture flags (composable)
    p.add_argument("--use-mhc", action="store_true")
    p.add_argument("--mhc-n", type=int, default=4)
    p.add_argument("--mhc-sinkhorn-iters", type=int, default=10)
    p.add_argument("--mhc-alpha-init", type=float, default=0.01)
    p.add_argument("--use-engram", action="store_true")
    p.add_argument("--engram-lr-mult", type=float, default=3.0)
    p.add_argument("--engram-head-dim", type=int, default=64)
    p.add_argument("--loop-mode", choices=["none", "iso_r2", "grow_r1_to_r2"], default="none")
    p.add_argument("--use-infigrow", action="store_true")
    p.add_argument("--use-attnres", action="store_true")
    p.add_argument("--attnres-block-size", type=int, default=2)
    p.add_argument("--gated-attn-mode", choices=["none", "headwise", "elementwise"], default="none")
    p.add_argument("--use-canon", action="store_true")
    p.add_argument("--canon-kernel", type=int, default=4)
    p.add_argument("--use-value-res", action="store_true")
    p.add_argument("--use-mtp", action="store_true")
    p.add_argument("--mtp-loss-weight", type=float, default=0.3)
    p.add_argument("--fast-grand-max", action="store_true", help="Enable verified Ascend 950PR fused grand_max kernels")
    p.add_argument("--use-mxfp8-hid", action="store_true", help="Enable MXFP8 on hidden linears (BF16 lm_head)")

    # Eval / logging
    p.add_argument("--eval-batches", type=int, default=64)
    p.add_argument("--eval-mbs", type=int, default=4)
    p.add_argument("--log-every", type=int, default=64)
    p.add_argument("--sync-every", type=int, default=16)
    p.add_argument("--no-probes", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.use_infigrow and args.loop_mode != "none":
        raise ValueError("--use-infigrow and --loop-mode cannot be combined directly (both grow depth 6L->10L)")

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    samples_path = run_dir / "samples.jsonl"
    summary_path = run_dir / "summary.json"
    if metrics_path.exists():
        metrics_path.unlink()
    if samples_path.exists():
        samples_path.unlink()

    weights = tuple(float(x.strip()) for x in args.weights.split(","))
    tok_per_step = args.mbs * args.seq_len * args.ga

    device = torch.device("npu:0")
    torch.manual_seed(args.seed)
    torch.npu.manual_seed_all(args.seed)

    # Exact baseline target active FLOPs: C_target = 6 * N_act_baseline * D_baseline
    base_arch = ArchConfig()
    n_act_baseline = _compute_n_act_for_stage(args.preset, 10, 64, 4, base_arch, loop_r=1)
    d_baseline = args.baseline_steps * tok_per_step
    c_target = 6.0 * float(n_act_baseline) * float(d_baseline)

    arch_cfg = ArchConfig(
        use_mhc=bool(args.use_mhc),
        mhc_n=int(args.mhc_n),
        mhc_sinkhorn_iters=int(args.mhc_sinkhorn_iters),
        mhc_alpha_init=float(args.mhc_alpha_init),
        use_engram=bool(args.use_engram),
        engram_head_dim=int(args.engram_head_dim),
        engram_lr_mult=float(args.engram_lr_mult),
        loop_mode=str(args.loop_mode),
        loop_repeats=2 if args.loop_mode == "iso_r2" else 1,
        loop_max_repeats=2,
        use_attnres=bool(args.use_attnres),
        attnres_block_size=int(args.attnres_block_size),
        gated_attn_mode=str(args.gated_attn_mode),
        use_canon=bool(args.use_canon),
        canon_kernel=int(args.canon_kernel),
        use_value_res=bool(args.use_value_res),
        use_mtp=bool(args.use_mtp),
        mtp_loss_weight=float(args.mtp_loss_weight),
        fast_engram=bool(args.fast_grand_max),
        fast_engram_bf16_gate=bool(args.fast_grand_max),
        fast_engram_mxfp8=bool(args.fast_grand_max and args.use_mxfp8_hid),
        fast_mhc_sinkhorn=bool(args.fast_grand_max),
        fast_mhc_mixin=bool(args.fast_grand_max),
        fast_mhc_mixout=bool(args.fast_grand_max),
        fast_mhc_deferred_rms=bool(args.fast_grand_max),
    )

    # Build exact Iso-FLOPs stage plan
    # Each stage: dict(stage_id, num_layers, n_routed, top_k, loop_r, n_act, steps, end_step, rw_len, rw_frac)
    if args.use_infigrow:
        raw_stages = [
            (1, 6, 32, 2, 1, 0.10, 0, 0.0),
            (2, 6, 32, 4, 1, 0.10, 24, 0.10),
            (3, 6, 64, 4, 1, 0.15, 32, 0.10),
            (4, 10, 64, 4, 1, 0.65, 96, 0.05),
        ]
    elif args.loop_mode == "grow_r1_to_r2":
        raw_stages = [
            (1, 6, 64, 4, 1, 0.35, 0, 0.0),
            (2, 6, 64, 4, 2, 0.65, 64, 0.10),
        ]
    elif args.loop_mode == "iso_r2":
        raw_stages = [(1, 6, 64, 4, 2, 1.00, 0, 0.0)]
    else:
        raw_stages = [(1, 10, 64, 4, 1, 1.00, 0, 0.0)]

    stages: list[dict] = []
    cum_steps = 0
    for sid, n_l, n_e, tk, lr_r, flop_frac, rw_len, rw_frac in raw_stages:
        n_act = _compute_n_act_for_stage(args.preset, n_l, n_e, tk, arch_cfg, loop_r=lr_r)
        if args.override_steps > 0:
            st_steps = max(2, int(round(args.override_steps * flop_frac)))
        else:
            st_steps = max(1, int(round((c_target * flop_frac) / (6.0 * float(n_act) * float(tok_per_step)))))
        stages.append({
            "stage_id": sid,
            "num_layers": n_l,
            "n_routed": n_e,
            "top_k": tk,
            "loop_r": lr_r,
            "n_act": n_act,
            "steps": st_steps,
            "start_step": cum_steps + 1,
            "end_step": cum_steps + st_steps,
            "rw_len": rw_len,
            "rw_frac": rw_frac,
        })
        cum_steps += st_steps

    total_steps = cum_steps
    decay_steps = max(1, int(round(total_steps * args.decay_ratio)))
    cooldown_start_step = total_steps - decay_steps
    rewarm_points = [
        (stages[i - 1]["end_step"], stages[i]["rw_len"], stages[i]["rw_frac"])
        for i in range(1, len(stages))
        if stages[i]["rw_len"] > 0
    ]
    stage_end_set = {s["end_step"]: s["stage_id"] for s in stages[:-1]}

    # Compute exact active-FLOP checkpoints for matched evals (0%, 20%, 40%, 60%, 80%, 90%, 100%)
    total_planned_flops = sum(6.0 * s["n_act"] * s["steps"] * tok_per_step for s in stages)
    eval_fracs = [0.20, 0.40, 0.60, 0.80, 0.90]
    eval_steps_map: dict[int, str] = {}
    if args.override_steps == 0:
        for frac in eval_fracs:
            target_f = total_planned_flops * frac
            acc_f = 0.0
            for s in stages:
                sf = 6.0 * s["n_act"] * tok_per_step
                if acc_f + sf * s["steps"] >= target_f:
                    local = max(1, min(s["steps"], int(round((target_f - acc_f) / sf))))
                    step_at = s["start_step"] - 1 + local
                    eval_steps_map[step_at] = f"flop_{int(frac*100)}pct"
                    break
                acc_f += sf * s["steps"]
    eval_steps_map[cooldown_start_step] = "pre_cooldown"
    eval_steps_map[total_steps] = "final"

    # Build initial model
    s0 = stages[0]
    init_cfg = build_stage_config(
        args.preset,
        num_layers=s0["num_layers"],
        n_routed_experts=s0["n_routed"],
        num_experts_per_tok=s0["top_k"],
        attn_implementation="npu_fusion_attention",
    )
    model = InfixV1ForCausalLM(init_cfg)
    cast_infix_model_dtype(model, torch.bfloat16)
    model.to(device)

    fast_cfg = FastNPUConfig(
        use_triton_cswiglu=True,
        preshift_labels=True,
        use_mxfp8_linear=bool(args.use_mxfp8_hid),
        use_mxfp8_lm_head=False,
        use_mxfp8_moe=False,
        z_loss_weight=float(args.z_loss_weight),
    )
    patch_infix_fast_npu(model, fast_cfg)
    apply_arch_variants(model, arch_cfg, tokenizer_dir=args.tokenizer_dir)

    opt = FastBF16MasterMuon(
        model.named_parameters(),
        lr=args.lr_max,
        momentum=0.95,
        ns_steps=5,
        weight_decay=args.weight_decay,
        bf16_buf=True,
        engram_lr_mult=args.engram_lr_mult,
        qkv_sizes_map=extract_qkv_sizes_map(model),
    )

    init_p_stats = count_arch_params(model)
    assert init_p_stats["active_non_embed"] == stages[0]["n_act"], (
        f"Exact Iso-FLOPs n_act mismatch: model={init_p_stats['active_non_embed']} vs calc={stages[0]['n_act']}"
    )
    opt_summary = opt.param_group_summary()
    print(
        f"[INIT:{args.arm_name}] preset={args.preset} N_act_base={n_act_baseline/1e6:.2f}M "
        f"N_act_s0={init_p_stats['active_non_embed']/1e6:.2f}M N_tot={init_p_stats['total_params']/1e6:.2f}M "
        f"eng_tbl={init_p_stats['engram_table_params']/1e6:.2f}M eng_act={init_p_stats['engram_active_params']/1e6:.2f}M "
        f"mhc={init_p_stats['mhc_params']/1e6:.2f}M | total_steps={total_steps:,} "
        f"C_target={c_target/1e17:.3f}e17 FLOPs | C_planned={total_planned_flops/1e17:.3f}e17 FLOPs",
        flush=True,
    )
    print(f"[STAGES:{args.arm_name}] {json.dumps(stages)}", flush=True)
    print(f"[OPT:{args.arm_name}] {json.dumps(opt_summary)}", flush=True)

    # Disjoint val bins
    val_bins = {
        "web": np.fromfile(args.val_web, dtype=np.uint32),
        "knowledge": np.fromfile(args.val_knowledge, dtype=np.uint32),
        "math": np.fromfile(args.val_math, dtype=np.uint32),
    }

    tokenizer = None
    if not args.no_probes:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir)

    sampler = StreamingMultiDomainPrefetcher(
        data_root=args.data_root,
        seq_len=args.seq_len,
        mbs=args.mbs,
        base_weights=weights,
        device=device,
        committed_cursors_path=None,
        queue_depth=6,
        extra_future_tokens=1 if args.use_mtp else 0,
    )
    sampler.start()

    def emit(rec: dict) -> None:
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")

    tokens_seen = 0
    active_flops = 0.0
    wall_train_s = 0.0
    best_val_loss = float("inf")
    eval_history: list[dict] = []
    growth_events: list[dict] = []

    def do_eval(tag: str, step_i: int, cur_stage: dict) -> dict:
        nonlocal best_val_loss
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
            "arm": args.arm_name,
            "tag": tag,
            "stage": cur_stage["stage_id"],
            "step": int(step_i),
            "tokens_seen": int(tokens_seen),
            "active_flops": float(active_flops),
            "flop_frac": float(active_flops / max(1.0, total_planned_flops)),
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
            f"[EVAL:{args.arm_name}:{tag}] step={step_i:05d} flop={100*rec['flop_frac']:5.1f}% "
            f"tok={tokens_seen/1e6:6.1f}M | web={losses['web']:.4f} know={losses['knowledge']:.4f} "
            f"math={losses['math']:.4f} comp={losses['composite']:.5f} (ppl={rec['val_ppl']:.2f}) "
            f"wall={wall_train_s/60:.1f}m ({dt:.1f}s)",
            flush=True,
        )
        return rec

    # Initial eval
    cur_stage_idx = 0
    cur_stage = stages[0]
    do_eval("step0", 0, cur_stage)

    def _get_live_refs():
        moes = [l.moe for l in model.model.layers if getattr(l, "is_moe_layer", False)]
        attns = [l.self_attn for l in model.model.layers]
        return moes, attns

    moe_layers, attn_layers = _get_live_refs()
    # Rolling expert counts for InfiGrow G2 hot-expert duplication
    ema_counts = [torch.zeros(m.num_experts, dtype=torch.float32, device=device) for m in moe_layers]

    model.train()
    torch.npu.reset_peak_memory_stats(device)
    win_start_t = time.perf_counter()
    win_start_step = 0
    peak_hbm_max = 0.0
    t_run_start = time.perf_counter()

    try:
        for step in range(1, total_steps + 1):
            cur_stage = stages[cur_stage_idx]
            lr = compute_wsd_lr(
                step, total_steps, args.warmup_steps, decay_steps,
                args.lr_max, args.lr_min, rewarm_points,
            )
            gamma = 0.0 if step > cooldown_start_step else float(args.router_bias_gamma)

            opt.set_lr(lr)
            opt.zero_grad()
            GLOBAL_MX_CACHE.clear()
            want_tel = (step % args.log_every == 0) or (step == 1) or (step == total_steps)
            set_arch_telemetry_enabled(model, want_tel)

            need_sync = (
                (step % args.sync_every == 0)
                or (step % args.log_every == 0)
                or (step == 1)
                or (step in eval_steps_map)
                or (step in stage_end_set)
            )

            ce_acc = torch.zeros((), dtype=torch.float32, device=device)
            zl_acc = torch.zeros((), dtype=torch.float32, device=device)
            mtp_acc = torch.zeros((), dtype=torch.float32, device=device)

            is_loop = arch_cfg.loop_mode != "none"
            if is_loop:
                max_r = arch_cfg.loop_max_repeats
                loop_counts: dict[tuple[int, int], torch.Tensor] = {}
                for l_i in range(arch_cfg.loop_core_start, arch_cfg.loop_core_end):
                    lyr = model.model.layers[l_i]
                    if lyr.is_moe_layer:
                        for r in range(cur_stage["loop_r"]):
                            loop_counts[(l_i, r)] = torch.zeros(lyr.moe.num_experts, dtype=torch.float32, device=device)
                tail_counts = [
                    torch.zeros(model.model.layers[l_i].moe.num_experts, dtype=torch.float32, device=device)
                    for l_i in range(arch_cfg.loop_core_end, len(model.model.layers))
                    if model.model.layers[l_i].is_moe_layer
                ]
            else:
                step_counts = [torch.zeros(m.num_experts, dtype=torch.float32, device=device) for m in moe_layers]

            for _ in range(args.ga):
                if args.use_mtp:
                    x, y, y_mtp = sampler.next_batch()
                    out = model(input_ids=x, labels=y, labels_mtp=y_mtp, use_cache=False)
                else:
                    x, y = sampler.next_batch()
                    out = model(input_ids=x, labels=y, use_cache=False)
                loss = out.loss / args.ga
                ce_mb = getattr(model, "_last_ce_loss", None)
                ce_acc.add_((ce_mb if ce_mb is not None else out.loss.detach().float()) / args.ga)
                zl_mb = getattr(model, "_last_z_loss", None)
                if zl_mb is not None:
                    zl_acc.add_(zl_mb / args.ga)
                mtp_mb = getattr(model, "_last_mtp_ce_loss", None)
                if mtp_mb is not None:
                    mtp_acc.add_(mtp_mb / args.ga)
                loss.backward()

                if is_loop:
                    for l_i in range(arch_cfg.loop_core_start, arch_cfg.loop_core_end):
                        lyr = model.model.layers[l_i]
                        if lyr.is_moe_layer and hasattr(lyr.moe, "_loop_expert_counts"):
                            for r in range(cur_stage["loop_r"]):
                                c_r = lyr.moe._loop_expert_counts[r]
                                if c_r is not None:
                                    loop_counts[(l_i, r)].add_(c_r.float())
                    t_idx = 0
                    for l_i in range(arch_cfg.loop_core_end, len(model.model.layers)):
                        lyr = model.model.layers[l_i]
                        if lyr.is_moe_layer:
                            if lyr.moe.last_expert_counts is not None:
                                tail_counts[t_idx].add_(lyr.moe.last_expert_counts.float())
                            t_idx += 1
                else:
                    for i, m in enumerate(moe_layers):
                        if m.last_expert_counts is not None:
                            step_counts[i].add_(m.last_expert_counts.float())

            gnorm_t = opt.clip_grad_norm_(args.max_grad_norm)
            opt.step()

            if is_loop:
                if gamma > 0.0:
                    with torch.no_grad():
                        for (l_i, r), c in loop_counts.items():
                            model.model.layers[l_i].moe.router_bias_per_loop[r].add_(
                                gamma * torch.sign(c.mean() - c)
                            )
                        t_idx = 0
                        for l_i in range(arch_cfg.loop_core_end, len(model.model.layers)):
                            lyr = model.model.layers[l_i]
                            if lyr.is_moe_layer:
                                c = tail_counts[t_idx]
                                lyr.moe.router_bias.add_(gamma * torch.sign(c.mean() - c))
                                t_idx += 1
                mr_list = [float((c.max() / c.mean().clamp_min(1e-6)).item()) for c in loop_counts.values()] if (step % args.log_every == 0) else []
            else:
                if args.use_infigrow and cur_stage["stage_id"] == 2:
                    for i, c in enumerate(step_counts):
                        ema_counts[i].mul_(0.99).add_(c, alpha=0.01)
                if gamma > 0.0:
                    with torch.no_grad():
                        for m, c in zip(moe_layers, step_counts):
                            m.router_bias.add_(gamma * torch.sign(c.mean() - c))
                mr_list = [float((c.max() / c.mean().clamp_min(1e-6)).item()) for c in step_counts] if (step % args.log_every == 0) else []

            tokens_seen += tok_per_step
            active_flops += 6.0 * float(cur_stage["n_act"]) * float(tok_per_step)

            if need_sync:
                torch.npu.synchronize(device)
                now_t = time.perf_counter()
                lv = float(ce_acc.item())
                zv = float(zl_acc.item())
                gv = float(gnorm_t.item())
                lse_rms = math.sqrt(max(0.0, zv / args.z_loss_weight)) if args.z_loss_weight > 0.0 else 0.0
                if not math.isfinite(lv) or not math.isfinite(zv) or not math.isfinite(gv):
                    raise RuntimeError(f"[{args.arm_name}] Non-finite at step {step}: loss={lv} z={zv} g={gv}")

                if step % args.log_every == 0 or step == 1 or step == total_steps:
                    dt_win = now_t - win_start_t
                    sw = max(1, step - win_start_step)
                    wall_train_s += dt_win
                    tps = (sw * tok_per_step) / max(dt_win, 1e-6)
                    step_ms = (dt_win * 1000.0) / sw
                    win_start_t = now_t
                    win_start_step = step

                    pk_hbm = torch.npu.max_memory_allocated(device) / (1024**3)
                    peak_hbm_max = max(peak_hbm_max, pk_hbm)
                    mr = sum(mr_list) / max(1, len(mr_list)) if mr_list else 1.0
                    sink_abs = sum(float(a.softmax_offset.abs().mean().item()) for a in attn_layers if a.softmax_offset is not None) / max(1, len(attn_layers))
                    lm_std = float(model.lm_head.weight.detach().float().std().item())
                    nm_mean = float(model.model.norm.weight.detach().float().mean().item())
                    arch_tel = collect_arch_telemetry(model)
                    eta_m = ((total_steps - step) * step_ms) / 60000.0

                    rec = {
                        "type": "train",
                        "arm": args.arm_name,
                        "stage": cur_stage["stage_id"],
                        "step": int(step),
                        "tokens_seen": int(tokens_seen),
                        "active_flops": float(active_flops),
                        "flop_frac": float(active_flops / max(1.0, total_planned_flops)),
                        "lr": float(lr),
                        "train_loss": lv,
                        "z_loss": zv,
                        "lse_rms": lse_rms,
                        "grad_norm": gv,
                        "step_ms": step_ms,
                        "tok_per_s": tps,
                        "peak_hbm_gb": pk_hbm,
                        "moe_max_mean": mr,
                        "sink_abs_mean": sink_abs,
                        "lm_head_std": lm_std,
                        "final_norm_mean": nm_mean,
                        "wall_train_s": wall_train_s,
                        **arch_tel,
                    }
                    emit(rec)
                    extra_s = ""
                    if "mhc_diag_mean" in arch_tel:
                        extra_s += f" mhc_d={arch_tel['mhc_diag_mean']:.3f}/e={arch_tel['mhc_sk_err_max']:.1e}"
                    if "ar_last_w" in arch_tel:
                        extra_s += f" ar_w={arch_tel['ar_last_w']:.3f}"
                    if "attn_gate_mean" in arch_tel:
                        extra_s += f" ag={arch_tel['attn_gate_mean']:.3f}"
                    if "vres_lam_mean" in arch_tel:
                        extra_s += f" vr={arch_tel['vres_lam_mean']:.3f}"
                    if "engram_gate_mean" in arch_tel:
                        extra_s += f" eng_g={arch_tel['engram_gate_mean']:.3f}±{arch_tel['engram_gate_std']:.3f}"
                    if "loop_inject_alpha" in arch_tel:
                        extra_s += f" la={arch_tel['loop_inject_alpha']:.3f}"
                    if args.use_mtp:
                        mtp_v = float(mtp_acc.item())
                        rec["mtp_loss"] = mtp_v
                        extra_s += f" mtp={mtp_v:.3f}"
                    print(
                        f"[{args.arm_name}:S{cur_stage['stage_id']}] step={step:05d}/{total_steps} "
                        f"tok={tokens_seen/1e6:6.1f}M flop={100*rec['flop_frac']:5.1f}% | "
                        f"loss={lv:.4f} lse={lse_rms:.2f} g={gv:.3f} lr={lr:.2e} | "
                        f"tps={tps:7,.0f} ({step_ms:5.0f}ms) hbm={pk_hbm:.1f}G moe={mr:.2f}{extra_s} | eta={eta_m:.1f}m",
                        flush=True,
                    )

            # Eval trigger
            if step in eval_steps_map:
                if step > win_start_step:
                    torch.npu.synchronize(device)
                    wall_train_s += time.perf_counter() - win_start_t
                    win_start_step = step
                do_eval(eval_steps_map[step], step, cur_stage)
                win_start_t = time.perf_counter()
                win_start_step = step

            # Stage growth transition trigger
            if step in stage_end_set:
                if step > win_start_step:
                    torch.npu.synchronize(device)
                    wall_train_s += time.perf_counter() - win_start_t
                    win_start_step = step
                next_stage = stages[cur_stage_idx + 1]
                prev_stage = cur_stage
                print(f"[GROWTH:{args.arm_name}] Transition S{prev_stage['stage_id']} -> S{next_stage['stage_id']} at step={step}", flush=True)
                do_eval(f"pre_g{prev_stage['stage_id']}", step, prev_stage)

                if args.use_infigrow:
                    if prev_stage["stage_id"] == 1:
                        ev = grow_topk(model, next_stage["top_k"])
                        ema_counts = [torch.zeros(m.num_experts, dtype=torch.float32, device=device) for m in moe_layers]
                    elif prev_stage["stage_id"] == 2:
                        ev = grow_experts_patched(
                            model, opt, next_stage["n_routed"], ema_counts,
                            noise_scale=args.noise_scale, seed=args.seed + step,
                        )
                    elif prev_stage["stage_id"] == 3:
                        t_cfg = build_stage_config(
                            args.preset, num_layers=next_stage["num_layers"],
                            n_routed_experts=next_stage["n_routed"],
                            num_experts_per_tok=next_stage["top_k"],
                            attn_implementation="npu_fusion_attention",
                        )
                        model, opt, ev = grow_depth_stack_patched(
                            model, opt, t_cfg, fast_cfg, arch_cfg, device,
                        )
                        moe_layers, attn_layers = _get_live_refs()
                    else:
                        raise RuntimeError(f"Unexpected InfiGrow stage {prev_stage['stage_id']}")
                elif args.loop_mode == "grow_r1_to_r2":
                    ev = set_loop_repeats(model, next_stage["loop_r"])
                else:
                    raise RuntimeError("Unexpected stage transition")

                ev["step"] = int(step)
                ev["tokens_seen"] = int(tokens_seen)
                ev["active_flops"] = float(active_flops)
                growth_events.append(ev)
                emit({"type": "growth", "arm": args.arm_name, **ev})
                cur_stage_idx += 1
                do_eval(f"post_g{prev_stage['stage_id']}", step, next_stage)
                win_start_t = time.perf_counter()
                win_start_step = step

        # Final generation probes
        if tokenizer is not None:
            probes = run_generation_probes(model, tokenizer, device, total_steps, tokens_seen, out_jsonl=samples_path)
            print(f"[PROBE:{args.arm_name}] saved {len(probes)} generations to {samples_path.name}", flush=True)

        total_wall_s = time.perf_counter() - t_run_start
        final_p_stats = count_arch_params(model)
        final_eval = eval_history[-1] if eval_history else {}
        summary = {
            "arm_name": args.arm_name,
            "preset": args.preset,
            "arch_config": arch_cfg.__dict__,
            "use_infigrow": bool(args.use_infigrow),
            "stages": stages,
            "growth_events": growth_events,
            "optimizer_summary": opt_summary,
            "param_stats_init": init_p_stats,
            "param_stats_final": final_p_stats,
            "n_act_baseline": int(n_act_baseline),
            "total_steps": int(total_steps),
            "tokens_seen": int(tokens_seen),
            "active_flops": float(active_flops),
            "c_target_flops": float(c_target),
            "flop_ratio_to_target": float(active_flops / max(1.0, c_target)),
            "wall_train_s": float(wall_train_s),
            "wall_total_s": float(total_wall_s),
            "die_hours": float(total_wall_s / 3600.0),
            "card_hours_dual_die_equiv": float(total_wall_s / 7200.0),
            "avg_tok_per_s": float(tokens_seen / max(wall_train_s, 1e-6)),
            "peak_hbm_gb": float(peak_hbm_max),
            "final_eval": final_eval,
            "best_val_loss": float(best_val_loss),
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        _atomic_write_json(summary_path, summary)
        print(
            f"[DONE:{args.arm_name}] comp={final_eval.get('val_loss', float('nan')):.5f} "
            f"(ppl={final_eval.get('val_ppl', float('nan')):.2f}) | "
            f"tok={tokens_seen/1e6:.1f}M flops={active_flops/1e17:.3f}e17 | "
            f"wall={total_wall_s/3600:.2f}h avg_tps={summary['avg_tok_per_s']:,.0f} peak={peak_hbm_max:.2f}G",
            flush=True,
        )
    finally:
        sampler.stop()


if __name__ == "__main__":
    main()
