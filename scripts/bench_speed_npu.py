#!/usr/bin/env python3
"""Controlled ablation benchmark for InfiX-V1 Ascend 950PR training speedups."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--preset", default="md")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--mbs", type=int, default=4)
    p.add_argument("--ga", type=int, default=16)
    p.add_argument("--warmup", type=int, default=4)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--label", default="exp")
    # Switches
    p.add_argument("--fast-npu", action="store_true")
    p.add_argument("--no-rmsnorm", action="store_true")
    p.add_argument("--no-rope", action="store_true")
    p.add_argument("--no-bsnd", action="store_true")
    p.add_argument("--triton-sink", action="store_true")
    p.add_argument("--triton-rope", action="store_true")
    p.add_argument("--triton-cswiglu", action="store_true")
    p.add_argument("--no-ce", action="store_true")
    p.add_argument("--preshift", action="store_true")
    p.add_argument("--no-qkv", action="store_true")
    p.add_argument("--no-dense-gu", action="store_true")
    p.add_argument("--no-moe-gu", action="store_true")
    p.add_argument("--mxfp8-linear", action="store_true")
    p.add_argument("--mxfp8-lm-head", action="store_true")
    p.add_argument("--mxfp8-moe", action="store_true")
    p.add_argument("--fast-opt", action="store_true")
    p.add_argument("--muon-bf16-buf", action="store_true")
    p.add_argument("--zero-sync", action="store_true")
    p.add_argument("--ram-prefetch", action="store_true")
    p.add_argument("--compile-mode", default="", choices=["", "npugraph_ex", "npu_reduce", "npu_default"])
    p.add_argument("--data-bin", default="/workspace/infix-v1-train/data/fineweb-edu-120m/train.bin")
    p.add_argument("--out-json", default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("npu:0")
    torch.manual_seed(42)
    torch.npu.manual_seed_all(42)

    cfg = build_stage_config(
        args.preset, num_layers=10, n_routed_experts=64,
        num_experts_per_tok=4, attn_implementation="npu_fusion_attention",
    )
    model = InfixV1ForCausalLM(cfg)
    cast_infix_model_dtype(model, torch.bfloat16)
    verify_fp32_guard(model)
    model.to(device)

    if args.fast_npu:
        fcfg = FastNPUConfig(
            use_npu_rmsnorm=not args.no_rmsnorm,
            use_fast_rope=not args.no_rope,
            use_bsnd_fa=not args.no_bsnd,
            use_triton_sink=args.triton_sink,
            use_triton_rope=args.triton_rope,
            use_triton_cswiglu=args.triton_cswiglu,
            use_fast_ce=not args.no_ce,
            preshift_labels=args.preshift,
            use_fused_qkv=not args.no_qkv,
            use_fused_dense_gu=not args.no_dense_gu,
            use_fused_moe_gu=not args.no_moe_gu,
            use_mxfp8_linear=args.mxfp8_linear,
            use_mxfp8_lm_head=args.mxfp8_lm_head,
            use_mxfp8_moe=args.mxfp8_moe,
        )
        patch_infix_fast_npu(model, fcfg)

    model.train()
    if args.compile_mode == "npugraph_ex":
        model = torch.compile(model, backend="npugraph_ex")
    elif args.compile_mode == "npu_reduce":
        model = torch.compile(model, backend="npu", mode="reduce-overhead")
    elif args.compile_mode == "npu_default":
        model = torch.compile(model, backend="npu")

    if args.fast_opt:
        qkv_map = extract_qkv_sizes_map(model)
        opt = FastBF16MasterMuon(
            model.named_parameters(), lr=3.7e-4, momentum=0.95, ns_steps=5,
            weight_decay=0.1, bf16_buf=args.muon_bf16_buf, qkv_sizes_map=qkv_map,
        )
    else:
        opt = BF16MasterMuon(model.named_parameters(), lr=3.7e-4, momentum=0.95, ns_steps=5, weight_decay=0.1)

    moe_layers = [l.moe for l in model.model.layers if getattr(l, "is_moe_layer", False)]

    if args.ram_prefetch:
        prefetch = PinnedRAMPrefetcher(args.data_bin, args.mbs, args.seq_len, device, preshift=args.preshift)
        prefetch.start()
        get_batch = prefetch.next_batch
    else:
        syn_batches = [
            torch.randint(0, cfg.vocab_size, (args.mbs, args.seq_len + (1 if args.preshift else 0)), dtype=torch.int64, device=device)
            for _ in range(args.ga)
        ]
        _bi = [0]
        def get_batch():
            t = syn_batches[_bi[0] % len(syn_batches)]
            _bi[0] += 1
            if args.preshift:
                return t[:, :-1], t[:, 1:]
            return t, t

    tok_per_step = args.mbs * args.seq_len * args.ga
    torch.npu.reset_peak_memory_stats(device)
    step_ms_list = []
    loss_list = []
    gamma = 0.003

    for it in range(args.warmup + args.steps):
        opt.zero_grad()
        GLOBAL_MX_CACHE.clear()
        torch.npu.synchronize(device)
        t0 = time.perf_counter()

        loss_acc = torch.zeros((), dtype=torch.float32, device=device) if args.zero_sync else 0.0
        step_counts = [torch.zeros(m.num_experts, dtype=torch.float32, device=device) for m in moe_layers]
        for _ in range(args.ga):
            x, y = get_batch()
            out = model(input_ids=x, labels=y, use_cache=False)
            loss = out.loss / args.ga
            if args.zero_sync:
                loss_acc.add_(loss.detach().float())
            else:
                loss_acc += float(loss.item())
            loss.backward()
            for i, m in enumerate(moe_layers):
                if m.last_expert_counts is not None:
                    step_counts[i].add_(m.last_expert_counts.float())
        gn = opt.clip_grad_norm_(1.0)
        opt.step()
        with torch.no_grad():
            for m, c in zip(moe_layers, step_counts):
                if args.zero_sync:
                    m.router_bias.add_(gamma * torch.sign(c.mean() - c))
                else:
                    if c.mean().item() > 0:
                        m.router_bias.add_(gamma * torch.sign(c.mean() - c))
        torch.npu.synchronize(device)
        dt = (time.perf_counter() - t0) * 1000.0
        step_loss = float(loss_acc.item()) if args.zero_sync else float(loss_acc)
        if not math.isfinite(step_loss):
            raise RuntimeError(f"Non-finite loss at it={it}: {step_loss}")
        if it >= args.warmup:
            step_ms_list.append(dt)
            loss_list.append(step_loss)

    mean_ms = sum(step_ms_list) / len(step_ms_list)
    tps = tok_per_step / (mean_ms / 1000.0)
    peak_gb = torch.npu.max_memory_allocated(device) / (1024**3)
    res_gb = torch.npu.max_memory_reserved(device) / (1024**3)
    res = {
        "label": args.label,
        "preset": args.preset,
        "seq_len": args.seq_len,
        "mbs": args.mbs,
        "ga": args.ga,
        "tok_per_step": tok_per_step,
        "mean_step_ms": mean_ms,
        "tok_per_s": tps,
        "peak_hbm_gb": peak_gb,
        "reserved_hbm_gb": res_gb,
        "loss_first": loss_list[0],
        "loss_last": loss_list[-1],
        "losses": loss_list,
        "args": vars(args),
    }
    print(
        f"[{args.label:34s}] mbs={args.mbs:2d} ga={args.ga:2d} | {tps:9,.0f} tok/s | "
        f"{mean_ms:7.1f} ms | hbm={peak_gb:5.2f}G (res={res_gb:5.2f}G) | loss={loss_list[0]:.4f}->{loss_list[-1]:.4f}",
        flush=True,
    )
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
