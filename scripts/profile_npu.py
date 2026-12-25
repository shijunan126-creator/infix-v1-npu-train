#!/usr/bin/env python3
"""Deep hardware/op probe and baseline bottleneck profiler for InfiX-V1 on Ascend 950PR."""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch_npu

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from infix_v1 import (  # noqa: E402
    InfixV1ForCausalLM,
    cast_infix_model_dtype,
    count_infix_params,
)
from infix_v1.growth import build_stage_config, verify_fp32_guard  # noqa: E402
from infix_v1.muon import BF16MasterMuon  # noqa: E402


CANDIDATE_OPS = [
    # Norm / RoPE / Activation
    "npu_rms_norm", "npu_add_rms_norm", "npu_layer_norm_eval",
    "npu_rotary_mul", "npu_apply_rotary_pos_emb", "npu_interleave_rope",
    "npu_swiglu", "npu_clipped_swiglu", "npu_fast_gelu", "npu_silu_mul",
    # Attention
    "npu_fusion_attention", "npu_fusion_attention_grad",
    "npu_fused_infer_attention_score", "npu_flash_attention",
    # MoE
    "npu_grouped_matmul", "npu_grouped_matmul_finalize_routing",
    "npu_moe_gating_top_k_sigmoid", "npu_moe_gating_top_k",
    "npu_moe_token_permute", "npu_moe_token_permute_with_routing_map",
    "npu_moe_token_unpermute", "npu_moe_compute_expert_tokens",
    "npu_moe_init_routing", "npu_moe_init_routing_v2",
    "npu_moe_finalize_routing",
    # Quant / FP8 / MXFP8 / HiF8
    "float8_e4m3fn", "float8_e5m2", "hifloat8", "float4_e2m1fn_x2",
    "npu_dynamic_mx_quant", "npu_dynamic_quant", "npu_quantize",
    "npu_quant_matmul", "npu_quant_grouped_matmul_dequant",
    "npu_weight_quant_batchmatmul", "npu_trans_quant_param",
    "npu_grouped_matmul_swiglu_quant", "npu_swiglu_mx_quant",
    "npu_dequant_swiglu_quant", "npu_dynamic_dual_level_mx_quant",
    "npu_quant_scatter", "npu_convert_weight_to_int4pack",
    # Loss / Optimizer / Memory / Format
    "npu_cross_entropy", "npu_cross_entropy_loss", "npu_softmax_cross_entropy_with_logits",
    "npu_apply_adam_w", "npu_apply_adam", "npu_format_cast",
    "npu_confusion_transpose", "npu_ffn", "npu_deep_norm",
]


def probe_stack() -> dict:
    info: dict = {
        "torch": torch.__version__,
        "torch_npu": getattr(torch_npu, "__version__", "unknown"),
        "device_name": torch.npu.get_device_name(0),
        "device_props": str(torch.npu.get_device_properties(0)),
    }
    for pkg in ("torchair", "triton", "transformers", "mindspeed", "apex"):
        try:
            m = __import__(pkg)
            info[f"pkg_{pkg}"] = getattr(m, "__version__", "installed")
        except Exception as e:
            info[f"pkg_{pkg}"] = f"missing ({type(e).__name__})"

    # Check torch.compile backends
    try:
        import torch._dynamo as dynamo
        info["compile_backends"] = sorted(dynamo.list_backends())
    except Exception as e:
        info["compile_backends"] = f"err: {e}"

    # Check torch_npu ops
    all_npu_attrs = set(dir(torch_npu))
    present = {op: (op in all_npu_attrs) for op in CANDIDATE_OPS}
    info["candidate_ops_present"] = [k for k, v in present.items() if v]
    info["candidate_ops_missing"] = [k for k, v in present.items() if not v]

    # Search extra interesting ops by substring
    for kw in ("mx", "float8", "fp8", "hif", "moe", "swiglu", "entropy", "rms", "rotary", "adam", "muon", "grouped", "format_cast", "rope", "clip"):
        matches = sorted([a for a in all_npu_attrs if kw in a.lower() and not a.startswith("_")])
        info[f"grep_{kw}"] = matches[:40]

    # Check torch_npu.optim & Graph APIs
    try:
        import torch_npu.optim as npu_optim
        info["npu_optim"] = sorted([a for a in dir(npu_optim) if not a.startswith("_")])
    except Exception as e:
        info["npu_optim"] = f"err: {e}"

    info["has_npu_graph"] = hasattr(torch.npu, "NPUGraph")
    info["has_npu_graph_ctx"] = hasattr(torch.npu, "graph")
    info["has_npu_format_cast"] = hasattr(torch_npu, "npu_format_cast")
    info["has_float8_torch"] = {
        "float8_e4m3fn": hasattr(torch, "float8_e4m3fn"),
        "float8_e5m2": hasattr(torch, "float8_e5m2"),
    }
    return info


def attach_phase_timers(model, device):
    """Wrap forward sections via hooks to time major blocks with NPU Events."""
    timings: dict[str, list[float]] = defaultdict(list)
    events: list[tuple[str, torch.npu.Event, torch.npu.Event]] = []
    handles = []

    def make_hooks(name: str):
        stack = []
        def pre(_mod, _inp):
            s = torch.npu.Event(enable_timing=True)
            s.record()
            stack.append(s)
        def post(_mod, _inp, _out):
            e = torch.npu.Event(enable_timing=True)
            e.record()
            s = stack.pop()
            events.append((name, s, e))
        return pre, post

    for name, mod in [
        ("embed_tokens", model.model.embed_tokens),
        ("final_norm", model.model.norm),
        ("lm_head", model.lm_head),
    ]:
        pre, post = make_hooks(name)
        handles.append(mod.register_forward_pre_hook(pre))
        handles.append(mod.register_forward_hook(post))

    for i, layer in enumerate(model.model.layers):
        for sub_name, mod in [
            ("input_layernorm", layer.input_layernorm),
            ("self_attn", layer.self_attn),
            ("post_attn_layernorm", layer.post_attention_layernorm),
        ]:
            pre, post = make_hooks(sub_name)
            handles.append(mod.register_forward_pre_hook(pre))
            handles.append(mod.register_forward_hook(post))
        if getattr(layer, "is_moe_layer", False):
            pre, post = make_hooks("moe")
            handles.append(layer.moe.register_forward_pre_hook(pre))
            handles.append(layer.moe.register_forward_hook(post))
            pre, post = make_hooks("share_expert")
            handles.append(layer.share_expert.register_forward_pre_hook(pre))
            handles.append(layer.share_expert.register_forward_hook(post))
        else:
            pre, post = make_hooks("dense_mlp")
            handles.append(layer.mlp.register_forward_pre_hook(pre))
            handles.append(layer.mlp.register_forward_hook(post))

    def flush():
        torch.npu.synchronize(device)
        for name, s, e in events:
            timings[name].append(s.elapsed_time(e))
        events.clear()

    def remove():
        for h in handles:
            h.remove()

    return timings, flush, remove


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--probe-only", action="store_true")
    p.add_argument("--preset", default="md")
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--mbs", type=int, default=4)
    p.add_argument("--ga", type=int, default=16)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--out-json", default="")
    p.add_argument("--profile-trace", default="/tmp/infix_prof")
    args = p.parse_args()

    print("=== STACK PROBE ===")
    stack = probe_stack()
    print(json.dumps(stack, indent=2))
    if args.probe_only:
        if args.out_json:
            Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out_json).write_text(json.dumps(stack, indent=2), encoding="utf-8")
        return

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
    model.train()
    stats = count_infix_params(model)
    print(f"\nModel {args.preset}: N_act={stats['active_non_embed']/1e6:.2f}M N_tot={stats['non_embed']/1e6:.2f}M N_all={stats['total']/1e6:.2f}M")

    opt = BF16MasterMuon(model.named_parameters(), lr=3.7e-4, momentum=0.95, ns_steps=5, weight_decay=0.1)
    moe_layers = [l.moe for l in model.model.layers if getattr(l, "is_moe_layer", False)]

    # Prepare synthetic random token batch matching vocab
    batches = [
        torch.randint(0, cfg.vocab_size, (args.mbs, args.seq_len), dtype=torch.int64, device=device)
        for _ in range(args.ga)
    ]

    torch.npu.reset_peak_memory_stats(device)
    tok_per_step = args.mbs * args.seq_len * args.ga

    print(f"\n=== BASELINE TIMING ({args.preset}, mbs={args.mbs}, ga={args.ga}, seq={args.seq_len}, tok/step={tok_per_step:,}) ===")
    fwd_ms, bwd_ms, clip_ms, opt_ms, tot_ms = [], [], [], [], []
    for it in range(args.warmup + args.steps):
        opt.zero_grad()
        torch.npu.synchronize(device)
        t_step = time.perf_counter()
        ef = eb = ec = eo = 0.0
        step_loss = 0.0
        for g in range(args.ga):
            x = batches[g]
            e0 = torch.npu.Event(enable_timing=True)
            e1 = torch.npu.Event(enable_timing=True)
            e2 = torch.npu.Event(enable_timing=True)
            e0.record()
            out = model(input_ids=x, labels=x, use_cache=False)
            loss = out.loss / args.ga
            e1.record()
            loss.backward()
            e2.record()
            step_loss += float(loss.item())
            ef += e0.elapsed_time(e1)
            eb += e1.elapsed_time(e2)
        e3 = torch.npu.Event(enable_timing=True)
        e4 = torch.npu.Event(enable_timing=True)
        e5 = torch.npu.Event(enable_timing=True)
        e3.record()
        gn = opt.clip_grad_norm_(1.0)
        e4.record()
        opt.step()
        e5.record()
        torch.npu.synchronize(device)
        dt = (time.perf_counter() - t_step) * 1000.0
        ec = e3.elapsed_time(e4)
        eo = e4.elapsed_time(e5)
        if it >= args.warmup:
            fwd_ms.append(ef)
            bwd_ms.append(eb)
            clip_ms.append(ec)
            opt_ms.append(eo)
            tot_ms.append(dt)
        print(f"  it={it}: step={dt:.1f}ms | tps={tok_per_step/(dt/1000):.0f} | fwd={ef:.1f} bwd={eb:.1f} clip={ec:.1f} opt={eo:.1f} | loss={step_loss:.4f} gn={gn:.3f}")

    peak_hbm_gb = torch.npu.max_memory_allocated(device) / (1024**3)
    res_hbm_gb = torch.npu.max_memory_reserved(device) / (1024**3)

    # Module-level forward breakdown (1 step, ga=1..4)
    timings, flush, remove = attach_phase_timers(model, device)
    opt.zero_grad()
    for _ in range(2):
        out = model(input_ids=batches[0], labels=batches[0], use_cache=False)
        out.loss.backward()
        flush()
    timings.clear()
    for g in range(4):
        out = model(input_ids=batches[g], labels=batches[g], use_cache=False)
        out.loss.backward()
        flush()
    remove()
    fwd_breakdown_ms = {k: float(np.sum(v) / 4.0) for k, v in timings.items()}
    print("\n=== PER-MICROBATCH FORWARD BREAKDOWN (avg over 4 mbs, ms) ===")
    total_mod_ms = sum(fwd_breakdown_ms.values())
    for k, v in sorted(fwd_breakdown_ms.items(), key=lambda kv: -kv[1]):
        print(f"  {k:22s}: {v:7.2f} ms ({100.0*v/max(total_mod_ms,1e-9):5.1f}%)")

    # Separate Muon vs AdamW step timing
    opt.zero_grad()
    out = model(input_ids=batches[0], labels=batches[0], use_cache=False)
    out.loss.backward()
    torch.npu.synchronize(device)
    t0 = time.perf_counter()
    # Time Muon only
    from infix_v1.muon import zeropower_via_newtonschulz5
    muon_t = 0.0
    for _, param, master, buf, wd in opt.muon_entries:
        if param.grad is None:
            continue
        g = param.grad.float()
        if wd != 0.0:
            master.mul_(1.0 - 3.7e-4 * wd)
        buf.mul_(0.95).add_(g)
        u = zeropower_via_newtonschulz5(g.add(buf, alpha=0.95), steps=5)
        master.add_(u, alpha=-3.7e-4)
        param.data.copy_(master.to(param.dtype))
    torch.npu.synchronize(device)
    muon_only_ms = (time.perf_counter() - t0) * 1000.0
    adamw_only_ms = float(np.mean(opt_ms)) - muon_only_ms

    # torch_npu.profiler trace (1 step, mbs=4, ga=2)
    print("\n=== TORCH_NPU PROFILER TOP-30 KERNELS (1 mbs fwd+bwd) ===")
    top_kernels = []
    try:
        Path(args.profile_trace).mkdir(parents=True, exist_ok=True)
        exp_cfg = torch_npu.profiler._ExperimentalConfig(
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
            aic_metrics=torch_npu.profiler.AiCMetrics.ArithmeticUtilization,
        )
        with torch_npu.profiler.profile(
            activities=[
                torch_npu.profiler.ProfilerActivity.CPU,
                torch_npu.profiler.ProfilerActivity.NPU,
            ],
            experimental_config=exp_cfg,
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(args.profile_trace),
        ) as prof:
            opt.zero_grad()
            for g in range(2):
                out = model(input_ids=batches[g], labels=batches[g], use_cache=False)
                (out.loss / 2).backward()
            opt.clip_grad_norm_(1.0)
            opt.step()
            prof.step()
        # Parse kernel_details.csv
        csvs = sorted(Path(args.profile_trace).rglob("kernel_details.csv"), key=lambda x: x.stat().st_mtime, reverse=True)
        if csvs:
            import csv
            agg = defaultdict(lambda: [0, 0.0])
            with csvs[0].open("r", encoding="utf-8") as f:
                rdr = csv.DictReader(f)
                dur_col = next((c for c in rdr.fieldnames if "Duration" in c), None)
                name_col = next((c for c in rdr.fieldnames if c == "Name" or "Op Name" in c), "Name")
                type_col = next((c for c in rdr.fieldnames if c == "Type"), None)
                for row in rdr:
                    key = row.get(type_col) or row.get(name_col) or "unknown"
                    try:
                        d = float(row.get(dur_col, 0.0) or 0.0)
                    except Exception:
                        d = 0.0
                    agg[key][0] += 1
                    agg[key][1] += d
            tot_us = sum(v[1] for v in agg.values())
            for k, (cnt, dur) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:30]:
                print(f"  {k:45s} | count={cnt:5d} | total={dur/1000:7.2f} ms ({100*dur/max(tot_us,1e-9):5.1f}%)")
                top_kernels.append({"op": k, "count": cnt, "total_ms": dur / 1000.0, "pct": 100.0 * dur / max(tot_us, 1e-9)})
            print(f"  TOTAL KERNEL TIME (2 mbs + 1 opt): {tot_us/1000:.2f} ms")
        else:
            print("  (no kernel_details.csv found)")
    except Exception as e:
        print(f"  profiler error: {e}")

    mean_step = float(np.mean(tot_ms))
    result = {
        "stack": stack,
        "config": {"preset": args.preset, "seq_len": args.seq_len, "mbs": args.mbs, "ga": args.ga, "tok_per_step": tok_per_step},
        "params": stats,
        "timing_ms": {
            "step_total_mean": mean_step,
            "fwd_mean": float(np.mean(fwd_ms)),
            "bwd_mean": float(np.mean(bwd_ms)),
            "clip_mean": float(np.mean(clip_ms)),
            "opt_mean": float(np.mean(opt_ms)),
            "muon_only_est_ms": muon_only_ms,
            "adamw_only_est_ms": adamw_only_ms,
            "overhead_sync_ms": mean_step - (float(np.mean(fwd_ms)) + float(np.mean(bwd_ms)) + float(np.mean(clip_ms)) + float(np.mean(opt_ms))),
        },
        "throughput_tok_per_s": tok_per_step / (mean_step / 1000.0),
        "peak_hbm_allocated_gb": peak_hbm_gb,
        "peak_hbm_reserved_gb": res_hbm_gb,
        "fwd_per_mbs_breakdown_ms": fwd_breakdown_ms,
        "top_kernels": top_kernels,
    }
    print(f"\n=== SUMMARY: {result['throughput_tok_per_s']:,.0f} tok/s | step={mean_step:.1f}ms | hbm={peak_hbm_gb:.2f}G (res={res_hbm_gb:.2f}G) ===")
    print(f"    fwd={result['timing_ms']['fwd_mean']:.1f}ms ({100*result['timing_ms']['fwd_mean']/mean_step:.1f}%)"
          f" | bwd={result['timing_ms']['bwd_mean']:.1f}ms ({100*result['timing_ms']['bwd_mean']/mean_step:.1f}%)"
          f" | clip={result['timing_ms']['clip_mean']:.1f}ms ({100*result['timing_ms']['clip_mean']/mean_step:.1f}%)"
          f" | opt={result['timing_ms']['opt_mean']:.1f}ms ({100*result['timing_ms']['opt_mean']/mean_step:.1f}%)"
          f" [muon~{muon_only_ms:.1f}ms, adamw~{adamw_only_ms:.1f}ms]")
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
