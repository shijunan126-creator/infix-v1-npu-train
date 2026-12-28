#!/usr/bin/env python3
"""100-step real 3-domain convergence parity + figure generator for grand_max on Ascend 950PR."""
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

from infix_v1 import InfixV1ForCausalLM, cast_infix_model_dtype  # noqa: E402
from infix_v1.arch_variants import (  # noqa: E402
    ArchConfig,
    apply_arch_variants,
    collect_arch_telemetry,
    set_arch_telemetry_enabled,
)
from infix_v1.fast_npu import (  # noqa: E402
    FastBF16MasterMuon,
    FastNPUConfig,
    GLOBAL_MX_CACHE,
    extract_qkv_sizes_map,
    patch_infix_fast_npu,
)
from infix_v1.growth import build_stage_config  # noqa: E402
from scripts.train_long_npu import StreamingMultiDomainPrefetcher, eval_multidomain_bf16  # noqa: E402


def run_parity_arm(
    name: str,
    fast_grand_max: bool,
    use_mxfp8_hid: bool,
    args: argparse.Namespace,
    val_bins: dict,
    device: torch.device,
) -> dict:
    print(f"\n=== PARITY ARM: {name} ===", flush=True)
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats(device)
    torch.manual_seed(args.seed)
    torch.npu.manual_seed_all(args.seed)

    cfg = build_stage_config(
        "md", num_layers=10, n_routed_experts=64,
        num_experts_per_tok=4, attn_implementation="npu_fusion_attention",
    )
    model = InfixV1ForCausalLM(cfg)
    cast_infix_model_dtype(model, torch.bfloat16)
    model.to(device)
    patch_infix_fast_npu(model, FastNPUConfig(
        use_triton_cswiglu=True,
        preshift_labels=True,
        use_mxfp8_linear=use_mxfp8_hid,
        use_mxfp8_lm_head=False,
        use_mxfp8_moe=False,
        z_loss_weight=1e-4,
    ))
    acfg = ArchConfig(
        use_mhc=True, mhc_n=4, mhc_sinkhorn_iters=10,
        use_engram=True, engram_lr_mult=3.0,
        gated_attn_mode="headwise",
        use_canon=True, canon_kernel=4,
        use_value_res=True,
        fast_engram=fast_grand_max,
        fast_engram_bf16_gate=fast_grand_max,
        fast_engram_mxfp8=(fast_grand_max and use_mxfp8_hid),
        fast_mhc_sinkhorn=fast_grand_max,
        fast_mhc_mixin=fast_grand_max,
        fast_mhc_mixout=fast_grand_max,
        fast_mhc_deferred_rms=fast_grand_max,
    )
    apply_arch_variants(model, acfg, tokenizer_dir=args.tokenizer_dir)

    opt = FastBF16MasterMuon(
        model.named_parameters(), lr=args.lr_max, momentum=0.95, ns_steps=5,
        weight_decay=0.1, bf16_buf=True, engram_lr_mult=3.0,
        qkv_sizes_map=extract_qkv_sizes_map(model),
    )

    sampler = StreamingMultiDomainPrefetcher(
        data_root=args.data_root,
        seq_len=args.seq_len,
        mbs=args.mbs,
        base_weights=(0.55, 0.23, 0.22),
        device=device,
        committed_cursors_path=None,
        queue_depth=6,
    )
    sampler.start()

    tok_per_step = args.mbs * args.seq_len * args.ga
    evals: list[dict] = []
    train_pts: list[dict] = []
    wall_s = 0.0
    t_win = time.perf_counter()
    win_step = 0

    def _eval(step_i: int) -> dict:
        set_arch_telemetry_enabled(model, False)
        torch.npu.synchronize(device)
        ls = eval_multidomain_bf16(model, val_bins, args.seq_len, args.eval_mbs, args.eval_batches, device)
        torch.npu.synchronize(device)
        rec = {
            "step": step_i,
            "tokens": step_i * tok_per_step,
            "web": float(ls["web"]),
            "knowledge": float(ls["knowledge"]),
            "math": float(ls["math"]),
            "composite": float(ls["composite"]),
            "ppl": float(math.exp(min(ls["composite"], 50.0))),
        }
        evals.append(rec)
        print(f"[{name}] EVAL step={step_i:03d} web={rec['web']:.4f} know={rec['knowledge']:.4f} math={rec['math']:.4f} comp={rec['composite']:.5f} (ppl={rec['ppl']:.2f})", flush=True)
        return rec

    try:
        _eval(0)
        model.train()
        t_win = time.perf_counter()
        win_step = 0
        for step in range(1, args.steps + 1):
            # Linear warmup 20 steps -> constant lr_max
            lr = args.lr_max * min(1.0, step / 20.0)
            opt.set_lr(lr)
            opt.zero_grad()
            GLOBAL_MX_CACHE.clear()
            want_tel = (step % 25 == 0) or (step == args.steps)
            set_arch_telemetry_enabled(model, want_tel)

            ce_acc = torch.zeros((), dtype=torch.float32, device=device)
            zl_acc = torch.zeros((), dtype=torch.float32, device=device)
            for _ in range(args.ga):
                x, y = sampler.next_batch()
                out = model(input_ids=x, labels=y, use_cache=False)
                (out.loss / args.ga).backward()
                ce_acc.add_(getattr(model, "_last_ce_loss", out.loss.detach().float()) / args.ga)
                zl_mb = getattr(model, "_last_z_loss", None)
                if zl_mb is not None:
                    zl_acc.add_(zl_mb / args.ga)

            gnorm = opt.clip_grad_norm_(1.0)
            opt.step()

            if want_tel:
                torch.npu.synchronize(device)
                now = time.perf_counter()
                dt = now - t_win
                wall_s += dt
                tps = ((step - win_step) * tok_per_step) / max(dt, 1e-6)
                t_win = now
                win_step = step
                lv = float(ce_acc.item())
                zv = float(zl_acc.item())
                lse = math.sqrt(max(0.0, zv / 1e-4))
                gv = float(gnorm.item())
                tel = collect_arch_telemetry(model)
                pt = {"step": step, "loss": lv, "lse_rms": lse, "grad_norm": gv, "tps": round(tps, 1), **tel}
                train_pts.append(pt)
                print(
                    f"[{name}] step={step:03d} loss={lv:.4f} lse={lse:.2f} g={gv:.3f} tps={tps:,.0f} "
                    f"mhc_d={tel.get('mhc_diag_mean',0):.3f} ag={tel.get('attn_gate_mean',0):.3f} "
                    f"vr={tel.get('vres_lam_mean',0):.3f} eng_g={tel.get('engram_gate_mean',0):.3f}",
                    flush=True,
                )

            if step % args.eval_every == 0:
                _eval(step)
                model.train()
                t_win = time.perf_counter()
                win_step = step

        pk_hbm = torch.npu.max_memory_allocated(device) / (1024 ** 3)
        avg_tps = (args.steps * tok_per_step) / max(wall_s, 1e-6)
        return {
            "name": name,
            "fast_grand_max": fast_grand_max,
            "use_mxfp8_hid": use_mxfp8_hid,
            "steps": args.steps,
            "tokens": args.steps * tok_per_step,
            "avg_tps": round(avg_tps, 1),
            "peak_hbm_gb": round(pk_hbm, 2),
            "wall_s": round(wall_s, 2),
            "evals": evals,
            "train_pts": train_pts,
        }
    finally:
        sampler.stop()
        del opt, model
        GLOBAL_MX_CACHE.clear()
        torch.npu.empty_cache()


def make_figure(ladder_path: Path, parity_path: Path, out_fig: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lad = json.loads(ladder_path.read_text(encoding="utf-8"))
    par = json.loads(parity_path.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=140)

    # Panel 1: Throughput ladder (Stage 4 10L)
    s4 = [r for r in lad["ladder"] if r.get("num_layers") == 10 and "m16g8" in r["label"] or r["label"] in ("G0_eager_bf16_m8g16", "G7_plus_deferred_rms_m8g16")]
    short_names = {
        "G0_eager_bf16_m8g16": "G0\nEager BF16",
        "G1_eager_mxfp8_m16g8": "G1\nEager MX8",
        "G2_fast_engram_rmsnorm_m8g16": "G2\n+EngNorm",
        "G3_fast_engram_full_m8g16": "G3\n+EngMX8",
        "G4_plus_triton_sinkhorn128_m8g16": "G4\n+Sinkhorn",
        "G5_plus_triton_mixin_m8g16": "G5\n+MixIn",
        "G6_plus_triton_mixout_m8g16": "G6\n+MixOut",
        "G7_plus_deferred_rms_m8g16": "G7\n+DefRMS(m8)",
        "G7_plus_deferred_rms_m16g8": "G7\n+DefRMS(m16)",
    }
    rows = [r for r in lad["ladder"] if r["label"] in short_names and "error" not in r]
    labels = [short_names[r["label"]] for r in rows]
    tps = [r["tok_per_s"] / 1000.0 for r in rows]
    hbms = [r["peak_hbm_gb"] for r in rows]
    colors = ["#7f8c8d", "#95a5a6"] + ["#2e86de"] * max(0, len(rows) - 3) + ["#10ac84"]
    bars = axes[0].bar(range(len(rows)), tps, color=colors[: len(rows)])
    for i, (b, v) in enumerate(zip(bars, tps)):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.1f}k", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[0].set_xticks(range(len(rows)))
    axes[0].set_xticklabels(labels, fontsize=7.2)
    axes[0].set_ylabel("Throughput (k tok/s)")
    axes[0].set_title("md (1.03B) grand_max Speedup Ladder\n(Ascend 950PR, 262K tok/step)")
    axes[0].grid(axis="y", alpha=0.3)

    # Panel 2: Peak HBM comparison
    bars2 = axes[1].bar(range(len(rows)), hbms, color=colors[: len(rows)])
    for b, v in zip(bars2, hbms):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.0f}G", ha="center", va="bottom", fontsize=7.5)
    axes[1].axhline(123.2, color="#e74c3c", ls="--", lw=1.0, label="950PR HBM (123.2G)")
    axes[1].set_xticks(range(len(rows)))
    axes[1].set_xticklabels(labels, fontsize=7.2)
    axes[1].set_ylabel("Peak HBM (GiB)")
    axes[1].set_title("Peak HBM Allocation")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    # Panel 3: 100-step real 3-domain parity
    arm_colors = {"eager_bf16": "#7f8c8d", "opt_bf16": "#2e86de", "opt_mxfp8_hid": "#10ac84"}
    for arm in par["arms"]:
        xs = [e["step"] for e in arm["evals"] if e["step"] > 0]
        ys = [e["composite"] for e in arm["evals"] if e["step"] > 0]
        axes[2].plot(xs, ys, marker="o", lw=2.0, color=arm_colors.get(arm["name"], "#333"),
                     label=f"{arm['name']} (s100={ys[-1]:.4f}, {arm['avg_tps']/1000:.1f}k/s)")
    axes[2].set_xlabel("Step (262K tok/step)")
    axes[2].set_ylabel("3-Domain Composite Val Loss")
    axes[2].set_title("Real 3-Domain 100-Step Convergence Parity")
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure {out_fig}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="/workspace/infix-v1-train/data_15b")
    ap.add_argument("--val-web", default="/workspace/infix-v1-train/data/fineweb-edu-120m/val.bin")
    ap.add_argument("--val-know", default="/workspace/infix-v1-train/data/wikipedia-en-40m/val.bin")
    ap.add_argument("--val-math", default="/workspace/infix-v1-train/data/finemath-4plus-35m/val.bin")
    ap.add_argument("--tokenizer-dir", default="/workspace/infix-v1-base-meta")
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--mbs", type=int, default=8)
    ap.add_argument("--ga", type=int, default=16)
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--eval-batches", type=int, default=32)
    ap.add_argument("--eval-mbs", type=int, default=4)
    ap.add_argument("--lr-max", type=float, default=3.7e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-json", default="results_grand_max_a5/parity_100step.json")
    ap.add_argument("--ladder-json", default="results_grand_max_a5/speed_ladder.json")
    ap.add_argument("--out-fig", default="results_grand_max_a5/figures/grand_max_a5_speed.png")
    args = ap.parse_args()

    device = torch.device("npu:0")
    torch.npu.set_device(device)

    val_bins = {
        "web": np.fromfile(args.val_web, dtype=np.uint32),
        "knowledge": np.fromfile(args.val_know, dtype=np.uint32),
        "math": np.fromfile(args.val_math, dtype=np.uint32),
    }

    arms = []
    for name, fg, mx in [
        ("eager_bf16", False, False),
        ("opt_bf16", True, False),
        ("opt_mxfp8_hid", True, True),
    ]:
        arms.append(run_parity_arm(name, fg, mx, args, val_bins, device))

    # Summary deltas vs eager_bf16 at final step
    base_f = arms[0]["evals"][-1]["composite"]
    opt_bf16_f = arms[1]["evals"][-1]["composite"]
    opt_mx_f = arms[2]["evals"][-1]["composite"]
    summary = {
        "delta_opt_bf16_vs_eager_bf16": round(opt_bf16_f - base_f, 5),
        "delta_opt_mxfp8_vs_opt_bf16": round(opt_mx_f - opt_bf16_f, 5),
        "delta_opt_mxfp8_vs_eager_bf16": round(opt_mx_f - base_f, 5),
    }
    print("\n=== PARITY SUMMARY ===", json.dumps(summary, indent=2), flush=True)

    p = Path(args.out_json)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"arms": arms, "summary": summary}, indent=2) + "\n", encoding="utf-8")

    lad_p = Path(args.ladder_json)
    if lad_p.exists():
        make_figure(lad_p, p, Path(args.out_fig))


if __name__ == "__main__":
    main()
