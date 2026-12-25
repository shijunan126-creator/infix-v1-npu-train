#!/usr/bin/env python3
"""Aggregate Ascend 950PR speed ablations + 100-step convergence parity into JSON & 4-panel PNG."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_if_exists(p: Path) -> dict | None:
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="/workspace/infix-v1-train/results_speed")
    args = ap.parse_args()
    rdir = Path(args.results_dir)
    fig_dir = rdir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Load all available benchmark JSONs
    files = {
        "s0_base": "s0_base.json",
        "s1_env_zsync": "s1_env_zsync.json",
        "s2_fused_mbs4": "s2_fused_mbs4.json",
        "s2_fused_mbs8": "s2_fused_mbs8.json",
        "s2_fused_mbs16": "s2_fused_mbs16.json",
        "s2b_bf16_m16_bb": "s2b_bf16_m16_bb.json",
        "s2c_final_m16": "s2c_final_m16.json",
        "md_s2c_ga8": "md_s2c_ga8.json",
        "s3e_final_m16": "s3e_final_m16.json",
        "s3f_final_m16": "s3f_final_m16.json",
        "s3f_final_m16_ram": "s3f_final_m16_ram.json",
        "s3g_final_m16_ga8_ram": "s3g_final_m16_ga8_ram.json",
        "s3g_mxlm_m16_ga8": "s3g_mxlm_m16_ga8.json",
        "s3k_final_mxall_ga8": "s3k_final_mxall_ga8.json",
        "md_m32_ga4": "md_m32_ga4.json",
        "md_m40_ga2": "md_m40_ga2.json",
        "md_s4k_m8": "md_s4k_m8.json",
        "md_s4k_m12": "md_s4k_m12.json",
        "mini_s0": "mini_s0.json",
        "mini_s2c_bf16_m8": "mini_s2c_bf16_m8.json",
        "mini_s3f_mxlm_m8": "mini_s3f_mxlm_m8.json",
        "mini_s3f_mxlm_m16": "mini_s3f_mxlm_m16.json",
        "mini_m16_ga8": "mini_m16_ga8.json",
        "mini_m24_ga4": "mini_m24_ga4.json",
        "mini_m32_ga2": "mini_m32_ga2.json",
        "mini_final_m16_ga8": "mini_final_m16_ga8.json",
    }
    data = {k: load_if_exists(rdir / v) for k, v in files.items()}
    base_prof = load_if_exists(rdir / "baseline_profile.json")
    parity = load_if_exists(rdir / "parity_validation.json")

    md_base_tps = data["s0_base"]["tok_per_s"]
    mini_base_tps = data["mini_s0"]["tok_per_s"]

    # Build clean ablation ladder
    md_ladder_keys = [
        ("S0\nBaseline\n(m4, g16)", "s0_base"),
        ("S1\nEnv+0Sync\n(m4, g16)", "s1_env_zsync"),
        ("S2\nFused NPU\n(m8, g8)", "s2_fused_mbs8"),
        ("S2b\nPreShift+\nBSND FA", "s2b_bf16_m16_bb"),
        ("S2c\nBF16 Best\n(m16, g8)", "md_s2c_ga8"),
        ("S3e\nMXFP8-Hid\n(m16, g4)", "s3e_final_m16"),
        ("S3f\nMXFP8-Full\n(m16, g4)", "s3f_final_m16"),
        ("S3g\nMXFP8-Full\n(m16, g8)", "s3g_mxlm_m16_ga8"),
    ]
    md_ladder = []
    for lbl, k in md_ladder_keys:
        if data.get(k):
            d = data[k]
            md_ladder.append({
                "label": lbl, "key": k,
                "tok_per_s": d["tok_per_s"],
                "speedup": d["tok_per_s"] / md_base_tps,
                "mean_step_ms": d["mean_step_ms"],
                "peak_hbm_gb": d["peak_hbm_gb"],
                "mbs": d["mbs"], "ga": d["ga"],
            })

    # Updated training time projections (md 1.03B)
    best_md_tps = max(d["tok_per_s"] for d in data.values() if d and d.get("preset") == "md")
    best_mini_tps = max(d["tok_per_s"] for d in data.values() if d and d.get("preset") == "mini")
    eta_table = []
    for name, D_B in [("2.6B (20x N_act)", 2.6), ("15.4B (Chinchilla N_tot)", 15.4), ("20.7B (Chinchilla N_all)", 20.7), ("100B (Practical Limit)", 100.0)]:
        D = D_B * 1e9
        h_old = D / md_base_tps / 3600.0
        h_new = D / best_md_tps / 3600.0
        eta_table.append({
            "milestone": name, "tokens_B": D_B,
            "md_baseline_hours": h_old, "md_optimized_hours": h_new,
            "md_optimized_days": h_new / 24.0, "md_8x950pr_hours": h_new / 7.2,
        })

    summary = {
        "hardware": "Ascend950PR_9579 (126 GiB HBM, 28 Cube / 56 Vector, 128 MB L2, 754 GiB Host RAM)",
        "md_baseline_tok_per_s": md_base_tps,
        "md_best_bf16_tok_per_s": data["md_s2c_ga8"]["tok_per_s"] if data.get("md_s2c_ga8") else None,
        "md_best_mxfp8_hidden_tok_per_s": data["s3e_final_m16"]["tok_per_s"] if data.get("s3e_final_m16") else None,
        "md_best_mxfp8_full_tok_per_s": best_md_tps,
        "md_max_speedup": best_md_tps / md_base_tps,
        "mini_baseline_tok_per_s": mini_base_tps,
        "mini_best_tok_per_s": best_mini_tps,
        "mini_max_speedup": best_mini_tps / mini_base_tps,
        "md_ladder": md_ladder,
        "eta_projections_md": eta_table,
        "rejected_optimizations": {
            "npu_moe_gating_top_k": "Backward cos_grad=-0.015875 (incorrect autograd in CANN 9.3.0-beta.2)",
            "triton_sink_scale": "Slower than eager BF16 scaling (5.72 vs 1.24 ms fwd due to scalar row loop)",
            "triton_partial_rope": "Slower than npu_rotary_mul+cat (92.4 vs 0.60 ms due to non-contiguous gather)",
            "fractal_nz_gmm": "0.98x vs ND on Ascend 950PR",
            "hifloat8_linear": "cos=0.9893, 1.79x (strictly dominated by MXFP8 cos=0.99914, 2.00x)",
            "npugraph_ex_mlp": "0.59x vs eager (TASK_QUEUE_ENABLE=1/2 already hides launch overhead)",
            "npu_graph_muon_ns5": "0.95x vs eager baddbmm5",
            "dual_stream_shared_moe": "+0.3% only (104.9k -> 105.2k)",
            "mxfp8_swiglu_down_gmm": "Slower f+b (2.30 vs 2.11 ms due to dW recompute & grad quant)",
        },
        "parity_summary": {
            k: {
                "tok_per_s": v["steady_tok_per_s"],
                "final_val_loss": v["final_val_loss"],
                "final_val_ppl": v["final_val_ppl"],
                "peak_hbm_gb": v["peak_hbm_gb"],
                "moe_max_mean_final": v["moe_max_mean_final"],
            }
            for k, v in (parity["runs"].items() if parity else [])
        },
        "all_runs": {k: v for k, v in data.items() if v is not None},
    }
    (rdir / "speed_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # ── 4-Panel Publication Figure ──
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.6), dpi=180)
    fig.suptitle(
        "InfiX-V1 Single-NPU Training Speed Optimization on Ascend 950PR (126 GiB HBM, 754 GiB RAM)",
        fontsize=13, fontweight="bold", y=0.98,
    )

    # Panel A: Ablation Ladder (md 1.03B + mini 1.90B side highlight)
    ax = axes[0, 0]
    labels = [x["label"] for x in md_ladder]
    vals = [x["tok_per_s"] / 1000.0 for x in md_ladder]
    colors = ["#64748b", "#64748b", "#3b82f6", "#2563eb", "#0ea5e9", "#f59e0b", "#ef4444", "#b91c1c"][:len(vals)]
    xs = np.arange(len(vals))
    bars = ax.bar(xs, vals, color=colors, width=0.68, edgecolor="black", linewidth=0.5)
    for b, x in zip(bars, md_ladder):
        ax.text(
            b.get_x() + b.get_width() / 2, b.get_height() + 1.8,
            f"{b.get_height():.1f}k\n({x['speedup']:.2f}×)",
            ha="center", va="bottom", fontsize=7.5, fontweight="bold",
        )
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=7.2)
    ax.set_ylabel("Throughput (K tokens / s)")
    ax.set_ylim(0, max(vals) * 1.24)
    ax.set_title("A. md (1.03B) Speed Optimization Ladder")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Per-Step Time Breakdown (Baseline vs S3f)
    ax = axes[0, 1]
    b_t = base_prof["timing_ms"]
    # Measured from task-763 S3f breakdown (1246.6 ms = fwd 367.4, bwd 782.2, clip+opt 96.9)
    # Plus S2c BF16 estimated from step ratio (1403.4 ms)
    s3f_fwd, s3f_bwd, s3f_opt = 367.4, 782.2, 91.6 + 5.3
    cats = ["Baseline\n(S0, m4 g16)", "Fused BF16\n(S2, m8 g8)", "MXFP8-Full\n(S3f, m16 g4)"]
    fwd_arr = np.array([b_t["fwd_mean"], 523.8, s3f_fwd])
    bwd_arr = np.array([b_t["bwd_mean"], 1214.3, s3f_bwd])
    opt_arr = np.array([b_t["clip_mean"] + b_t["opt_mean"], 5.2 + 167.0, s3f_opt])
    xc = np.arange(len(cats))
    ax.bar(xc, fwd_arr, label="Forward", color="#3b82f6", width=0.52, edgecolor="black", linewidth=0.5)
    ax.bar(xc, bwd_arr, bottom=fwd_arr, label="Backward", color="#ef4444", width=0.52, edgecolor="black", linewidth=0.5)
    ax.bar(xc, opt_arr, bottom=fwd_arr + bwd_arr, label="Clip + Opt (Muon/AdamW)", color="#10b981", width=0.52, edgecolor="black", linewidth=0.5)
    totals = fwd_arr + bwd_arr + opt_arr
    for i, tot in enumerate(totals):
        ax.text(i, tot + 55, f"{tot:.0f} ms\n({131072/(tot/1000)/1000:.1f}k tok/s)", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylabel("Step Time (ms, 131,072 tok/step)")
    ax.set_ylim(0, max(totals) * 1.22)
    ax.set_title("B. Per-Step Latency Breakdown (131K tok/step)")
    ax.legend(loc="upper right", fontsize=8.2)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel C: HBM Saturation & Throughput Across md & mini
    ax = axes[1, 0]
    md_pts = [
        (data["s0_base"]["peak_hbm_gb"], data["s0_base"]["tok_per_s"]/1000, "md S0\nm4"),
        (data["s2c_final_m16"]["peak_hbm_gb"], data["s2c_final_m16"]["tok_per_s"]/1000, "md BF16\nm16"),
        (data["s3f_final_m16"]["peak_hbm_gb"], data["s3f_final_m16"]["tok_per_s"]/1000, "md MXFP8\nm16"),
        (data["md_m32_ga4"]["peak_hbm_gb"], data["md_m32_ga4"]["tok_per_s"]/1000, "md MXFP8\nm32 g4"),
        (data["md_m40_ga2"]["peak_hbm_gb"], data["md_m40_ga2"]["tok_per_s"]/1000, "md MXFP8\nm40"),
    ]
    mini_pts = [
        (data["mini_s0"]["peak_hbm_gb"], data["mini_s0"]["tok_per_s"]/1000, "mini S0\nm4"),
        (data["mini_s2c_bf16_m8"]["peak_hbm_gb"], data["mini_s2c_bf16_m8"]["tok_per_s"]/1000, "mini BF16\nm8"),
        (data["mini_m16_ga8"]["peak_hbm_gb"], data["mini_m16_ga8"]["tok_per_s"]/1000, "mini MXFP8\nm16 g8"),
        (data["mini_m24_ga4"]["peak_hbm_gb"], data["mini_m24_ga4"]["tok_per_s"]/1000, "mini MXFP8\nm24"),
        (data["mini_m32_ga2"]["peak_hbm_gb"], data["mini_m32_ga2"]["tok_per_s"]/1000, "mini MXFP8\nm32"),
    ]
    ax.plot([p[0] for p in md_pts], [p[1] for p in md_pts], "o-", color="#dc2626", lw=2, ms=7, label="md (1.03B)")
    ax.plot([p[0] for p in mini_pts], [p[1] for p in mini_pts], "s--", color="#2563eb", lw=2, ms=7, label="mini (1.90B)")
    for h, t, lbl in md_pts:
        dy = -11 if "m40" in lbl else 6
        ax.annotate(lbl, (h, t), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=6.8, color="#991b1b")
    for h, t, lbl in mini_pts:
        dy = -13 if "m16" in lbl else 6
        ax.annotate(lbl, (h, t), textcoords="offset points", xytext=(0, dy), ha="center", fontsize=6.8, color="#1e40af")
    ax.axvline(126.1, color="black", linestyle=":", lw=1.2, label="HBM Limit (126 GiB)")
    ax.set_xlabel("Peak Allocated HBM (GiB)")
    ax.set_ylabel("Throughput (K tokens / s)")
    ax.set_xlim(20, 134)
    ax.set_ylim(25, 122)
    ax.set_title("C. HBM Utilization vs Throughput (md & mini)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.35)

    # Panel D: Real 100-Step FineWeb-Edu Convergence Parity
    ax = axes[1, 1]
    if parity and parity.get("runs"):
        style_map = {
            "baseline_bf16": ("Baseline BF16 (S0)", "#475569", "-", "o"),
            "opt_bf16": ("Opt BF16 (S2c)", "#2563eb", "--", "s"),
            "opt_mxfp8_hidden": ("MXFP8-Hidden (S3e)", "#f59e0b", "-.", "^"),
            "opt_mxfp8_full": ("MXFP8-Full (S3f)", "#dc2626", ":", "D"),
        }
        for k, (lbl, col, ls, mk) in style_map.items():
            if k not in parity["runs"]:
                continue
            eh = parity["runs"][k]["eval_history"]
            xs_p = [e["tokens_seen"] / 1e6 for e in eh]
            ys_p = [e["val_loss"] for e in eh]
            tps = parity["runs"][k]["steady_tok_per_s"] / 1000.0
            ax.plot(xs_p, ys_p, linestyle=ls, marker=mk, color=col, lw=1.8, ms=5.5, label=f"{lbl}: {ys_p[-1]:.4f} ({tps:.1f}k/s)")
        ax.set_xlabel("Tokens Seen (Millions, real FineWeb-Edu)")
        ax.set_ylabel("Held-Out Validation Loss")
        ax.set_title("D. 100-Step FineWeb-Edu Convergence Parity (13.1M tok)")
        ax.legend(loc="upper right", fontsize=7.8)
        ax.grid(True, linestyle="--", alpha=0.35)
    else:
        ax.text(0.5, 0.5, "Parity data missing", ha="center", va="center", transform=ax.transAxes)

    plt.tight_layout(rect=[0, 0, 1, 0.945])
    out_png = fig_dir / "infix_v1_speed_optimization.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)

    print("=== SPEED SUMMARY ===")
    print(f"md (1.03B):   {md_base_tps:,.0f} -> {best_md_tps:,.0f} tok/s ({best_md_tps/md_base_tps:.2f}x)")
    print(f"mini (1.90B): {mini_base_tps:,.0f} -> {best_mini_tps:,.0f} tok/s ({best_mini_tps/mini_base_tps:.2f}x)")
    print("ETA Projections (md 1.03B):")
    for row in eta_table:
        print(f"  {row['milestone']:28s} | old={row['md_baseline_hours']:6.1f}h -> new={row['md_optimized_hours']:6.1f}h ({row['md_optimized_days']:4.1f}d) | 8x950PR={row['md_8x950pr_hours']:5.1f}h")
    print(f"Saved: {rdir / 'speed_summary.json'}, {out_png}")


if __name__ == "__main__":
    main()
