#!/usr/bin/env python3
"""3-way ablation analyzer for Complete PACE:
  1. Static Mix     (InfiGrow + Muon + WSD, constant domain mix, fixed ga=8)
  2. InfiCoScale    (InfiGrow + Muon + WSD, staged curriculum, fixed ga=8)
  3. Full BS-Ramp   (InfiGrow + Muon + WSD, InfiCoScale + dynamic ga 2->4->4->8->16)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load(run_dir: Path) -> tuple[dict, list[dict], list[dict]]:
    s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    tr, ev = [], []
    with (run_dir / "metrics.jsonl").open("r", encoding="utf-8") as fp:
        for line in fp:
            rec = json.loads(line)
            if rec.get("type") == "train":
                tr.append(rec)
            elif rec.get("type") == "eval":
                ev.append(rec)
    return s, tr, ev


def _smooth(arr: np.ndarray, win: int = 25) -> np.ndarray:
    if len(arr) <= 2 or win <= 1:
        return arr
    win = min(win, len(arr))
    pad_l = win // 2
    pad_r = win - 1 - pad_l
    kernel = np.ones(win) / win
    return np.convolve(np.pad(arr, (pad_l, pad_r), mode="edge"), kernel, mode="valid")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", type=str, default="/workspace/infix-v1-train/results_pace_full")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    res_dir = Path(args.results_dir)
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("static_mix",  "Static Mix\n(fixed ga=8)",         "md_pace_static_mix",  "#1f77b4", "--", "s"),
        ("inficoscale", "InfiCoScale\n(fixed ga=8)",        "md_pace_inficoscale", "#ff7f0e", "-.", "^"),
        ("full_bsramp", "InfiCoScale + BS-Ramp\n(ga 2→16)", "md_pace_full_bsramp", "#d62728", "-",  "o"),
    ]

    loaded, rows = {}, {}
    for key, label, dirname, col, ls, mk in specs:
        s, tr, ev = _load(res_dir / "runs" / dirname)
        pts = [e for e in ev if int(e["tokens_seen"]) > 0]
        loaded[key] = {
            "label": label,
            "short": label.replace("\n", " "),
            "summary": s,
            "trains": tr,
            "evals": ev,
            "tok": np.array([float(e["tokens_seen"]) / 1e6 for e in pts]),
            "c": np.array([float(e["flops_act"]) for e in pts]),
            "comp": np.array([float(e["val_loss"]) for e in pts]),
            "web": np.array([float(e["val_web"]) for e in pts]),
            "know": np.array([float(e["val_knowledge"]) for e in pts]),
            "math": np.array([float(e["val_math"]) for e in pts]),
            "color": col,
            "ls": ls,
            "mk": mk,
        }
        rows[key] = {
            "name": label.replace("\n", " "),
            "steps": int(s["config"]["total_steps"]),
            "tokens_seen": int(s["config"]["tokens_seen"]),
            "tokens_by_domain": s["config"]["tokens_by_domain"],
            "domain_shares": s["config"]["domain_shares"],
            "flops_act": float(s["flops_act"]),
            "val_web": float(s["final_val_web"]),
            "val_knowledge": float(s["final_val_knowledge"]),
            "val_math": float(s["final_val_math"]),
            "val_composite": float(s["final_val_loss"]),
            "val_composite_ppl": float(s["final_val_ppl"]),
            "peak_hbm_gb": float(s["peak_hbm_gb"]),
            "steady_tok_per_s": float(s["steady_tok_per_s"]),
            "moe_max_mean_final": float(s["moe_max_mean_final"]),
            "sink_abs_mean_final": float(s["sink_abs_mean_final"]),
            "wall_train_min": float(s["wall_train_seconds"]) / 60.0,
        }

    summary_out = {
        "runs": rows,
        "deltas_composite": {
            "inficoscale_minus_static_mix": rows["inficoscale"]["val_composite"] - rows["static_mix"]["val_composite"],
            "bsramp_minus_inficoscale": rows["full_bsramp"]["val_composite"] - rows["inficoscale"]["val_composite"],
            "bsramp_minus_static_mix": rows["full_bsramp"]["val_composite"] - rows["static_mix"]["val_composite"],
        },
        "deltas_by_domain_inficoscale_vs_static": {
            d: rows["inficoscale"][f"val_{d}"] - rows["static_mix"][f"val_{d}"]
            for d in ("web", "knowledge", "math")
        },
        "deltas_by_domain_bsramp_vs_static": {
            d: rows["full_bsramp"][f"val_{d}"] - rows["static_mix"][f"val_{d}"]
            for d in ("web", "knowledge", "math")
        },
        "growth_events": {
            k: loaded[k]["summary"].get("growth_events", []) for k in ("static_mix", "inficoscale", "full_bsramp")
        },
    }

    summary_path = res_dir / "pace_full_summary.json"
    summary_path.write_text(json.dumps(summary_out, indent=2) + "\n", encoding="utf-8")

    # ── 4-Panel Figure ──
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })
    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.6), dpi=160)
    fig.suptitle(
        "InfiX-V1 Complete PACE: InfiCoScale + Dynamic Batch Size Ramp-up (md 1.03B, Muon+InfiGrow+WSD, Ascend 950PR)",
        fontsize=13.2,
        fontweight="bold",
        y=0.985,
    )

    # Panel A: Composite Val Loss vs Active FLOPs
    ax = axes[0, 0]
    for key, *_ in specs:
        d = loaded[key]
        ax.plot(
            d["c"], d["comp"], linestyle=d["ls"], marker=d["mk"], markersize=4.0,
            linewidth=2.0 if key == "full_bsramp" else 1.8, color=d["color"],
            label=f"{d['short']} ({rows[key]['val_composite']:.4f})",
        )
    top_y = max(loaded[k]["comp"].max() for k in loaded)
    for ev in loaded["inficoscale"]["summary"].get("growth_events", []):
        gc = float(ev["cum_flops_act"])
        ax.axvline(gc, color="#555555", linestyle=":", linewidth=1.0, alpha=0.6)
        ax.text(gc, top_y * 0.99, f"G{ev['growth_idx']}", fontsize=7.8, ha="center", va="top", color="#333333")
    ax.set_xscale("log")
    ax.set_xlabel(r"Cumulative Active Compute FLOPs ($C_{\mathrm{act}}$)")
    ax.set_ylabel("3-Domain Composite Val Loss")
    ax.set_title("A. Composite Loss vs Compute (Iso-FLOPs)")
    ax.legend(fontsize=8.0, loc="upper right", frameon=True)

    # Panel B: Final Per-Domain Val Loss Grouped Bars
    ax = axes[0, 1]
    doms = [("val_web", "Web\n(FineWeb-Edu)"), ("val_knowledge", "Knowledge\n(Wikipedia)"), ("val_math", "Math\n(FineMath-4+)"), ("val_composite", "Composite\n(Mean)")]
    x = np.arange(len(doms))
    w = 0.25
    for idx, (key, *_) in enumerate(specs):
        vals = [rows[key][dk] for dk, _ in doms]
        bars = ax.bar(x + (idx - 1) * w, vals, width=w, color=loaded[key]["color"], alpha=0.88, edgecolor="black", linewidth=0.7, label=loaded[key]["short"])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2.0, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=6.6, rotation=90)
    all_v = [rows[k][dk] for k in rows for dk, _ in doms]
    ax.set_ylim(max(0.0, min(all_v) - 0.25), max(all_v) + 0.35)
    ax.set_xticks(x)
    ax.set_xticklabels([dl for _, dl in doms], fontsize=8.8)
    ax.set_ylabel("Final Held-out Val Loss")
    ax.set_title("B. Final Per-Domain Validation Loss Breakdown")
    ax.legend(fontsize=7.6, loc="upper right", frameon=True)

    # Panel C: Per-Domain Trajectories (InfiCoScale vs Static Mix)
    ax = axes[1, 0]
    d_col = {"web": "#1f77b4", "know": "#2ca02c", "math": "#d62728"}
    d_lbl = {"web": "Web", "know": "Knowledge", "math": "Math"}
    for dk in ("web", "know", "math"):
        ax.plot(loaded["static_mix"]["tok"], loaded["static_mix"][dk], "--", color=d_col[dk], linewidth=1.4, alpha=0.72, label=f"{d_lbl[dk]} (Static)")
        ax.plot(loaded["full_bsramp"]["tok"], loaded["full_bsramp"][dk], "-", color=d_col[dk], linewidth=2.0, label=f"{d_lbl[dk]} (Full BS-Ramp)")
    for b_tok, b_lbl in ((15.73, "G1"), (28.31, "G2"), (44.04, "G3"), (100.66, "Anneal")):
        ax.axvline(b_tok, color="#666666", linestyle=":", linewidth=1.0, alpha=0.55)
        ax.text(b_tok, ax.get_ylim()[1] * 0.99, b_lbl, fontsize=7.0, ha="center", va="top")
    ax.set_xlabel("Tokens Seen (Millions)")
    ax.set_ylabel("Held-out Domain Val Loss")
    ax.set_title("C. Per-Domain Convergence: Static Mix vs Full PACE")
    ax.legend(fontsize=7.4, ncol=2, loc="upper right", frameon=True)

    # Panel D: Dynamic Batch Size & MoE Load Ratio vs Tokens Seen
    ax = axes[1, 1]
    ax2 = ax.twinx()
    ax2.grid(False)
    for key, *_ in specs:
        tr = loaded[key]["trains"]
        tok = np.array([float(r["tokens_seen"]) / 1e6 for r in tr])
        moe = _smooth(np.array([float(r["moe_max_mean"]) for r in tr]), win=25)
        tps_step = np.array([float(r["tokens_per_step"]) / 1024.0 for r in tr])
        ax.plot(tok, moe, linestyle=loaded[key]["ls"], color=loaded[key]["color"], linewidth=1.6, label=f"{loaded[key]['short']} MoE")
        if key == "full_bsramp":
            ax2.step(tok, tps_step, where="post", color="#333333", linestyle="-", linewidth=1.6, alpha=0.75, label="Batch Size (BS-Ramp)")
        elif key == "static_mix":
            ax2.step(tok, tps_step, where="post", color="#777777", linestyle=":", linewidth=1.2, alpha=0.65, label="Fixed 64K tok/step")
    ax.set_xlabel("Tokens Seen (Millions)")
    ax.set_ylabel("MoE Load Ratio (max / mean)")
    ax2.set_ylabel("Global Batch Size (K tokens / step)")
    ax.set_title("D. Dynamic Batch Size Ramp-up & MoE Balance")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.4, loc="upper right", frameon=True)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path = fig_dir / "infix_v1_pace_inficoscale_bsramp.png"
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)

    print("=== InfiX-V1 Complete PACE 3-Way Summary ===")
    for key, *_ in specs:
        r = rows[key]
        print(
            f"  {r['name']:30s} | steps={r['steps']:4d} | C_act={r['flops_act']:.4e} | "
            f"web={r['val_web']:.4f} know={r['val_knowledge']:.4f} math={r['val_math']:.4f} | "
            f"comp={r['val_composite']:.5f} (ppl={r['val_composite_ppl']:.2f}) | wall={r['wall_train_min']:.2f}m | moe={r['moe_max_mean_final']:.2f}"
        )
    print("Composite deltas:", json.dumps(summary_out["deltas_composite"], indent=2))
    print("InfiCoScale vs Static by domain:", json.dumps(summary_out["deltas_by_domain_inficoscale_vs_static"], indent=2))
    print("BS-Ramp vs Static by domain:", json.dumps(summary_out["deltas_by_domain_bsramp_vs_static"], indent=2))
    print(f"Saved: {summary_path}, {fig_path}")


if __name__ == "__main__":
    main()
