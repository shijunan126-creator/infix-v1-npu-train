#!/usr/bin/env python3
"""Aggregate and plot Iso-FLOPs & Iso-Wall-Clock architecture ablation results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_arm(arm_dir: Path) -> tuple[dict, list[dict]]:
    summary = json.loads((arm_dir / "summary.json").read_text(encoding="utf-8"))
    rows = []
    mp = arm_dir / "metrics.jsonl"
    if mp.exists():
        for line in mp.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return summary, rows


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs-root", type=str, required=True)
    p.add_argument("--out-fig", type=str, default="")
    p.add_argument("--out-md", type=str, default="")
    args = p.parse_args()

    root = Path(args.runs_root)
    arms: list[tuple[dict, list[dict]]] = []
    for d in sorted(root.iterdir()):
        if d.is_dir() and (d / "summary.json").exists():
            arms.append(load_arm(d))

    if not arms:
        raise SystemExit(f"No completed summary.json files found under {root}")

    # Find baseline for delta calculation
    base = next((s for s, _ in arms if "baseline" in s["arm_name"]), arms[0][0])
    base_loss = float(base["final_eval"]["val_loss"])
    base_wall = float(base["wall_total_s"])
    base_web = float(base["final_eval"]["val_web"])
    base_know = float(base["final_eval"]["val_knowledge"])
    base_math = float(base["final_eval"]["val_math"])

    arms_sorted = sorted(arms, key=lambda x: float(x[0]["final_eval"]["val_loss"]))

    lines = [
        "| Arm | Total / Act (M) | Tokens (M) | FLOPs/Base | Wall (h) | Tok/s | HBM (G) | Web | Know | Math | Comp Loss | ΔLoss | PPL |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s, _ in arms_sorted:
        fe = s["final_eval"]
        pf = s["param_stats_final"]
        dl = float(fe["val_loss"]) - base_loss
        lines.append(
            f"| `{s['arm_name']}` | {pf['total_params']/1e6:.0f} / {pf['active_non_embed']/1e6:.1f} | "
            f"{s['tokens_seen']/1e6:.1f} | {s['flop_ratio_to_target']:.4f} | {s['wall_total_s']/3600:.2f} | "
            f"{s['avg_tok_per_s']:,.0f} | {s['peak_hbm_gb']:.1f} | "
            f"{fe['val_web']:.4f} | {fe['val_knowledge']:.4f} | {fe['val_math']:.4f} | "
            f"**{fe['val_loss']:.5f}** | {dl:+.5f} | {fe['val_ppl']:.2f} |"
        )
    table_md = "\n".join(lines)
    print(table_md)

    if args.out_md:
        Path(args.out_md).write_text(table_md + "\n", encoding="utf-8")

    if args.out_fig:
        fig_path = Path(args.out_fig)
        fig_path.parent.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        ax0, ax1, ax2, ax3 = axes.ravel()
        colors = plt.cm.tab10.colors

        # 1. Val Loss vs Active FLOPs
        for i, (s, rows) in enumerate(arms_sorted):
            evs = [r for r in rows if r.get("type") == "eval" and r.get("step", 0) > 0]
            xs = [r["active_flops"] / 1e17 for r in evs]
            ys = [r["val_loss"] for r in evs]
            ax0.plot(xs, ys, marker="o", markersize=3, linewidth=1.8, color=colors[i % 10], label=s["arm_name"])
        ax0.set_title("Iso-FLOPs Convergence (Composite Val Loss)")
        ax0.set_xlabel("Active FLOPs (x1e17)")
        ax0.set_ylabel("Pure BF16 Composite Val Loss")
        ax0.grid(alpha=0.3)
        ax0.legend(fontsize=8)

        # 2. Val Loss vs Wall-Clock Hours
        for i, (s, rows) in enumerate(arms_sorted):
            evs = [r for r in rows if r.get("type") == "eval" and r.get("step", 0) > 0]
            xs = [r["wall_train_s"] / 3600.0 for r in evs]
            ys = [r["val_loss"] for r in evs]
            ax1.plot(xs, ys, marker="o", markersize=3, linewidth=1.8, color=colors[i % 10], label=s["arm_name"])
        ax1.set_title("Iso-Wall-Clock Convergence (1x Die Hours)")
        ax1.set_xlabel("Training Wall-Clock (hours)")
        ax1.set_ylabel("Pure BF16 Composite Val Loss")
        ax1.grid(alpha=0.3)

        # 3. Per-Domain Delta vs Baseline
        labels = [s["arm_name"] for s, _ in arms_sorted]
        x = range(len(labels))
        w = 0.25
        dw = [float(s["final_eval"]["val_web"]) - base_web for s, _ in arms_sorted]
        dk = [float(s["final_eval"]["val_knowledge"]) - base_know for s, _ in arms_sorted]
        dm = [float(s["final_eval"]["val_math"]) - base_math for s, _ in arms_sorted]
        ax2.bar([k - w for k in x], dw, width=w, label="Web")
        ax2.bar(x, dk, width=w, label="Knowledge")
        ax2.bar([k + w for k in x], dm, width=w, label="Math")
        ax2.axhline(0.0, color="black", linewidth=0.8)
        ax2.set_xticks(list(x))
        ax2.set_xticklabels(labels, rotation=25, ha="right", fontsize=8)
        ax2.set_title("Final ΔLoss vs Baseline (lower is better)")
        ax2.set_ylabel("Δ Pure BF16 Loss")
        ax2.grid(axis="y", alpha=0.3)
        ax2.legend(fontsize=8)

        # 4. Efficiency Pareto Frontier (Final Loss vs Total Wall Hours)
        for i, (s, _) in enumerate(arms_sorted):
            wx = s["wall_total_s"] / 3600.0
            ly = float(s["final_eval"]["val_loss"])
            ax3.scatter([wx], [ly], s=80, color=colors[i % 10], zorder=3)
            ax3.annotate(s["arm_name"], (wx, ly), textcoords="offset points", xytext=(5, 4), fontsize=8)
        ax3.axvline(base_wall / 3600.0, color="gray", linestyle="--", linewidth=0.9)
        ax3.axhline(base_loss, color="gray", linestyle="--", linewidth=0.9)
        ax3.set_title("Efficiency Frontier (Final Loss vs Die-Hours)")
        ax3.set_xlabel("Total Die-Hours (dual-die card-hours = x0.5)")
        ax3.set_ylabel("Final Pure BF16 Composite Val Loss")
        ax3.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(fig_path, dpi=150)
        print(f"Saved figure to {fig_path}")


if __name__ == "__main__":
    main()
