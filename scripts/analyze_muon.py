#!/usr/bin/env python3
"""5-way Iso-FLOPs comparison on md (1.03B):
  1. Static AdamW + Cosine
  2. Static AdamW + WSD
  3. InfiGrow 4-Stage + AdamW + WSD
  4. Static Muon + WSD
  5. InfiGrow 4-Stage + Muon + WSD (Full PACE)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _load_run(run_dir: Path) -> tuple[dict, list[dict], list[dict]]:
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    trains, evals = [], []
    with (run_dir / "metrics.jsonl").open("r", encoding="utf-8") as fp:
        for line in fp:
            rec = json.loads(line)
            if rec.get("type") == "train":
                trains.append(rec)
            elif rec.get("type") == "eval":
                evals.append(rec)
    return summary, trains, evals


def _build_wall_lookup(trains: list[dict]) -> dict[int, float]:
    out = {0: 0.0}
    cum = 0.0
    for r in trains:
        if "wall_train_s" in r:
            cum = float(r["wall_train_s"])
        else:
            cum += float(r["step_ms"]) / 1000.0
        out[int(r["step"])] = cum
    return out


def _interp_flops_to_loss(evals: list[dict], target_loss: float) -> float | None:
    pts = [(float(e["flops_act"]), float(e["val_loss"])) for e in evals if float(e["flops_act"]) > 0]
    for i in range(len(pts) - 1):
        c1, l1 = pts[i]
        c2, l2 = pts[i + 1]
        if l1 >= target_loss >= l2 and l1 != l2:
            frac = (l1 - target_loss) / (l1 - l2)
            log_c = np.log10(c1) + frac * (np.log10(c2) - np.log10(c1))
            return float(10.0 ** log_c)
    return None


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
    p.add_argument("--cosine-dir", type=str, default="/workspace/infix-v1-train/results_100m/runs/md")
    p.add_argument("--infigrow-dir", type=str, default="/workspace/infix-v1-train/results_infigrow")
    p.add_argument("--results-dir", type=str, default="/workspace/infix-v1-train/results_muon")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    ig_dir = Path(args.infigrow_dir)
    res_dir = Path(args.results_dir)
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    specs = [
        ("static_adamw_cosine", "Static AdamW\n+ Cosine", Path(args.cosine_dir), "#666666", "--", "o"),
        ("static_adamw_wsd", "Static AdamW\n+ WSD", ig_dir / "runs" / "md_static_wsd", "#1f77b4", "-.", "s"),
        ("infigrow_adamw_wsd", "InfiGrow\n+ AdamW + WSD", ig_dir / "runs" / "md_infigrow_wsd", "#ff7f0e", "-", "^"),
        ("static_muon_wsd", "Static Muon\n+ WSD", res_dir / "runs" / "md_static_muon_wsd", "#2ca02c", "--", "D"),
        ("infigrow_muon_wsd", "Full PACE\nInfiGrow+Muon+WSD", res_dir / "runs" / "md_infigrow_muon_wsd", "#d62728", "-", "P"),
    ]

    loaded = {}
    rows = {}
    for key, label, rdir, col, ls, mk in specs:
        s, tr, ev = _load_run(rdir)
        wt = _build_wall_lookup(tr)
        pts = [e for e in ev if int(e["step"]) > 0]
        loaded[key] = {
            "label": label,
            "short": label.replace("\n", " "),
            "summary": s,
            "trains": tr,
            "evals": ev,
            "wt": wt,
            "c": np.array([float(e["flops_act"]) for e in pts]),
            "w": np.array([float(e.get("wall_train_s", wt.get(int(e["step"]), 0.0))) / 60.0 for e in pts]),
            "l": np.array([float(e["val_loss"]) for e in pts]),
            "color": col,
            "ls": ls,
            "mk": mk,
        }
        wall_train_s = float(s.get("wall_train_seconds", wt[max(wt)]))
        rows[key] = {
            "name": label.replace("\n", " "),
            "optimizer": s["config"].get("optimizer", "adamw"),
            "steps": int(s["config"].get("total_steps", s["config"].get("max_steps"))),
            "tokens_seen": int(s["config"]["tokens_seen"]),
            "flops_act": float(s["flops_act"]),
            "final_val_loss": float(s["final_val_loss"]),
            "final_val_ppl": float(s["final_val_ppl"]),
            "peak_hbm_gb": float(s["peak_hbm_gb"]),
            "steady_tok_per_s": float(s["steady_tok_per_s"]),
            "moe_max_mean_final": float(s["moe_max_mean_final"]),
            "sink_abs_mean_final": float(s["sink_abs_mean_final"]),
            "wall_train_min": wall_train_s / 60.0,
            "wall_total_min": float(s["wall_seconds"]) / 60.0,
        }

    # Pairwise deltas and FLOPs savings vs baselines
    def _saving(cand_key: str, base_key: str) -> float | None:
        c_hit = _interp_flops_to_loss(loaded[cand_key]["evals"], rows[base_key]["final_val_loss"])
        if c_hit is None:
            return None
        return 100.0 * (1.0 - c_hit / rows[base_key]["flops_act"])

    summary_out = {
        "runs": rows,
        "deltas": {
            "muon_vs_adamw_static_wsd": rows["static_muon_wsd"]["final_val_loss"] - rows["static_adamw_wsd"]["final_val_loss"],
            "muon_vs_adamw_infigrow_wsd": rows["infigrow_muon_wsd"]["final_val_loss"] - rows["infigrow_adamw_wsd"]["final_val_loss"],
            "infigrow_vs_static_muon_wsd": rows["infigrow_muon_wsd"]["final_val_loss"] - rows["static_muon_wsd"]["final_val_loss"],
            "full_pace_vs_static_adamw_wsd": rows["infigrow_muon_wsd"]["final_val_loss"] - rows["static_adamw_wsd"]["final_val_loss"],
            "full_pace_vs_static_adamw_cosine": rows["infigrow_muon_wsd"]["final_val_loss"] - rows["static_adamw_cosine"]["final_val_loss"],
        },
        "flops_saving_pct": {
            "static_muon_wsd_vs_static_adamw_cosine": _saving("static_muon_wsd", "static_adamw_cosine"),
            "static_muon_wsd_vs_static_adamw_wsd": _saving("static_muon_wsd", "static_adamw_wsd"),
            "full_pace_vs_static_adamw_cosine": _saving("infigrow_muon_wsd", "static_adamw_cosine"),
            "full_pace_vs_static_adamw_wsd": _saving("infigrow_muon_wsd", "static_adamw_wsd"),
            "full_pace_vs_infigrow_adamw_wsd": _saving("infigrow_muon_wsd", "infigrow_adamw_wsd"),
            "full_pace_vs_static_muon_wsd": _saving("infigrow_muon_wsd", "static_muon_wsd"),
        },
        "infigrow_muon_growth_events": loaded["infigrow_muon_wsd"]["summary"].get("growth_events", []),
        "muon_optimizer_groups_static": loaded["static_muon_wsd"]["summary"].get("optimizer_groups", {}),
    }

    summary_path = res_dir / "muon_summary.json"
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
        "InfiX-V1 5-Way Iso-FLOPs Ablation: Cosine → WSD → InfiGrow → Muon → Full PACE (md 1.03B, Ascend 950PR)",
        fontsize=13.4,
        fontweight="bold",
        y=0.985,
    )

    # Panel A: Val Loss vs Cumulative Active FLOPs
    ax = axes[0, 0]
    for key, *_ in specs:
        d = loaded[key]
        ax.plot(
            d["c"], d["l"], linestyle=d["ls"], marker=d["mk"], markersize=3.8,
            linewidth=2.1 if key in ("infigrow_muon_wsd", "static_muon_wsd") else 1.7,
            color=d["color"],
            label=f"{d['short']} ({rows[key]['final_val_loss']:.4f})",
        )
    ax.set_xscale("log")
    ax.set_xlabel(r"Cumulative Active Compute FLOPs ($C_{\mathrm{act}}$)")
    ax.set_ylabel("Held-out FineWeb-Edu Val Loss")
    ax.set_title("A. Iso-FLOPs Compute Efficiency")
    ax.legend(fontsize=7.6, loc="upper right", frameon=True)

    # Panel B: Val Loss vs Wall-Clock Training Time
    ax = axes[0, 1]
    for key, *_ in specs:
        d = loaded[key]
        ax.plot(
            d["w"], d["l"], linestyle=d["ls"], marker=d["mk"], markersize=3.8,
            linewidth=2.1 if key in ("infigrow_muon_wsd", "static_muon_wsd") else 1.7,
            color=d["color"],
            label=f"{d['short']} ({rows[key]['wall_train_min']:.1f}m)",
        )
    ax.set_xlabel("Wall-Clock Training Time (minutes)")
    ax.set_ylabel("Held-out FineWeb-Edu Val Loss")
    ax.set_title("B. Wall-Clock Convergence Speed")
    ax.legend(fontsize=7.6, loc="upper right", frameon=True)

    # Panel C: Final Iso-FLOPs Val Loss & PPL Bar Comparison
    ax = axes[1, 0]
    keys_ord = [s[0] for s in specs]
    x_pos = np.arange(len(keys_ord))
    vals = [rows[k]["final_val_loss"] for k in keys_ord]
    ppls = [rows[k]["final_val_ppl"] for k in keys_ord]
    cols = [loaded[k]["color"] for k in keys_ord]
    bars = ax.bar(x_pos, vals, color=cols, alpha=0.88, edgecolor="black", linewidth=0.8, width=0.62)
    y_lo = min(vals) - 0.16
    y_hi = max(vals) + 0.14
    ax.set_ylim(max(0.0, y_lo), y_hi)
    for bar, v, ppl in zip(bars, vals, ppls):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0, v + 0.012,
            f"{v:.4f}\n(PPL {ppl:.1f})",
            ha="center", va="bottom", fontsize=7.9, fontweight="bold",
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels([loaded[k]["label"] for k in keys_ord], fontsize=8.0)
    ax.set_ylabel("Final Held-out Val Loss (Iso-FLOPs)")
    ax.set_title(r"C. Final Val Loss Breakdown ($C_{\mathrm{act}} \approx 7.945 \times 10^{16}$)")

    # Panel D: MoE Load Ratio & Attention Sink Dynamics (AdamW vs Muon)
    ax = axes[1, 1]
    ax2 = ax.twinx()
    ax2.grid(False)
    for key in ("static_adamw_wsd", "infigrow_adamw_wsd", "static_muon_wsd", "infigrow_muon_wsd"):
        d = loaded[key]
        tr = d["trains"]
        st = np.array([int(r["step"]) for r in tr])
        moe = _smooth(np.array([float(r["moe_max_mean"]) for r in tr]), win=25)
        sink = _smooth(np.array([float(r["sink_abs_mean"]) for r in tr]), win=25)
        ax.plot(st, moe, linestyle=d["ls"], color=d["color"], linewidth=1.6, label=f"{d['short']} MoE")
        ax2.plot(st, sink, ":", color=d["color"], linewidth=1.4, alpha=0.88)
    ax.set_xlabel("Training Step (lines = MoE max/mean, dotted = |sink| mean)")
    ax.set_ylabel("MoE Load Ratio (max / mean)")
    ax2.set_ylabel(r"Attention Sink $|\mathrm{softmax\_offset}|$ Mean")
    ax.set_title("D. Aux-Loss-Free MoE Balancing & Sink Dynamics")
    ax.legend(fontsize=7.3, loc="upper right", frameon=True)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path = fig_dir / "infix_v1_muon_pace_comparison.png"
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)

    print("=== InfiX-V1 5-Way Iso-FLOPs Comparison ===")
    for k in keys_ord:
        r = rows[k]
        print(
            f"  {r['name']:28s} | opt={r['optimizer']:5s} | tok={r['tokens_seen']/1e6:6.2f}M | "
            f"C_act={r['flops_act']:.4e} | val_loss={r['final_val_loss']:.5f} (ppl={r['final_val_ppl']:.2f}) | "
            f"wall={r['wall_train_min']:.2f}m | tps={r['steady_tok_per_s']:.0f} | hbm={r['peak_hbm_gb']:.2f}G | moe={r['moe_max_mean_final']:.2f}"
        )
    print("Deltas:", json.dumps(summary_out["deltas"], indent=2))
    print("FLOPs savings (%):", json.dumps(summary_out["flops_saving_pct"], indent=2))
    print(f"Saved: {summary_path}, {fig_path}")


if __name__ == "__main__":
    main()
