#!/usr/bin/env python3
"""Compare Static Cosine vs Static WSD vs InfiGrow 4-stage + WSD on Ascend 950PR."""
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
    p.add_argument("--baseline-cosine-dir", type=str, default="/workspace/infix-v1-train/results_100m/runs/md")
    p.add_argument("--results-dir", type=str, default="/workspace/infix-v1-train/results_infigrow")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    res_dir = Path(args.results_dir)
    fig_dir = res_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    s_cos, tr_cos, ev_cos = _load_run(Path(args.baseline_cosine_dir))
    s_wsd, tr_wsd, ev_wsd = _load_run(res_dir / "runs" / "md_static_wsd")
    s_ig, tr_ig, ev_ig = _load_run(res_dir / "runs" / "md_infigrow_wsd")

    wt_cos = _build_wall_lookup(tr_cos)
    wt_wsd = _build_wall_lookup(tr_wsd)
    wt_ig = _build_wall_lookup(tr_ig)

    def _ev_points(evals, wt_map):
        pts = [e for e in evals if int(e["step"]) > 0]
        c = np.array([float(e["flops_act"]) for e in pts])
        w = np.array([float(e.get("wall_train_s", wt_map.get(int(e["step"]), 0.0))) / 60.0 for e in pts])
        l = np.array([float(e["val_loss"]) for e in pts])
        st = np.array([int(e["step"]) for e in pts])
        return c, w, l, st

    c_cos, w_cos, l_cos, st_cos = _ev_points(ev_cos, wt_cos)
    c_wsd, w_wsd, l_wsd, st_wsd = _ev_points(ev_wsd, wt_wsd)
    c_ig, w_ig, l_ig, st_ig = _ev_points(ev_ig, wt_ig)

    iso_tok_ev = [e for e in ev_ig if e.get("tag") == "iso_tok"]
    ig_loss_at_iso_tok = float(iso_tok_ev[-1]["val_loss"]) if iso_tok_ev else None

    c_match_cos = _interp_flops_to_loss(ev_ig, float(s_cos["final_val_loss"]))
    c_match_wsd = _interp_flops_to_loss(ev_ig, float(s_wsd["final_val_loss"]))

    def _row(name: str, s: dict, wt_map: dict) -> dict:
        wall_train_s = float(s.get("wall_train_seconds", wt_map[max(wt_map)]))
        return {
            "name": name,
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

    comparison = {
        "static_cosine": _row("Static md + Cosine", s_cos, wt_cos),
        "static_wsd": _row("Static md + WSD", s_wsd, wt_wsd),
        "infigrow_wsd": _row("InfiGrow 4-Stage + WSD", s_ig, wt_ig),
        "infigrow_val_loss_at_100m_iso_tok": ig_loss_at_iso_tok,
        "infigrow_flops_to_match_static_cosine": c_match_cos,
        "infigrow_flops_to_match_static_wsd": c_match_wsd,
        "flops_saving_vs_static_cosine_pct": (
            100.0 * (1.0 - c_match_cos / float(s_cos["flops_act"])) if c_match_cos else None
        ),
        "flops_saving_vs_static_wsd_pct": (
            100.0 * (1.0 - c_match_wsd / float(s_wsd["flops_act"])) if c_match_wsd else None
        ),
        "delta_infigrow_minus_static_wsd": float(s_ig["final_val_loss"]) - float(s_wsd["final_val_loss"]),
        "delta_infigrow_minus_static_cosine": float(s_ig["final_val_loss"]) - float(s_cos["final_val_loss"]),
        "delta_static_wsd_minus_static_cosine": float(s_wsd["final_val_loss"]) - float(s_cos["final_val_loss"]),
        "growth_events": s_ig.get("growth_events", []),
    }

    summary_path = res_dir / "infigrow_summary.json"
    summary_path.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.2), dpi=160)
    fig.suptitle(
        "InfiX-V1 PACE (InfiGrow + WSD) vs Static From-Scratch — md 1.03B Iso-FLOPs (Ascend 950PR)",
        fontsize=13.6,
        fontweight="bold",
        y=0.985,
    )

    col_cos, col_wsd, col_ig = "#555555", "#1f77b4", "#d62728"

    # Panel A: Val Loss vs Cumulative Active Compute FLOPs
    ax = axes[0, 0]
    ax.plot(c_cos, l_cos, "--o", color=col_cos, markersize=4, linewidth=1.8, label=f"Static Cosine ({s_cos['final_val_loss']:.4f})")
    ax.plot(c_wsd, l_wsd, "-s", color=col_wsd, markersize=4, linewidth=2.0, label=f"Static WSD ({s_wsd['final_val_loss']:.4f})")
    ax.plot(c_ig, l_ig, "-^", color=col_ig, markersize=4.5, linewidth=2.2, label=f"InfiGrow + WSD ({s_ig['final_val_loss']:.4f})")
    top_y = float(max(l_cos.max(), l_wsd.max(), l_ig.max()))
    for ev in s_ig.get("growth_events", []):
        gc = float(ev["cum_flops_act"])
        ax.axvline(gc, color=col_ig, linestyle=":", linewidth=1.1, alpha=0.65)
        ax.text(
            gc, top_y * 0.99,
            f"G{ev['growth_idx']}", color=col_ig, fontsize=8.0, ha="center", va="top",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.85, edgecolor="none"),
        )
    ax.set_xscale("log")
    ax.set_xlabel(r"Cumulative Active Compute FLOPs ($C_{\mathrm{act}}$)")
    ax.set_ylabel("Held-out FineWeb-Edu Val Loss")
    ax.set_title("A. Iso-FLOPs Compute Efficiency")
    ax.legend(fontsize=8.2, loc="upper right", frameon=True)

    # Panel B: Val Loss vs Wall-Clock Training Time
    ax = axes[0, 1]
    ax.plot(w_cos, l_cos, "--o", color=col_cos, markersize=4, linewidth=1.8, label=f"Static Cosine ({wt_cos[max(wt_cos)]/60:.1f}m)")
    ax.plot(w_wsd, l_wsd, "-s", color=col_wsd, markersize=4, linewidth=2.0, label=f"Static WSD ({s_wsd['wall_train_seconds']/60:.1f}m)")
    ax.plot(w_ig, l_ig, "-^", color=col_ig, markersize=4.5, linewidth=2.2, label=f"InfiGrow + WSD ({s_ig['wall_train_seconds']/60:.1f}m)")
    ax.set_xlabel("Wall-Clock Training Time (minutes)")
    ax.set_ylabel("Held-out FineWeb-Edu Val Loss")
    ax.set_title("B. Wall-Clock Convergence Speed")
    ax.legend(fontsize=8.2, loc="upper right", frameon=True)

    # Panel C: Growth Transition Continuity & Re-Warmup Recovery
    ax = axes[1, 0]
    ax.plot(st_ig, l_ig, "-o", color=col_ig, markersize=4.5, linewidth=2.0, label="InfiGrow + WSD evals")
    ax.plot(st_wsd, l_wsd, "--", color=col_wsd, linewidth=1.4, alpha=0.75, label="Static WSD (same step axis)")
    labels_g = {1: "G1: top_k 2->4", 2: "G2: E 32->64\n(hot+noise)", 3: "G3: 6L->10L\n(stack)"}
    for ev in s_ig.get("growth_events", []):
        gs = int(ev["step"])
        ax.axvline(gs, color="#444444", linestyle=":", linewidth=1.2, alpha=0.8)
        ax.scatter([gs], [ev["post_val_loss"]], color="gold", edgecolor="black", s=70, zorder=6)
        ax.annotate(
            f"{labels_g[ev['growth_idx']]}\nd={ev['delta_val_loss']:+.3f}",
            (gs, ev["post_val_loss"]),
            textcoords="offset points",
            xytext=(8, 18 if ev["growth_idx"] != 2 else 36),
            fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.9, edgecolor="#cccccc"),
        )
    ax.set_xlabel("Training Step")
    ax.set_ylabel("Held-out FineWeb-Edu Val Loss")
    ax.set_title("C. InfiGrow Transition Continuity & Recovery")
    ax.legend(fontsize=8.0, loc="upper right", frameon=True)

    # Panel D: MoE Load Balance & Attention Sink Dynamics
    ax = axes[1, 1]
    ax2 = ax.twinx()
    ax2.grid(False)
    for name, tr, col, ls in (
        ("Cosine", tr_cos, col_cos, "--"),
        ("WSD", tr_wsd, col_wsd, "-."),
        ("InfiGrow+WSD", tr_ig, col_ig, "-"),
    ):
        st = np.array([int(r["step"]) for r in tr])
        moe = _smooth(np.array([float(r["moe_max_mean"]) for r in tr]), win=25)
        sink = _smooth(np.array([float(r["sink_abs_mean"]) for r in tr]), win=25)
        ax.plot(st, moe, ls, color=col, linewidth=1.7, label=f"{name} MoE")
        ax2.plot(st, sink, ":", color=col, linewidth=1.5, alpha=0.9)
    for ev in s_ig.get("growth_events", []):
        ax.axvline(int(ev["step"]), color=col_ig, linestyle=":", linewidth=0.9, alpha=0.45)
    ax.set_xlabel("Training Step (lines = MoE max/mean, dotted = |sink| mean)")
    ax.set_ylabel("MoE Load Ratio (max / mean)")
    ax2.set_ylabel(r"Attention Sink $|\mathrm{softmax\_offset}|$ Mean")
    ax.set_title("D. Aux-Loss-Free MoE Balancing & Sink Dynamics")
    ax.legend(fontsize=8.0, loc="upper right", frameon=True)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path = fig_dir / "infix_v1_infigrow_comparison.png"
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)

    print("=== InfiX-V1 3-Way Comparison Summary ===")
    for k in ("static_cosine", "static_wsd", "infigrow_wsd"):
        r = comparison[k]
        print(
            f"  {r['name']:24s} | steps={r['steps']:4d} | tok={r['tokens_seen']/1e6:6.2f}M | "
            f"C_act={r['flops_act']:.4e} | val_loss={r['final_val_loss']:.5f} (ppl={r['final_val_ppl']:.2f}) | "
            f"wall={r['wall_train_min']:.2f}m | hbm={r['peak_hbm_gb']:.2f}G | moe={r['moe_max_mean_final']:.2f}"
        )
    print(f"Delta InfiGrow - Static WSD   : {comparison['delta_infigrow_minus_static_wsd']:+.5f}")
    print(f"Delta InfiGrow - Static Cosine: {comparison['delta_infigrow_minus_static_cosine']:+.5f}")
    print(f"Delta Static WSD - Cosine     : {comparison['delta_static_wsd_minus_static_cosine']:+.5f}")
    if c_match_wsd is not None:
        print(f"FLOPs saving vs Static WSD    : {comparison['flops_saving_vs_static_wsd_pct']:+.2f}%")
    if c_match_cos is not None:
        print(f"FLOPs saving vs Static Cosine : {comparison['flops_saving_vs_static_cosine_pct']:+.2f}%")
    for ev in comparison["growth_events"]:
        print(
            f"  G{ev['growth_idx']} ({ev['op']}) step={ev['step']}: "
            f"{ev['pre_val_loss']:.5f} -> {ev['post_val_loss']:.5f} (delta={ev['delta_val_loss']:+.5f}, wall={ev['growth_wall_s']:.2f}s)"
        )
    print(f"Saved: {summary_path}, {fig_path}")


if __name__ == "__main__":
    main()

