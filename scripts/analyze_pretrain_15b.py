#!/usr/bin/env python3
"""Analyze & plot 15.44B-token InfiX-V1 md (1.03B) single-NPU pretraining results."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import curve_fit


def power_law(D, E, B, beta):
    return E + B * np.power(D, -beta)


def fit_power_law(tokens: np.ndarray, losses: np.ndarray) -> dict | None:
    mask = (tokens >= 2e8) & np.isfinite(losses)
    if mask.sum() < 4:
        mask = (tokens > 0) & np.isfinite(losses)
    if mask.sum() < 3:
        return None
    D = tokens[mask] / 1e9
    L = losses[mask]
    try:
        popt, _ = curve_fit(
            power_law,
            D,
            L,
            p0=[max(0.0, float(L.min()) - 0.5), 2.0, 0.2],
            bounds=([0.0, 1e-4, 0.01], [float(L.min()), 1e4, 1.5]),
            maxfev=20000,
        )
        pred = power_law(D, *popt)
        ss_res = float(np.sum((L - pred) ** 2))
        ss_tot = float(np.sum((L - np.mean(L)) ** 2))
        r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
        rmse = float(np.sqrt(np.mean((L - pred) ** 2)))
        return {"E": float(popt[0]), "B": float(popt[1]), "beta": float(popt[2]), "R2": r2, "RMSE": rmse}
    except Exception:
        return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", default="/workspace/infix-v1-train/runs/pretrain_15b")
    p.add_argument("--out-dir", default="/workspace/infix-v1-train/results_pretrain_15b")
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    train_recs, eval_recs = [], []
    with (run_dir / "metrics.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if r.get("type") == "train":
                train_recs.append(r)
            elif r.get("type") == "eval":
                eval_recs.append(r)

    if not eval_recs:
        raise RuntimeError("No eval records found!")

    eval_tok = np.array([r["tokens_seen"] for r in eval_recs], dtype=np.float64)
    eval_comp = np.array([r["val_loss"] for r in eval_recs], dtype=np.float64)
    eval_web = np.array([r["val_web"] for r in eval_recs], dtype=np.float64)
    eval_know = np.array([r["val_knowledge"] for r in eval_recs], dtype=np.float64)
    eval_math = np.array([r["val_math"] for r in eval_recs], dtype=np.float64)

    fit_comp = fit_power_law(eval_tok, eval_comp)
    fit_web = fit_power_law(eval_tok, eval_web)

    summary = {
        "total_steps": int(train_recs[-1]["step"]) if train_recs else 0,
        "tokens_seen": int(eval_recs[-1]["tokens_seen"]),
        "final_eval": eval_recs[-1],
        "best_eval": min(eval_recs, key=lambda r: r["val_loss"]),
        "mean_tok_per_s_mxfp8": (
            float(np.mean([r["tok_per_s"] for r in train_recs if str(r.get("precision_mode", "")).startswith("mxfp8") and r["step"] > 64]))
            if any(str(r.get("precision_mode", "")).startswith("mxfp8") and r["step"] > 64 for r in train_recs)
            else 0.0
        ),
        "mean_tok_per_s_bf16": float(np.mean([r["tok_per_s"] for r in train_recs if r.get("precision_mode") == "bf16"])) if any(r.get("precision_mode") == "bf16" for r in train_recs) else 0.0,
        "peak_hbm_gb": float(max((r["peak_hbm_gb"] for r in train_recs), default=0.0)),
        "wall_train_hours": float(eval_recs[-1].get("wall_train_s", 0.0) / 3600.0),
        "power_law_composite_B": fit_comp,
        "power_law_web_B": fit_web,
        "num_evals": len(eval_recs),
        "eval_history": eval_recs,
    }
    (out_dir / "pretrain_15b_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Save filtered eval JSONL
    with (out_dir / "metrics_eval.jsonl").open("w", encoding="utf-8") as f:
        for r in eval_recs:
            f.write(json.dumps(r) + "\n")

    # Render samples.md
    samples_path = run_dir / "samples.jsonl"
    if samples_path.exists():
        lines = ["# InfiX-V1 md (1.03B) Pretraining Generation Samples\n"]
        by_step: dict[int, list[dict]] = {}
        for ln in samples_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            by_step.setdefault(int(r["step"]), []).append(r)
        for st in sorted(by_step):
            tok_b = by_step[st][0]["tokens_seen"] / 1e9
            lines.append(f"\n## Step {st:,} ({tok_b:.2f}B tokens)\n")
            for r in by_step[st]:
                lines.append(f"- **[{r['tag']}]** `{r['prompt']}`\n  > {r['completion'].strip().replace(chr(10), ' ')}\n")
        (out_dir / "samples.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 4-panel figure
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=160)
    tok_b_tr = np.array([r["tokens_seen"] / 1e9 for r in train_recs])
    tr_loss = np.array([r["train_loss"] for r in train_recs])
    tr_tps = np.array([r["tok_per_s"] / 1e3 for r in train_recs])
    tr_moe = np.array([r["moe_max_mean"] for r in train_recs])
    tr_lr = np.array([r["lr"] for r in train_recs])
    tok_b_ev = eval_tok / 1e9

    ax = axes[0, 0]
    if len(tok_b_ev) > 1:
        ax.plot(tok_b_ev[1:], eval_comp[1:], "o-", color="#111827", lw=2, ms=3, label="Composite")
        ax.plot(tok_b_ev[1:], eval_web[1:], "-", color="#2563eb", lw=1.4, label="FineWeb-Edu (55%)")
        ax.plot(tok_b_ev[1:], eval_know[1:], "-", color="#059669", lw=1.4, label="Wikipedia-EN (23%)")
        ax.plot(tok_b_ev[1:], eval_math[1:], "-", color="#d97706", lw=1.4, label="FineMath-4+ (22%)")
    ax.set_title("Validation Loss by Domain (Pure BF16 Eval)")
    ax.set_xlabel("Tokens Seen (B)")
    ax.set_ylabel("Validation Loss")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    if len(tok_b_tr) > 0:
        ax.plot(tok_b_tr, tr_loss, alpha=0.35, color="#6366f1", lw=0.8, label="Train Loss")
    if len(tok_b_ev) > 1:
        ax.plot(tok_b_ev[1:], eval_comp[1:], "o-", color="#111827", lw=1.8, ms=3, label="Val Composite")
    if fit_comp and len(tok_b_ev) > 2:
        grid = np.linspace(max(0.2, float(tok_b_ev[1])), float(tok_b_ev[-1]), 200)
        ax.plot(grid, power_law(grid, fit_comp["E"], fit_comp["B"], fit_comp["beta"]), "--", color="#dc2626", lw=1.5,
                label=f"Fit: {fit_comp['E']:.2f}+{fit_comp['B']:.2f}D^-{fit_comp['beta']:.3f} (R²={fit_comp['R2']:.4f})")
    ax.set_xscale("log")
    ax.set_title("Scaling Trajectory (Log-Token Scale)")
    ax.set_xlabel("Tokens Seen (B, log)")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.plot(tok_b_tr, tr_tps, color="#0ea5e9", lw=1.2, label="Throughput (ktok/s)")
    ax.set_ylabel("Throughput (k tok/s)", color="#0ea5e9")
    ax2 = ax.twinx()
    ax2.plot(tok_b_tr, tr_lr * 1e4, color="#f43f5e", lw=1.2, ls="--", label="LR (×1e-4)")
    ax2.set_ylabel("LR (×1e-4)", color="#f43f5e")
    ax.set_title("Throughput & WSD LR Schedule")
    ax.set_xlabel("Tokens Seen (B)")
    ax.grid(alpha=0.3)

    ax = axes[1, 1]
    ax.plot(tok_b_tr, tr_moe, color="#10b981", lw=1.2, label="MoE max/mean load")
    ax.axhline(1.0, color="#6b7280", ls=":", lw=1)
    ax.set_title("Aux-Loss-Free MoE Load Balancing")
    ax.set_xlabel("Tokens Seen (B)")
    ax.set_ylabel("max / mean expert load")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle(f"InfiX-V1 md (1.03B) Single-NPU Ascend 950PR Pretraining — {summary['tokens_seen']/1e9:.2f}B Tokens", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(fig_dir / "infix_v1_pretrain_15b.png", dpi=160)
    plt.close(fig)
    print(f"Saved summary + figure to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
