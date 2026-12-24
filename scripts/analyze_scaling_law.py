#!/usr/bin/env python3
"""Analyze InfiX-V1 5-model scaling law runs and generate 4-panel figure."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

PRESET_ORDER = ["xs", "sm", "s10", "md", "mini"]
COLORS = {
    "xs": "#1f77b4",
    "sm": "#ff7f0e",
    "s10": "#2ca02c",
    "md": "#9467bd",
    "mini": "#d62728",
}


def r2_score(y: np.ndarray, yhat: np.ndarray) -> float:
    ss_res = float(np.sum((y - yhat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return 1.0 - ss_res / max(ss_tot, 1e-12)


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def fit_power_law_1d(x: np.ndarray, y: np.ndarray, x_scale: float = 1e6):
    xs = x / x_scale
    y_min = float(np.min(y))

    def residuals(p):
        E, logA, alpha = p
        return (E + np.exp(logA) * np.power(xs, -alpha)) - y

    p0 = [max(0.5, y_min - 1.0), np.log(2.0), 0.15]
    lb = [0.0, -10.0, 0.01]
    ub = [y_min + 0.5, 20.0, 2.0]
    res = least_squares(residuals, p0, bounds=(lb, ub), loss="soft_l1", max_nfev=20000)
    E, logA, alpha = res.x
    A = float(np.exp(logA) * (x_scale ** alpha))
    yhat = E + A * np.power(x, -alpha)
    return {
        "E": float(E),
        "A": A,
        "exponent": float(alpha),
        "r2": r2_score(y, yhat),
        "rmse": rmse(y, yhat),
        "yhat": yhat,
    }


def fit_chinchilla(N: np.ndarray, D: np.ndarray, y: np.ndarray, n_scale: float = 1e8, d_scale: float = 1e7):
    ns = N / n_scale
    ds = D / d_scale
    y_min = float(np.min(y))

    def residuals(p):
        E, logA, alpha, logB, beta = p
        return (E + np.exp(logA) * np.power(ns, -alpha) + np.exp(logB) * np.power(ds, -beta)) - y

    best = None
    for e_init in (1.0, 1.8, max(0.3, y_min - 1.5)):
        for a_init, b_init in ((0.2, 0.2), (0.34, 0.28), (0.1, 0.4)):
            p0 = [e_init, np.log(1.0), a_init, np.log(1.5), b_init]
            lb = [0.0, -10.0, 0.01, -10.0, 0.01]
            ub = [y_min + 0.5, 20.0, 2.0, 20.0, 2.0]
            res = least_squares(residuals, p0, bounds=(lb, ub), loss="soft_l1", max_nfev=30000)
            if best is None or res.cost < best.cost:
                best = res

    E, logA, alpha, logB, beta = best.x
    A = float(np.exp(logA) * (n_scale ** alpha))
    B = float(np.exp(logB) * (d_scale ** beta))
    yhat = E + A * np.power(N, -alpha) + B * np.power(D, -beta)
    return {
        "E": float(E),
        "A": A,
        "alpha": float(alpha),
        "B": B,
        "beta": float(beta),
        "r2": r2_score(y, yhat),
        "rmse": rmse(y, yhat),
        "yhat": yhat,
    }


def predict_chinchilla(fit: dict, N: np.ndarray, D: np.ndarray) -> np.ndarray:
    return fit["E"] + fit["A"] * np.power(N, -fit["alpha"]) + fit["B"] * np.power(D, -fit["beta"])


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", type=str, default="/workspace/infix-v1-train/results")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    runs_dir = results_dir / "runs"
    fig_dir = results_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    summaries = {}
    all_eval_rows = []
    train_curves = {}

    for preset in PRESET_ORDER:
        sp = runs_dir / preset / "summary.json"
        if not sp.exists():
            print(f"[WARN] Missing {sp}, skipping.")
            continue
        s = json.loads(sp.read_text(encoding="utf-8"))
        summaries[preset] = s
        n_act = float(s["params"]["active_non_embed"])
        n_tot = float(s["params"]["non_embed"])
        n_all = float(s["params"]["total"])
        warmup_steps = int(s["config"]["warmup_steps"])

        for ev in s["eval_history"]:
            all_eval_rows.append({
                "preset": preset,
                "step": int(ev["step"]),
                "post_warmup": int(ev["step"]) > warmup_steps,
                "N_act_non_embed": n_act,
                "N_tot_non_embed": n_tot,
                "N_total": n_all,
                "tokens_seen": int(ev["tokens_seen"]),
                "flops_act": float(ev["flops_act"]),
                "flops_tot": float(ev["flops_tot"]),
                "val_loss": float(ev["val_loss"]),
                "val_ppl": float(ev["val_ppl"]),
                "moe_max_mean": ev.get("moe_max_mean"),
                "sink_abs_mean": ev.get("sink_abs_mean"),
            })

        lp = runs_dir / preset / "metrics.jsonl"
        if lp.exists():
            tr_steps, tr_moe, tr_sink = [], [], []
            with lp.open("r", encoding="utf-8") as fp:
                for line in fp:
                    rec = json.loads(line)
                    if rec.get("type") == "train":
                        tr_steps.append(rec["step"])
                        tr_moe.append(rec["moe_max_mean"])
                        tr_sink.append(rec["sink_abs_mean"])
            train_curves[preset] = {"steps": tr_steps, "moe": tr_moe, "sink": tr_sink}

    present_presets = [p for p in PRESET_ORDER if p in summaries]
    assert len(present_presets) >= 4, f"Need at least 4 presets for scaling fit, got {present_presets}"

    # Export CSV
    csv_path = results_dir / "scaling_points.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(all_eval_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_eval_rows)

    # 1. Fixed-token parameter scaling law (final annealed checkpoints)
    final_rows = []
    for p in present_presets:
        ev = summaries[p]["eval_history"][-1]
        final_rows.append({
            "preset": p,
            "N_act": float(summaries[p]["params"]["active_non_embed"]),
            "N_tot": float(summaries[p]["params"]["non_embed"]),
            "N_all": float(summaries[p]["params"]["total"]),
            "D": float(ev["tokens_seen"]),
            "C_act": float(ev["flops_act"]),
            "val_loss": float(ev["val_loss"]),
            "val_ppl": float(ev["val_ppl"]),
            "peak_hbm_gb": float(summaries[p]["peak_hbm_gb"]),
            "steady_tok_per_s": float(summaries[p]["steady_tok_per_s"]),
            "moe_max_mean_final": float(summaries[p]["moe_max_mean_final"]),
            "sink_abs_mean_final": float(summaries[p]["sink_abs_mean_final"]),
        })

    N_act_f = np.array([r["N_act"] for r in final_rows])
    N_tot_f = np.array([r["N_tot"] for r in final_rows])
    L_f = np.array([r["val_loss"] for r in final_rows])

    fit_N_act = fit_power_law_1d(N_act_f, L_f, x_scale=1e7)
    fit_N_tot = fit_power_law_1d(N_tot_f, L_f, x_scale=1e8)

    # 2. Compute-optimal frontier across post-warmup points (bin lower envelope + final points)
    pw_rows = [r for r in all_eval_rows if r["post_warmup"]]
    C_pw = np.array([r["flops_act"] for r in pw_rows])
    L_pw = np.array([r["val_loss"] for r in pw_rows])
    N_pw = np.array([r["N_act_non_embed"] for r in pw_rows])
    D_pw = np.array([r["tokens_seen"] for r in pw_rows])

    # Build log-spaced bins to extract empirical lower frontier
    bins = np.logspace(np.log10(C_pw.min()), np.log10(C_pw.max()), 9)
    front_C, front_L = [], []
    for i in range(len(bins) - 1):
        mask = (C_pw >= bins[i]) & (C_pw <= bins[i + 1] if i == len(bins) - 2 else C_pw < bins[i + 1])
        if np.any(mask):
            idx = np.argmin(L_pw[mask])
            front_C.append(float(C_pw[mask][idx]))
            front_L.append(float(L_pw[mask][idx]))
    front_C_arr = np.array(front_C)
    front_L_arr = np.array(front_L)
    fit_C = fit_power_law_1d(front_C_arr, front_L_arr, x_scale=1e16)

    # 3. Data scaling law on largest model (mini)
    largest = present_presets[-1]
    l_rows = [r for r in pw_rows if r["preset"] == largest]
    D_l = np.array([r["tokens_seen"] for r in l_rows], dtype=np.float64)
    L_l = np.array([r["val_loss"] for r in l_rows], dtype=np.float64)
    fit_D_largest = fit_power_law_1d(D_l, L_l, x_scale=1e6)

    # 4. Joint Chinchilla fit across all post-warmup points + Leave-Largest-Model-Out extrapolation
    fit_chin = fit_chinchilla(N_pw, D_pw, L_pw)

    mask_train_loo = np.array([r["preset"] != largest for r in pw_rows])
    mask_test_loo = ~mask_train_loo
    fit_chin_loo = fit_chinchilla(N_pw[mask_train_loo], D_pw[mask_train_loo], L_pw[mask_train_loo])
    pred_largest_all = predict_chinchilla(fit_chin_loo, N_pw[mask_test_loo], D_pw[mask_test_loo])
    actual_largest_final = float(final_rows[-1]["val_loss"])
    pred_largest_final = float(
        predict_chinchilla(fit_chin_loo, np.array([final_rows[-1]["N_act"]]), np.array([final_rows[-1]["D"]]))[0]
    )

    # Leave-largest-out 1D param fit on xs..md -> predict mini
    fit_N_loo = fit_power_law_1d(N_act_f[:-1], L_f[:-1], x_scale=1e7)
    pred_N_loo_final = float(fit_N_loo["E"] + fit_N_loo["A"] * (final_rows[-1]["N_act"] ** -fit_N_loo["exponent"]))

    def _clean(d: dict) -> dict:
        return {k: v for k, v in d.items() if k != "yhat"}

    summary_out = {
        "presets_present": present_presets,
        "dataset": summaries[present_presets[0]]["dataset"],
        "final_points": final_rows,
        "fit_fixed_token_N_act": _clean(fit_N_act),
        "fit_fixed_token_N_tot": _clean(fit_N_tot),
        "fit_compute_frontier_C_act": {
            **_clean(fit_C),
            "frontier_C": front_C,
            "frontier_L": front_L,
        },
        f"fit_data_{largest}": _clean(fit_D_largest),
        "fit_chinchilla_all": _clean(fit_chin),
        "leave_largest_out": {
            "held_out_preset": largest,
            "chinchilla_fit_without_largest": _clean(fit_chin_loo),
            "actual_final_val_loss": actual_largest_final,
            "chinchilla_predicted_final_val_loss": pred_largest_final,
            "chinchilla_abs_err": abs(pred_largest_final - actual_largest_final),
            "chinchilla_rel_err_pct": 100.0 * abs(pred_largest_final - actual_largest_final) / actual_largest_final,
            "chinchilla_curve_rmse": rmse(L_pw[mask_test_loo], pred_largest_all),
            "param_1d_fit_without_largest": _clean(fit_N_loo),
            "param_1d_predicted_final_val_loss": pred_N_loo_final,
            "param_1d_abs_err": abs(pred_N_loo_final - actual_largest_final),
            "param_1d_rel_err_pct": 100.0 * abs(pred_N_loo_final - actual_largest_final) / actual_largest_final,
        },
        "monotonic_val_loss": bool(all(L_f[i] > L_f[i + 1] for i in range(len(L_f) - 1))),
    }

    json_path = results_dir / "scaling_summary.json"
    json_path.write_text(json.dumps(summary_out, indent=2) + "\n", encoding="utf-8")

    # ── 4-Panel Publication-Quality Figure ──
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.8), dpi=160)
    fig.suptitle(
        f"InfiX-V1 Single-NPU Scaling Law Validation ({summary_out['dataset']}, Ascend 950PR)",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )

    # Panel A: Val Loss vs Compute FLOPs
    ax = axes[0, 0]
    for p in present_presets:
        rows = [r for r in pw_rows if r["preset"] == p]
        C_p = np.array([r["flops_act"] for r in rows])
        L_p = np.array([r["val_loss"] for r in rows])
        n_m = summaries[p]["params"]["active_non_embed"] / 1e6
        ax.plot(C_p, L_p, "-o", markersize=4, linewidth=1.8, color=COLORS[p], label=f"{p} ({n_m:.1f}M act)")
    c_grid = np.logspace(np.log10(front_C_arr.min() * 0.8), np.log10(front_C_arr.max() * 1.2), 200)
    l_grid_c = fit_C["E"] + fit_C["A"] * np.power(c_grid, -fit_C["exponent"])
    ax.plot(
        c_grid, l_grid_c, "k--", linewidth=2.0,
        label=rf"Frontier: $L={fit_C['E']:.2f}+A\,C^{{-{fit_C['exponent']:.3f}}}$ ($R^2={fit_C['r2']:.4f}$)",
    )
    ax.set_xscale("log")
    ax.set_xlabel(r"Active Compute FLOPs ($C = 6 N_{\mathrm{act}} D$)")
    ax.set_ylabel("Held-out Validation Loss")
    ax.set_title("A. Compute Scaling Frontier (All Post-Warmup Evals)")
    ax.legend(fontsize=8.2, frameon=True)

    # Panel B: Final Val Loss vs Active Non-Embed Params + LOO Prediction
    ax = axes[0, 1]
    for r in final_rows:
        p = r["preset"]
        ax.scatter(r["N_act"] / 1e6, r["val_loss"], s=95, color=COLORS[p], zorder=5, edgecolor="black", linewidth=0.8)
        ax.annotate(
            f"{p}\n{r['val_loss']:.3f}",
            (r["N_act"] / 1e6, r["val_loss"]),
            textcoords="offset points",
            xytext=(0, 9),
            ha="center",
            fontsize=8.2,
        )
    n_grid = np.logspace(np.log10(N_act_f.min() * 0.8), np.log10(N_act_f.max() * 1.25), 200)
    l_grid_n = fit_N_act["E"] + fit_N_act["A"] * np.power(n_grid, -fit_N_act["exponent"])
    ax.plot(
        n_grid / 1e6, l_grid_n, color="#333333", linewidth=2.0,
        label=rf"All 5: $L={fit_N_act['E']:.2f}+A\,N^{{-{fit_N_act['exponent']:.3f}}}$ ($R^2={fit_N_act['r2']:.4f}$)",
    )
    ax.scatter(
        final_rows[-1]["N_act"] / 1e6,
        pred_N_loo_final,
        s=120,
        marker="X",
        color="gold",
        edgecolor="black",
        linewidth=1.0,
        zorder=6,
        label=f"LOO pred {largest}: {pred_N_loo_final:.3f} (err {abs(pred_N_loo_final - actual_largest_final):.3f})",
    )
    ax.set_xscale("log")
    ax.set_xlabel(r"Active Non-Embedding Parameters $N_{\mathrm{act}}$ (Millions)")
    ax.set_ylabel("Final Held-out Validation Loss")
    ax.set_title("B. Fixed-Token Parameter Scaling Law")
    ax.legend(fontsize=8.2, frameon=True)

    # Panel C: Joint Chinchilla L(N,D) Predicted vs Actual Parity
    ax = axes[1, 0]
    pred_tr = fit_chin_loo["yhat"]
    act_tr = L_pw[mask_train_loo]
    act_te = L_pw[mask_test_loo]
    ax.scatter(act_tr, pred_tr, s=36, alpha=0.85, color="#1f77b4", label=f"Fit pts (xs..md, n={len(act_tr)})")
    ax.scatter(
        act_te, pred_largest_all, s=55, marker="D", color="#d62728", edgecolor="black", linewidth=0.6,
        label=f"Extrapolated {largest} (n={len(act_te)}, RMSE={summary_out['leave_largest_out']['chinchilla_curve_rmse']:.4f})",
    )
    lo = min(float(L_pw.min()), float(pred_largest_all.min())) - 0.1
    hi = max(float(L_pw.max()), float(pred_largest_all.max())) + 0.1
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.3, label="Ideal y = x")
    ax.text(
        0.04, 0.94,
        rf"All-5 fit: $\alpha={fit_chin['alpha']:.3f},\ \beta={fit_chin['beta']:.3f},\ E={fit_chin['E']:.2f}$"
        "\n"
        rf"$R^2={fit_chin['r2']:.4f},\ \mathrm{{RMSE}}={fit_chin['rmse']:.4f}$",
        transform=ax.transAxes,
        va="top",
        fontsize=8.4,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.88, edgecolor="#cccccc"),
    )
    ax.set_xlabel("Actual Held-out Validation Loss")
    ax.set_ylabel("Chinchilla Predicted Validation Loss")
    ax.set_title(r"C. Joint $L(N_{\mathrm{act}}, D)$ Fit & Leave-Largest-Out Extrapolation")
    ax.legend(fontsize=8.0, loc="lower right", frameon=True)

    # Panel D: InfiX-V1 MoE Balance & Attention Sink Dynamics
    ax = axes[1, 1]
    ax2 = ax.twinx()
    ax2.grid(False)
    for p in present_presets:
        if p in train_curves:
            tc = train_curves[p]
            # light smoothing for readability
            win = max(1, len(tc["steps"]) // 25)
            kernel = np.ones(win) / win
            st = np.array(tc["steps"])
            moe_s = np.convolve(tc["moe"], kernel, mode="same")
            sink_s = np.convolve(tc["sink"], kernel, mode="same")
            ax.plot(st, moe_s, "-", linewidth=1.5, color=COLORS[p], label=f"{p} MoE")
            ax2.plot(st, sink_s, ":", linewidth=1.5, color=COLORS[p], alpha=0.9)
    ax.set_xlabel("Training Step (solid = MoE max/mean, dotted = |sink| mean)")
    ax.set_ylabel("MoE Load Ratio (max / mean)")
    ax2.set_ylabel(r"Attention Sink $|\mathrm{softmax\_offset}|$ Mean")
    ax.set_title("D. InfiX-V1 MoE Balancing & Learnable Sink Dynamics")
    ax.legend(fontsize=7.8, ncol=2, loc="upper left", frameon=True)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path = fig_dir / "infix_v1_scaling_law.png"
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)

    print("=== Scaling Law Analysis Summary ===")
    print(f"Monotonic final val_loss (xs -> mini): {summary_out['monotonic_val_loss']}")
    for r in final_rows:
        print(
            f"  {r['preset']:4s}: N_act={r['N_act']/1e6:6.2f}M N_tot={r['N_tot']/1e6:7.2f}M "
            f"D={r['D']/1e6:5.2f}M val_loss={r['val_loss']:.5f} ppl={r['val_ppl']:.2f} "
            f"hbm={r['peak_hbm_gb']:.2f}G tps={r['steady_tok_per_s']:.1f} moe={r['moe_max_mean_final']:.2f}"
        )
    print(f"Fixed-token L(N_act): E={fit_N_act['E']:.4f} A={fit_N_act['A']:.4e} alpha={fit_N_act['exponent']:.4f} R2={fit_N_act['r2']:.5f}")
    print(f"Compute frontier L(C): E={fit_C['E']:.4f} A={fit_C['A']:.4e} gamma={fit_C['exponent']:.4f} R2={fit_C['r2']:.5f}")
    print(f"Joint Chinchilla all-5: E={fit_chin['E']:.4f} alpha={fit_chin['alpha']:.4f} beta={fit_chin['beta']:.4f} R2={fit_chin['r2']:.5f} RMSE={fit_chin['rmse']:.5f}")
    loo = summary_out["leave_largest_out"]
    print(
        f"LOO ({loo['held_out_preset']}): actual={loo['actual_final_val_loss']:.5f} | "
        f"Chinchilla pred={loo['chinchilla_predicted_final_val_loss']:.5f} (err={loo['chinchilla_abs_err']:.5f}, {loo['chinchilla_rel_err_pct']:.2f}%) | "
        f"1D-N pred={loo['param_1d_predicted_final_val_loss']:.5f} (err={loo['param_1d_abs_err']:.5f}, {loo['param_1d_rel_err_pct']:.2f}%)"
    )
    print(f"Saved: {csv_path}, {json_path}, {fig_path}")


if __name__ == "__main__":
    main()
