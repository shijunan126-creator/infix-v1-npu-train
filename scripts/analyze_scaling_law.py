#!/usr/bin/env python3
"""Analyze InfiX-V1 scaling law runs (iso-topology 10L ladder + 6L depth controls)
and generate a publication-grade 4-panel figure."""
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

PRESET_ORDER = ["xs", "sm", "xs10", "s10", "md", "mini"]
ISO_10L_PRESETS = ["xs10", "s10", "md", "mini"]
CONTROL_6L_PRESETS = ["xs", "sm"]

COLORS = {
    "xs": "#1f77b4",
    "sm": "#ff7f0e",
    "xs10": "#17becf",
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

    best = None
    for e_init in (max(0.5, y_min - 1.5), max(1.0, y_min - 0.5), 3.0):
        for a_init in (0.1, 0.25, 0.5):
            p0 = [e_init, np.log(max(0.5, float(np.max(y) - e_init))), a_init]
            lb = [0.0, -10.0, 0.01]
            ub = [y_min + 0.5, 20.0, 2.0]
            res = least_squares(residuals, p0, bounds=(lb, ub), loss="soft_l1", max_nfev=25000)
            if best is None or res.cost < best.cost:
                best = res
    E, logA, alpha = best.x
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
    for e_init in (1.0, 2.5, max(0.3, y_min - 1.5)):
        for a_init, b_init in ((0.2, 0.2), (0.34, 0.28), (0.08, 0.35)):
            p0 = [e_init, np.log(0.8), a_init, np.log(1.5), b_init]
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
        family = "10L_iso" if preset in ISO_10L_PRESETS else "6L_ctrl"

        for ev in s["eval_history"]:
            all_eval_rows.append({
                "preset": preset,
                "family": family,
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

    present_all = [p for p in PRESET_ORDER if p in summaries]
    present_10l = [p for p in ISO_10L_PRESETS if p in summaries]
    present_6l = [p for p in CONTROL_6L_PRESETS if p in summaries]
    assert len(present_10l) == 4, f"Need all 4 iso-topology 10L presets, got {present_10l}"

    # Export CSV
    csv_path = results_dir / "scaling_points.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(all_eval_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_eval_rows)

    def _final_row(p: str) -> dict:
        ev = summaries[p]["eval_history"][-1]
        return {
            "preset": p,
            "family": "10L_iso" if p in ISO_10L_PRESETS else "6L_ctrl",
            "N_act": float(summaries[p]["params"]["active_non_embed"]),
            "N_tot": float(summaries[p]["params"]["non_embed"]),
            "N_all": float(summaries[p]["params"]["total"]),
            "D": float(ev["tokens_seen"]),
            "C_act": float(ev["flops_act"]),
            "lr_max": float(summaries[p]["config"]["lr_max"]),
            "val_loss": float(ev["val_loss"]),
            "val_ppl": float(ev["val_ppl"]),
            "peak_hbm_gb": float(summaries[p]["peak_hbm_gb"]),
            "steady_tok_per_s": float(summaries[p]["steady_tok_per_s"]),
            "moe_max_mean_final": float(summaries[p]["moe_max_mean_final"]),
            "sink_abs_mean_final": float(summaries[p]["sink_abs_mean_final"]),
        }

    final_all = [_final_row(p) for p in present_all]
    final_10l = [_final_row(p) for p in present_10l]
    final_6l = [_final_row(p) for p in present_6l]

    N_act_10l = np.array([r["N_act"] for r in final_10l])
    N_tot_10l = np.array([r["N_tot"] for r in final_10l])
    L_10l = np.array([r["val_loss"] for r in final_10l])
    L_6l = np.array([r["val_loss"] for r in final_6l])

    # 1. Primary 10L iso-topology fixed-token scaling laws
    fit_10l_N_act = fit_power_law_1d(N_act_10l, L_10l, x_scale=1e7)
    fit_10l_N_tot = fit_power_law_1d(N_tot_10l, L_10l, x_scale=1e8)

    # 2. Compute-optimal frontier on 10L iso-topology post-warmup points
    pw_all = [r for r in all_eval_rows if r["post_warmup"]]
    pw_10l = [r for r in pw_all if r["preset"] in ISO_10L_PRESETS]

    C_10l = np.array([r["flops_act"] for r in pw_10l])
    L_pw_10l = np.array([r["val_loss"] for r in pw_10l])
    N_pw_10l = np.array([r["N_act_non_embed"] for r in pw_10l])
    D_pw_10l = np.array([r["tokens_seen"] for r in pw_10l])

    n_bins = min(12, max(8, len(pw_10l) // 5))
    bins = np.logspace(np.log10(C_10l.min()), np.log10(C_10l.max()), n_bins + 1)
    front_C, front_L = [], []
    for i in range(len(bins) - 1):
        mask = (C_10l >= bins[i]) & (C_10l <= bins[i + 1] if i == len(bins) - 2 else C_10l < bins[i + 1])
        if np.any(mask):
            idx = np.argmin(L_pw_10l[mask])
            front_C.append(float(C_10l[mask][idx]))
            front_L.append(float(L_pw_10l[mask][idx]))
    front_C_arr = np.array(front_C)
    front_L_arr = np.array(front_L)
    fit_C_10l = fit_power_law_1d(front_C_arr, front_L_arr, x_scale=1e16)

    # 3. Data scaling law on largest model (mini)
    l_rows = [r for r in pw_10l if r["preset"] == "mini"]
    fit_D_mini = fit_power_law_1d(
        np.array([r["tokens_seen"] for r in l_rows], dtype=np.float64),
        np.array([r["val_loss"] for r in l_rows], dtype=np.float64),
        x_scale=1e6,
    )

    # 4. Joint Chinchilla fit on 10L iso-topology family + Leave-Largest-Model-Out (xs10,s10,md -> mini)
    fit_chin_10l = fit_chinchilla(N_pw_10l, D_pw_10l, L_pw_10l)

    mask_tr_loo = np.array([r["preset"] != "mini" for r in pw_10l])
    mask_te_loo = ~mask_tr_loo
    fit_chin_loo = fit_chinchilla(N_pw_10l[mask_tr_loo], D_pw_10l[mask_tr_loo], L_pw_10l[mask_tr_loo])
    pred_mini_curve = predict_chinchilla(fit_chin_loo, N_pw_10l[mask_te_loo], D_pw_10l[mask_te_loo])
    actual_mini_final = float(final_10l[-1]["val_loss"])
    pred_mini_final = float(
        predict_chinchilla(fit_chin_loo, np.array([final_10l[-1]["N_act"]]), np.array([final_10l[-1]["D"]]))[0]
    )

    fit_N_loo = fit_power_law_1d(N_act_10l[:-1], L_10l[:-1], x_scale=1e7)
    pred_N_loo_final = float(fit_N_loo["E"] + fit_N_loo["A"] * (final_10l[-1]["N_act"] ** -fit_N_loo["exponent"]))

    # Also record all-6-model joint Chinchilla fit for full transparency
    fit_chin_all6 = fit_chinchilla(
        np.array([r["N_act_non_embed"] for r in pw_all]),
        np.array([r["tokens_seen"] for r in pw_all]),
        np.array([r["val_loss"] for r in pw_all]),
    )

    # Depth/topology shift summary (6L vs 10L at same width)
    depth_comparison = []
    for p6, p10 in (("xs", "xs10"), ("sm", "s10")):
        if p6 in summaries and p10 in summaries:
            l6 = float(summaries[p6]["eval_history"][-1]["val_loss"])
            l10 = float(summaries[p10]["eval_history"][-1]["val_loss"])
            depth_comparison.append({
                "width_pair": f"{p6} (6L) vs {p10} (10L)",
                "loss_6L": l6,
                "loss_10L": l10,
                "delta_10L_minus_6L": l10 - l6,
            })

    def _clean(d: dict) -> dict:
        return {k: v for k, v in d.items() if k != "yhat"}

    summary_out = {
        "presets_present": present_all,
        "iso_10l_presets": present_10l,
        "control_6l_presets": present_6l,
        "dataset": summaries[present_10l[0]]["dataset"],
        "final_points_all": final_all,
        "final_points_10l": final_10l,
        "depth_topology_comparison": depth_comparison,
        "monotonic_10l_val_loss": bool(all(L_10l[i] > L_10l[i + 1] for i in range(len(L_10l) - 1))),
        "monotonic_6l_val_loss": bool(all(L_6l[i] > L_6l[i + 1] for i in range(len(L_6l) - 1))) if len(L_6l) >= 2 else None,
        "fit_10l_fixed_token_N_act": _clean(fit_10l_N_act),
        "fit_10l_fixed_token_N_tot": _clean(fit_10l_N_tot),
        "fit_10l_compute_frontier_C_act": {
            **_clean(fit_C_10l),
            "frontier_C": front_C,
            "frontier_L": front_L,
        },
        "fit_data_mini": _clean(fit_D_mini),
        "fit_chinchilla_10l": _clean(fit_chin_10l),
        "fit_chinchilla_all6": _clean(fit_chin_all6),
        "leave_largest_out_10l": {
            "train_presets": ["xs10", "s10", "md"],
            "held_out_preset": "mini",
            "chinchilla_fit_without_mini": _clean(fit_chin_loo),
            "actual_final_val_loss": actual_mini_final,
            "chinchilla_predicted_final_val_loss": pred_mini_final,
            "chinchilla_abs_err": abs(pred_mini_final - actual_mini_final),
            "chinchilla_rel_err_pct": 100.0 * abs(pred_mini_final - actual_mini_final) / actual_mini_final,
            "chinchilla_curve_rmse": rmse(L_pw_10l[mask_te_loo], pred_mini_curve),
            "param_1d_fit_without_mini": _clean(fit_N_loo),
            "param_1d_predicted_final_val_loss": pred_N_loo_final,
            "param_1d_abs_err": abs(pred_N_loo_final - actual_mini_final),
            "param_1d_rel_err_pct": 100.0 * abs(pred_N_loo_final - actual_mini_final) / actual_mini_final,
        },
    }

    json_path = results_dir / "scaling_summary.json"
    json_path.write_text(json.dumps(summary_out, indent=2) + "\n", encoding="utf-8")

    # ── 4-Panel Publication-Quality Figure ──
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })
    tok_vals = [float(r["D"]) for r in final_10l]
    tok_m = tok_vals[0] / 1e6
    same_tok = all(abs(v - tok_vals[0]) < 1.0 for v in tok_vals)
    tok_label = f"{tok_m:.2f}M tok/model" if same_tok else f"{min(tok_vals)/1e6:.2f}-{max(tok_vals)/1e6:.2f}M tok/model"
    tok_axis_label = f"{tok_m:.2f}M tokens" if same_tok else f"{min(tok_vals)/1e6:.2f}-{max(tok_vals)/1e6:.2f}M tokens"
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 10.0), dpi=160)
    fig.suptitle(
        f"InfiX-V1 Single-NPU Scaling Law Validation (FineWeb-Edu, {tok_label}, Ascend 950PR)",
        fontsize=13.8,
        fontweight="bold",
        y=0.985,
    )

    # Panel A: Val Loss vs Compute FLOPs
    ax = axes[0, 0]
    for p in present_10l:
        rows = [r for r in pw_all if r["preset"] == p]
        C_p = np.array([r["flops_act"] for r in rows])
        L_p = np.array([r["val_loss"] for r in rows])
        n_m = summaries[p]["params"]["active_non_embed"] / 1e6
        ax.plot(C_p, L_p, "-o", markersize=4.5, linewidth=2.0, color=COLORS[p], label=f"{p} 10L ({n_m:.1f}M act)")
    for p in present_6l:
        rows = [r for r in pw_all if r["preset"] == p]
        C_p = np.array([r["flops_act"] for r in rows])
        L_p = np.array([r["val_loss"] for r in rows])
        n_m = summaries[p]["params"]["active_non_embed"] / 1e6
        ax.plot(
            C_p, L_p, "--^", markersize=4.5, linewidth=1.4, markerfacecolor="white",
            color=COLORS[p], alpha=0.85, label=f"{p} 6L ctrl ({n_m:.1f}M act)",
        )
    c_grid = np.logspace(np.log10(front_C_arr.min() * 0.8), np.log10(front_C_arr.max() * 1.2), 200)
    l_grid_c = fit_C_10l["E"] + fit_C_10l["A"] * np.power(c_grid, -fit_C_10l["exponent"])
    ax.plot(
        c_grid, l_grid_c, "k:", linewidth=2.0,
        label=rf"10L frontier ($R^2={fit_C_10l['r2']:.4f}$)",
    )
    ax.set_xscale("log")
    ax.set_xlabel(r"Active Compute FLOPs ($C = 6 N_{\mathrm{act}} D$)")
    ax.set_ylabel("Held-out FineWeb-Edu Val Loss")
    ax.set_title("A. Compute Scaling Curves (10L Ladder + 6L Controls)" if present_6l else "A. Compute Scaling Curves (10L Iso-Topology)")
    ax.legend(fontsize=7.6, frameon=True, loc="upper right")

    # Panel B: Final Val Loss vs Active Non-Embed Params
    ax = axes[0, 1]
    offsets_10l = {"xs10": (-14, -28), "s10": (0, 12), "md": (0, -26), "mini": (0, 14)}
    for r in final_10l:
        p = r["preset"]
        ax.scatter(r["N_act"] / 1e6, r["val_loss"], s=100, color=COLORS[p], zorder=5, edgecolor="black", linewidth=0.9)
        ax.annotate(
            f"{p} (10L)\n{r['val_loss']:.3f}",
            (r["N_act"] / 1e6, r["val_loss"]),
            textcoords="offset points",
            xytext=offsets_10l.get(p, (0, 10)),
            ha="center",
            fontsize=8.0,
        )
    for r in final_6l:
        p = r["preset"]
        ax.scatter(
            r["N_act"] / 1e6, r["val_loss"], s=85, marker="^", facecolor="white",
            edgecolor=COLORS[p], linewidth=1.6, zorder=5,
            label=f"{p} (6L ctrl): {r['val_loss']:.3f}",
        )
        ax.annotate(
            f"{p} (6L)\n{r['val_loss']:.3f}",
            (r["N_act"] / 1e6, r["val_loss"]),
            textcoords="offset points",
            xytext=(0, -25),
            ha="center",
            fontsize=7.8,
            color="#444444",
        )
    n_grid = np.logspace(np.log10(N_act_10l.min() * 0.8), np.log10(N_act_10l.max() * 1.25), 200)
    l_grid_n = fit_10l_N_act["E"] + fit_10l_N_act["A"] * np.power(n_grid, -fit_10l_N_act["exponent"])
    ax.plot(
        n_grid / 1e6, l_grid_n, color="#222222", linewidth=2.0,
        label=rf"10L fit: $L={fit_10l_N_act['E']:.2f}+A\,N^{{-{fit_10l_N_act['exponent']:.3f}}}$ ($R^2={fit_10l_N_act['r2']:.4f}$)",
    )
    ax.scatter(
        final_10l[-1]["N_act"] / 1e6,
        pred_N_loo_final,
        s=120,
        marker="X",
        color="gold",
        edgecolor="black",
        linewidth=1.0,
        zorder=6,
        label=f"LOO pred mini: {pred_N_loo_final:.3f} (err {abs(pred_N_loo_final - actual_mini_final):.3f})",
    )
    ax.set_xscale("log")
    ax.set_xlabel(r"Active Non-Embedding Parameters $N_{\mathrm{act}}$ (Millions)")
    ax.set_ylabel(f"Final Held-out Val Loss ({tok_axis_label})")
    ax.set_title("B. Fixed-Token Parameter Scaling (10L Iso-Topology)")
    ax.legend(fontsize=7.6, frameon=True, loc="upper right")

    # Panel C: Joint Chinchilla L(N, D) Parity Plot (10L LOO -> mini)
    ax = axes[1, 0]
    pred_tr = fit_chin_loo["yhat"]
    act_tr = L_pw_10l[mask_tr_loo]
    act_te = L_pw_10l[mask_te_loo]
    ax.scatter(act_tr, pred_tr, s=42, alpha=0.88, color="#1f77b4", label=f"10L fit (xs10, s10, md; n={len(act_tr)})")
    ax.scatter(
        act_te, pred_mini_curve, s=62, marker="D", color="#d62728", edgecolor="black", linewidth=0.7,
        label=f"Extrapolated mini 1.9B (RMSE={summary_out['leave_largest_out_10l']['chinchilla_curve_rmse']:.4f})",
    )
    lo = min(float(L_pw_10l.min()), float(pred_mini_curve.min())) - 0.12
    hi = max(float(L_pw_10l.max()), float(pred_mini_curve.max())) + 0.12
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.3, label="Ideal y = x")
    panel_c_text = (
        rf"10L all-4: $\alpha={fit_chin_10l['alpha']:.3f},\ \beta={fit_chin_10l['beta']:.3f},\ E={fit_chin_10l['E']:.2f}$"
        "\n"
        rf"$R^2={fit_chin_10l['r2']:.4f},\ \mathrm{{RMSE}}={fit_chin_10l['rmse']:.4f}$"
    )
    if present_6l:
        panel_c_text += "\n" + rf"All-6 $R^2={fit_chin_all6['r2']:.4f}$"
    ax.text(
        0.04, 0.94,
        panel_c_text,
        transform=ax.transAxes,
        va="top",
        fontsize=8.1,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.90, edgecolor="#cccccc"),
    )
    ax.set_xlabel("Actual Held-out Validation Loss")
    ax.set_ylabel("Chinchilla Predicted Validation Loss")
    ax.set_title(r"C. 10L Joint $L(N_{\mathrm{act}}, D)$ Fit & Leave-Largest-Out Extrapolation")
    ax.legend(fontsize=7.8, loc="lower right", frameon=True)

    # Panel D: InfiX-V1 MoE Balance & Attention Sink Dynamics
    ax = axes[1, 1]
    ax2 = ax.twinx()
    ax2.grid(False)
    for p in present_10l + present_6l:
        if p in train_curves:
            tc = train_curves[p]
            win = max(1, len(tc["steps"]) // 25)
            kernel = np.ones(win) / win
            st = np.array(tc["steps"])
            moe_arr = np.array(tc["moe"], dtype=np.float64)
            sink_arr = np.array(tc["sink"], dtype=np.float64)
            # Edge-padded moving average to avoid artificial boundary drop at step 0/512
            if win > 1:
                pad_l = win // 2
                pad_r = win - 1 - pad_l
                moe_s = np.convolve(np.pad(moe_arr, (pad_l, pad_r), mode="edge"), kernel, mode="valid")
                sink_s = np.convolve(np.pad(sink_arr, (pad_l, pad_r), mode="edge"), kernel, mode="valid")
            else:
                moe_s, sink_s = moe_arr, sink_arr
            ls_moe = "-" if p in ISO_10L_PRESETS else "--"
            ax.plot(st, moe_s, ls_moe, linewidth=1.45, color=COLORS[p], label=f"{p} MoE")
            ax2.plot(st, sink_s, ":", linewidth=1.35, color=COLORS[p], alpha=0.9)
    ax.set_xlabel("Training Step (solid/dash = MoE max/mean, dotted = |sink| mean)")
    ax.set_ylabel("MoE Load Ratio (max / mean)")
    ax2.set_ylabel(r"Attention Sink $|\mathrm{softmax\_offset}|$ Mean")
    ax.set_title("D. Aux-Loss-Free MoE Balancing & Learnable Sink Dynamics")
    ax.legend(fontsize=7.4, ncol=2, loc="upper left", frameon=True)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path = fig_dir / "infix_v1_scaling_law.png"
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)

    print("=== InfiX-V1 Scaling Law Analysis Summary ===")
    print(f"Monotonic 10L iso-topology (xs10->s10->md->mini): {summary_out['monotonic_10l_val_loss']}")
    print(f"Monotonic 6L control (xs->sm): {summary_out['monotonic_6l_val_loss']}")
    for r in final_all:
        print(
            f"  {r['preset']:4s} [{r['family']}] : N_act={r['N_act']/1e6:6.2f}M N_tot={r['N_tot']/1e6:7.2f}M "
            f"val_loss={r['val_loss']:.5f} ppl={r['val_ppl']:.2f} hbm={r['peak_hbm_gb']:.2f}G "
            f"tps={r['steady_tok_per_s']:.1f} moe={r['moe_max_mean_final']:.2f} sink={r['sink_abs_mean_final']:.5f}"
        )
    for dc in depth_comparison:
        print(f"  Depth shift {dc['width_pair']}: {dc['loss_6L']:.5f} -> {dc['loss_10L']:.5f} (delta={dc['delta_10L_minus_6L']:+.5f})")
    print(f"10L Fixed-token L(N_act): E={fit_10l_N_act['E']:.4f} A={fit_10l_N_act['A']:.4e} alpha={fit_10l_N_act['exponent']:.4f} R2={fit_10l_N_act['r2']:.5f}")
    print(f"10L Fixed-token L(N_tot): E={fit_10l_N_tot['E']:.4f} A={fit_10l_N_tot['A']:.4e} alpha={fit_10l_N_tot['exponent']:.4f} R2={fit_10l_N_tot['r2']:.5f}")
    print(f"10L Compute frontier L(C): E={fit_C_10l['E']:.4f} A={fit_C_10l['A']:.4e} gamma={fit_C_10l['exponent']:.4f} R2={fit_C_10l['r2']:.5f}")
    print(f"10L Joint Chinchilla: E={fit_chin_10l['E']:.4f} alpha={fit_chin_10l['alpha']:.4f} beta={fit_chin_10l['beta']:.4f} R2={fit_chin_10l['r2']:.5f} RMSE={fit_chin_10l['rmse']:.5f}")
    print(f"All-6 Joint Chinchilla: E={fit_chin_all6['E']:.4f} alpha={fit_chin_all6['alpha']:.4f} beta={fit_chin_all6['beta']:.4f} R2={fit_chin_all6['r2']:.5f} RMSE={fit_chin_all6['rmse']:.5f}")
    loo = summary_out["leave_largest_out_10l"]
    print(
        f"10L LOO (mini): actual={loo['actual_final_val_loss']:.5f} | "
        f"Chinchilla pred={loo['chinchilla_predicted_final_val_loss']:.5f} (err={loo['chinchilla_abs_err']:.5f}, {loo['chinchilla_rel_err_pct']:.2f}%) | "
        f"1D-N pred={loo['param_1d_predicted_final_val_loss']:.5f} (err={loo['param_1d_abs_err']:.5f}, {loo['param_1d_rel_err_pct']:.2f}%)"
    )
    print(f"Saved: {csv_path}, {json_path}, {fig_path}")


if __name__ == "__main__":
    main()
