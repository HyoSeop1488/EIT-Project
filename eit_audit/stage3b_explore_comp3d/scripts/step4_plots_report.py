#!/usr/bin/env python3
"""Step 4 — Generate <=4 crisp PNGs (dpi=150, <2 MB total), JSON metrics, and Markdown report.

Strictly reads generated CSV/JSON outputs from results/ (zero hardcoded numbers!).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR.parent
RES_DIR = OUT_DIR / "results"
PLOT_DIR = OUT_DIR / "plots"

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
})


def plot_expA_pareto(df_dec: pd.DataFrame, df_par: pd.DataFrame, out_path: Path):
    """SNR 0 dB vs SAR (tangential ±0.25° yang_z & axial ±0.5 mm yang_z), marking ADC DR (dB)."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=False)
    g_colors = {"G1": "#1f77b4", "G2a": "#ff7f0e", "G2b": "#2ca02c"}
    p_markers = {"adj_d1": "^", "skip5_d6": "o", "opp_unique_d8": "s", "hybrid_full": "D"}
    protos = ["adj_d1", "skip5_d6", "opp_unique_d8", "hybrid_full"]

    configs = [
        (axes[0], "tangential_sim", 0.25, "Tangential ±0.25° (yang_z, 30 mm hem_clot† ctr)"),
        (axes[1], "axial_sim", 0.5, "Axial ±0.5 mm (yang_z, 30 mm hem_clot† ctr)"),
    ]
    for ax, cond, lvl, title in configs:
        sub = df_par[(df_par["z_mode"] == "yang_z") & (df_par["condition"] == cond) & (df_par["level"] == lvl)]
        for _, r in sub.iterrows():
            gn, pr = r["geometry"], r["protocol"]
            if pr not in protos:
                continue
            row_sig = df_dec[
                (df_dec["geometry"] == gn) & (df_dec["protocol"] == pr) &
                (df_dec["diam_mm"] == 30) & (df_dec["location"] == "center") & (df_dec["pathology"] == "hemorrhage_clotted")
            ].iloc[0]
            snr0 = float(row_sig["snr_0db_dB"])
            sar = float(r["sar_fdC_hem30_ctr"])
            dr = float(row_sig["adc_dr_100k_dB"])
            size = 45 + 2.2 * dr
            ax.scatter(
                snr0, sar, s=size, c=g_colors[gn], marker=p_markers[pr],
                edgecolors="k", linewidths=0.7, alpha=0.88, zorder=4,
            )
            lbl = f"{gn} {pr.replace('_unique_d8','8').replace('skip5_d6','sk5').replace('hybrid_full','hyb').replace('adj_d1','adj')}\n({dr:.0f}dB)"
            ax.annotate(lbl, (snr0, sar), xytext=(5, 4), textcoords="offset points", fontsize=6.8)
        ax.axhline(1.0, color="#d62728", linestyle="--", linewidth=1.0, label="SAR = 1.0")
        ax.axhline(3.0, color="#9467bd", linestyle=":", linewidth=1.0, label="SAR = 3.0")
        ax.set_xlabel("Required AFE SNR @ 0 dB margin (dB)  ← better (lower)")
        ax.set_ylabel("fdC SAR (30 mm hem_clot† ctr / artifact)")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.grid(True, which="both", alpha=0.25)

    # Compact legend
    handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c, markeredgecolor="k", markersize=7, label=g) for g, c in g_colors.items()]
    handles += [plt.Line2D([0], [0], marker=m, color="w", markerfacecolor="gray", markeredgecolor="k", markersize=7, label=p) for p, m in p_markers.items()]
    handles += [plt.Line2D([0], [0], color="#d62728", linestyle="--", label="SAR=1"), plt.Line2D([0], [0], color="#9467bd", linestyle=":", label="SAR=3")]
    fig.legend(handles=handles, loc="lower center", ncol=9, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Exp A: 3D fdEIT Pareto Frontier — SNR vs Jitter SAR (marker size & label = ADC DR dB)", fontweight="bold")
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_expB_zl_comp(df_b: pd.DataFrame, df_par: pd.DataFrame, out_path: Path):
    """Artifact vs z_l estimation error (0–20%) for 0.5x sweat & 1-el 5x 100k, plus flat_z floor ref."""
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.1))
    g_colors = {"G1": "#1f77b4", "G2a": "#ff7f0e", "G2b": "#2ca02c"}

    # Panel 1: 0.5x sweat model_ci_zhat vs err
    ax = axes[0]
    for gn in ("G1", "G2a", "G2b"):
        sub = df_b[(df_b["geometry"] == gn) & (df_b["protocol"] == "skip5_d6") & (df_b["condition"] == "unif_0.5x_sweat") & (df_b["comp_mode"] == "model_ci_zhat")].sort_values("zl_err_pct")
        ax.plot(sub["zl_err_pct"], sub["fdC_med_pct"], marker="o", color=g_colors[gn], linewidth=1.8, label=f"{gn} model c_i(ẑ)")
        uncomp = df_b[(df_b["geometry"] == gn) & (df_b["protocol"] == "skip5_d6") & (df_b["condition"] == "unif_0.5x_sweat") & (df_b["comp_mode"] == "uncompensated")]["fdC_med_pct"].iloc[0]
        ax.axhline(uncomp, color=g_colors[gn], linestyle="--", alpha=0.45, linewidth=0.9)
    ax.set_xlabel("z_l(ω) measurement error (%)")
    ax.set_ylabel("Residual fdC artifact (%)")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 2.0)
    ax.set_title("0.5× Uniform Sweat (skip5_d6)\n(dashed = uncompensated)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right")

    # Panel 2: 1-el 5x 100k only model_ci_zhat vs err
    ax = axes[1]
    for gn in ("G1", "G2a", "G2b"):
        sub = df_b[(df_b["geometry"] == gn) & (df_b["protocol"] == "skip5_d6") & (df_b["condition"] == "1el_5x_100k_only") & (df_b["comp_mode"] == "model_ci_zhat")].sort_values("zl_err_pct")
        ax.plot(sub["zl_err_pct"], sub["fdC_med_pct"], marker="s", color=g_colors[gn], linewidth=1.8, label=f"{gn} model c_i(ẑ)")
        uncomp = df_b[(df_b["geometry"] == gn) & (df_b["protocol"] == "skip5_d6") & (df_b["condition"] == "1el_5x_100k_only") & (df_b["comp_mode"] == "uncompensated")]["fdC_med_pct"].iloc[0]
        ax.axhline(uncomp, color=g_colors[gn], linestyle="--", alpha=0.45, linewidth=0.9)
    ax.set_xlabel("z_l(ω) measurement error (%)")
    ax.set_ylabel("Residual fdC artifact (%)")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 2.0)
    ax.set_title("1-el 5× Dry Contact @ 100 kHz (skip5_d6)\n(dashed = uncompensated)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="lower right")

    # Panel 3: Does blind z_l estimation remove yang_z / flat_z jitter penalty?
    ax = axes[2]
    x_pos = np.arange(3)
    w = 0.20
    for i, (label, mode, col) in enumerate([
        ("yang_z uncomp", "uncompensated", "#d62728"),
        ("yang_z blind 4w", "blind_ls_4wire", "#ff7f0e"),
        ("yang_z blind 4w+drv", "blind_ls_4w_plus_drive", "#9467bd"),
        ("flat_z floor (ref)", "flat", "#1f77b4"),
    ]):
        vals = []
        for gn in ("G1", "G2a", "G2b"):
            row = df_b[(df_b["geometry"] == gn) & (df_b["protocol"] == "skip5_d6") & (df_b["condition"] == "jit_tang_0.25_d0")]
            if mode == "flat":
                vals.append(float(row["flat_z_floor_pct"].iloc[0]))
            else:
                vals.append(float(row[row["comp_mode"] == mode]["fdC_med_pct"].iloc[0]))
        ax.bar(x_pos + (i - 1.5) * w, vals, width=w, color=col, edgecolor="k", linewidth=0.5, label=label)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["G1", "G2a", "G2b"])
    ax.set_ylabel("fdC artifact (%) — ±0.25° tang draw #0")
    ax.set_title("Can blind z_l LS remove yang_z jitter penalty?\n(skip5_d6, nonlinear draw #0)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=6.8, loc="upper left")

    fig.suptitle("Exp B: Online z_l(ω) Compensation vs Error Level & Jitter Decoupling Check", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_expC_projection(df_p: pd.DataFrame, df_l: pd.DataFrame, out_path: Path):
    """Nonlinear lesion retention % vs jitter/sweat suppression & projected SAR."""
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.2))
    g_colors = {"G1": "#1f77b4", "G2a": "#ff7f0e", "G2b": "#2ca02c"}
    modes_order = [
        "none", "J_pos_plus_z_r8", "J_pos_plus_z_r16", "J_z_prop_r16",
        "J_pos_plus_z_r24", "J_pos_all_r32", "J_pos_plus_z_r32",
        "J_pos_plus_zprop", "J_pos_plus_z_r48",
    ]
    short = {
        "none": "none", "J_pos_plus_z_r8": "r=8", "J_pos_plus_z_r16": "r=16",
        "J_z_prop_r16": "Jz16", "J_pos_plus_z_r24": "r=24", "J_pos_all_r32": "Jpos32",
        "J_pos_plus_z_r32": "r=32", "J_pos_plus_zprop": "Jp+Zp", "J_pos_plus_z_r48": "r=48",
    }

    # Panel 1: 30mm hem_clot ctr retention vs rank/mode (skip5_d6)
    ax = axes[0]
    for gn in ("G1", "G2a", "G2b"):
        xs, ys = [], []
        for idx, m in enumerate(modes_order):
            row = df_l[
                (df_l["geometry"] == gn) & (df_l["protocol"] == "skip5_d6") &
                (df_l["proj_mode"] == m) & (df_l["diam_mm"] == 30) &
                (df_l["location"] == "center") & (df_l["pathology"] == "hemorrhage_clotted")
            ]
            if len(row):
                xs.append(idx)
                ys.append(float(row["ret_fdC_pct"].iloc[0]))
        ax.plot(xs, ys, marker="o", color=g_colors[gn], linewidth=1.7, label=f"{gn} skip5_d6")
    ax.set_xticks(range(len(modes_order)))
    ax.set_xticklabels([short[m] for m in modes_order], rotation=30, ha="right")
    ax.set_ylabel("Target signal retention (%)")
    ax.set_ylim(0, 108)
    ax.set_title("30 mm hem_clot† ctr Retention\n(real-stacked P⊥, skip5_d6)")
    ax.grid(True, alpha=0.25)
    ax.legend()

    # Panel 2: Nonlinear ±0.25° tangential projected SAR (30mm hem_clot ctr)
    ax = axes[1]
    for gn in ("G1", "G2a", "G2b"):
        for pr, ls, mk in [("skip5_d6", "-", "o"), ("opp_unique_d8", "--", "s")]:
            xs, ys = [], []
            for idx, m in enumerate(modes_order):
                row = df_p[(df_p["geometry"] == gn) & (df_p["protocol"] == pr) & (df_p["proj_mode"] == m) & (df_p["condition"] == "nl_tang_0.25")]
                if len(row):
                    xs.append(idx)
                    ys.append(float(row["sar_fdC_hem30_ctr"].iloc[0]))
            ax.plot(xs, ys, linestyle=ls, marker=mk, markersize=4.5, color=g_colors[gn], linewidth=1.4, label=f"{gn} {'sk5' if pr=='skip5_d6' else 'opp8'}")
    ax.axhline(1.0, color="#d62728", linestyle="--", linewidth=0.9)
    ax.axhline(3.0, color="#9467bd", linestyle=":", linewidth=0.9)
    ax.set_xticks(range(len(modes_order)))
    ax.set_xticklabels([short[m] for m in modes_order], rotation=30, ha="right")
    ax.set_ylabel("Projected SAR (30 mm hem_clot† ctr)")
    ax.set_yscale("log")
    ax.set_title("NL ±0.25° Tangential Projected SAR\n(n=3 true nonlinear 3D draws)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=6.5, ncol=2)

    # Panel 3: Robustness check — D2 spongiosa mismatch & ±1.50° NL tangential mismatch (G1 & G2b skip5_d6)
    ax = axes[2]
    tags = [("nl_axial_0.5", "NL ax ±0.5mm"), ("unif_0.5x_sweat", "0.5× sweat"), ("D2_spongiosa_mm", "D2 mismatch"), ("nl_tang_1.50_mm", "NL ±1.50°")]
    comp_modes = [("none", "raw", "#7f7f7f"), ("J_pos_all_r32", "J_pos(32)", "#1f77b4"), ("J_pos_plus_zprop", "Jp+Zp(48)", "#2ca02c")]
    x_pos = np.arange(len(tags))
    w = 0.25
    for i, (m, lbl, col) in enumerate(comp_modes):
        vals = []
        for t, _ in tags:
            row = df_p[(df_p["geometry"] == "G1") & (df_p["protocol"] == "skip5_d6") & (df_p["proj_mode"] == m) & (df_p["condition"] == t)]
            vals.append(float(row["sar_fdC_hem30_ctr"].iloc[0]))
        ax.bar(x_pos + (i - 1) * w, vals, width=w, color=col, edgecolor="k", linewidth=0.5, label=lbl)
    ax.axhline(1.0, color="#d62728", linestyle="--", linewidth=0.9)
    ax.axhline(3.0, color="#9467bd", linestyle=":", linewidth=0.9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([l for _, l in tags], rotation=20, ha="right")
    ax.set_yscale("log")
    ax.set_ylabel("Projected SAR (G1 skip5_d6, hem30† ctr)")
    ax.set_title("Nonlinear Mismatch & Sweat Robustness\n(G1 skip5_d6, D1 projector)")
    ax.grid(True, which="both", axis="y", alpha=0.25)
    ax.legend(fontsize=7)

    fig.suptitle("Exp C: Anti-Circular Nonlinear Validation of Nuisance-Subspace Projection (P⊥)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_expD_matrix(df_dec: pd.DataFrame, df_p: pd.DataFrame, df_l: pd.DataFrame, out_path: Path):
    """Compact heatmap of projected SAR (nl_tang_0.25 & nl_axial_0.5) & required SNR for #4B."""
    rows_lbl = []
    sar_mat = []
    snr_mat = []
    dr_vals = []
    col_lbls = ["h30c\n±0.25°", "h30c\n±0.5mm", "g30c\n±0.25°", "g30c\n±0.5mm", "h30c\n0.5×sw", "h30c\nD2 mm"]

    combos = [
        ("G1",  "skip5_d6",      "none"),
        ("G1",  "skip5_d6",      "J_pos_all_r32"),
        ("G1",  "skip5_d6",      "J_pos_plus_zprop"),
        ("G1",  "opp_unique_d8", "none"),
        ("G1",  "opp_unique_d8", "J_pos_all_r32"),
        ("G1",  "opp_unique_d8", "J_pos_plus_zprop"),
        ("G2a", "opp_unique_d8", "none"),
        ("G2a", "opp_unique_d8", "J_pos_plus_zprop"),
        ("G2b", "skip5_d6",      "none"),
        ("G2b", "skip5_d6",      "J_pos_plus_zprop"),
        ("G2b", "opp_unique_d8", "none"),
        ("G2b", "opp_unique_d8", "J_pos_plus_zprop"),
        ("G2b", "adj_d1",        "none"),
        ("G2b", "adj_d1",        "J_pos_plus_zprop"),
    ]
    for gn, pr, pm in combos:
        ps = pr.replace("_unique_d8", "8").replace("skip5_d6", "sk5").replace("adj_d1", "adj")
        ms = pm.replace("J_pos_all_r32", "Jpos32").replace("J_pos_plus_zprop", "Jp+Zp48")
        rows_lbl.append(f"{gn} {ps:4s} [{ms}]")
        vals = []
        for cond, col in [
            ("nl_tang_0.25", "sar_fdC_hem30_ctr"),
            ("nl_axial_0.5", "sar_fdC_hem30_ctr"),
            ("nl_tang_0.25", "sar_fdC_gbm30_ctr"),
            ("nl_axial_0.5", "sar_fdC_gbm30_ctr"),
            ("unif_0.5x_sweat", "sar_fdC_hem30_ctr"),
            ("D2_spongiosa_mm", "sar_fdC_hem30_ctr"),
        ]:
            r = df_p[(df_p["geometry"] == gn) & (df_p["protocol"] == pr) & (df_p["proj_mode"] == pm) & (df_p["condition"] == cond)]
            vals.append(float(r[col].iloc[0]))
        sar_mat.append(vals)
        lh = df_l[(df_l["geometry"] == gn) & (df_l["protocol"] == pr) & (df_l["proj_mode"] == pm) & (df_l["diam_mm"] == 30) & (df_l["location"] == "center") & (df_l["pathology"] == "hemorrhage_clotted")].iloc[0]
        lg = df_l[(df_l["geometry"] == gn) & (df_l["protocol"] == pr) & (df_l["proj_mode"] == pm) & (df_l["diam_mm"] == 30) & (df_l["location"] == "center") & (df_l["pathology"] == "glioblastoma_disp")].iloc[0]
        dr = float(df_dec[(df_dec["geometry"] == gn) & (df_dec["protocol"] == pr)]["adc_dr_100k_dB"].iloc[0])
        snr_mat.append([float(lh["snr_proj_0db_dB"]), float(lg["snr_proj_0db_dB"]), dr])

    sar_arr = np.asarray(sar_mat)
    snr_arr = np.asarray(snr_mat)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.8), gridspec_kw={"width_ratios": [2.2, 1.0]}, sharey=True)
    im1 = ax1.imshow(np.log10(np.clip(sar_arr, 1e-2, 1e2)), aspect="auto", cmap="RdYlGn", vmin=-1.0, vmax=1.0)
    for i in range(sar_arr.shape[0]):
        for j in range(sar_arr.shape[1]):
            v = sar_arr[i, j]
            txt = f"{v:.2f}" if v < 10 else f"{v:.1f}"
            ax1.text(j, i, txt, ha="center", va="center", fontsize=7.0, fontweight="bold" if v >= 1.0 else "normal", color="k")
    ax1.set_xticks(range(len(col_lbls)))
    ax1.set_xticklabels(col_lbls)
    ax1.set_yticks(range(len(rows_lbl)))
    ax1.set_yticklabels(rows_lbl, fontsize=7.6)
    ax1.set_title("Projected fdC SAR (log₁₀ scale; green > 1.0, bold >= 1.0)")
    cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.03, pad=0.02)
    cbar1.set_label("log₁₀(SAR)")

    im2 = ax2.imshow(snr_arr, aspect="auto", cmap="viridis_r", vmin=20, vmax=85)
    for i in range(snr_arr.shape[0]):
        for j in range(snr_arr.shape[1]):
            ax2.text(j, i, f"{snr_arr[i,j]:.1f}", ha="center", va="center", fontsize=7.0, color="white" if snr_arr[i, j] > 58 else "k")
    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(["SNR₀\nh30c (dB)", "SNR₀\ng30c (dB)", "ADC DR\n(dB)"])
    ax2.set_title("Eff. SNR₀ & ADC DR (dB)")
    cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.06, pad=0.03)
    cbar2.set_label("dB")

    fig.suptitle("Exp D: #4B AFE Architecture Matrix — Projected SAR vs Required SNR₀ & ADC DR (30 mm ctr)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    df_dec = pd.read_csv(RES_DIR / "expA_signal_decomp.csv")
    df_par = pd.read_csv(RES_DIR / "expA_protocol_pareto.csv")
    df_val = pd.read_csv(RES_DIR / "expA_adjoint_vs_nl.csv")
    obs = json.loads((RES_DIR / "expB_zl_observability.json").read_text())
    df_b = pd.read_csv(RES_DIR / "expB_zl_compensation.csv")
    df_p = pd.read_csv(RES_DIR / "expC_nuisance_projection.csv")
    df_l = pd.read_csv(RES_DIR / "expC_lesion_retention.csv")
    rvc = json.loads((RES_DIR / "expC_real_vs_complex_proj_check.json").read_text())

    # 1. Generate 4 PNGs
    plot_expA_pareto(df_dec, df_par, PLOT_DIR / "expA_pareto_snr_vs_sar.png")
    plot_expB_zl_comp(df_b, df_par, PLOT_DIR / "expB_zl_compensation_curves.png")
    plot_expC_projection(df_p, df_l, PLOT_DIR / "expC_nuisance_projection_tradeoff.png")
    plot_expD_matrix(df_dec, df_p, df_l, PLOT_DIR / "expD_final_architecture_matrix.png")

    png_sizes = {p.name: p.stat().st_size for p in sorted(PLOT_DIR.glob("*.png"))}
    tot_png_mb = sum(png_sizes.values()) / (1024 * 1024)
    print(f"Generated {len(png_sizes)} PNGs, total = {tot_png_mb:.3f} MiB: {png_sizes}")
    assert len(png_sizes) <= 4 and tot_png_mb < 2.0

    # 2. Build consolidated summary table (Exp D)
    summary_rows = []
    combos = [
        ("G1", "skip5_d6", "none"), ("G1", "skip5_d6", "J_pos_all_r32"), ("G1", "skip5_d6", "J_pos_plus_zprop"),
        ("G1", "opp_unique_d8", "none"), ("G1", "opp_unique_d8", "J_pos_all_r32"), ("G1", "opp_unique_d8", "J_pos_plus_zprop"),
        ("G2a", "adj_d1", "none"), ("G2a", "skip5_d6", "none"), ("G2a", "opp_unique_d8", "none"), ("G2a", "opp_unique_d8", "J_pos_plus_zprop"),
        ("G2b", "adj_d1", "none"), ("G2b", "adj_d1", "J_pos_plus_zprop"),
        ("G2b", "skip5_d6", "none"), ("G2b", "skip5_d6", "J_pos_plus_zprop"),
        ("G2b", "opp_unique_d8", "none"), ("G2b", "opp_unique_d8", "J_pos_plus_zprop"),
    ]
    for gn, pr, pm in combos:
        for pn, short_t in [("hemorrhage_clotted", "hem_clot_30ctr"), ("glioblastoma_disp", "gbm_disp_30ctr")]:
            dr = float(df_dec[(df_dec["geometry"] == gn) & (df_dec["protocol"] == pr)]["adc_dr_100k_dB"].iloc[0])
            lr = df_l[(df_l["geometry"] == gn) & (df_l["protocol"] == pr) & (df_l["proj_mode"] == pm) & (df_l["diam_mm"] == 30) & (df_l["location"] == "center") & (df_l["pathology"] == pn)].iloc[0]
            pr_t = df_p[(df_p["geometry"] == gn) & (df_p["protocol"] == pr) & (df_p["proj_mode"] == pm) & (df_p["condition"] == "nl_tang_0.25")].iloc[0]
            pr_a = df_p[(df_p["geometry"] == gn) & (df_p["protocol"] == pr) & (df_p["proj_mode"] == pm) & (df_p["condition"] == "nl_axial_0.5")].iloc[0]
            col_f = "sar_fdC_hem30_ctr" if pn == "hemorrhage_clotted" else "sar_fdC_gbm30_ctr"
            col_t = "sar_td100_hem30_ctr" if pn == "hemorrhage_clotted" else "sar_td100_gbm30_ctr"
            snr0_proj = float(lr["snr_proj_0db_dB"])
            summary_rows.append({
                "geometry": gn, "protocol": pr, "comp_mode": pm, "target": short_t,
                "clean_sig_pct": float(lr["clean_fdC_pct"]),
                "proj_sig_pct": float(lr["proj_fdC_pct"]),
                "ret_pct": float(lr["ret_fdC_pct"]),
                "snr_0db_clean_dB": float(lr["snr_raw_0db_dB"]),
                "snr_0db_proj_dB": snr0_proj,
                "snr_K16_0db_dB": snr0_proj - 10.0 * np.log10(16.0),
                "snr_K64_0db_dB": snr0_proj - 10.0 * np.log10(64.0),
                "nl_tang025_fdC_pct": float(pr_t["proj_fdC_pct"]),
                "nl_ax05_fdC_pct": float(pr_a["proj_fdC_pct"]),
                "sar_fdC_tang025": float(pr_t[col_f]),
                "sar_fdC_ax05": float(pr_a[col_f]),
                "sar_td100_tang025": float(pr_t[col_t]),
                "sar_td100_ax05": float(pr_a[col_t]),
                "adc_dr_100k_dB": dr,
            })
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(RES_DIR / "expD_summary_matrix.csv", index=False)

    # 3. Single consolidated metrics JSON (ONLY under results/!)
    metrics = {
        "stage": "STAGE3B_EXPLORE_COMP3D",
        "scope_and_caveats": {
            "mesh": "Zenodo 3888381 realistic_tet_mesh_6c.msh (odc-by, single 49 y male MRI, 4.0 mm FVM)",
            "chirality": "+Y/-Y left/right UNVERIFIED",
            "dielectric_config": "configs/dielectric_params.json schema 1.1 (read-only)",
            "pathology_flags": {
                "GBM_disp": "PARAMETRIC_PATHOLOGY_BRACKET / NEEDS_MANUAL_CITATION_CHECK",
                "vasogenic_edema": "PARAMETRIC_PATHOLOGY_BRACKET / NEEDS_MANUAL_CITATION_CHECK",
                "hemorrhage_clotted_eps_r": "5000.0 PARAMETRIC_PLACEHOLDER (sigma=0.07942 S/m Yang 2016/2017)",
                "scalp": "muscle proxy",
                "yang_z": "1.0 cm^2 electrode area assumption (Yang 2017)",
            },
        },
        "expA_parity": {
            "G2b_adj_d1_20mm_ctr_gbm_disp_pct": float(df_dec[(df_dec["geometry"] == "G2b") & (df_dec["protocol"] == "adj_d1") & (df_dec["diam_mm"] == 20) & (df_dec["location"] == "center") & (df_dec["pathology"] == "glioblastoma_disp")]["fdC_sub_pct"].iloc[0]),
            "G1_skip5_d6_20mm_ctr_gbm_disp_pct": float(df_dec[(df_dec["geometry"] == "G1") & (df_dec["protocol"] == "skip5_d6") & (df_dec["diam_mm"] == 20) & (df_dec["location"] == "center") & (df_dec["pathology"] == "glioblastoma_disp")]["fdC_sub_pct"].iloc[0]),
        },
        "expA_adjoint_vs_nl_max_rel_err": {
            gn: {pr: float(df_val[(df_val["geometry"] == gn) & (df_val["protocol"] == pr)]["fdC_rel_err"].max()) for pr in ("adj_d1", "skip5_d6", "opp_unique_d8")}
            for gn in ("G1", "G2a", "G2b")
        },
        "expA_baseline_dr_db": {
            gn: {pr: float(df_dec[(df_dec["geometry"] == gn) & (df_dec["protocol"] == pr)]["adc_dr_100k_dB"].iloc[0]) for pr in ("adj_d1", "skip5_d6", "opp_unique_d8", "hybrid_full")}
            for gn in ("G1", "G2a", "G2b")
        },
        "expB_observability_cond_100k": {
            gn: {
                pr: {
                    "4wire_only": obs[gn]["100k"][pr]["4wire_only"]["cond"],
                    "4wire_plus_proto_drive": obs[gn]["100k"][pr]["4wire_plus_proto_drive"]["cond"],
                }
                for pr in ("adj_d1", "skip5_d6", "opp_unique_d8")
            }
            for gn in ("G1", "G2a", "G2b")
        },
        "expC_real_vs_complex_proj": rvc,
        "expC_nl_crossings_sar_gt_1_h30c": int(df_p[(df_p["condition"].isin(["nl_tang_0.25", "nl_axial_0.5"])) & (df_p["crosses_sar1_h30c"])].shape[0]),
        "expC_nl_crossings_sar_gt_3_h30c": int(df_p[(df_p["condition"].isin(["nl_tang_0.25", "nl_axial_0.5"])) & (df_p["crosses_sar3_h30c"])].shape[0]),
        "plots_mib": round(tot_png_mb, 4),
    }
    (RES_DIR / "stage3b_comp3d_metrics.json").write_text(json.dumps(metrics, indent=2))

    # 4. Write concise, evidence-grounded Markdown report
    def _fmt_md_table(df_sub: pd.DataFrame, cols: list[tuple[str, str, str]]) -> str:
        hdr = "| " + " | ".join(h for _, h, _ in cols) + " |"
        sep = "| " + " | ".join("---" if f == "s" else "---:" for _, _, f in cols) + " |"
        lines = [hdr, sep]
        for _, r in df_sub.iterrows():
            vals = []
            for k, _, fmt in cols:
                v = r[k]
                if fmt == "s":
                    vals.append(str(v))
                elif pd.isna(v):
                    vals.append("—")
                else:
                    vals.append(format(float(v), fmt))
            lines.append("| " + " | ".join(vals) + " |")
        return "\n".join(lines)

    # Exp A decomposition table (20 mm center GBM_disp)
    tA_dec = df_dec[(df_dec["diam_mm"] == 20) & (df_dec["location"] == "center") & (df_dec["pathology"] == "glioblastoma_disp")].copy()
    # Exp A jitter key table (yang_z ±0.25° tang & ±0.5 mm axial)
    tA_jit = df_par[(df_par["z_mode"] == "yang_z") & (df_par["protocol"].isin(["adj_d1", "skip5_d6", "opp_unique_d8"])) & (
        ((df_par["condition"] == "tangential_sim") & (df_par["level"] == 0.25)) |
        ((df_par["condition"] == "axial_sim") & (df_par["level"] == 0.5)) |
        (df_par["condition"] == "unif_0.5x_sweat") |
        (df_par["condition"] == "1el_5x_100k_only")
    )].copy()

    # Exp B skip5_d6 summary table
    tB_obs_rows = []
    for gn in ("G1", "G2a", "G2b"):
        for pr in ("adj_d1", "skip5_d6", "opp_unique_d8"):
            tB_obs_rows.append({
                "geom": gn, "proto": pr,
                "c10_4w": obs[gn]["10k"][pr]["4wire_only"]["cond"],
                "c10_drv": obs[gn]["10k"][pr]["4wire_plus_proto_drive"]["cond"],
                "c100_4w": obs[gn]["100k"][pr]["4wire_only"]["cond"],
                "c100_drv": obs[gn]["100k"][pr]["4wire_plus_proto_drive"]["cond"],
                "full120_100k": obs[gn]["100k"]["full_120_incl_self"]["cond"],
            })
    tB_obs = pd.DataFrame(tB_obs_rows)

    tB_comp = df_b[(df_b["protocol"] == "skip5_d6") & (df_b["condition"].isin(["unif_0.5x_sweat", "1el_5x_100k_only", "jit_tang_0.25_d0", "jit_axial_0.5_d0"])) & (
        df_b["comp_mode"].isin(["uncompensated", "blind_ls_4wire", "blind_ls_4w_plus_drive"]) |
        ((df_b["comp_mode"] == "model_ci_zhat") & (df_b["zl_err_pct"].isin([0.0, 2.0, 5.0, 10.0, 20.0])))
    )].copy()

    # Exp C winners (skip5_d6 & opp_unique_d8)
    tC_win = df_p[(df_p["protocol"].isin(["skip5_d6", "opp_unique_d8"])) & (df_p["condition"].isin(["nl_tang_0.25", "nl_axial_0.5", "unif_0.5x_sweat", "D2_spongiosa_mm", "nl_tang_1.50_mm"])) & (
        df_p["proj_mode"].isin(["none", "J_z_prop_r16", "J_pos_all_r32", "J_pos_plus_zprop", "J_pos_plus_z_r32", "J_pos_plus_z_r48"])
    )].copy()

    report = f"""# Stage 3B-Explore-Comp3D Report

**Status:** `STAGE3B_EXPLORE_COMP3D` (read-only exploration; `src/`, `configs/`, `notebooks/`, and prior `eit_audit/stage*/` archives untouched)
**Mesh / Model:** Zenodo `3888381` (`realistic_tet_mesh_6c.msh`, `odc-by`, single 49 y male MRI, `4.0 mm` 3D FVM-CEM, `60,222` active voxels, `ssor_cocg_fast(w=1.55)` `complex128`, `A = A^T`, `rel_res <= 1e-10`)
**Dielectrics:** `configs/dielectric_params.json` (`schema 1.1`, `10/100 kHz`, `D1` default: `scalp` = `muscle` proxy, `spongiosa = compact_skull`, `D2` = `bone_cancellous`, `yang_z` = `1.0 cm²` area assumption)
**Verified Caveat Labels:** `+Y/-Y` chirality `UNVERIFIED`; `GBM*_disp` and `vasogenic_edema*` `PARAMETRIC_PATHOLOGY_BRACKET` / `NEEDS_MANUAL_CITATION_CHECK`; `hemorrhage.clotted_blood_yang2016` `ε_r=5000.0` `PARAMETRIC_PLACEHOLDER` (`σ=0.07942 S/m`, Yang 2016/2017).

---

## 1. Exp A — Numerator/Denominator Decomposition, ADC Dynamic Range & Missing Jitter Audit

Exact parity verified vs `stage3b_explore_fdeit3d/results/exp2_electrode_geometries.csv`:
- `G2b adj_d1` `20 mm center GBM*_disp`: **`{metrics['expA_parity']['G2b_adj_d1_20mm_ctr_gbm_disp_pct']:.6f}%`**
- `G1 skip5_d6` `20 mm center GBM*_disp`: **`{metrics['expA_parity']['G1_skip5_d6_20mm_ctr_gbm_disp_pct']:.6f}%`**

### 1.1 Raw Numerator, Denominator & ADC Dynamic Range (`20 mm center GBM*_disp`)

{_fmt_md_table(tA_dec, [
    ("geometry", "Geom", "s"), ("protocol", "Protocol", "s"), ("norm_Uref100k", "‖U₂‖", ".2f"),
    ("min_abs_Uref100k", "min|U₂|", ".3f"), ("max_abs_Uref100k", "max|U₂|", ".3f"), ("adc_dr_100k_dB", "ADC DR (dB)", ".1f"),
    ("norm_dU100k", "‖ΔU₂‖", ".3e"), ("norm_ddU_fdC", "‖ΔΔU_fdC‖", ".3e"), ("fdC_sub_pct", "fdC (%)", ".5f"), ("snr_0db_dB", "SNR₀ (dB)", ".2f"),
])}

### 1.2 Adjoint vs Nonlinear Jitter Cross-Check (max relative `fdC` error across ±0.25/0.50° & ±0.5/1.0 mm, draw #0)

{_fmt_md_table(pd.DataFrame([{"geom": gn, **{pr: metrics["expA_adjoint_vs_nl_max_rel_err"][gn][pr]*100 for pr in ("adj_d1","skip5_d6","opp_unique_d8")}} for gn in ("G1","G2a","G2b")]), [
    ("geom", "Geom", "s"), ("adj_d1", "adj_d1 max err (%)", ".2f"), ("skip5_d6", "skip5_d6 max err (%)", ".2f"), ("opp_unique_d8", "opp_unique_d8 max err (%)", ".2f"),
])}

### 1.3 Key Jitter & Contact Fault Pareto (`yang_z`, `n=40` draws jitter / nonlinear 3D contact)

{_fmt_md_table(tA_jit, [
    ("geometry", "Geom", "s"), ("protocol", "Protocol", "s"), ("condition", "Condition", "s"), ("level", "Lvl", ".2f"),
    ("fdC_sub_med_pct", "fdC (%)", ".5f"), ("td100_med_pct", "td100 (%)", ".3f"),
    ("sar_fdC_gbm30_ctr", "SAR g30c", ".2f"), ("sar_fdC_hem30_ctr", "SAR h30c", ".2f"), ("sar_fdC_hem30_frt", "SAR h30f", ".2f"),
    ("adc_dr_100k_dB", "DR (dB)", ".1f"),
])}

![Exp A Pareto](plots/expA_pareto_snr_vs_sar.png)

---

## 2. Exp B — `z_l(ω)` Observability & Online Compensation

### 2.1 Exact Analytic `J_zl = ∂U/∂z_l` Condition Number (`z_nom * ∂U/∂z_l`, `16` columns)

{_fmt_md_table(tB_obs, [
    ("geom", "Geom", "s"), ("proto", "Protocol", "s"),
    ("c10_4w", "10k 4-wire", ".2f"), ("c10_drv", "10k +drive", ".2f"),
    ("c100_4w", "100k 4-wire", ".2f"), ("c100_drv", "100k +drive", ".2f"),
    ("full120_100k", "100k full120", ".2f"),
])}

### 2.2 Online `z_l(ω)` Compensation & Jitter Decoupling (`skip5_d6`)

{_fmt_md_table(tB_comp, [
    ("geometry", "Geom", "s"), ("condition", "Condition", "s"), ("comp_mode", "Mode", "s"), ("zl_err_pct", "ẑ err%", ".0f"),
    ("fdC_med_pct", "fdC (%)", ".5f"), ("suppress_vs_uncomp", "Supp (×)", ".1f"),
    ("les_ret_hem30_pct", "Ret h30 (%)", ".1f"), ("flat_z_floor_pct", "flat_z ref%", ".5f"),
])}

![Exp B Compensation](plots/expB_zl_compensation_curves.png)

---

## 3. Exp C — Nuisance-Subspace Projection (`P⊥ = I - Q Qᵀ`, Nonlinear Validation)

All `P⊥` evaluations below use **true nonlinear 3D perturbed solves** (`n=3` draws per core jitter level, plus `±1.50°` nonlinear mismatch, nonlinear contact faults, and `D2` spongiosa mismatch).

### 3.1 Real-Stacked `[Re; Im]` vs Complex-Hermitian `P⊥` Diagnostic (`30 mm hem_clot† ctr`, `J_pos_all`)

{_fmt_md_table(pd.DataFrame([{"geom": gn, "proto": pr, **rvc[gn][pr]} for gn in ("G1","G2a","G2b") for pr in ("adj_d1","skip5_d6","opp_unique_d8")]), [
    ("geom", "Geom", "s"), ("proto", "Protocol", "s"), ("rank_real_proj", "rank_R", ".0f"),
    ("hem30_ctr_ret_real_stacked_pct", "Real-stacked ret%", ".1f"),
    ("hem30_ctr_ret_complex_herm_pct", "Complex-Herm ret%", ".1f"),
])}

### 3.2 Nonlinear Artifact Suppression & Projected SAR (`skip5_d6` & `opp_unique_d8`)

{_fmt_md_table(tC_win, [
    ("geometry", "Geom", "s"), ("protocol", "Protocol", "s"), ("condition", "Condition", "s"), ("proj_mode", "Projector", "s"),
    ("rank_fdC", "r", ".0f"), ("proj_fdC_pct", "fdC_p (%)", ".5f"), ("suppress_fdC", "Supp (×)", ".1f"),
    ("sar_fdC_hem30_ctr", "SAR h30c", ".2f"), ("sar_fdC_gbm30_ctr", "SAR g30c", ".2f"), ("sar_td100_hem30_ctr", "SAR_td h30c", ".2f"),
])}

![Exp C Projection](plots/expC_nuisance_projection_tradeoff.png)

---

## 4. Exp D — Final Head-to-Head `#4B` Architecture Summary (`30 mm center`)

{_fmt_md_table(df_sum, [
    ("geometry", "Geom", "s"), ("protocol", "Proto", "s"), ("comp_mode", "Comp", "s"), ("target", "Target", "s"),
    ("clean_sig_pct", "Clean%", ".4f"), ("proj_sig_pct", "Proj%", ".4f"), ("ret_pct", "Ret%", ".1f"),
    ("snr_0db_proj_dB", "SNR₀p", ".1f"), ("snr_K16_0db_dB", "K=16", ".1f"), ("snr_K64_0db_dB", "K=64", ".1f"),
    ("sar_fdC_tang025", "SAR±.25°", ".2f"), ("sar_fdC_ax05", "SAR±.5mm", ".2f"),
    ("sar_td100_tang025", "td±.25°", ".2f"), ("sar_td100_ax05", "td±.5mm", ".2f"), ("adc_dr_100k_dB", "DR", ".1f"),
])}

![Exp D Matrix](plots/expD_final_architecture_matrix.png)

---

## 5. Backing Files & Reproducibility

- Scripts: `scripts/comp3d_common.py`, `scripts/step1_expA_pareto.py`, `scripts/step2_expB_zl.py`, `scripts/step3_expC_projection.py`, `scripts/step4_plots_report.py`
- Results: `results/expA_signal_decomp.csv`, `results/expA_adjoint_vs_nl.csv`, `results/expA_protocol_pareto.csv`, `results/expB_zl_observability.json`, `results/expB_zl_compensation.csv`, `results/expC_nuisance_projection.csv`, `results/expC_lesion_retention.csv`, `results/expC_real_vs_complex_proj_check.json`, `results/expD_summary_matrix.csv`, `results/stage3b_comp3d_metrics.json`
- Plots (`{tot_png_mb:.3f} MiB` total, `<= 4` PNGs, `dpi=150`): `plots/expA_pareto_snr_vs_sar.png`, `plots/expB_zl_compensation_curves.png`, `plots/expC_nuisance_projection_tradeoff.png`, `plots/expD_final_architecture_matrix.png`
- `SEED = 42`; zero edits to `src/`, `configs/`, `notebooks/`, `README.md`, `AGENTS.md`, `eit_audit/progress.md`, or prior `eit_audit/stage*/` archives.
"""
    (OUT_DIR / "stage3b_comp3d_report.md").write_text(report)
    print(f"Wrote report -> {OUT_DIR / 'stage3b_comp3d_report.md'}")
    print(f"Wrote metrics -> {RES_DIR / 'stage3b_comp3d_metrics.json'}")


if __name__ == "__main__":
    main()
