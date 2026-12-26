"""Generate 4 crisp publication-grade figures (dpi=150, < 2 MB total) for Stage 3B-Explore-CEM."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
EXP_DIR = SCRIPT_DIR.parent
RES_DIR = EXP_DIR / "results"
PLOT_DIR = EXP_DIR / "plots"
sys.path.insert(0, str(SCRIPT_DIR))

from cem_fem import build_head_mesh

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.0,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.28,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = {
    "adj_d1": "#2B5B84",
    "skip3_d4": "#D95F02",
    "skip5_d6": "#1B9E77",
    "opp_unique": "#7570B3",
    "hybrid_full": "#E7298A",
    "Ridge_xy": "#5E6B78",
    "GN_Tikhonov_abs": "#1B9E77",
}


def plot_exp0_mesh_and_verify() -> None:
    ver = json.loads((RES_DIR / "step0_verification.json").read_text())
    head_c = build_head_mesh(a=0.095, b=0.081, n_per_period=8, edges_per_el=2, fine=False)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.2, 4.7), dpi=150)

    # Panel A: 4-layer elliptical anatomical mesh + resolved 2-edge electrodes
    triang = mtri.Triangulation(head_c.node[:, 0] * 1e3, head_c.node[:, 1] * 1e3, head_c.element)
    # Brain=0, CSF=1, Skull=2, Scalp=3
    cmap = matplotlib.colors.ListedColormap(["#E6D5D5", "#4BA3C7", "#D9D2C5", "#E8B89A"])
    ax0.tripcolor(triang, facecolors=head_c.tri_region, cmap=cmap, vmin=0, vmax=3, edgecolors="#555555", linewidth=0.18)
    for l in range(head_c.n_el):
        for (i_n, j_n) in head_c.el_edges[l]:
            xs = [head_c.node[i_n, 0] * 1e3, head_c.node[j_n, 0] * 1e3]
            ys = [head_c.node[i_n, 1] * 1e3, head_c.node[j_n, 1] * 1e3]
            ax0.plot(xs, ys, color="#111111", linewidth=3.4, solid_capstyle="butt", zorder=5)
        # Label every 2nd electrode cleanly outside boundary
        mid_n = head_c.el_edges[l][0, 1]
        px, py = head_c.node[mid_n, 0] * 1e3, head_c.node[mid_n, 1] * 1e3
        ax0.text(px * 1.11, py * 1.12, f"e{l}", ha="center", va="center", fontsize=7.0, color="#111111")
    ax0.set_aspect("equal")
    ax0.set_xlim(-118, 118)
    ax0.set_ylim(-106, 106)
    ax0.set_xlabel("x (mm)")
    ax0.set_ylabel("y (mm)")
    ax0.set_title("A. 4-Layer Elliptical CEM Head (a=95, b=81 mm)")
    ax0.grid(False)
    leg_patches = [
        Patch(facecolor="#E6D5D5", edgecolor="#555", label="Brain (0.107 S/m, r<=0.72)"),
        Patch(facecolor="#4BA3C7", edgecolor="#555", label="CSF (1.79 S/m, 0.72-0.76)"),
        Patch(facecolor="#D9D2C5", edgecolor="#555", label="Skull (0.010 S/m, 0.76-0.85)"),
        Patch(facecolor="#E8B89A", edgecolor="#555", label="Scalp (0.33 S/m, 0.85-1.00)"),
        Patch(facecolor="#111111", label="16 Electrodes (2 edges ea.)"),
    ]
    ax0.legend(handles=leg_patches, loc="lower center", bbox_to_anchor=(0.5, -0.34), ncol=2, frameon=True, fontsize=7.4)

    # Panel B: PEM limiting convergence + invariant annotations
    df_p = pd.DataFrame(ver["pem_convergence"])
    ax1.loglog(df_p["width_deg"], df_p["rel_err_vs_pem"], "o-", color="#2B5B84", linewidth=2.0, markersize=6.0, label="CEM (z_l=1e-7) vs PEM")
    # O(w) reference guide line
    w_ref = np.array([df_p["width_deg"].min(), df_p["width_deg"].max()])
    y_ref = df_p["rel_err_vs_pem"].iloc[-1] * (w_ref / w_ref[0])
    ax1.loglog(w_ref, y_ref, "--", color="#888888", linewidth=1.2, label="O(width) slope")
    ax1.set_xlabel("Electrode Angular Width (deg)")
    ax1.set_ylabel("||U_CEM - V_PEM||_2 / ||V_PEM||_2")
    ax1.set_title("B. PEM Limiting Convergence & Verified Invariants")
    ax1.legend(loc="upper left", frameon=True)
    inv = ver["invariants"]
    note = (
        f"4-layer head + 50x non-unif. z_l:\n"
        f"  Symmetry |K-K^T|   : {inv['matrix_symmetry_max_abs']:.1e}\n"
        f"  Zero-sum |sum U_l| : {inv['zero_sum_gauge_max_abs']:.1e}\n"
        f"  Current cons. err  : {inv['current_recovery_max_abs']:.1e}\n"
        f"  Reciprocity (rel)  : {inv['reciprocity_max_rel']:.1e}\n"
        f"  Adjoint J vs 4-FD  : {inv['jacobian_fd_max_rel_err']:.1e}\n"
        f"  vs pyEIT norm ratio: {ver['pyeit_norm_ratio']:.4f}"
    )
    ax1.text(
        0.97, 0.06, note, transform=ax1.transAxes,
        ha="right", va="bottom", fontsize=7.6, family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F7F9FB", edgecolor="#CBD5E1"),
    )

    fig.subplots_adjust(bottom=0.25, wspace=0.28, top=0.89, left=0.07, right=0.97)
    fig.suptitle("Stage 3B-Explore-CEM: Exact 2D CEM Solver Verification", fontsize=11.5, fontweight="bold")
    fig.savefig(PLOT_DIR / "exp0_cem_verification_and_mesh.png", dpi=150)
    plt.close(fig)


def plot_exp1_contact_swings() -> None:
    df = pd.read_csv(RES_DIR / "exp1b_dynamic_zl_swings.csv")
    df_c = df[(df["mode"] == "cranial_4layer") & (df["case"] == "1el_e0")].copy()
    df_2 = df[(df["mode"] == "cranial_4layer") & (df["case"] == "2el_e0e1") & (df["z_mult"] == 5.0)].copy()

    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(13.2, 4.3), dpi=150)

    # Panel A: 1-el loose contact false shift (unmasked vs masked)
    for pn, lbl in [("adj_d1", "adj_d1"), ("skip3_d4", "skip3_d4"), ("opp_unique", "opp_unique")]:
        s = df_c[df_c["protocol"] == pn].sort_values("z_mult")
        ax0.plot(s["z_mult"], s["false_shift_unmasked_pct"], "o-", color=COLORS[pn], linewidth=1.9, label=f"{lbl} (unmasked)")
        ax0.plot(s["z_mult"], s["false_shift_masked_pct"], "s--", color=COLORS[pn], linewidth=1.4, alpha=0.85, label=f"{lbl} (masked)")
    ax0.axhline(0.194, color="#333333", linestyle=":", linewidth=1.3, label="10 mm tumor (skip3)")
    ax0.set_xscale("log")
    ax0.set_xlabel("Loose Electrode z_k Multiplier (x z_0)")
    ax0.set_ylabel("Normal False Shift ||dU||_2 / ||U_ref||_2 (%)")
    ax0.set_title("A. 1-El Loose Contact (Cranial 4-Layer)")
    ax0.set_ylim(0, 0.37)

    # Panel B: Signal-to-Artifact Ratio (SAR) unmasked vs masked
    for pn in ["adj_d1", "skip3_d4", "opp_unique"]:
        s = df_c[df_c["protocol"] == pn].sort_values("z_mult")
        ax1.plot(s["z_mult"], s["sar_near_unmasked"], "o-", color=COLORS[pn], linewidth=1.9)
        ax1.plot(s["z_mult"], s["sar_near_masked"], "s--", color=COLORS[pn], linewidth=1.4, alpha=0.85)
    ax1.axhline(1.0, color="#B91C1C", linestyle=":", linewidth=1.4, label="SAR = 1.0 (parity)")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlabel("Loose Electrode z_k Multiplier (x z_0)")
    ax1.set_ylabel("Tumor / Artifact Ratio (SAR)")
    ax1.set_title("B. Channel-Masking Rescue (Near Tumor)")
    ax1.legend(loc="upper right", frameon=True)

    # Panel C: 2-el 5x loose contact & uncalibrated sweat bar summary
    x = np.arange(3)
    w = 0.25
    pn_order = ["adj_d1", "skip3_d4", "opp_unique"]
    unm = [float(df_2[df_2["protocol"] == p]["false_shift_unmasked_pct"].iloc[0]) for p in pn_order]
    msk = [float(df_2[df_2["protocol"] == p]["false_shift_masked_pct"].iloc[0]) for p in pn_order]
    tum = [float(df_2[df_2["protocol"] == p]["tumor_near_masked_pct"].iloc[0]) for p in pn_order]
    ax2.bar(x - w, unm, width=w, color="#C2410C", label="2-el 5x unmasked")
    ax2.bar(x, msk, width=w, color="#F59E0B", label="2-el 5x masked (shunt)")
    ax2.bar(x + w, tum, width=w, color="#1B9E77", label="10 mm tumor (masked)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(pn_order)
    ax2.set_ylabel("Relative Shift ||dU||_2 / ||U_ref||_2 (%)")
    ax2.set_title("C. 2-Adjacent 5x Loose Electrodes (Cranial)")
    ax2.legend(loc="upper right", frameon=True, fontsize=7.6)

    # Shared legend for Panels A/B
    h0, l0 = ax0.get_legend_handles_labels()
    fig.legend(h0, l0, loc="lower center", bbox_to_anchor=(0.35, 0.01), ncol=4, frameon=True, fontsize=7.6)
    fig.subplots_adjust(bottom=0.23, top=0.85, wspace=0.28, left=0.06, right=0.98)
    fig.suptitle("Exp 1: Dynamic Contact Impedance Swings & Passive-Shunt Residual (z_0 = 0.01 Ohm*m^2)", fontsize=11.0, fontweight="bold")
    fig.savefig(PLOT_DIR / "exp1_contact_impedance_swings.png", dpi=150)
    plt.close(fig)


def plot_exp2_dual_shunting() -> None:
    df = pd.read_csv(RES_DIR / "exp2a_4layer_dual_shunting.csv")
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.6, 4.6), dpi=150)

    models = ["hom", "2layer", "3layer", "4layer"]
    model_labels = ["Homog.\n(Brain)", "2-Layer\n(Sk+Br)", "3-Layer\n(+CSF)", "4-Layer\n(+Scalp+CSF)"]
    x = np.arange(len(models))
    w = 0.19
    p_order = ["adj_d1", "skip3_d4", "skip5_d6", "opp_unique"]

    for ax, kind, title in [
        (ax0, "tumor", "A. 10 mm Mid Tumor (r=0.40, sigma=0.375 S/m)"),
        (ax1, "edema", "B. 10 mm Mid Edema (r=0.40, sigma=0.135 S/m)"),
    ]:
        sub = df[(df["kind"] == kind) & (df["depth"] == "mid")]
        for i, pn in enumerate(p_order):
            vals = [float(sub[(sub["head_model"] == m) & (sub["protocol"] == pn)]["rel_shift_pct_mean"].iloc[0]) for m in models]
            ax.bar(x + (i - 1.5) * w, vals, width=w, color=COLORS[pn], label=pn)
        ax.axhline(1.000, color="#DC2626", linestyle="--", linewidth=1.2, label="40 dB floor (1.00%)")
        ax.axhline(0.316, color="#7C2D12", linestyle=":", linewidth=1.3, label="50 dB floor (0.316%)")
        ax.axhline(0.100, color="#0F766E", linestyle="-.", linewidth=1.2, label="60 dB floor (0.100%)")
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(model_labels)
        ax.set_ylabel("Mean Relative Shift ||dU||_2 / ||U_ref||_2 (%)")
        ax.set_title(title)
        ax.set_ylim(0.015, 4.5)

    h, l = ax0.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, 0.01), ncol=7, frameon=True, fontsize=7.6)
    fig.subplots_adjust(bottom=0.22, top=0.86, wspace=0.24, left=0.07, right=0.98)
    fig.suptitle("Exp 2A: Dual Shunting Attenuation (PARAMETRIC_4LAYER_SINGLE_RANGE_LITERATURE_APPROX)", fontsize=11.0, fontweight="bold")
    fig.savefig(PLOT_DIR / "exp2_4layer_dual_shunting.png", dpi=150)
    plt.close(fig)


def plot_exp2_localization() -> None:
    df = pd.read_csv(RES_DIR / "exp2b_4layer_localization.csv")
    df_ext = pd.read_csv(RES_DIR / "exp2c_gn_lam_and_60db_check.csv")
    sub = df[df["head_model"] == "4layer"].copy()
    p_order = ["adj_d1", "skip3_d4", "skip5_d6", "hybrid_full"]
    x = np.arange(len(p_order))
    w = 0.20

    fig, (ax0, ax1, ax2) = plt.subplots(1, 3, figsize=(14.0, 4.6), dpi=150)

    series = [
        ("Ridge_xy", 40.0, "#94A3B8", "Ridge (40 dB)"),
        ("GN_Tikhonov_abs", 40.0, "#6EE7B7", "GN lam<=0.5 (40 dB)"),
        ("Ridge_xy", 50.0, "#334155", "Ridge (50 dB)"),
        ("GN_Tikhonov_abs", 50.0, "#047857", "GN lam<=0.5 (50 dB)"),
    ]
    for i, (meth, snr, col, lbl) in enumerate(series):
        vals_pe = [float(sub[(sub["protocol"] == p) & (sub["method"] == meth) & (sub["snr_db"] == snr)]["pe_r_mean"].iloc[0]) for p in p_order]
        vals_s8 = [float(sub[(sub["protocol"] == p) & (sub["method"] == meth) & (sub["snr_db"] == snr)]["s8_acc"].iloc[0]) for p in p_order]
        ax0.bar(x + (i - 1.5) * w, vals_pe, width=w, color=col, edgecolor="#1F2937", linewidth=0.5, label=lbl)
        ax1.bar(x + (i - 1.5) * w, vals_s8, width=w, color=col, edgecolor="#1F2937", linewidth=0.5, label=lbl)

    ax0.set_xticks(x)
    ax0.set_xticklabels(p_order, fontsize=8.0)
    ax0.set_ylabel("Mean Position Error PE/R (lower better)")
    ax0.set_title("A. PE/R: Capped GN (lam<=0.5) vs Ridge")
    ax0.set_ylim(0, 0.50)

    ax1.axhline(0.125, color="#DC2626", linestyle=":", linewidth=1.2, label="Random (1/8 = 0.125)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(p_order, fontsize=8.0)
    ax1.set_ylabel("8-Sector Accuracy S8 (higher better)")
    ax1.set_title("B. S8 Acc: Capped GN vs Ridge (n=300)")
    ax1.set_ylim(0, 0.52)

    # Panel C: Extended lambda (lam=50-200) rescue at 50 dB & 60 dB (PE/R)
    cats = ["skip5\n50 dB", "hybrid\n50 dB", "skip5\n60 dB", "hybrid\n60 dB"]
    xc = np.arange(len(cats))
    wc = 0.25
    keys = [("skip5_d6", 50.0), ("hybrid_full", 50.0), ("skip5_d6", 60.0), ("hybrid_full", 60.0)]
    r_vals = [float(df_ext[(df_ext["protocol"] == p) & (df_ext["snr_db"] == s) & (df_ext["method"] == "Ridge_xy")]["pe_r_mean"].iloc[0]) for p, s in keys]
    g_vals = [float(df_ext[(df_ext["protocol"] == p) & (df_ext["snr_db"] == s) & (df_ext["method"] == "GN_Tikh_ext_lam")]["pe_r_mean"].iloc[0]) for p, s in keys]
    t_vals = [float(df_ext[(df_ext["protocol"] == p) & (df_ext["snr_db"] == s) & (df_ext["method"] == "GN_Tikh_tumor_only")]["pe_r_mean"].iloc[0]) for p, s in keys]
    ax2.bar(xc - wc, r_vals, width=wc, color="#334155", edgecolor="#1F2937", linewidth=0.5, label="Ridge (all)")
    ax2.bar(xc, g_vals, width=wc, color="#047857", edgecolor="#1F2937", linewidth=0.5, label="GN lam=50-200 (all)")
    ax2.bar(xc + wc, t_vals, width=wc, color="#D97706", edgecolor="#1F2937", linewidth=0.5, label="GN lam=50-200 (tumor)")
    for xi, gv, tv in zip(xc, g_vals, t_vals):
        ax2.text(xi, gv + 0.008, f"{gv:.2f}", ha="center", va="bottom", fontsize=6.8, color="#065F46")
        ax2.text(xi + wc, tv + 0.008, f"{tv:.2f}", ha="center", va="bottom", fontsize=6.8, color="#92400E")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(cats, fontsize=8.0)
    ax2.set_ylabel("Mean Position Error PE/R (lower better)")
    ax2.set_title("C. Extended lam=50-200 & 60 dB Rescue")
    ax2.set_ylim(0, 0.36)
    ax2.legend(loc="upper right", frameon=True, fontsize=7.4)

    h, l = ax1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.35, 0.01), ncol=5, frameon=True, fontsize=7.8)
    fig.subplots_adjust(bottom=0.20, top=0.85, wspace=0.27, left=0.055, right=0.985)
    fig.suptitle("Exp 2B/2C: 4-Layer Anatomical Head Localization (head_coarse -> head_fine)", fontsize=11.0, fontweight="bold")
    fig.savefig(PLOT_DIR / "exp2_4layer_localization_gn_vs_ridge.png", dpi=150)
    plt.close(fig)


def main() -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    plot_exp0_mesh_and_verify()
    plot_exp1_contact_swings()
    plot_exp2_dual_shunting()
    plot_exp2_localization()
    total_kb = 0.0
    for p in sorted(PLOT_DIR.glob("*.png")):
        kb = p.stat().st_size / 1024.0
        total_kb += kb
        print(f"Saved {p.name:42s}: {kb:6.1f} KiB")
    print(f"Total PNG size: {total_kb:.1f} KiB")


if __name__ == "__main__":
    main()
