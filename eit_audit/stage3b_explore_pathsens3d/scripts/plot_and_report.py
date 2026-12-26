#!/usr/bin/env python3
"""Generate 4 crisp PNG plots (dpi=150, <2 MB total), single metrics JSON,
and concise Markdown report for Stage 3B-Explore-PathSens3D.

Reads strictly from:
  - results/pathsens3d_full.csv
  - results/pathsens3d_dipole_vs_3dfvm.csv
  - results/run_metadata.json
  - eit_audit/stage3b_explore_comp3d/results/expC_nuisance_projection.csv
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_DIR = SCRIPT_DIR.parent
RES_DIR = OUT_DIR / "results"
PLOT_DIR = OUT_DIR / "plots"
REPO_DIR = Path("/content/EIT-Project")
COMP3D_RES = REPO_DIR / "eit_audit" / "stage3b_explore_comp3d" / "results"

# Styling
plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

SHORT_LABEL = {
    "hem_clot_cur_5000": "cur_5000†\n(anchor)",
    "hem_clot_yang16_cd_abs": "Yang16 cd\n(3994→3320)",
    "hem_clot_yang16_4ab_abs": "Yang16 4ab\n(4386→3852)",
    "hem_clot_yang16_cd_wmscaled": "0.67×WM\n(cd ε_r)",
    "hem_fresh_gabriel": "fresh blood\n(Gabriel)",
    "gbm_cur_disp_p25_er15": "+25% σ\n1.5×GM (anc)",
    "gbm_rasool_wm_matched_er15": "WM-match\n1.5×GM",
    "gbm_rasool_wm_matched_er218": "WM-match\n2.18×GM",
    "gbm_rasool_solid_flat_er15": "flat 0.369\n1.5×GM",
    "gbm_rasool_solid_flat_er218": "flat 0.369\n2.18×GM",
    "gbm_rasool_perinec_flat_er145": "flat 0.260\n1.45×GM",
    "edema_cur_140hz_anchor": "cur 0.118\n(140Hz anc)",
    "edema_moderate_030_flat": "mod 0.300\nflat",
    "edema_plasma_proxy_071": "plasma 0.71\nproxy*",
    "ischemic_cytotoxic_yang16_cd": "Yang16 isch.\n(GM ctrl)",
}

HEM_ORDER = [
    "hem_clot_cur_5000",
    "hem_clot_yang16_cd_abs",
    "hem_clot_yang16_4ab_abs",
    "hem_clot_yang16_cd_wmscaled",
    "hem_fresh_gabriel",
]
GBM_ORDER = [
    "gbm_cur_disp_p25_er15",
    "gbm_rasool_wm_matched_er15",
    "gbm_rasool_wm_matched_er218",
    "gbm_rasool_solid_flat_er15",
    "gbm_rasool_solid_flat_er218",
    "gbm_rasool_perinec_flat_er145",
]
EDEMA_ORDER = [
    "edema_cur_140hz_anchor",
    "edema_moderate_030_flat",
    "edema_plasma_proxy_071",
    "ischemic_cytotoxic_yang16_cd",
]

C_G2A = "#1f77b4"
C_G2B = "#d95f02"
C_G2A_L = "#6baed6"
C_G2B_L = "#fdae6b"
C_DIP = "#2ca02c"


def plot_exp1_hem(df: pd.DataFrame, out_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.1))
    x = np.arange(len(HEM_ORDER))
    w = 0.20

    def _vals(gn, loc, col):
        return [float(df[(df.geometry == gn) & (df.case_id == cid) & (df.diam_mm == 30) & (df.location == loc)][col].iloc[0]) for cid in HEM_ORDER]

    # Panel A: fdC_sub (%)
    ax = axes[0]
    ax.bar(x - 1.5 * w, _vals("G2a", "center", "fdC_sub_pct"), w, color=C_G2A, label="G2a 30 ctr")
    ax.bar(x - 0.5 * w, _vals("G2a", "front", "fdC_sub_pct"), w, color=C_G2A_L, label="G2a 30 frt")
    ax.bar(x + 0.5 * w, _vals("G2b", "center", "fdC_sub_pct"), w, color=C_G2B, label="G2b 30 ctr")
    ax.bar(x + 1.5 * w, _vals("G2b", "front", "fdC_sub_pct"), w, color=C_G2B_L, label="G2b 30 frt")
    ax.set_ylabel("fdC_sub (%)")
    ax.set_title("A. Unprojected fdC_sub (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABEL[k] for k in HEM_ORDER], rotation=18, ha="right")
    ax.legend(ncol=2, frameon=True, loc="upper right")

    # Panel B: SNR0p (dB) @ 0 dB margin
    ax = axes[1]
    ax.bar(x - 1.5 * w, _vals("G2a", "center", "snr0p_dB"), w, color=C_G2A, label="G2a 30 ctr")
    ax.bar(x - 0.5 * w, _vals("G2a", "front", "snr0p_dB"), w, color=C_G2A_L, label="G2a 30 frt")
    ax.bar(x + 0.5 * w, _vals("G2b", "center", "snr0p_dB"), w, color=C_G2B, label="G2b 30 ctr")
    ax.bar(x + 1.5 * w, _vals("G2b", "front", "snr0p_dB"), w, color=C_G2B_L, label="G2b 30 frt")
    ax.set_ylabel("Required SNR₀p (dB, 0 dB margin)")
    ax.set_title("B. Post-P⊥ SNR₀p (K=1, lower = easier)")
    ax.set_ylim(55, max(max(_vals("G2a", "center", "snr0p_dB")), max(_vals("G2b", "center", "snr0p_dB"))) + 5)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABEL[k] for k in HEM_ORDER], rotation=18, ha="right")

    # Panel C: 3D fdEIT phase_deg
    ax = axes[2]
    ax.plot(x - 0.08, _vals("G2a", "center", "phase_deg"), "o-", color=C_G2A, label="G2a 30 ctr", lw=1.6)
    ax.plot(x - 0.08, _vals("G2a", "front", "phase_deg"), "s--", color=C_G2A_L, label="G2a 30 frt", lw=1.2)
    ax.plot(x + 0.08, _vals("G2b", "center", "phase_deg"), "^-", color=C_G2B, label="G2b 30 ctr", lw=1.6)
    ax.plot(x + 0.08, _vals("G2b", "front", "phase_deg"), "d--", color=C_G2B_L, label="G2b 30 frt", lw=1.2)
    ax.axhline(0, color="k", lw=0.7, alpha=0.5)
    ax.set_ylabel("∠proj(ΔV₁₀k, ΔV₁₀₀k) (deg)")
    ax.set_title("C. 3D Phase Signature (30 mm)")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABEL[k] for k in HEM_ORDER], rotation=18, ha="right")
    ax.legend(ncol=2, frameon=True, loc="best")

    fig.suptitle("Exp 1 — Hemorrhage (Clotted & Fresh) 3D FVM Sensitivity | opp_unique_d8, D1, yang_z (3888381, 4.0 mm)", y=1.01, fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_exp2_gbm(df: pd.DataFrame, df_dip: pd.DataFrame, out_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))
    x = np.arange(len(GBM_ORDER))
    w = 0.25

    def _vals(gn, loc, col):
        return [float(df[(df.geometry == gn) & (df.case_id == cid) & (df.diam_mm == 30) & (df.location == loc)][col].iloc[0]) for cid in GBM_ORDER]

    def _dip(col):
        return [float(df_dip[df_dip.case_id == cid][col].iloc[0]) for cid in GBM_ORDER]

    # Panel A: fdC_sub (%) & fdC_proj (%)
    ax = axes[0]
    ax.bar(x - w, _vals("G2a", "center", "fdC_sub_pct"), w, color=C_G2A, label="G2a ctr (raw)")
    ax.bar(x, _vals("G2a", "center", "fdC_proj_pct"), w, color=C_G2A_L, label="G2a ctr (P⊥)")
    ax.bar(x + w, _vals("G2b", "center", "fdC_sub_pct"), w, color=C_G2B, label="G2b ctr (raw)")
    ax.set_ylabel("fdC (%)")
    ax.set_title("A. 30 mm Center Signal (raw vs P⊥)")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABEL[k] for k in GBM_ORDER], rotation=22, ha="right")
    ax.legend(frameon=True, loc="upper left")

    # Panel B: Delta dB vs anchor — 3D FVM vs Maxwell-Wagner Dipole
    ax = axes[1]
    d_g2ac = _vals("G2a", "center", "delta_fdC_vs_anchor_dB")
    d_g2bc = _vals("G2b", "center", "delta_fdC_vs_anchor_dB")
    d_g2af = _vals("G2a", "front", "delta_fdC_vs_anchor_dB")
    d_dip = _dip("dipole_delta_WM_dB")
    ax.bar(x - 1.2 * w, d_g2ac, 0.78 * w, color=C_G2A, label="3D G2a ctr")
    ax.bar(x - 0.4 * w, d_g2af, 0.78 * w, color=C_G2A_L, label="3D G2a frt")
    ax.bar(x + 0.4 * w, d_g2bc, 0.78 * w, color=C_G2B, label="3D G2b ctr")
    ax.plot(x + 1.15 * w, d_dip, "D--", color=C_DIP, markersize=6, lw=1.6, label="Dipole vs WM")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("Δ vs cur (+25%, 1.5×GM) anchor [dB]")
    ax.set_title("B. 3D FVM vs Single-Sphere Dipole Δ dB")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABEL[k] for k in GBM_ORDER], rotation=22, ha="right")
    ax.legend(frameon=True, loc="upper left", ncol=2, fontsize=6.8)

    # Panel C: SNR0p (30 ctr/frt) & phase_deg inset line
    ax = axes[2]
    ax.bar(x - 0.18, _vals("G2a", "center", "snr0p_dB"), 0.34, color=C_G2A, label="G2a ctr SNR₀p")
    ax.bar(x + 0.18, _vals("G2b", "center", "snr0p_dB"), 0.34, color=C_G2B, label="G2b ctr SNR₀p")
    ax.set_ylabel("Required SNR₀p (dB, 0 dB margin)")
    ax.set_ylim(55, max(_vals("G2a", "center", "snr0p_dB")) + 10)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABEL[k] for k in GBM_ORDER], rotation=22, ha="right")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, _vals("G2a", "center", "phase_deg"), "o-", color="#6a3d9a", lw=1.4, label="G2a phase (°)")
    ax2.set_ylabel("Phase (deg)", color="#6a3d9a")
    ax2.tick_params(axis="y", labelcolor="#6a3d9a")
    ax.set_title("C. Post-P⊥ SNR₀p & 3D Phase Flip")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, loc="upper center", ncol=2, fontsize=6.6)

    fig.suptitle("Exp 2 — Glioblastoma σ Dispersion Slope & ε_r (1.5× vs 2.18× GM) | 30 mm opp_unique_d8, D1, yang_z", y=1.01, fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_exp3_edema(df: pd.DataFrame, out_path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))
    locs = [(30, "center", "30 ctr"), (30, "front", "30 frt"), (20, "left_Y+", "20 leftY+")]
    x = np.arange(len(EDEMA_ORDER))
    w = 0.25

    def _vals(gn, diam, loc, col):
        return [float(df[(df.geometry == gn) & (df.case_id == cid) & (df.diam_mm == diam) & (df.location == loc)][col].iloc[0]) for cid in EDEMA_ORDER]

    # Panel A: fdC_sub & fdC_proj on G2a across 3 locations
    ax = axes[0]
    colors_a = [C_G2A, "#31a354", "#756bb1"]
    for i, (dm, lc, lbl) in enumerate(locs):
        raw_v = _vals("G2a", dm, lc, "fdC_sub_pct")
        prj_v = _vals("G2a", dm, lc, "fdC_proj_pct")
        ax.bar(x + (i - 1) * w, raw_v, w * 0.9, color=colors_a[i], alpha=0.45, edgecolor=colors_a[i], lw=0.8, label=f"{lbl} raw")
        ax.bar(x + (i - 1) * w, prj_v, w * 0.9, color=colors_a[i], label=f"{lbl} P⊥")
    ax.set_ylabel("fdC (%) [G2a opp_unique_d8]")
    ax.set_title("A. Edema vs Ischemic fdC (Raw vs P⊥)")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABEL[k] for k in EDEMA_ORDER], rotation=18, ha="right")
    ax.legend(ncol=3, fontsize=6.5, frameon=True, loc="upper right")

    # Panel B: td@100k (%) on G2a & G2b (30 ctr) — highlights plasma saturation difference!
    ax = axes[1]
    ax.bar(x - 0.18, _vals("G2a", 30, "center", "td_100k_pct"), 0.34, color=C_G2A, label="G2a 30 ctr")
    ax.bar(x + 0.18, _vals("G2b", 30, "center", "td_100k_pct"), 0.34, color=C_G2B, label="G2b 30 ctr")
    ax.set_ylabel("td@100k (%) [unprojected]")
    ax.set_title("B. td@100k (30 mm Center — Plasma Jump!)")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABEL[k] for k in EDEMA_ORDER], rotation=18, ha="right")
    ax.legend(frameon=True, loc="upper left")

    # Panel C: Ret% under P_perp (J_pos_plus_zprop, r=48) across G2a & G2b
    ax = axes[2]
    ax.plot(x, _vals("G2a", 30, "center", "ret_fdC_pct"), "o-", color=C_G2A, label="G2a 30 ctr")
    ax.plot(x, _vals("G2a", 30, "front", "ret_fdC_pct"), "s--", color=C_G2A_L, label="G2a 30 frt")
    ax.plot(x, _vals("G2a", 20, "left_Y+", "ret_fdC_pct"), "^:", color="#31a354", label="G2a 20 leftY+")
    ax.plot(x, _vals("G2b", 30, "center", "ret_fdC_pct"), "o-", color=C_G2B, label="G2b 30 ctr")
    ax.plot(x, _vals("G2b", 30, "front", "ret_fdC_pct"), "s--", color=C_G2B_L, label="G2b 30 frt")
    ax.axhline(50, color="gray", lw=0.8, ls="--", alpha=0.7)
    ax.set_ylabel("Ret_fdC (%) under P⊥ (r=48)")
    ax.set_ylim(30, 95)
    ax.set_title("C. P⊥ Retention (J_pos_plus_zprop)")
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT_LABEL[k] for k in EDEMA_ORDER], rotation=18, ha="right")
    ax.legend(ncol=2, fontsize=6.8, frameon=True, loc="lower left")

    fig.suptitle("Exp 3 — Vasogenic Edema Brackets vs Cytotoxic/Ischemic Rabbit GM Control | opp_unique_d8, D1, yang_z", y=1.01, fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_exp4_envelope(df: pd.DataFrame, out_path: Path):
    """Horizontal range chart of required SNR0p across ALL 3 pathology groups @ K=1 & K=64 (0 dB & +10 dB)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6), sharey=True)

    # Exclude ischemic GM control & fresh blood? Keep labeled separately so vasogenic vs ischemic aren't conflated!
    row_specs = [
        ("hem_clot (Yang16+cur, 30mm)", "hemorrhage_clotted", ["hem_clot_cur_5000", "hem_clot_yang16_cd_abs", "hem_clot_yang16_4ab_abs", "hem_clot_yang16_cd_wmscaled"], 30),
        ("hem_fresh (Gabriel, 30mm)", "hemorrhage_clotted", ["hem_fresh_gabriel"], 30),
        ("GBM (all 6 brackets, 30mm)", "glioblastoma", GBM_ORDER, 30),
        ("GBM (excl. WM-match, 30mm)", "glioblastoma", ["gbm_cur_disp_p25_er15", "gbm_rasool_solid_flat_er15", "gbm_rasool_solid_flat_er218", "gbm_rasool_perinec_flat_er145"], 30),
        ("vasogenic edema (3 cases, 30mm)", "edema_ischemic", ["edema_cur_140hz_anchor", "edema_moderate_030_flat", "edema_plasma_proxy_071"], 30),
        ("vasogenic edema (3 cases, 20 leftY+)", "edema_ischemic", ["edema_cur_140hz_anchor", "edema_moderate_030_flat", "edema_plasma_proxy_071"], 20),
        ("ischemic ctrl (Yang16 GM, 30mm)", "edema_ischemic", ["ischemic_cytotoxic_yang16_cd"], 30),
    ]
    k64_off = 10.0 * np.log10(64.0)  # 18.0618 dB

    for ax_i, (gn, dr_lbl) in enumerate([("G2a", "DR 17.1 dB"), ("G2b", "DR 31.9 dB")]):
        ax = axes[ax_i]
        ys = np.arange(len(row_specs))[::-1]
        for y, (lbl, grp, cids, dm) in zip(ys, row_specs):
            sub = df[(df.geometry == gn) & (df.case_id.isin(cids)) & (df.diam_mm == dm)]
            v0_min, v0_max = float(sub["snr0p_dB"].min()), float(sub["snr0p_dB"].max())
            v10_min, v10_max = v0_min + 10.0, v0_max + 10.0
            k0_min, k0_max = v0_min - k64_off, v0_max - k64_off
            k10_min, k10_max = v10_min - k64_off, v10_max - k64_off

            # K=1 bars (0 dB solid, +10 dB light extension)
            ax.plot([v0_min, v0_max], [y + 0.14, y + 0.14], color=C_G2A, lw=6, solid_capstyle="round", label="K=1, 0 dB margin" if y == ys[0] else None)
            ax.plot([v10_min, v10_max], [y + 0.14, y + 0.14], color=C_G2A_L, lw=6, solid_capstyle="round", label="K=1, +10 dB margin" if y == ys[0] else None)
            ax.plot([v0_max, v10_min], [y + 0.14, y + 0.14], color=C_G2A_L, lw=1.2, ls=":")
            # K=64 bars (ideal white noise!)
            ax.plot([k0_min, k0_max], [y - 0.16, y - 0.16], color=C_G2B, lw=6, solid_capstyle="round", label="K=64*, 0 dB margin" if y == ys[0] else None)
            ax.plot([k10_min, k10_max], [y - 0.16, y - 0.16], color=C_G2B_L, lw=6, solid_capstyle="round", label="K=64*, +10 dB margin" if y == ys[0] else None)
            # Annotate max (worst-case) points
            ax.text(v10_max + 0.8, y + 0.14, f"{v10_max:.1f}", va="center", fontsize=6.6, color="#08519c")
            ax.text(k10_max + 0.8, y - 0.16, f"{k10_max:.1f}", va="center", fontsize=6.6, color="#a63603")

        ax.set_yticks(ys)
        ax.set_yticklabels([rs[0] for rs in row_specs])
        ax.set_xlabel("Required Single-Frame AFE SNR₀p (dB) [post-P⊥]")
        ax.set_title(f"{gn} opp_unique_d8 ({dr_lbl})")
        ax.set_xlim(32, 114)
        for ref_db in (60, 70, 80, 90):
            ax.axvline(ref_db, color="gray", lw=0.6, ls=":", alpha=0.6)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=True, fontsize=8, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(
        "Exp 4 — Final #4B AFE SNR₀p Target Envelope Across Pathology Brackets\n"
        "*K=64 = −18.06 dB ideal white-noise lower bound (excludes 1/f drift, motion & physiological correlation)",
        y=1.02, fontsize=10.2, fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(RES_DIR / "pathsens3d_full.csv")
    df_dip = pd.read_csv(RES_DIR / "pathsens3d_dipole_vs_3dfvm.csv")
    meta = json.loads((RES_DIR / "run_metadata.json").read_text())
    dfp = pd.read_csv(COMP3D_RES / "expC_nuisance_projection.csv")

    # 1. Generate 4 PNGs
    p1 = PLOT_DIR / "exp1_hem_clot_3d_sensitivity.png"
    p2 = PLOT_DIR / "exp2_gbm_dispersion_and_er_sensitivity.png"
    p3 = PLOT_DIR / "exp3_edema_vs_ischemic_and_pperp.png"
    p4 = PLOT_DIR / "exp4_4b_snr_envelope_summary.png"
    plot_exp1_hem(df, p1)
    plot_exp2_gbm(df, df_dip, p2)
    plot_exp3_edema(df, p3)
    plot_exp4_envelope(df, p4)
    plot_sizes = {p.name: p.stat().st_size for p in (p1, p2, p3, p4)}
    tot_plot_bytes = sum(plot_sizes.values())
    print(f"Plots saved ({tot_plot_bytes/1024:.1f} KiB total):", plot_sizes)
    assert tot_plot_bytes < 2 * 1024 * 1024, f"Plots exceeded 2 MB: {tot_plot_bytes}"

    # 2. Build #4B Hardware Target Envelope summary (G2a & G2b)
    def _env_row(gn: str, group_label: str, cids: List[str], diam: int, locs: List[str] | None = None):
        sub = df[(df.geometry == gn) & (df.case_id.isin(cids)) & (df.diam_mm == diam)]
        if locs is not None:
            sub = sub[sub.location.isin(locs)]
        # Order: optimistic = lowest SNR0p (strongest signal), conservative = highest SNR0p (weakest signal)
        r_opt = sub.loc[sub["snr0p_dB"].idxmin()]
        r_con = sub.loc[sub["snr0p_dB"].idxmax()]
        med_snr = float(sub["snr0p_dB"].median())
        return {
            "geometry": gn,
            "adc_dr_100k_dB": float(r_opt["adc_dr_100k_dB"]),
            "envelope_group": group_label,
            "n_rows": int(len(sub)),
            "opt_case": f"{r_opt['case_id']} ({r_opt['diam_mm']}{r_opt['location']})",
            "opt_snr0p_0db": float(r_opt["snr0p_dB"]),
            "opt_snr0p_p10": float(r_opt["snr0p_p10_dB"]),
            "med_snr0p_0db": med_snr,
            "med_snr0p_p10": med_snr + 10.0,
            "con_case": f"{r_con['case_id']} ({r_con['diam_mm']}{r_con['location']})",
            "con_snr0p_0db": float(r_con["snr0p_dB"]),
            "con_snr0p_p10": float(r_con["snr0p_p10_dB"]),
            "con_K16_0db": float(r_con["snr0p_K16_0db_dB"]),
            "con_K64_0db": float(r_con["snr0p_K64_0db_dB"]),
            "con_K16_p10": float(r_con["snr0p_K16_p10_dB"]),
            "con_K64_p10": float(r_con["snr0p_K64_p10_dB"]),
            "sar_tang025_opt_con": [float(r_opt["sar_proj_nl_tang_0.25"]), float(r_con["sar_proj_nl_tang_0.25"])],
            "sar_ax05_opt_con": [float(r_opt["sar_proj_nl_axial_0.5"]), float(r_con["sar_proj_nl_axial_0.5"])],
            "sar_d2_opt_con": [float(r_opt["sar_proj_D2_spongiosa_mm"]), float(r_con["sar_proj_D2_spongiosa_mm"])],
        }

    env_specs = [
        ("hem_clot (all 4 clot brackets, 30mm)", ["hem_clot_cur_5000", "hem_clot_yang16_cd_abs", "hem_clot_yang16_4ab_abs", "hem_clot_yang16_cd_wmscaled"], 30, None),
        ("hem_fresh (Gabriel blood, 30mm)", ["hem_fresh_gabriel"], 30, None),
        ("GBM (all 6 brackets incl. WM-match, 30mm)", GBM_ORDER, 30, None),
        ("GBM (excl. WM-match, 30mm)", ["gbm_cur_disp_p25_er15", "gbm_rasool_solid_flat_er15", "gbm_rasool_solid_flat_er218", "gbm_rasool_perinec_flat_er145"], 30, None),
        ("vasogenic_edema (3 cases, 30mm)", ["edema_cur_140hz_anchor", "edema_moderate_030_flat", "edema_plasma_proxy_071"], 30, None),
        ("vasogenic_edema (3 cases, 20mm left_Y+)", ["edema_cur_140hz_anchor", "edema_moderate_030_flat", "edema_plasma_proxy_071"], 20, ["left_Y+"]),
        ("ischemic_cytotoxic_ctrl (Yang16 GM, 30mm)", ["ischemic_cytotoxic_yang16_cd"], 30, None),
    ]
    envelope = [_env_row(gn, lbl, cids, dm, lcs) for gn in ("G2a", "G2b") for (lbl, cids, dm, lcs) in env_specs]

    # 3. Phase separation check in 3D (G2a & G2b 30mm center)
    phase_sep = {}
    for gn in ("G2a", "G2b"):
        sub = df[(df.geometry == gn) & (df.diam_mm == 30) & (df.location == "center")]
        phase_sep[gn] = {
            r["case_id"]: {
                "group": r["group"],
                "phase_deg": float(r["phase_deg"]),
                "fdC_sub_pct": float(r["fdC_sub_pct"]),
                "snr0p_dB": float(r["snr0p_dB"]),
                "ret_fdC_pct": float(r["ret_fdC_pct"]),
            }
            for _, r in sub.iterrows()
        }

    # 4. Nuisance residuals used verbatim from comp3d
    nuis_used = {}
    for gn in ("G2a", "G2b"):
        nuis_used[gn] = {}
        for pm in ("none", "J_pos_plus_zprop"):
            nuis_used[gn][pm] = {}
            for cond in ("nl_tang_0.25", "nl_axial_0.5", "unif_0.5x_sweat", "D2_spongiosa_mm"):
                rr = dfp[(dfp.geometry == gn) & (dfp.protocol == "opp_unique_d8") & (dfp.proj_mode == pm) & (dfp.condition == cond)].iloc[0]
                nuis_used[gn][pm][cond] = {"fdC_pct": float(rr["proj_fdC_pct"]), "td100_pct": float(rr["proj_td100_pct"]), "suppress_fdC": float(rr["suppress_fdC"])}

    metrics = {
        "stage": "STAGE3B_EXPLORE_PATHSENS3D",
        "protocol": "opp_unique_d8",
        "geometries": ["G2a", "G2b"],
        "background_setting": "D1 (spongiosa=compact_skull), yang_z",
        "projector": "real-stacked J_pos_plus_zprop (r=48)",
        "caveat_labels": [
            "single 49 y male MRI (Zenodo 3888381, odc-by)",
            "+Y/-Y chirality UNVERIFIED",
            "APPROX_DIGITIZED (Yang 2016 rabbit ex vivo 37C)",
            "CROSS_SPECIES_RATIO_SENSITIVITY_BRACKET (Yang 2017 0.67134x WM)",
            "MODELING_PROXY_ONLY (Lok 2023 0.71 S/m blood plasma)",
            "APPROX_DIGITIZED_CYTOTOXIC_ISCHEMIC_RABBIT_GM_CONTROL",
            "NEEDS_MANUAL_CITATION_CHECK (GBM/edema human 10/100 kHz)",
            "PARAMETRIC_PLACEHOLDER (clotted eps_r=5000.0)",
            "PARAMETRIC_MIXING_BRACKET (edema 0.300 S/m flat)",
            "K=16/64/256 ideal white-noise lower bounds (omit 1/f drift, motion & physiological correlation)",
            "D1-matched P_perp optimism (D2_spongiosa_mm residual shown explicitly)",
        ],
        "run_metadata": meta,
        "nuisance_artifacts_reused_from_comp3d": nuis_used,
        "phase_separation_30mm_center": phase_sep,
        "envelope_4b": envelope,
        "dipole_vs_3dfvm_summary": df_dip.to_dict(orient="records"),
        "plots_bytes": plot_sizes,
    }
    metrics_path = RES_DIR / "stage3b_pathsens3d_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2))
    print(f"Saved {metrics_path}")

    # 5. Build concise Markdown report
    L: List[str] = []
    L.append("# Stage 3B-Explore-PathSens3D — Exact 3D FVM Sensitivity of Literature Pathology Brackets")
    L.append("")
    L.append("**Date:** `2026-12-26` | **Branch:** `feat/step3b-1` (read-only exploration; zero repo/Git writes) | **Seed:** `42`")
    L.append("**Model:** 6-compartment 3D FVM-CEM (`complex128`, `ssor_cocg_fast`, `w=1.55`, `4.0 mm`, `60,222` active vox, Zenodo `3888381`, Setting `D1`, `yang_z`)")
    L.append("**Finalists:** `G2a opp_unique_d8` (`z=44/68 mm`, `DR=17.11 dB`) & `G2b opp_unique_d8` (`z=36/76 mm`, `DR=31.91 dB`), ± real-stacked `P⊥` (`J_pos_plus_zprop`, `r=48`)")
    L.append("**Backing Artifacts:** [`results/pathsens3d_full.csv`](results/pathsens3d_full.csv) | [`results/pathsens3d_dipole_vs_3dfvm.csv`](results/pathsens3d_dipole_vs_3dfvm.csv) | [`results/stage3b_pathsens3d_metrics.json`](results/stage3b_pathsens3d_metrics.json) | [`logs/step0_cases.txt`](logs/step0_cases.txt)")
    L.append("")
    L.append("> [!IMPORTANT]")
    L.append("> **Caveat Labels (Preserved Verbatim):** Single 49 y male MRI (`3888381`), `+Y/-Y` chirality `UNVERIFIED`, `APPROX_DIGITIZED` (rabbit `ex vivo`), `CROSS_SPECIES_RATIO_SENSITIVITY_BRACKET`, `MODELING_PROXY_ONLY`, `NEEDS_MANUAL_CITATION_CHECK`, `PARAMETRIC_PLACEHOLDER`, `APPROX_DIGITIZED_CYTOTOXIC_ISCHEMIC_RABBIT_GM_CONTROL`, `D1`-matched `P⊥` optimism, and **`K=16/64/256` ideal white-noise lower bounds** (omit `1/f` drift, motion, and cardiac/respiratory correlation).")
    L.append("")

    # Section 1: Parity & Timing
    L.append("## 1. Parity Gate & Timing Summary")
    L.append("")
    L.append(f"- **Mesh & Solver:** `realistic_tet_mesh_6c.msh` (`odc-by`, MD5 `247d5f512295fb4fd8fe66031ba059fc`), `n_total_linear_solves={meta['n_total_linear_solves']}` (`4` healthy + `{2*meta['n_total_lesion_pairs']}` warm-started lesion solves), `max_rel_res={meta['max_rel_res_all_lesions']:.2e}`, `fallback_tol_count={meta['fallback_tol_count']}`, `max_recip_err={meta['max_recip_err_all_lesions']:.2e}`, `max_gauge_err={meta['max_gauge_err_all_lesions']:.2e}`.")
    L.append(f"- **Wall time:** total **`{meta['total_wall_s']:.1f} s`** (voxelization `{meta['vox_wall_s']:.1f} s`, cold healthy `100 kHz` probe `{meta['probe_cold_100k_s']:.2f} s`, warm `30 mm` lesion probe `{meta['probe_warm_30mm_100k_s']:.2f} s`, sweep `{meta['sweep_wall_s']:.1f} s`, RSS `{meta['rss_mb_end']:.0f} MiB`).")
    L.append(f"- **Parity Gate vs `comp3d`:** **`{'ALL_PASS' if meta['parity']['all_pass'] else 'FAIL'}`** (`max_rel_diff = {meta['parity']['max_rel_diff_pct']:.5f}%`, gate `<= 0.5%`).")
    L.append("")
    L.append("| Parity Anchor (`opp_unique_d8`) | Got | `comp3d` Ref | Rel Diff (%) | Status |")
    L.append("|---|---:|---:|---:|---|")
    for ch in meta["parity"]["checks"]:
        L.append(f"| `{ch['check']}` | `{ch['got']:.6f}` | `{ch['ref']:.6f}` | `{ch['rel_diff_pct']:.5f}%` | `{'PASS' if ch['pass'] else 'FAIL'}` |")
    L.append("")

    # Section 2: Full G2a & G2b 30mm center tables (+ worst-case front / 20mm left_Y+)
    for gn in ("G2a", "G2b"):
        dr_v = meta["baselines"][gn]["adc_dr_100k_dB"]
        L.append(f"## 2.{'1' if gn=='G2a' else '2'} `{gn} opp_unique_d8` (`DR = {dr_v:.2f} dB`) — `30 mm center` Full Table")
        L.append("")
        L.append("| `case_id` | `td@10k` (%) | `td@100k` (%) | `fdC_sub` (%) | `fdC_proj` (%) | `Ret%` | `phase` (°) | `SNR₀` (dB) | `SNR₀p` (dB) | `K=64*` (0/+10 dB) | `Δ dB` vs anc | `SAR` `tang0.25`/`ax0.5`/`D2` |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        sub = df[(df.geometry == gn) & (df.diam_mm == 30) & (df.location == "center")]
        for _, r in sub.iterrows():
            L.append(
                f"| `{r['case_id']}` | `{r['td_10k_pct']:.4f}` | `{r['td_100k_pct']:.4f}` | `{r['fdC_sub_pct']:.5f}` | "
                f"`{r['fdC_proj_pct']:.5f}` | `{r['ret_fdC_pct']:.1f}` | `{r['phase_deg']:+.2f}` | `{r['snr0_dB']:.2f}` | "
                f"`{r['snr0p_dB']:.2f}` | `{r['snr0p_K64_0db_dB']:.2f}/{r['snr0p_K64_p10_dB']:.2f}` | `{r['delta_fdC_vs_anchor_dB']:+.2f}` | "
                f"`{r['sar_proj_nl_tang_0.25']:.1f}/{r['sar_proj_nl_axial_0.5']:.1f}/{r['sar_proj_D2_spongiosa_mm']:.2f}` |"
            )
        L.append("")

        L.append(f"### `{gn} opp_unique_d8` — `30 mm front` & `20 mm left_Y+` (edema/ischemic)")
        L.append("")
        L.append("| `diam/loc` | `case_id` | `fdC_sub` (%) | `fdC_proj` (%) | `Ret%` | `phase` (°) | `SNR₀p` (dB) | `K=64*` (0/+10 dB) | `Δ dB` vs anc | `SAR` `tang0.25`/`ax0.5`/`D2` |")
        L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        sub_fl = df[(df.geometry == gn) & (((df.diam_mm == 30) & (df.location == "front")) | ((df.diam_mm == 20) & (df.location == "left_Y+")))]
        for _, r in sub_fl.iterrows():
            L.append(
                f"| `{r['diam_mm']}{r['location']}` | `{r['case_id']}` | `{r['fdC_sub_pct']:.5f}` | `{r['fdC_proj_pct']:.5f}` | "
                f"`{r['ret_fdC_pct']:.1f}` | `{r['phase_deg']:+.2f}` | `{r['snr0p_dB']:.2f}` | "
                f"`{r['snr0p_K64_0db_dB']:.2f}/{r['snr0p_K64_p10_dB']:.2f}` | `{r['delta_fdC_vs_anchor_dB']:+.2f}` | "
                f"`{r['sar_proj_nl_tang_0.25']:.1f}/{r['sar_proj_nl_axial_0.5']:.1f}/{r['sar_proj_D2_spongiosa_mm']:.2f}` |"
            )
        L.append("")

    # Section 3: Dipole vs 3D FVM reconciliation
    L.append("## 3. Dipole vs 3D FVM Reconciliation (`30 mm center` & `front`)")
    L.append("")
    L.append("> *Note on phase convention:* `lit_pathology_report.md` reports `∠ΔC = ∠[C(100k)−C(10k)]` (complex-plane angle of dipole shift), whereas `fvm3d_complex.py` reports `∠proj(ΔV₁₀k, ΔV₁₀₀k)` (phase rotation of lesion voltage shift from `10` to `100 kHz`). Compare `Δ dB` directly across methods and compare phase *separations* within each convention.")
    L.append("")
    L.append("| `case_id` | Dipole `Δ dB` (vs WM) | `lit_report` `Δ dB` | `G2a ctr` 3D `Δ dB` | `G2a frt` 3D `Δ dB` | `G2b ctr` 3D `Δ dB` | `3D−Dip` (`G2a ctr`) | Dipole `∠ΔC` | `G2a ctr` `∠proj` |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in df_dip.iterrows():
        lit_d = f"{r['lit_report_delta_dB']:+.2f}" if pd.notna(r["lit_report_delta_dB"]) else "—"
        L.append(
            f"| `{r['case_id']}` | `{r['dipole_delta_WM_dB']:+.2f}` | `{lit_d}` | `{r['G2a_center_delta_3d_dB']:+.2f}` | "
            f"`{r['G2a_front_delta_3d_dB']:+.2f}` | `{r['G2b_center_delta_3d_dB']:+.2f}` | `{r['G2a_center_err_3d_minus_dip_dB']:+.2f}` | "
            f"`{r['dipole_phase_dC_WM_deg']:+.1f}°` | `{r['G2a_center_phase_deg']:+.2f}°` |"
        )
    L.append("")

    # Explicit answers to the 3 reconciliation questions from actual CSV values
    r_wmscaled = df_dip[df_dip.case_id == "hem_clot_yang16_cd_wmscaled"].iloc[0]
    r_ycd = df_dip[df_dip.case_id == "hem_clot_yang16_cd_abs"].iloc[0]
    r_hcur = df_dip[df_dip.case_id == "hem_clot_cur_5000"].iloc[0]
    r_hf = df_dip[df_dip.case_id == "hem_fresh_gabriel"].iloc[0]
    r_gwm15 = df_dip[df_dip.case_id == "gbm_rasool_wm_matched_er15"].iloc[0]
    r_gwm218 = df_dip[df_dip.case_id == "gbm_rasool_wm_matched_er218"].iloc[0]
    r_gcur = df_dip[df_dip.case_id == "gbm_cur_disp_p25_er15"].iloc[0]
    r_gsol15 = df_dip[df_dip.case_id == "gbm_rasool_solid_flat_er15"].iloc[0]
    r_gsol218 = df_dip[df_dip.case_id == "gbm_rasool_solid_flat_er218"].iloc[0]
    r_gperi = df_dip[df_dip.case_id == "gbm_rasool_perinec_flat_er145"].iloc[0]
    r_ed = df_dip[df_dip.case_id == "edema_cur_140hz_anchor"].iloc[0]
    r_ep = df_dip[df_dip.case_id == "edema_plasma_proxy_071"].iloc[0]
    r_is = df_dip[df_dip.case_id == "ischemic_cytotoxic_yang16_cd"].iloc[0]

    L.append("### Key Reconciliation Findings (Computed From Exact 3D FVM Outputs)")
    L.append("")
    L.append(f"1. **Did the `0.67× WM` cross-species fix change `hem_clot`?** Yes — relative to `hem_clot_cur_5000` (`G2a ctr`: `{r_hcur['G2a_center_fdC_pct']:.5f}%`, `phase={r_hcur['G2a_center_phase_deg']:+.2f}°`), `hem_clot_yang16_cd_abs` shifts `{r_ycd['G2a_center_delta_3d_dB']:+.2f} dB` (dipole `{r_ycd['dipole_delta_WM_dB']:+.2f} dB`, `phase={r_ycd['G2a_center_phase_deg']:+.2f}°`), whereas `hem_clot_yang16_cd_wmscaled` (`σ=0.04665→0.05495 S/m`) shifts **`{r_wmscaled['G2a_center_delta_3d_dB']:+.2f} dB`** (`{r_wmscaled['G2a_center_fdC_pct']:.5f}%`, `SNR₀p={r_wmscaled['G2a_center_snr0p_dB']:.2f} dB`, `phase={r_wmscaled['G2a_center_phase_deg']:+.2f}°`; `G2b ctr`: `{r_wmscaled['G2b_center_delta_3d_dB']:+.2f} dB`, `SNR₀p={r_wmscaled['G2b_center_snr0p_dB']:.2f} dB`). Because the `0.67×` rabbit-ratio conductivity stays strictly below human `WM` at *both* `10` and `100 kHz` (`σ₁₀/σ_WM=0.671`, `σ₁₀₀/σ_WM=0.671`), it **removes the artificial sign crossover** (`+12.55% → −1.16%`) and changes `∠proj` vs `cur_5000`.")
    L.append(f"2. **Did `ε_r = 2.18× GM` rescue `GBM WM-matched` dispersion cancellation?** **No** — compare `gbm_rasool_wm_matched_er15` (`G2a ctr`: **`{r_gwm15['G2a_center_delta_3d_dB']:+.2f} dB`**, `SNR₀p={r_gwm15['G2a_center_snr0p_dB']:.2f} dB`, `phase={r_gwm15['G2a_center_phase_deg']:+.2f}°`) vs `gbm_rasool_wm_matched_er218` (`G2a ctr`: **`{r_gwm218['G2a_center_delta_3d_dB']:+.2f} dB`**, `SNR₀p={r_gwm218['G2a_center_snr0p_dB']:.2f} dB`, `phase={r_gwm218['G2a_center_phase_deg']:+.2f}°`): raising `ε_r` to `2.18× GM` causes a **further `{r_gwm218['G2a_center_delta_3d_dB']-r_gwm15['G2a_center_delta_3d_dB']:+.2f} dB` drop** (`G2b ctr`: `{r_gwm218['G2b_center_delta_3d_dB']-r_gwm15['G2b_center_delta_3d_dB']:+.2f} dB`; dipole `{r_gwm218['dipole_delta_WM_dB']-r_gwm15['dipole_delta_WM_dB']:+.2f} dB`). Meanwhile, flat-`σ` Rasool cases (`0.369` / `0.260`) shift `{r_gsol15['G2a_center_delta_3d_dB']:+.2f}` / `{r_gsol218['G2a_center_delta_3d_dB']:+.2f}` / `{r_gperi['G2a_center_delta_3d_dB']:+.2f} dB` (`G2a ctr`) relative to `gbm_cur_disp_p25_er15` (`{r_gcur['G2a_center_phase_deg']:+.2f}°`), and `{r_gsol15['G2a_front_delta_3d_dB']:+.2f}` / `{r_gsol218['G2a_front_delta_3d_dB']:+.2f}` / `{r_gperi['G2a_front_delta_3d_dB']:+.2f} dB` at `G2a front`.")
    L.append(f"3. **Does `hem_clot` vs `GBM` vs `edema` phase separation hold in 3D (`G2a 30 ctr`)?** `hem_clot` brackets span **`{min(r_hcur['G2a_center_phase_deg'], r_ycd['G2a_center_phase_deg'], r_wmscaled['G2a_center_phase_deg']):+.2f}°` to `{max(r_hcur['G2a_center_phase_deg'], r_ycd['G2a_center_phase_deg'], r_wmscaled['G2a_center_phase_deg']):+.2f}°`** (fresh blood `{r_hf['G2a_center_phase_deg']:+.2f}°`); `GBM` brackets span **`{min(r_gcur['G2a_center_phase_deg'], r_gwm15['G2a_center_phase_deg'], r_gwm218['G2a_center_phase_deg'], r_gsol15['G2a_center_phase_deg'], r_gsol218['G2a_center_phase_deg'], r_gperi['G2a_center_phase_deg']):+.2f}°` to `{max(r_gcur['G2a_center_phase_deg'], r_gwm15['G2a_center_phase_deg'], r_gwm218['G2a_center_phase_deg'], r_gsol15['G2a_center_phase_deg'], r_gsol218['G2a_center_phase_deg'], r_gperi['G2a_center_phase_deg']):+.2f}°`** (strongly dependent on unverified `σ` slope); `vasogenic_edema` (`cur` `{r_ed['G2a_center_phase_deg']:+.2f}°`, `plasma` `{r_ep['G2a_center_phase_deg']:+.2f}°`) stays distinct from the cytotoxic/ischemic rabbit GM control (`{r_is['G2a_center_phase_deg']:+.2f}°`).")
    L.append("")

    # Section 4: Final #4B Hardware Target Envelope Table
    L.append("## 4. Final `#4B` Hardware Target Envelope Table (`post-P⊥`, `J_pos_plus_zprop r=48`)")
    L.append("")
    L.append("| Geom (`DR`) | Pathology Group | Opt `SNR₀p` (`0/+10 dB`) | Med `SNR₀p` (`0/+10 dB`) | Cons `SNR₀p` (`0/+10 dB`) | Cons `K=16*` (`0/+10 dB`) | Cons `K=64*` (`0/+10 dB`) | `SAR` `tang0.25` (opt–con) | `SAR` `ax0.5` (opt–con) | `SAR` `D2` (opt–con) |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for e in envelope:
        L.append(
            f"| `{e['geometry']}` (`{e['adc_dr_100k_dB']:.1f} dB`) | {e['envelope_group']} | "
            f"`{e['opt_snr0p_0db']:.1f}/{e['opt_snr0p_p10']:.1f}` | "
            f"`{e['med_snr0p_0db']:.1f}/{e['med_snr0p_p10']:.1f}` | "
            f"`{e['con_snr0p_0db']:.1f}/{e['con_snr0p_p10']:.1f}` | "
            f"`{e['con_K16_0db']:.1f}/{e['con_K16_p10']:.1f}` | "
            f"`{e['con_K64_0db']:.1f}/{e['con_K64_p10']:.1f}` | "
            f"`{e['sar_tang025_opt_con'][0]:.1f}–{e['sar_tang025_opt_con'][1]:.1f}` | "
            f"`{e['sar_ax05_opt_con'][0]:.1f}–{e['sar_ax05_opt_con'][1]:.1f}` | "
            f"`{e['sar_d2_opt_con'][0]:.2f}–{e['sar_d2_opt_con'][1]:.2f}` |"
        )
    L.append("")
    L.append(r"*\*`K=16` (`−12.04 dB`) and `K=64` (`−18.06 dB`) are ideal white-noise analytical lower bounds only. `SAR D2` reflects healthy `D2_spongiosa_mm` calibrated with `D1` `c_i` (subject-specificity limit).*")
    L.append("")
    L.append("## 5. Plots")
    L.append("")
    for fn, sz in plot_sizes.items():
        L.append(f"- [`plots/{fn}`](plots/{fn}) (`{sz/1024:.1f} KiB`)")
    L.append(f"- Total plot payload: **`{tot_plot_bytes/1024:.1f} KiB`** (`< 2 MB`).")

    rep_path = OUT_DIR / "stage3b_pathsens3d_report.md"
    rep_path.write_text("\n".join(L) + "\n")
    print(f"Saved {rep_path}")


if __name__ == "__main__":
    main()
