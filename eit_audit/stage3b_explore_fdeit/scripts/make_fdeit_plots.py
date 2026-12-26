"""Generate 4 publication-quality PNG figures (dpi=150) for Stage 3B-Explore-fdEIT-Lit."""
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
EXP_DIR = SCRIPT_DIR.parent
RES_DIR = EXP_DIR / "results"
PLOT_DIR = EXP_DIR / "plots"

sys.path.append(str(SCRIPT_DIR))
from compute_cole_cole import COLE_COLE_IFAC, cole_cole_eval  # noqa: E402

plt.rcParams.update({
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "legend.fontsize": 7.8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": ":",
})


def plot_exp0_spectra() -> None:
    freqs = np.logspace(3, 6, 300)  # 1 kHz - 1 MHz
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=150)

    specs = [
        ("csf", "CSF (Gabriel App. C)", "#1f77b4", "-"),
        ("blood", "Fresh Blood (Gabriel)", "#d62728", "-"),
        ("muscle", "Muscle / Scalp proxy", "#ff7f0e", "-"),
        ("brain_grey_matter", "Gray Matter", "#2ca02c", "-"),
        ("brain_white_matter", "White Matter", "#17becf", "-"),
        ("bone_cortical", "Cortical Bone", "#7f7f7f", "-"),
        ("skin_wet", "Skin (wet)", "#9467bd", "--"),
        ("fat_infiltrated", "Fat (infiltrated)", "#8c564b", "--"),
    ]
    for key, label, col, ls in specs:
        _, s, er = cole_cole_eval(COLE_COLE_IFAC[key], freqs)
        ax1.loglog(freqs / 1e3, s, color=col, linestyle=ls, lw=1.7, label=label)
        ax2.loglog(freqs / 1e3, er, color=col, linestyle=ls, lw=1.7, label=label)

    # Overlay pathology brackets at 10 kHz & 100 kHz
    ax1.plot([10, 100], [0.300, 0.375], "s--", color="#111111", ms=5, lw=1.3, label="Glioblastoma* (bracket)")
    ax1.plot([10, 100], [0.118, 0.123], "^--", color="#e377c2", ms=5, lw=1.3, label="Edema* (bracket)")
    ax1.plot([10, 100], [0.07942, 0.07942], "D:", color="#8b0000", ms=4.5, lw=1.3, label="Clotted Blood (Yang '16/'17)")

    for ax in (ax1, ax2):
        ax.axvline(10, color="black", ls=":", lw=1.1, alpha=0.75)
        ax.axvline(100, color="black", ls=":", lw=1.1, alpha=0.75)
        ax.set_xlabel("Frequency (kHz)")
        ax.set_xlim(1, 1000)

    ax1.text(10.6, 1.35, "10 kHz", rotation=90, fontsize=7.5, va="top", color="#333333")
    ax1.text(106, 1.35, "100 kHz", rotation=90, fontsize=7.5, va="top", color="#333333")
    ax2.text(10.6, 130, "10 kHz", rotation=90, fontsize=7.5, va="bottom", color="#333333")
    ax2.text(106, 130, "100 kHz", rotation=90, fontsize=7.5, va="bottom", color="#333333")

    ax1.set_ylabel("Conductivity σ (S/m)")
    ax1.set_title("A. Conductivity Dispersion (1 kHz–1 MHz)")
    ax1.set_ylim(2e-3, 4.0)
    ax2.set_ylabel("Relative Permittivity ε_r (-)")
    ax2.set_title("B. Permittivity Dispersion (β-Dispersion Band)")
    ax2.set_ylim(80, 1.5e5)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=7.4, frameon=True, framealpha=0.95, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle(
        "Primary Literature 4-Pole Cole–Cole Spectra (Gabriel 1996c Table 1 & Appendix C; *Pathology Brackets Parametric)",
        fontsize=10.8, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0.11, 1, 0.945])
    fig.savefig(PLOT_DIR / "exp0_cole_cole_10_100khz_spectra.png", dpi=150)
    plt.close(fig)


def plot_exp1_pathologies() -> None:
    df = pd.read_csv(RES_DIR / "exp1_fdeit_pathology_separation.csv")
    sub = df[(df["head"] == "thin") & (df["protocol"] == "skip5_d6") & (df["geometry"] == "20mm_mid")].copy()
    order = [
        ("hemorrhage_fresh", "Hem. (Fresh\nGabriel)"),
        ("glioblastoma_disp", "GBM\n(+25% σ*)"),
        ("glioblastoma_flat_sig", "GBM\n(flat σ*)"),
        ("vasogenic_edema", "Edema\n(WM ε_r*)"),
        ("hemorrhage_clotted", "Hem. (Clotted\nYang '16/'17)"),
    ]
    rows = [sub[sub["pathology"] == k].iloc[0] for k, _ in order]
    labels = [lbl for _, lbl in order]
    x = np.arange(len(order))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=150)

    b1 = ax1.bar(x - w, [r["td_10k_pct"] for r in rows], w, color="#4e79a7", label="tdEIT @ 10 kHz")
    b2 = ax1.bar(x, [r["td_100k_pct"] for r in rows], w, color="#f28e2b", label="tdEIT @ 100 kHz")
    b3 = ax1.bar(x + w, [r["ddv_fd_c_pct"] for r in rows], w, color="#59a14f", label="fdEIT ΔΔU_fd,c (per-ch)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylabel("Boundary Shift (% of ||U_ref(100k)||₂)")
    ax1.set_title("A. 20 mm Mid-Brain Shift: tdEIT vs Calibrated fdEIT")
    ax1.set_ylim(0, 0.78)
    for bar in b3:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}%", ha="center", va="bottom", fontsize=6.6, rotation=90)
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel B: Dispersion signature (|dU_100k|/|dU_10k| vs complex phase angle) with clean non-overlapping labels
    colors = ["#d62728", "#111111", "#7f7f7f", "#e377c2", "#8b0000"]
    markers = ["o", "s", "^", "P", "D"]
    xytexts = [
        (24.0, 1.00),   # Hem Fresh
        (24.0, 1.15),   # GBM +25%
        (24.0, 0.87),   # GBM flat
        (24.0, 0.74),   # Edema
        (96.0, 1.24),   # Hem Clotted
    ]
    for (k, lbl), r, col, mk, (tx, ty) in zip(order, rows, colors, markers, xytexts):
        px = r["lesion_phase_shift_deg"]
        py = r["slope_norm_100_10"]
        ax2.scatter(px, py, s=85, color=col, marker=mk, zorder=5, edgecolors="white", linewidth=0.7)
        short = lbl.replace("\n", " ")
        ax2.annotate(
            f"{short}\n({px:+.1f}°, {py:.2f}×)",
            xy=(px, py),
            xytext=(tx, ty),
            fontsize=6.9,
            va="center",
            ha="center" if abs(px) > 50 else "left",
            arrowprops=dict(arrowstyle="-", color="#777777", lw=0.7),
        )
    ax2.axhline(1.0, color="#666666", ls=":", lw=1.0)
    ax2.axvline(0.0, color="#666666", ls=":", lw=1.0)
    ax2.set_xlabel("Complex Phase Shift ∠⟨ΔU₁₀k, ΔU₁₀₀k⟩ (deg)")
    ax2.set_ylabel("Amplitude Ratio ||ΔU₁₀₀k||₂ / ||ΔU₁₀k||₂")
    ax2.set_title("B. Dual-Frequency Dispersion Signature (Sub-Type Separation)")
    ax2.set_xlim(-22, 130)
    ax2.set_ylim(0.70, 1.50)

    fig.suptitle(
        "Exp 1: 4-Layer Thin-Scalp Head (skip5_d6, 20 mm Mid-Brain, 2D h_z=1 m; *Parametric Pathology Bracket)",
        fontsize=10.5, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(PLOT_DIR / "exp1_fdeit_tumor_edema_hemorrhage.png", dpi=150)
    plt.close(fig)


def plot_exp2_jitter() -> None:
    df = pd.read_csv(RES_DIR / "exp2_fdeit_vs_belt_jitter.csv")
    dfa = pd.read_csv(RES_DIR / "exp2b_async_jitter_control.csv")
    sub_f = df[(df["z_mode"] == "flat_z") & (df["protocol"] == "skip5_d6")].sort_values("jitter_deg")
    sub_y = df[(df["z_mode"] == "yang_z") & (df["protocol"] == "skip5_d6")].sort_values("jitter_deg")
    async_val = float(dfa[dfa["protocol"] == "skip5_d6"]["async_fd_c_sub_med_pct"].iloc[0])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=150)
    x = np.arange(len(sub_f))
    lbls = [f"±{v:.2f}°" for v in sub_f["jitter_deg"]]
    w = 0.21

    ax1.bar(x - 1.5 * w, sub_f["td100_med_pct"], w, color="#d62728", label="tdEIT @ 100 kHz")
    ax1.bar(x - 0.5 * w, sub_y["fd_w_sub_med_pct"], w, color="#ff9896", label="fdEIT α_c (Yang z_l)")
    ax1.bar(x + 0.5 * w, sub_y["fd_c_sub_med_pct"], w, color="#f28e2b", label="fdEIT c_i (Yang z_l)")
    ax1.bar(x + 1.5 * w, sub_f["fd_c_sub_med_pct"], w, color="#2ca02c", label="fdEIT c_i (flat z_l)")
    # Async negative control marker at +/-0.50 deg (x=1)
    ax1.plot(1 - 1.5 * w, async_val, "v", color="#111111", ms=8, zorder=6, label=f"Async fdEIT ±0.5° ({async_val:.2f}%)")

    # Lesion reference lines (flat_z fdC signal for 10mm & 20mm dispersive tumor)
    s10 = float(sub_f["sig_t10_fdC_pct"].iloc[0])
    s20 = float(sub_f["sig_t20_fdC_pct"].iloc[0])
    ax1.axhline(s20, color="#1f77b4", ls="--", lw=1.3, label=f"20 mm GBM* fdC ({s20:.3f}%)")
    ax1.axhline(s10, color="#17becf", ls=":", lw=1.4, label=f"10 mm GBM* fdC ({s10:.3f}%)")

    ax1.set_yscale("log")
    ax1.set_ylim(5e-3, 18)
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls)
    ax1.set_xlabel("Elastic-Belt Random Electrode Angle Jitter (n = 40/level)")
    ax1.set_ylabel("Median False Shift (% of ||U_ref(100k)||₂, log)")
    ax1.set_title("A. Belt-Jitter Artifact: tdEIT vs Simultaneous fdEIT")
    ax1.legend(loc="upper left", fontsize=6.8, frameon=True, framealpha=0.92, ncol=2)

    # Panel B: SAR comparison for 10mm & 20mm dispersive tumor
    ax2.plot(x, sub_f["sar_td100_t10"], "o--", color="#d62728", lw=1.7, ms=6, label="tdEIT 100k (10 mm GBM*)")
    ax2.plot(x, sub_y["sar_fdC_t10"], "s-", color="#f28e2b", lw=1.7, ms=6, label="fdEIT c_i Yang z_l (10 mm)")
    ax2.plot(x, sub_f["sar_fdC_t10"], "^-", color="#2ca02c", lw=1.7, ms=6, label="fdEIT c_i flat z_l (10 mm)")
    ax2.plot(x, sub_y["sar_fdC_t20"], "s:", color="#b85a00", lw=1.7, ms=6, label="fdEIT c_i Yang z_l (20 mm)")
    ax2.plot(x, sub_f["sar_fdC_t20"], "^:", color="#0f6b0f", lw=1.7, ms=6, label="fdEIT c_i flat z_l (20 mm)")
    ax2.axhline(1.0, color="#111111", ls="--", lw=1.1, label="SAR = 1.0 threshold")
    ax2.set_yscale("log")
    ax2.set_ylim(0.012, 16)
    ax2.set_xticks(x)
    ax2.set_xticklabels(lbls)
    ax2.set_xlabel("Elastic-Belt Random Electrode Angle Jitter (n = 40/level)")
    ax2.set_ylabel("Signal-to-Artifact Ratio (SAR, log)")
    ax2.set_title("B. Suppression Factor & Tumor SAR (42–85× Reduction)")
    for i, r in sub_f.reset_index(drop=True).iterrows():
        ry = sub_y.reset_index(drop=True).iloc[i]
        ax2.text(i, r["sar_fdC_t20"] * 1.25, f"{ry['suppress_fdC_vs_td100']:.0f}× / {r['suppress_fdC_vs_td100']:.0f}×", ha="center", va="bottom", fontsize=7.0, color="#222222")
    ax2.legend(loc="lower center", fontsize=6.6, frameon=True, framealpha=0.93, ncol=2)

    fig.suptitle(
        "Exp 2: Simultaneous 10/100 kHz fdEIT vs Elastic-Belt Jitter Wall (thin_fine, skip5_d6, Exact Parity)",
        fontsize=10.5, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(PLOT_DIR / "exp2_fdeit_defeats_belt_jitter.png", dpi=150)
    plt.close(fig)


def plot_exp3_contact_afe() -> None:
    df3 = pd.read_csv(RES_DIR / "exp3a_freq_dependent_contact.csv")
    dfa = pd.read_csv(RES_DIR / "exp3b_afe_mismatch_calibration.csv")
    sub = df3[df3["protocol"] == "skip5_d6"]
    sub_a = dfa[dfa["protocol"] == "skip5_d6"].iloc[0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4), dpi=150)

    cond_order = [
        ("unif_drop_0.02_to_0.005", "Unif. Drop\n(20→5 mΩ·m²)"),
        ("yang2017_drop_420_to_96", "Yang '17 Drop\n(420→96 Ω)"),
        ("yang_e0_5x_both_freq", "e0 5× Dry\n(Both Freq)"),
        ("yang_e0_5x_10k_only", "e0 5× Dry\n(10 kHz Only)"),
        ("yang_e0_5x_100k_only", "e0 5× Dry\n(100 kHz Only)"),
    ]
    rows = [sub[sub["condition"] == k].iloc[0] for k, _ in cond_order]
    lbls = [l for _, l in cond_order]
    x = np.arange(len(cond_order))
    w = 0.34

    b1 = ax1.bar(x - w / 2, [r["fdC_sub_unmasked_pct"] for r in rows], w, color="#d62728", label="Unmasked (192 ch)")
    b2 = ax1.bar(x + w / 2, [r["fdC_sub_masked_pct"] for r in rows], w, color="#4e79a7", label="Mask touching e0 (144 ch)")
    t20_sig = float(sub[sub["condition"] == "yang_e0_5x_both_freq"]["t20_fdC_unmasked_pct"].iloc[0])
    ax1.axhline(t20_sig, color="#2ca02c", ls="--", lw=1.3, label=f"20 mm GBM* fdC ({t20_sig:.3f}%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(lbls, fontsize=7.6)
    ax1.set_ylabel("False fdEIT Shift (% of ||U_ref(100k)||₂)")
    ax1.set_title("A. Frequency-Dependent z_l(ω) & 1-El Dry Contact")
    ax1.set_ylim(0, 1.95)
    for b in (b1, b2):
        for bar in b:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.03, f"{h:.3f}", ha="center", va="bottom", fontsize=6.4, rotation=90)
    ax1.legend(loc="upper right", fontsize=7.2, frameon=True, framealpha=0.92)

    # Panel B: AFE inter-frequency mismatch calibration (log scale, clip machine zero to 1e-13 for display)
    afe_lbls = [
        "Uncalibrated\n(ideal α_c)",
        "Scalar α_c\n(phase only)",
        "Per-Ch c_i\n(healthy cal.)",
        "AFE + ±0.5° Jit\n(scalar α_c)",
        "AFE + ±0.5° Jit\n(per-ch c_i)",
        "20 mm GBM*\n(after c_i cal.)",
    ]
    afe_vals = [
        float(sub_a["uncal_ideal_alpha_pct"]),
        float(sub_a["scalar_alpha_afe_pct"]),
        max(float(sub_a["per_ch_cal_afe_pct"]), 1e-6),  # floor only for visual bar if ~1e-14
        float(sub_a["afe_plus_jit05_scalar_pct"]),
        float(sub_a["afe_plus_jit05_perch_pct"]),
        float(sub_a["t20_sig_per_ch_afe_pct"]),
    ]
    afe_cols = ["#d62728", "#f28e2b", "#2ca02c", "#d62728", "#1f77b4", "#59a14f"]
    xa = np.arange(len(afe_lbls))
    bars = ax2.bar(xa, afe_vals, 0.58, color=afe_cols)
    ax2.set_yscale("log")
    ax2.set_ylim(5e-7, 500)
    ax2.set_xticks(xa)
    ax2.set_xticklabels(afe_lbls, fontsize=7.1)
    ax2.set_ylabel("Residual / Signal (% of ||U_ref(100k)||₂, log)")
    ax2.set_title("B. AFE +155.7° Phase & 0.55–2.84× Gain Calibration")
    texts = [
        f"{afe_vals[0]:.1f}%",
        f"{afe_vals[1]:.1f}%",
        f"{float(sub_a['per_ch_cal_afe_pct']):.1e}%\n(exact zero)",
        f"{afe_vals[3]:.1f}%",
        f"{afe_vals[4]:.3f}%",
        f"{afe_vals[5]:.3f}%",
    ]
    for bar, txt in zip(bars, texts):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h * 1.45, txt, ha="center", va="bottom", fontsize=6.5)

    fig.suptitle(
        "Exp 3: Human-Head Contact Impedance z_l(ω) (Yang 2017) & AFE Mismatch (Nolte 14833292, skip5_d6)",
        fontsize=10.5, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(PLOT_DIR / "exp3_freq_dependent_contact_and_afe_cal.png", dpi=150)
    plt.close(fig)


def main() -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    plot_exp0_spectra()
    plot_exp1_pathologies()
    plot_exp2_jitter()
    plot_exp3_contact_afe()
    total = 0
    for p in sorted(PLOT_DIR.glob("*.png")):
        sz = p.stat().st_size
        total += sz
        print(f"  {p.name}: {sz/1024:.1f} KiB")
    print(f"Total PNG size: {total/1024:.1f} KiB ({total/1e6:.2f} MB SI)")


if __name__ == "__main__":
    main()
