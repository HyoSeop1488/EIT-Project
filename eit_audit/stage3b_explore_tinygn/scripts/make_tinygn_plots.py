"""Generate 4 crisp PNGs (dpi=150) for Stage 3B-Explore-TinyGN."""
from __future__ import annotations

import json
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

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.fontsize": 7.5,
    "legend.frameon": True,
    "legend.framealpha": 0.9,
})


def plot_exp1() -> None:
    df_lam = pd.read_csv(RES_DIR / "exp1a_lambda_sweep.csv")
    df_nos = pd.read_csv(RES_DIR / "exp1b_noser_sweep.csv")
    df_gcv = pd.read_csv(RES_DIR / "exp1d_gcv_lcurve.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.1), dpi=150)
    colors = {"skip5_d6": "#1f6fb2", "hybrid_full": "#c44e2b"}

    # Panel A: Unclipped lambda sweep PE/R @ 60 dB
    ax = axes[0]
    for pn, lbl in [("skip5_d6", "skip5_d6 (192 ch)"), ("hybrid_full", "hybrid_full (400 ch)")]:
        s = df_lam[(df_lam["protocol"] == pn) & (df_lam["snr_db"] == 60.0)].sort_values("lam_rel")
        ax.plot(s["lam_rel"], s["pe_r_mean"], "-o", color=colors[pn], lw=1.8, ms=4, label=f"{lbl} overall")
        ax.plot(s["lam_rel"], s["tumor_pe_r_mean"], "--s", color=colors[pn], lw=1.2, ms=3.5, alpha=0.85, label=f"{lbl} tumor-only")
        g_row = df_gcv[(df_gcv["protocol"] == pn) & (df_gcv["snr_db"] == 60.0)].iloc[0]
        ax.axvline(g_row["gcv_lam_rel_med"], color=colors[pn], ls=":", lw=1.0, alpha=0.7)
        ax.axvline(g_row["lcurve_lam_rel_med"], color=colors[pn], ls="-.", lw=1.0, alpha=0.7)
    ax.set_xscale("log")
    ax.set_xlabel(r"Regularization $\lambda_{\mathrm{rel}}$ (log scale)")
    ax.set_ylabel("Mean PE/R (normalized ellipse)")
    ax.set_title("A. Unclipped λ Sweep @ 60 dB (p=0, th=0.5)")
    ax.grid(True, which="both", ls=":", alpha=0.35)
    ax.legend(loc="upper right", fontsize=6.6)
    ax.text(0.02, 0.03, "dotted=GCV, dash-dot=L-curve", transform=ax.transAxes,
            fontsize=6.5, va="bottom", color="#444",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))

    # Panel B: Unclipped lambda sweep r_bias_slope @ 60 dB
    ax = axes[1]
    for pn, lbl in [("skip5_d6", "skip5_d6"), ("hybrid_full", "hybrid_full")]:
        s = df_lam[(df_lam["protocol"] == pn) & (df_lam["snr_db"] == 60.0)].sort_values("lam_rel")
        ax.plot(s["lam_rel"], s["r_bias_slope"], "-o", color=colors[pn], lw=1.8, ms=4, label=f"{lbl} overall")
        ax.plot(s["lam_rel"], s["tumor_r_bias_slope"], "--s", color=colors[pn], lw=1.2, ms=3.5, alpha=0.85, label=f"{lbl} tumor-only")
    ax.axhline(1.0, color="#333", ls="--", lw=0.9, alpha=0.6, label="Ideal slope = 1.0")
    ax.set_xscale("log")
    ax.set_xlabel(r"Regularization $\lambda_{\mathrm{rel}}$ (log scale)")
    ax.set_ylabel(r"Radial calibration slope ($r_{\mathrm{pred}}$ vs $r_{\mathrm{true}}$)")
    ax.set_title("B. Radial Bias Slope vs λ @ 60 dB")
    ax.set_ylim(0.25, 1.08)
    ax.grid(True, which="both", ls=":", alpha=0.35)
    ax.legend(loc="lower left", fontsize=7)

    # Panel C: NOSER depth weighting p=0..1.0 @ 60 dB (ring PE/R + slope)
    ax = axes[2]
    s5 = df_nos[(df_nos["protocol"] == "skip5_d6") & (df_nos["snr_db"] == 60.0)].sort_values("p")
    hy = df_nos[(df_nos["protocol"] == "hybrid_full") & (df_nos["snr_db"] == 60.0)].sort_values("p")
    ax.plot(s5["p"], s5["pe_r_deep"], "-^", color="#2c7bb6", lw=1.6, ms=5, label="skip5 Deep PE/R")
    ax.plot(s5["p"], s5["pe_r_mid"], "-o", color="#4dac26", lw=1.6, ms=4.5, label="skip5 Mid PE/R")
    ax.plot(s5["p"], s5["pe_r_shallow"], "-v", color="#d7191c", lw=1.6, ms=5, label="skip5 Shallow PE/R")
    ax.plot(s5["p"], s5["pe_r_mean"], "-s", color="#222222", lw=1.8, ms=4.5, label="skip5 Overall PE/R")
    ax.plot(hy["p"], hy["pe_r_mean"], "--s", color="#c44e2b", lw=1.5, ms=4, label="hybrid Overall PE/R")
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(s5["p"], s5["r_bias_slope"], ":D", color="#6a3d9a", lw=1.4, ms=4, label="skip5 r_bias")
    ax2.plot(hy["p"], hy["r_bias_slope"], ":D", color="#b15928", lw=1.4, ms=4, label="hybrid r_bias")
    ax2.set_ylabel("r_bias slope (dotted)", color="#555")
    ax2.set_ylim(0.25, 0.72)
    ax.set_xlabel(r"NOSER column exponent $p$ ($J_w = J\,\mathrm{diag}(s^{-p})$)")
    ax.set_ylabel("Mean PE/R (solid/dashed)")
    ax.set_title("C. NOSER Depth Trade-off @ 60 dB")
    ax.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax.set_ylim(0.08, 0.235)
    ax.grid(True, ls=":", alpha=0.35)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, fontsize=6.0, bbox_to_anchor=(0.0, 1.0))

    fig.suptitle("4-Layer CEM Head (head_coarse → head_fine, n=300): Unclipped λ & NOSER Depth Weighting", fontsize=11, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "exp1_unclipped_lambda_and_noser_depth.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_exp2() -> None:
    df_comp = pd.read_csv(RES_DIR / "exp2b_tinygn_pareto.csv")
    roc_data = json.loads((RES_DIR / "exp2a_roc_cache.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=150)

    # Panel A: Combined Flash KiB vs PE/R @ 60 dB
    ax = axes[0]
    sub = df_comp[(df_comp["snr_db"] == 60.0) & (df_comp["method"].str.contains("int8"))].copy()
    sub["kib"] = sub["combined_bytes"] / 1024.0

    styles = [
        ("skip5_d6", "svd", "#1f6fb2", "o", "skip5_d6 + Grid/Full SVD int8"),
        ("skip5_d6", "direct", "#6baed6", "s", "skip5_d6 + Grid Direct int8"),
        ("hybrid_full", "svd", "#c44e2b", "^", "hybrid_full + Grid/Full SVD int8"),
        ("hybrid_full", "direct", "#f4a582", "D", "hybrid_full + Grid Direct int8"),
    ]
    for pn, kind, col, mk, lbl in styles:
        m = (sub["protocol"] == pn) & (sub["method"].str.contains("svd") if kind == "svd" else sub["method"].str.contains("direct"))
        ss = sub[m]
        ax.scatter(ss["kib"], ss["pe_r_mean"], c=col, marker=mk, s=42, alpha=0.88, edgecolors="white", lw=0.4, label=lbl, zorder=4)

    # Reference lines for uncompressed fp32
    ref_s5 = df_comp[(df_comp["snr_db"] == 60.0) & (df_comp["protocol"] == "skip5_d6") & (df_comp["variant"].str.startswith("p0")) & (df_comp["method"] == "full_fp32_ref")]["pe_r_mean"].iloc[0]
    ref_hy = df_comp[(df_comp["snr_db"] == 60.0) & (df_comp["protocol"] == "hybrid_full") & (df_comp["variant"].str.startswith("p0")) & (df_comp["method"] == "full_fp32_ref")]["pe_r_mean"].iloc[0]
    ax.axhline(ref_s5, color="#1f6fb2", ls="--", lw=1.0, alpha=0.65, label=f"skip5 fp32 ref (802 KiB): {ref_s5:.3f}")
    ax.axhline(ref_hy, color="#c44e2b", ls="--", lw=1.0, alpha=0.65, label=f"hybrid fp32 ref (1.66 MiB): {ref_hy:.3f}")
    ax.axvline(24.0, color="#222222", ls="-", lw=1.8, alpha=0.85, label="MCU Flash cap (24 KiB)")
    ax.axvspan(0, 24.0, color="#eaf7ea", alpha=0.5, zorder=0)

    # Annotate two Pareto champions
    ax.annotate("hybrid grid48_svd_k8\n5.83 KiB, PE/R=0.112", xy=(5968 / 1024, 0.1119), xytext=(10.5, 0.104),
                fontsize=6.8, color="#8c2d04", arrowprops=dict(arrowstyle="->", color="#8c2d04", lw=0.9))
    ax.annotate("skip5 grid96_svd_k12\n5.65 KiB, PE/R=0.141", xy=(5788 / 1024, 0.1412), xytext=(10.0, 0.130),
                fontsize=6.8, color="#08519c", arrowprops=dict(arrowstyle="->", color="#08519c", lw=0.9))

    ax.set_xlabel("Combined Flash: CircCNN_tiny + TinyGN [KiB, ESTIMATED_INT8_BYTES]")
    ax.set_ylabel("Mean PE/R @ 60 dB (head_fine, n=300)")
    ax.set_title("A. Combined <= 24 KiB Flash Pareto Frontier")
    ax.set_xlim(0, 58)
    ax.set_ylim(0.098, 0.162)
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(loc="upper right", fontsize=6.5)

    # Panel B: CircCNN_tiny int8_sim vs F0_norm ROC curves
    ax = axes[1]
    roc_specs = [
        ("skip5_d6_60db", "#1f6fb2", "-", "skip5_d6 CircCNN int8 @ 60 dB"),
        ("hybrid_full_60db", "#c44e2b", "-", "hybrid_full CircCNN int8 @ 60 dB"),
        ("skip5_d6_50db", "#1f6fb2", "--", "skip5_d6 CircCNN int8 @ 50 dB"),
        ("hybrid_full_50db", "#c44e2b", "--", "hybrid_full CircCNN int8 @ 50 dB"),
    ]
    for key, col, ls, lbl in roc_specs:
        d = roc_data[key]
        ax.plot(d["cnn_fpr"], d["cnn_tpr"], color=col, ls=ls, lw=1.8, label=f"{lbl} (AUC={d['cnn_auc']:.3f})")
    # Add F0_norm baselines
    d50 = roc_data["skip5_d6_50db"]
    d60 = roc_data["skip5_d6_60db"]
    ax.plot(d60["f0_fpr"], d60["f0_tpr"], color="#666666", ls=":", lw=1.4, label=f"skip5_d6 F0_norm @ 60 dB (AUC={d60['f0_auc']:.3f})")
    ax.plot(d50["f0_fpr"], d50["f0_tpr"], color="#999999", ls="-.", lw=1.3, label=f"skip5_d6 F0_norm @ 50 dB (AUC={d50['f0_auc']:.3f})")
    ax.axvline(0.05, color="#333", ls=":", lw=0.8, alpha=0.6)
    ax.text(0.058, 0.10, "FPR=5%", fontsize=7, color="#333")
    ax.set_xlabel("False Positive Rate (1 − Specificity)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.set_title("B. Binary Detection ROC (CircCNN_tiny int8_sim, n=400)")
    ax.set_xlim(-0.01, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, ls=":", alpha=0.35)
    ax.legend(loc="lower right", fontsize=6.8)

    fig.suptitle("MCU <= 24 KiB Co-Existence: TinyGN SVD/Grid + CircCNN_tiny (SIMULATED_INT8_EVAL)", fontsize=11, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "exp2_tinygn_circcnn_24kib_pareto.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_exp3() -> None:
    df_a = pd.read_csv(RES_DIR / "exp3a_scalp_thickness_atten.csv")
    df_l = pd.read_csv(RES_DIR / "exp3b_scalp_thickness_loc.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=150)

    # Panel A: Mid 10 mm tumor & edema shift (%) thick vs thin
    ax = axes[0]
    p_order = ["adj_d1", "skip3_d4", "skip5_d6", "opp_unique"]
    x = np.arange(len(p_order))
    w = 0.20

    def get_vals(scalp_tag, kind):
        s = df_a[(df_a["scalp"] == scalp_tag) & (df_a["kind"] == kind) & (df_a["depth"] == "mid")].set_index("protocol")
        return [float(s.loc[p, "rel_shift_pct"]) for p in p_order]

    b1 = ax.bar(x - 1.5 * w, get_vals("thick_12.2-14.3mm", "tumor"), w, color="#2c7bb6", label="Tumor — Thick (12.2–14.3 mm)")
    b2 = ax.bar(x - 0.5 * w, get_vals("thin_6.5-7.6mm", "tumor"), w, color="#d7191c", label="Tumor — Thin (6.5–7.6 mm)")
    b3 = ax.bar(x + 0.5 * w, get_vals("thick_12.2-14.3mm", "edema"), w, color="#92c5de", label="Edema — Thick (12.2–14.3 mm)")
    b4 = ax.bar(x + 1.5 * w, get_vals("thin_6.5-7.6mm", "edema"), w, color="#f4a582", label="Edema — Thin (6.5–7.6 mm)")

    ax.axhline(0.3162, color="#444444", ls="--", lw=1.2, label="50 dB noise floor (0.316%)")
    ax.axhline(0.1000, color="#111111", ls=":", lw=1.2, label="60 dB noise floor (0.100%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.008, f"{h:.2f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(p_order)
    ax.set_ylabel(r"Relative boundary shift $\|\Delta U\|_2 / \|U_{\mathrm{ref}}\|_2$ [%]")
    ax.set_title("A. 10 mm Mid Inclusion Shift: Thick vs Thin Scalp")
    ax.set_ylim(0, 0.445)
    ax.grid(True, axis="y", ls=":", alpha=0.35)
    ax.legend(loc="upper left", fontsize=6.5, ncol=2)

    # Panel B: Localization PE/R & S8 comparison (p=0.0, head_fine n=200)
    ax = axes[1]
    cases = [
        ("skip5_d6", 50.0, "skip5\n50 dB"),
        ("hybrid_full", 50.0, "hybrid\n50 dB"),
        ("skip5_d6", 60.0, "skip5\n60 dB"),
        ("hybrid_full", 60.0, "hybrid\n60 dB"),
    ]
    xc = np.arange(len(cases))
    wc = 0.34
    th_pe, tn_pe, th_s8, tn_s8 = [], [], [], []
    for pn, snr, _ in cases:
        r_th = df_l[(df_l["scalp"] == "thick_12.2-14.3mm") & (df_l["protocol"] == pn) & (df_l["snr_db"] == snr) & (df_l["weight"] == "p=0.0")].iloc[0]
        r_tn = df_l[(df_l["scalp"] == "thin_6.5-7.6mm") & (df_l["protocol"] == pn) & (df_l["snr_db"] == snr) & (df_l["weight"] == "p=0.0")].iloc[0]
        th_pe.append(r_th["pe_r_mean"]); tn_pe.append(r_tn["pe_r_mean"])
        th_s8.append(r_th["s8_acc"]); tn_s8.append(r_tn["s8_acc"])

    bt1 = ax.bar(xc - wc / 2, th_pe, wc, color="#2c7bb6", label="Thick scalp PE/R")
    bt2 = ax.bar(xc + wc / 2, tn_pe, wc, color="#d7191c", label="Thin scalp PE/R")
    for b, s8 in zip(bt1, th_s8):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, f"{b.get_height():.3f}\nS8:{s8:.2f}", ha="center", va="bottom", fontsize=6.4, color="#1b4f72")
    for b, s8 in zip(bt2, tn_s8):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, f"{b.get_height():.3f}\nS8:{s8:.2f}", ha="center", va="bottom", fontsize=6.4, color="#922b21")

    ax.set_xticks(xc)
    ax.set_xticklabels([c[2] for c in cases])
    ax.set_ylabel("Mean PE/R (lower is better)")
    ax.set_title("B. Independent-Mesh Localization (p=0.0, n_test=200)")
    ax.set_ylim(0, 0.345)
    ax.grid(True, axis="y", ls=":", alpha=0.35)
    ax.legend(loc="upper right", fontsize=7.5)

    fig.suptitle("Physiological Scalp Thickness Sensitivity (6.5–7.6 mm vs 12.2–14.3 mm, 4-Layer CEM Head)", fontsize=11, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "exp3_thick_vs_thin_scalp_comparison.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


def plot_exp4() -> None:
    df_j = pd.read_csv(RES_DIR / "exp3c_joint_jitter_contact.csv")

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=150)

    # Panel A: Grouped bars of Normal false shift % (median + p95 error bar) on log scale
    ax = axes[0]
    j_vals = [0.0, 0.25, 0.50]
    x = np.arange(len(j_vals))
    w = 0.13
    configs = [
        ("adj_d1", "OFF", "#9ecae1", "adj_d1: z_k OFF"),
        ("adj_d1", "1el_5x_unmasked", "#3182bd", "adj_d1: 1-el 5× unmasked"),
        ("adj_d1", "1el_5x_masked", "#08519c", "adj_d1: 1-el 5× masked"),
        ("skip5_d6", "OFF", "#fcae91", "skip5_d6: z_k OFF"),
        ("skip5_d6", "1el_5x_unmasked", "#fb6a4a", "skip5_d6: 1-el 5× unmasked"),
        ("skip5_d6", "1el_5x_masked", "#a50f15", "skip5_d6: 1-el 5× masked"),
    ]
    for idx, (pn, zm, col, lbl) in enumerate(configs):
        offs = (idx - 2.5) * w
        meds, p95s = [], []
        for jv in j_vals:
            row = df_j[(df_j["protocol"] == pn) & (df_j["jitter_deg"] == jv) & (df_j["z_mode"] == zm)].iloc[0]
            meds.append(max(row["joint_med_pct"], 0.005))  # floor for log plot only if 0
            p95s.append(max(row["joint_p95_pct"] - row["joint_med_pct"], 0.0))
        bars = ax.bar(x + offs, meds, w, color=col, label=lbl, edgecolor="white", lw=0.4)
        # Skip errorbar when exact 0
        for xi, m, e in zip(x + offs, meds, p95s):
            if m > 0.01:
                ax.errorbar(xi, m, yerr=[[0.0], [e]], fmt="none", ecolor="#222", elinewidth=0.9, capsize=2)

    tum_adj = float(df_j[df_j["protocol"] == "adj_d1"]["tumor_mid_pct"].iloc[0])
    tum_s5 = float(df_j[df_j["protocol"] == "skip5_d6"]["tumor_mid_pct"].iloc[0])
    ax.axhline(tum_s5, color="#a50f15", ls="--", lw=1.2, label=f"10 mm tumor skip5_d6 ({tum_s5:.3f}%)")
    ax.axhline(tum_adj, color="#08519c", ls=":", lw=1.2, label=f"10 mm tumor adj_d1 ({tum_adj:.3f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels(["0.00°\n(rigid belt)", "±0.25°\n(~0.4 mm)", "±0.50°\n(~0.8 mm)"])
    ax.set_ylabel("Normal False Shift % (bar=median, cap=p95)")
    ax.set_title("A. Joint Belt Jitter × 1-el 5× Loose Contact (n=40)")
    ax.set_ylim(0, 4.55)
    ax.grid(True, axis="y", ls=":", alpha=0.35)
    ax.legend(loc="upper left", fontsize=6.2, ncol=2)

    # Panel B: Quadrature vs linear additive ratio (joint cases only)
    ax = axes[1]
    sub = df_j[(df_j["jitter_deg"] > 0.0) & (df_j["z_mode"] != "OFF")].copy()
    labels = [f"{r.protocol.replace('_d1','').replace('_d6','')}\n±{r.jitter_deg:.2f}°\n{'mask' if 'masked' in r.z_mode and 'un' not in r.z_mode else 'unm'}" for r in sub.itertuples()]
    xb = np.arange(len(sub))
    wb = 0.35
    b_sum = ax.bar(xb - wb / 2, sub["ratio_vs_sum"], wb, color="#4e79a7", label=r"Joint / $(s_{\mathrm{jit}} + s_z)$ (linear sum)")
    b_q = ax.bar(xb + wb / 2, sub["ratio_vs_quad"], wb, color="#59a14f", label=r"Joint / $\sqrt{s_{\mathrm{jit}}^2 + s_z^2}$ (quadrature)")
    ax.axhline(1.0, color="#222", ls="--", lw=1.1, label="Exact match = 1.00")
    for b in b_q:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=6.2, rotation=90)
    for b in b_sum:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() - 0.012, f"{b.get_height():.2f}", ha="center", va="top", fontsize=6.2, rotation=90, color="white", fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(labels, fontsize=7.0)
    ax.set_ylabel("Interaction Ratio (median over n=40)")
    ax.set_title("B. Artifact Superposition: Quadrature vs Linear Sum")
    ax.set_ylim(0.70, 1.16)
    ax.grid(True, axis="y", ls=":", alpha=0.35)
    ax.legend(loc="lower center", ncol=1, fontsize=6.8)

    fig.suptitle("Thick 4-Layer CEM Head: Geometric Belt Jitter Dominates 1-el 5× Contact Swing", fontsize=11, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "exp4_joint_jitter_and_contact_z.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


def main() -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    plot_exp1()
    plot_exp2()
    plot_exp3()
    plot_exp4()
    total = 0
    for p in sorted(PLOT_DIR.glob("*.png")):
        sz = p.stat().st_size
        total += sz
        print(f"  {p.name:44s} {sz/1024:.1f} KiB")
    print(f"Total plots size: {total/1024:.1f} KiB")


if __name__ == "__main__":
    main()
