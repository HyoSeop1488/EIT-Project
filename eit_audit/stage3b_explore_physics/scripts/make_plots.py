"""Generate 4 crisp matplotlib figures (dpi=150) for Stage 3B-Explore-Physics."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
EXP_DIR = ROOT / "eit_audit" / "stage3b_explore_physics"
RES_DIR = EXP_DIR / "results"
PLOT_DIR = EXP_DIR / "plots"

PROTO_ORDER = [
    "adj_d1",
    "skip1_d2",
    "skip2_d3",
    "skip3_d4",
    "skip5_d6",
    "opp_unique_d8",
    "hybrid_budget_adj_s3",
    "hybrid_full_adj_s3",
]
PROTO_LABELS = {
    "adj_d1": "adj\n(208)",
    "skip1_d2": "skip1\n(192)",
    "skip2_d3": "skip2\n(192)",
    "skip3_d4": "skip3\n(192)",
    "skip5_d6": "skip5\n(192)",
    "opp_unique_d8": "opp_u\n(96)",
    "hybrid_budget_adj_s3": "hyb_b\n(200)",
    "hybrid_full_adj_s3": "hyb_f\n(400)",
}

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
})


def plot_exp_a_patterns_csf() -> None:
    df = pd.read_csv(RES_DIR / "expA_depth_attenuation.csv")
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6), sharex=True)

    colors = {
        "no_skull": "#4c78a8",
        "cranial_2layer": "#e45756",
        "cranial_3layer_csf": "#f58518",
        "no_skull_14": "#4c78a8",
        "cranial_2layer_14": "#e45756",
        "cranial_3layer_thin_csf_14": "#54a24b",
    }
    x = np.arange(len(PROTO_ORDER))
    labels = [PROTO_LABELS[p] for p in PROTO_ORDER]

    # Top-left: Mid-depth tumor (r=0.35) shift % (n10 thick CSF vs n14 thin CSF)
    ax = axes[0, 0]
    for tag, model, lbl, ls, mk in [
        ("n10_thick_csf", "no_skull", "No skull (n10)", "--", "o"),
        ("n10_thick_csf", "cranial_2layer", "2-layer skull (n10)", "-", "s"),
        ("n14_thin_csf", "cranial_3layer_thin_csf_14", "3-layer thin CSF Δr=0.04 (n14)", "-", "^"),
        ("n10_thick_csf", "cranial_3layer_csf", "3-layer thick CSF Δr=0.08 (n10)", "-", "d"),
    ]:
        s = df[(df["mesh_tag"] == tag) & (df["model"] == model) & (df["depth"] == "mid") & (df["subtype"] == "tumor")]
        y = [float(s[s["protocol"] == p]["dv_rel_pct_mean"].iloc[0]) for p in PROTO_ORDER]
        ax.plot(x, y, linestyle=ls, marker=mk, linewidth=1.8, markersize=5, label=lbl, color=colors[model])
    ax.axhline(0.91, color="#555555", linestyle=":", linewidth=1.1, label="liuxx012 leg (0.91%)")
    ax.axhline(1.00, color="#888888", linestyle="-.", linewidth=1.0, label="40 dB AWGN (1.00%)")
    ax.axhline(0.048, color="#222222", linestyle=":", linewidth=0.9, label="25520786 brachial (0.048%)")
    ax.set_yscale("log")
    ax.set_ylabel("||ΔV||₂ / ||V_ref||₂ (%)")
    ax.set_title("Mid-Depth Tumor (r=0.35, σ=0.375, r_inc=0.10)")
    ax.set_ylim(0.018, 2.8)
    ax.grid(True, axis="y", alpha=0.3, which="both")
    ax.legend(loc="lower center", ncol=2, frameon=True, fontsize=6.5)

    # Top-right: Shallow tumor (r=0.60) shift %
    ax = axes[0, 1]
    for tag, model, lbl, ls, mk in [
        ("n10_thick_csf", "no_skull", "No skull (n10)", "--", "o"),
        ("n10_thick_csf", "cranial_2layer", "2-layer skull (n10)", "-", "s"),
        ("n14_thin_csf", "cranial_3layer_thin_csf_14", "3-layer thin CSF Δr=0.04 (n14)", "-", "^"),
        ("n10_thick_csf", "cranial_3layer_csf", "3-layer thick CSF Δr=0.08 (n10)", "-", "d"),
    ]:
        s = df[(df["mesh_tag"] == tag) & (df["model"] == model) & (df["depth"] == "shallow") & (df["subtype"] == "tumor")]
        y = [float(s[s["protocol"] == p]["dv_rel_pct_mean"].iloc[0]) for p in PROTO_ORDER]
        ax.plot(x, y, linestyle=ls, marker=mk, linewidth=1.8, markersize=5, label=lbl, color=colors[model])
    ax.axhline(0.91, color="#555555", linestyle=":", linewidth=1.1, label="liuxx012 leg (0.91%)")
    ax.axhline(2.02, color="#777777", linestyle="--", linewidth=1.0, label="Nolte 14833292 (2.02%)")
    ax.axhline(2.90, color="#aa3333", linestyle=":", linewidth=1.1, label="liuxx012 arm (2.90%)")
    ax.set_yscale("log")
    ax.set_ylabel("||ΔV||₂ / ||V_ref||₂ (%)")
    ax.set_title("Shallow Tumor (r=0.60, σ=0.375, r_inc=0.10)")
    ax.set_ylim(0.06, 4.4)
    ax.grid(True, axis="y", alpha=0.3, which="both")
    ax.legend(loc="lower left", ncol=2, frameon=True, fontsize=6.5)

    # Bottom-left: Attenuation ratio (NoSkull / Model) at mid-depth tumor
    ax = axes[1, 0]
    for tag, model, lbl, mk in [
        ("n10_thick_csf", "cranial_2layer", "2-layer skull (n10)", "s"),
        ("n14_thin_csf", "cranial_3layer_thin_csf_14", "3-layer thin CSF Δr=0.04 (n14)", "^"),
        ("n10_thick_csf", "cranial_3layer_csf", "3-layer thick CSF Δr=0.08 (n10)", "d"),
    ]:
        s = df[(df["mesh_tag"] == tag) & (df["model"] == model) & (df["depth"] == "mid") & (df["subtype"] == "tumor")]
        y = [float(s[s["protocol"] == p]["atten_rel_pct_mean"].iloc[0]) for p in PROTO_ORDER]
        ax.plot(x, y, marker=mk, linewidth=1.8, markersize=5, label=lbl, color=colors[model])
    ax.set_ylabel("Attenuation Ratio (NoSkull / Model)")
    ax.set_title("Skull + CSF Relative Attenuation (Mid-Depth Tumor)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right", frameon=True)

    # Bottom-right: Deep tumor (r=0.05) vs Mid-depth edema (r=0.35) on 2-layer vs thin-CSF
    ax = axes[1, 1]
    for tag, model, depth, st, lbl, ls, mk in [
        ("n10_thick_csf", "cranial_2layer", "deep", "tumor", "2L deep tumor (r=0.05)", "-", "o"),
        ("n10_thick_csf", "cranial_2layer", "mid", "edema", "2L mid edema (σ=0.118)", "--", "s"),
        ("n14_thin_csf", "cranial_3layer_thin_csf_14", "deep", "tumor", "3L-thin deep tumor (r=0.05)", "-", "^"),
        ("n14_thin_csf", "cranial_3layer_thin_csf_14", "mid", "edema", "3L-thin mid edema (σ=0.118)", "--", "d"),
    ]:
        s = df[(df["mesh_tag"] == tag) & (df["model"] == model) & (df["depth"] == depth) & (df["subtype"] == st)]
        y = [float(s[s["protocol"] == p]["dv_rel_pct_mean"].iloc[0]) for p in PROTO_ORDER]
        ax.plot(x, y, linestyle=ls, marker=mk, linewidth=1.8, markersize=5, label=lbl)
    ax.axhline(0.048, color="#222222", linestyle=":", linewidth=0.9, label="25520786 brachial (0.048%)")
    ax.axhline(1.00, color="#888888", linestyle="-.", linewidth=1.0, label="40 dB AWGN (1.00%)")
    ax.set_yscale("log")
    ax.set_ylabel("||ΔV||₂ / ||V_ref||₂ (%)")
    ax.set_title("Hard Cases: Deep Tumor & Low-Contrast Edema")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0.004, 1.4)
    ax.grid(True, axis="y", alpha=0.3, which="both")
    ax.legend(loc="lower left", ncol=2, frameon=True, fontsize=6.5)

    fig.suptitle("Experiment A: 16-Electrode Excitation Patterns × Skull & CSF Shunting (PEM, 2D Circular)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(PLOT_DIR / "expA_patterns_2layer_vs_csf_3layer.png", dpi=150)
    plt.close(fig)


def plot_exp_a_tradeoff() -> None:
    df_loc = pd.read_csv(RES_DIR / "expA_localization_ridge.csv")
    df_jac = pd.read_csv(RES_DIR / "expA_jacobian_svd.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    short = {
        "adj_d1": "adj",
        "skip1_d2": "s1",
        "skip2_d3": "s2",
        "skip3_d4": "s3",
        "skip5_d6": "s5",
        "opp_unique_d8": "opp_u",
        "hybrid_budget_adj_s3": "hyb_b",
        "hybrid_full_adj_s3": "hyb_f",
    }

    # Panel 1: 2-layer @ 40 dB: Tumor median shift % vs S8 accuracy
    ax = axes[0]
    s2 = df_loc[(df_loc["model"] == "cranial_2layer") & (df_loc["snr_db"] == 40.0)]
    for _, row in s2.iterrows():
        c = "#e45756" if row["protocol"] == "adj_d1" else ("#54a24b" if row["protocol"] == "skip3_d4" else "#4c78a8")
        sz = 40 + 0.35 * row["n_meas"]
        ax.scatter(row["dv_pct_med_tumor"], row["s8_acc"], s=sz, color=c, alpha=0.88, edgecolors="k", linewidths=0.7)
        ax.annotate(short[row["protocol"]], (row["dv_pct_med_tumor"], row["s8_acc"]), xytext=(5, 4), textcoords="offset points", fontsize=8)
    ax.axvline(1.0, color="#888888", linestyle="-.", linewidth=0.9, label="40 dB noise (1.0%)")
    ax.set_xlabel("Median Tumor ||ΔV||₂ / ||V_ref||₂ (%)")
    ax.set_ylabel("Sector-8 Accuracy (Ridge, n10 @ 40 dB)")
    ax.set_title("2-Layer Cranial: Shift vs S8 Acc")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")

    # Panel 2: Median Angular Error (deg) across protocols: 2-layer (40 vs 30 dB)
    ax = axes[1]
    x = np.arange(len(PROTO_ORDER))
    w = 0.36
    y40 = [float(s2[s2["protocol"] == p]["med_ang_err_deg"].iloc[0]) for p in PROTO_ORDER]
    s2_30 = df_loc[(df_loc["model"] == "cranial_2layer") & (df_loc["snr_db"] == 30.0)]
    y30 = [float(s2_30[s2_30["protocol"] == p]["med_ang_err_deg"].iloc[0]) for p in PROTO_ORDER]
    ax.bar(x - w / 2, y40, width=w, color="#4c78a8", label="40 dB AWGN")
    ax.bar(x + w / 2, y30, width=w, color="#f58518", label="30 dB AWGN")
    ax.set_xticks(x)
    ax.set_xticklabels([short[p] for p in PROTO_ORDER])
    ax.set_ylabel("Median Angular Error (°)")
    ax.set_title("2-Layer Cranial: Ridge Angular Error")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right")

    # Panel 3: Brain-ROI Jacobian Frobenius sensitivity norm vs cond(s1/s20)
    ax = axes[2]
    offsets_2l = {
        "adj_d1": (6, 6), "skip1_d2": (-10, 7), "skip2_d3": (5, -9),
        "skip3_d4": (5, 2), "skip5_d6": (-12, -11), "opp_unique_d8": (-18, 6),
        "hybrid_budget_adj_s3": (6, -7), "hybrid_full_adj_s3": (-18, -11),
    }
    for mn, col, mk, lbl in [
        ("cranial_2layer", "#4c78a8", "o", "2-layer skull"),
        ("cranial_3layer_csf", "#e45756", "d", "3-layer + thick CSF"),
    ]:
        sj = df_jac[df_jac["model"] == mn]
        for _, row in sj.iterrows():
            dx, dy = offsets_2l.get(row["protocol"], (4, 3)) if mn == "cranial_2layer" else (4, 3)
            ax.scatter(row["brain_cond_s1_s20"], row["brain_frob_norm"], color=col, marker=mk, s=55, alpha=0.85)
            ax.annotate(short[row["protocol"]], (row["brain_cond_s1_s20"], row["brain_frob_norm"]), xytext=(dx, dy), textcoords="offset points", fontsize=7.0)
        ax.scatter([], [], color=col, marker=mk, label=lbl)
    ax.set_yscale("log")
    ax.set_xlabel("Brain-ROI Jacobian Cond Ratio s₁ / s₂₀")
    ax.set_ylabel("Brain-ROI ||J_rel||_F (log scale)")
    ax.set_title("Jacobian Conditioning vs Brain Sensitivity")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend(loc="upper right")

    fig.suptitle("Experiment A: Detection Margin vs Localization & Jacobian Conditioning (Train n8 → Test n10)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOT_DIR / "expA_detection_vs_localization_tradeoff.png", dpi=150)
    plt.close(fig)


def plot_exp_b_belt() -> None:
    df_d = pd.read_csv(RES_DIR / "expB_belt_distortions.csv")
    df_r = pd.read_csv(RES_DIR / "expB_jitter_aug_rescue.csv")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0), gridspec_kw={"width_ratios": [1.55, 1.0]})

    # Left: Shift % median across deformations for cranial_2layer (adj vs skip3 vs opp) + extremity adj
    ax = axes[0]
    defs = [
        "rigid_rot_1.5deg_normal",
        "rigid_rot_5.0deg_normal",
        "iid_jitter_pm0.50deg",
        "iid_jitter_pm1.50deg",
        "iid_jitter_pm2.25deg",
        "local_stretch_1.5deg",
        "local_stretch_3.0deg",
        "ellipse_ab1.05_unmatched",
        "ellipse_ab1.15_unmatched",
        "ellipse_ab1.25_unmatched",
        "ellipse_ab1.15_ref_absorbed",
    ]
    dlabels = [
        "Rigid +1.5°",
        "Rigid +5.0°",
        "Jitter ±0.5°",
        "Jitter ±1.5°",
        "Jitter ±2.25°",
        "Stretch 1.5°",
        "Stretch 3.0°",
        "Ellipse 1.05 (unm)",
        "Ellipse 1.15 (unm)",
        "Ellipse 1.25 (unm)",
        "Ellipse 1.15 (ref)",
    ]
    y = np.arange(len(defs))
    h = 0.25
    series = [
        ("cranial_2layer", "adj_d1", "#e45756", "Cranial 2L adj"),
        ("cranial_2layer", "skip3_d4", "#54a24b", "Cranial 2L skip3"),
        ("extremity", "adj_d1", "#4c78a8", "Extremity adj"),
    ]
    for idx_s, (mode, proto, col, lbl) in enumerate(series):
        sub = df_d[(df_d["mode"] == mode) & (df_d["protocol"] == proto)]
        vals = [max(float(sub[sub["deformation"] == d]["shift_pct_median"].iloc[0]), 0.005) for d in defs]
        ax.barh(y + (idx_s - 1) * h, vals, height=h, color=col, label=lbl)
    ax.axvline(0.91, color="#555555", linestyle=":", linewidth=1.0, label="Ext/leg noise (0.91%)")
    ax.axvline(0.66, color="#aa3333", linestyle="--", linewidth=1.0, label="Cranial 2L tum med (0.66%)")
    ax.set_xscale("log")
    ax.set_yticks(y)
    ax.set_yticklabels(dlabels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Median ||V_def - V_ref||₂ / ||V_ref||₂ (%) [log; 0 plotted at 0.005%]")
    ax.set_title("Unmatched Elastic Belt Distortions vs Absorbed Ellipse Ref")
    ax.grid(True, axis="x", alpha=0.3, which="both")
    ax.legend(loc="upper left", fontsize=7.0, frameon=True)

    # Right: Jitter-aug rescue (extremity adj-208, test_jitter1.5_40dB)
    ax = axes[1]
    tj = df_r[df_r["test_set"] == "test_jitter1.5_40dB"].copy()
    labels_r = ["F0 norm\n(clean thr)", "LogReg\nAWGN", "LogReg\n+Jit1.5°", "MLP\nAWGN", "MLP\n+Jit1.5°"]
    keys = [
        ("F0_norm_clean_thr", "F0_norm"),
        ("RegimeB_AWGN_only", "LogReg"),
        ("RegimeB_plus_Jitter1.5", "LogReg"),
        ("RegimeB_AWGN_only", "MLP(32,16)"),
        ("RegimeB_plus_Jitter1.5", "MLP(32,16)"),
    ]
    xr = np.arange(len(keys))
    w = 0.27
    aurocs = [float(tj[(tj["train_regime"] == r) & (tj["model"] == m)]["auroc"].iloc[0]) for r, m in keys]
    fprs = [float(tj[(tj["train_regime"] == r) & (tj["model"] == m)]["fpr"].iloc[0]) for r, m in keys]
    recs = [float(tj[(tj["train_regime"] == r) & (tj["model"] == m)]["recall"].iloc[0]) for r, m in keys]
    ax.bar(xr - w, aurocs, width=w, color="#4c78a8", label="AUROC")
    ax.bar(xr, fprs, width=w, color="#e45756", label="FPR (target ≤0.05)")
    ax.bar(xr + w, recs, width=w, color="#54a24b", label="Recall")
    ax.axhline(0.05, color="#aa2222", linestyle=":", linewidth=0.9)
    ax.set_xticks(xr)
    ax.set_xticklabels(labels_r, fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Metric Value")
    ax.set_title("±1.5° Jitter Rescue Test (Extremity adj-208, 40 dB)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right", fontsize=7.5, frameon=True)

    fig.suptitle("Experiment B: Elastic Belt Mechanics (Smooth Angular Warp, n10, n=100)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(PLOT_DIR / "expB_elastic_belt_distortions.png", dpi=150)
    plt.close(fig)


def plot_exp_c_frontend() -> None:
    df_g = pd.read_csv(RES_DIR / "expC_gain_imbalance.csv")
    df_j = pd.read_csv(RES_DIR / "expC_session_jump.csv")
    df_p = pd.read_csv(RES_DIR / "expC_phase_rotation_placeholder.csv")
    df_f = pd.read_csv(RES_DIR / "expC_handedness_flip.csv")

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6))

    # Top-left: Gain imbalance F0 AUROC (extremity vs cranial)
    ax = axes[0, 0]
    conds = [
        ("baseline_40dB", "global_l2", "Base\n40 dB"),
        ("gain_pm12pct_uncalibrated", "global_l2", "±12%\nuncal"),
        ("gain_pm12pct_calibrated", "global_l2", "±12%\ncal L2"),
        ("gain_pm12pct_calibrated", "channelwise_abs", "±12%\ncal ch"),
        ("gain_0.55_2.84x_uncalibrated", "global_l2", "0.55–2.84×\nuncal"),
        ("gain_0.55_2.84x_calibrated", "global_l2", "0.55–2.84×\ncal L2"),
        ("gain_0.55_2.84x_calibrated", "channelwise_abs", "0.55–2.84×\ncal ch"),
    ]
    x = np.arange(len(conds))
    w = 0.36
    y_ext = [float(df_g[(df_g["mode"] == "extremity") & (df_g["condition"] == c) & (df_g["norm_type"] == nt)]["f0_auroc"].iloc[0]) for c, nt, _ in conds]
    y_cr = [float(df_g[(df_g["mode"] == "cranial_2layer") & (df_g["condition"] == c) & (df_g["norm_type"] == nt)]["f0_auroc"].iloc[0]) for c, nt, _ in conds]
    ax.bar(x - w / 2, y_ext, width=w, color="#4c78a8", label="Extremity")
    ax.bar(x + w / 2, y_cr, width=w, color="#f58518", label="Cranial 2L")
    ax.axhline(0.5, color="#888888", linestyle=":", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, _, lbl in conds], fontsize=7.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F0_norm AUROC")
    ax.set_title("Per-Channel Static Gain Imbalance (40 dB)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="lower left")

    # Top-right: +3.0% Session jump raw vs alpha-rescaled
    ax = axes[0, 1]
    jconds = [
        ("baseline_40dB", "Baseline\n40 dB"),
        ("session_jump_plus3pct_raw", "+3% Jump\nraw"),
        ("session_jump_plus3pct_alpha_rescaled", "+3% Jump\nα-rescaled"),
    ]
    xj = np.arange(len(jconds))
    wj = 0.20
    ext_au = [float(df_j[(df_j["mode"] == "extremity") & (df_j["condition"] == c)]["f0_auroc"].iloc[0]) for c, _ in jconds]
    ext_fp = [float(df_j[(df_j["mode"] == "extremity") & (df_j["condition"] == c)]["f0_fpr"].iloc[0]) for c, _ in jconds]
    cr_au = [float(df_j[(df_j["mode"] == "cranial_2layer") & (df_j["condition"] == c)]["f0_auroc"].iloc[0]) for c, _ in jconds]
    cr_fp = [float(df_j[(df_j["mode"] == "cranial_2layer") & (df_j["condition"] == c)]["f0_fpr"].iloc[0]) for c, _ in jconds]
    ax.bar(xj - 1.5 * wj, ext_au, width=wj, color="#4c78a8", label="Ext AUROC")
    ax.bar(xj - 0.5 * wj, ext_fp, width=wj, color="#9ecae1", edgecolor="#4c78a8", label="Ext FPR")
    ax.bar(xj + 0.5 * wj, cr_au, width=wj, color="#e45756", label="Cran AUROC")
    ax.bar(xj + 1.5 * wj, cr_fp, width=wj, color="#f4b6b6", edgecolor="#e45756", label="Cran FPR")
    ax.set_xticks(xj)
    ax.set_xticklabels([lbl for _, lbl in jconds])
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("F0_norm Metric")
    ax.set_title("+3.0% Global Session Jump Recovery")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right", ncol=2, fontsize=7.5)

    # Bottom-left: +155.7 deg phase rotation (log scale residual %)
    ax = axes[1, 0]
    p_cols = [
        ("true_fd_shift_pct", "True unrot\nfdEIT"),
        ("raw_rotated_fd_shift_pct", "Raw +155.7°\nrotated"),
        ("phase_aligned_fd_shift_pct", "Real-phase\nexp(-jφ̂)"),
        ("complex_alpha_aligned_pct", "Complex α_c\naligned"),
    ]
    xp = np.arange(len(p_cols))
    wp = 0.35
    yn = [max(float(df_p[df_p["case"] == "normal_bg"][c].iloc[0]), 1e-3) for c, _ in p_cols]
    ya = [max(float(df_p[df_p["case"] == "anomaly_tumor"][c].iloc[0]), 1e-3) for c, _ in p_cols]
    ax.bar(xp - wp / 2, yn, width=wp, color="#4c78a8", label="Normal bg")
    ax.bar(xp + wp / 2, ya, width=wp, color="#e45756", label="Anomaly (tumor)")
    ax.set_yscale("log")
    ax.set_xticks(xp)
    ax.set_xticklabels([lbl for _, lbl in p_cols], fontsize=8)
    ax.set_ylabel("Residual ||ΔV||₂ / ||V_f1||₂ (%) [log; 3.4e-13→1e-3]")
    ax.set_title("+155.7° Phase Rotation (PARAMETRIC_PLACEHOLDER)")
    ax.grid(True, axis="y", alpha=0.3, which="both")
    ax.legend(loc="upper right")

    # Bottom-right: Handedness reversal S8 accuracy
    ax = axes[1, 1]
    fl_items = [
        ("canonical_int8_MLP64_32", "orig_wiring", "int8\norig"),
        ("canonical_int8_MLP64_32", "flip0_handedness_vs_orig_lbl", "int8\nflip0\n(wrong)"),
        ("canonical_int8_MLP64_32", "flip180_vs_orig_lbl", "int8\nflip180\n(wrong)"),
        ("canonical_int8_MLP64_32", "flip180_inv_calibrated", "int8\nflip180\n(perm fix)"),
        ("quick_MLP64_32_no_aug", "orig_wiring", "no-aug\norig"),
        ("quick_MLP64_32_no_aug", "flip180_vs_true_mirror_lbl", "no-aug\nmirror"),
        ("quick_MLP64_32_flip180_aug", "flip180_vs_true_mirror_lbl", "aug\nmirror"),
    ]
    xf = np.arange(len(fl_items))
    yf = [float(df_f[(df_f["model"] == m) & (df_f["test_case"] == tc)]["s8_acc"].iloc[0]) for m, tc, _ in fl_items]
    fcols = ["#4c78a8", "#e45756", "#e45756", "#54a24b", "#72b7b2", "#f58518", "#54a24b"]
    ax.bar(xf, yf, color=fcols, width=0.65)
    ax.axhline(0.125, color="#888888", linestyle=":", linewidth=0.9, label="Chance (1/8)")
    ax.set_xticks(xf)
    ax.set_xticklabels([lbl for _, _, lbl in fl_items], fontsize=7.5)
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("Sector-8 Accuracy (@ 40 dB)")
    ax.set_title("Electrode Handedness Reversal (flip+180°)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right")

    fig.suptitle("Experiment C: Real-Hardware Frontend Perturbations (Nolte 14833292 Profile)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(PLOT_DIR / "expC_frontend_perturbations.png", dpi=150)
    plt.close(fig)


def main() -> None:
    plot_exp_a_patterns_csf()
    plot_exp_a_tradeoff()
    plot_exp_b_belt()
    plot_exp_c_frontend()
    total_bytes = 0
    for p in sorted(PLOT_DIR.glob("*.png")):
        sz = p.stat().st_size
        total_bytes += sz
        print(f"Saved {p.name}: {sz / 1024:.1f} KiB")
    print(f"Total plots size: {total_bytes / (1024 * 1024):.2f} MiB")


if __name__ == "__main__":
    main()
