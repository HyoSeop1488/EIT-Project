"""Stage 2B Step 6 — Generate 5 publication-ready PNG figures inside eit_audit/stage2b/plots/."""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

RES = "eit_audit/stage2b/results"
PLT = "eit_audit/stage2b/plots"

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "legend.fontsize": 8.5,
    "figure.facecolor": "white",
})


def plot1_auroc_subtype_vs_snr():
    bdf = pd.read_csv(os.path.join(RES, "binary_benchmark.csv"))
    sdf = pd.read_csv(os.path.join(RES, "binary_subtype_breakdown.csv"))

    # Use ordered SNR x-axis (map 'clean' -> 60 dB display label 'inf')
    snr_order = ["clean", "50dB", "40dB", "35dB", "30dB", "20dB"]
    snr_x = [60, 50, 40, 35, 30, 20]
    snr_lbl = ["∞", "50", "40", "35", "30", "20"]

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), sharex=True)
    colors_m = {"NormThreshold": "#6c757d", "LogReg": "#1f77b4", "LinearSVC": "#2ca02c", "MLP": "#d62728"}
    styles_m = {"NormThreshold": "--", "LogReg": "-", "LinearSVC": "-.", "MLP": "-"}

    for col, mode in enumerate(["extremity", "cranial"]):
        ax = axes[0, col]
        sub_b = bdf[(bdf["mode"] == mode) & (bdf["regime"] == "RegimeB_noise_aug") & (bdf["noise"].isin(snr_order))]
        for model, feat in [("NormThreshold", "F0_norm"), ("LogReg", "F1_dv_norm"), ("LogReg", "F2_hankel_svd"), ("MLP", "F1_dv_norm")]:
            d = sub_b[(sub_b["model"] == model) & (sub_b["feature"] == feat)].set_index("noise").reindex(snr_order)
            lbl = "NormThreshold (||x||₂)" if model == "NormThreshold" else f"{model} ({feat})"
            ls = ":" if (model == "LogReg" and feat == "F2_hankel_svd") else styles_m[model]
            c = "#9467bd" if (model == "LogReg" and feat == "F2_hankel_svd") else colors_m[model]
            ax.plot(snr_x, d["auroc"], marker="o", lw=2, ls=ls, color=c, label=lbl)

        ax.axvline(40.82, color="#0d6efd", ls="--", lw=1.2, alpha=0.75, label="liuxx012 leg (0.91%)")
        ax.axvline(30.75, color="#fd7e14", ls="--", lw=1.2, alpha=0.75, label="liuxx012 arm (2.90%)")
        ax.set_title(f"{mode.capitalize()} — Binary AUROC (test_mesh, Regime B)")
        ax.set_ylabel("AUROC")
        ax.set_ylim(0.45, 1.03)
        ax.invert_xaxis()
        ax.legend(loc="upper left", frameon=True, framealpha=0.92)

        # Row 2: Subtype sensitivities for MLP (F1_dv_norm) + multi2 OOD recall
        ax2 = axes[1, col]
        sub_s = sdf[(sdf["mode"] == mode) & (sdf["regime"] == "RegimeB_noise_aug") & (sdf["feature"] == "F1_dv_norm") & (sdf["model"] == "MLP") & (sdf["noise"].isin(snr_order))]
        sub_colors = {"high_pos_tumor": "#d62728", "neg_contrast": "#17a2b8", "low_pos_edema": "#2ca02c"}
        sub_labels = {"high_pos_tumor": "Tumor (high +)", "neg_contrast": "Neg-contrast cyst/lipoma", "low_pos_edema": "Edema (low +)"}
        for st in sorted(sub_s["subtype"].unique()):
            d = sub_s[sub_s["subtype"] == st].set_index("noise").reindex(snr_order)
            ax2.plot(snr_x, d["recall_spec95"], marker="s", lw=2, color=sub_colors.get(st, "#333"), label=sub_labels.get(st, st))

        # multi2 OOD recall
        dm = sub_b[(sub_b["model"] == "MLP") & (sub_b["feature"] == "F1_dv_norm")].set_index("noise").reindex(snr_order)
        ax2.plot(snr_x, dm["multi2_recall_spec95"], marker="^", lw=1.8, ls="--", color="#343a40", label="OOD multi-2 (test_multi)")

        ax2.axvline(40.82, color="#0d6efd", ls="--", lw=1.2, alpha=0.75)
        ax2.axvline(30.75, color="#fd7e14", ls="--", lw=1.2, alpha=0.75)
        ax2.set_title(f"{mode.capitalize()} — Subtype Sensitivity (MLP F1, Spec≥0.95)")
        ax2.set_xlabel("SNR (dB)  [AWGN calibrated to ||V_ref_subj||₂]")
        ax2.set_ylabel("Recall / Sensitivity")
        ax2.set_ylim(-0.02, 1.05)
        ax2.set_xticks(snr_x)
        ax2.set_xticklabels(snr_lbl)
        ax2.legend(loc="lower left", frameon=True, framealpha=0.92)

    fig.suptitle("Stage 2B: Binary Detection & Per-Subtype Limits Across SNR (Mesh-Independent n_layer=10)", y=0.99, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(PLT, "auroc_f1_vs_snr.png"), dpi=220)
    plt.close(fig)


def plot2_feature_ablation():
    bdf = pd.read_csv(os.path.join(RES, "binary_benchmark.csv"))
    ldf = pd.read_csv(os.path.join(RES, "feature_latency.csv"))

    feats = ["F0_norm", "F1_dv_norm", "F2_hankel_svd", "F3_hybrid"]
    flbls = ["F0_norm\n(3d)", "F1_dv_norm\n(208d)", "F2_hankel\n(32d)", "F3_hybrid\n(240d)"]
    x = np.arange(len(feats))
    w = 0.36

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.6))
    for i, mode in enumerate(["extremity", "cranial"]):
        ax = axes[i]
        sub = bdf[(bdf["mode"] == mode) & (bdf["regime"] == "RegimeB_noise_aug") & (bdf["model"] == "MLP")]
        a40 = sub[sub["noise"] == "40dB"].set_index("feature").reindex(feats)["auroc"].to_numpy()
        a30 = sub[sub["noise"] == "30dB"].set_index("feature").reindex(feats)["auroc"].to_numpy()
        b1 = ax.bar(x - w / 2, a40, width=w, color="#1f77b4", label="40 dB (1.00%)")
        b2 = ax.bar(x + w / 2, a30, width=w, color="#ff7f0e", label="30 dB (3.16%)")
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(flbls)
        ax.set_ylim(0.45, 1.05)
        ax.set_ylabel("AUROC (MLP, Regime B)")
        ax.set_title(f"{mode.capitalize()} — Feature Ablation")
        ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # Panel 3: CPU feature extraction latency (log scale)
    ax3 = axes[2]
    lat = ldf.set_index("feature").reindex(feats)["median_ms"].to_numpy()
    bars = ax3.bar(x, lat, color=["#6c757d", "#1f77b4", "#9467bd", "#2ca02c"], width=0.58)
    ax3.set_yscale("log")
    for bar, v in zip(bars, lat):
        ax3.text(bar.get_x() + bar.get_width() / 2, v * 1.25, f"{v:.4f} ms", ha="center", va="bottom", fontsize=7.8)
    ax3.set_xticks(x)
    ax3.set_xticklabels(flbls)
    ax3.set_ylim(1e-3, 3.0)
    ax3.set_ylabel("Median CPU Latency (ms/frame, log)")
    ax3.set_title("Feature Extraction Cost (500 frames)")

    fig.suptitle("Stage 2B: Honest Hankel-SVD Proxy vs Normalized 208-dim ΔV", y=1.01, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(PLT, "feature_ablation_hankel_vs_dv.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot3_localization_confusion():
    c = np.load(os.path.join(RES, "localization_plot_cache.npz"))
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.0))

    for col, (mode, pfx, r_mm) in enumerate([("Extremity", "ext", 50), ("Cranial", "cra", 90)]):
        yt = c[f"{pfx}_cm_true"]
        yp = c[f"{pfx}_cm_pred"]
        cm = confusion_matrix(yt, yp, labels=list(range(8)))
        cm_n = cm / cm.sum(axis=1, keepdims=True)
        ax = axes[0, col]
        im = ax.imshow(cm_n, vmin=0, vmax=1, cmap="Blues")
        acc = (yt == yp).mean()
        d = np.abs(yt - yp)
        adj1 = (np.minimum(d, 8 - d) <= 1).mean()
        ax.set_title(f"{mode} Sector-8 @ 40 dB (MLP F1)\nTop-1={acc:.3f} | ±1 Sector={adj1:.3f}")
        ax.set_xlabel("Predicted Sector")
        ax.set_ylabel("True Sector")
        ax.set_xticks(range(8))
        ax.set_yticks(range(8))
        for i in range(8):
            for j in range(8):
                val = cm[i, j]
                if val > 0:
                    ax.text(j, i, str(val), ha="center", va="center",
                            color="white" if cm_n[i, j] > 0.5 else "black", fontsize=8)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # Row 2: PE/R and angular error histograms
        ax2 = axes[1, col]
        pe = c[f"{pfx}_pe"]
        ang = c[f"{pfx}_ang"]
        ax2.hist(pe, bins=25, color="#1f77b4", alpha=0.72, edgecolor="white", label=f"PE/R (med={np.median(pe):.3f}, ~{np.median(pe)*r_mm:.1f} mm)")
        ax2.axvline(np.median(pe), color="#d62728", ls="--", lw=1.8)
        ax2.set_title(f"{mode} Position Error @ 40 dB (MLPReg F1)\nMed Ang Err={np.median(ang):.1f}° | p90={np.percentile(ang, 90):.1f}°")
        ax2.set_xlabel("Normalized Position Error (PE / R)")
        ax2.set_ylabel("Test Frames (Anomaly only)")
        ax2.legend(loc="upper right")

    fig.suptitle("Stage 2B: Single-Inclusion Localization on Mesh-Independent test_mesh (40 dB)", y=0.99, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(os.path.join(PLT, "localization_sector_confusion.png"), dpi=220)
    plt.close(fig)


def plot4_eehernandez():
    c = np.load(os.path.join(RES, "eehernandez_plot_cache.npz"))
    xy = c["xy"]
    cx, cy, r_ls = float(c["cx_ls"]), float(c["cy_ls"]), float(c["r_ls"])
    th_gt = c["theta_gt"]
    th_pr = c["theta_pred_strided"]
    errs = c["errs_strided"]
    folds = c["strided_folds"]

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.5))

    # Panel 1: Trajectory colored by strided block fold
    ax = axes[0]
    sc = ax.scatter(xy[:, 0], xy[:, 1], c=folds, cmap="tab10", s=14, alpha=0.85)
    t_circ = np.linspace(0, 2 * np.pi, 200)
    ax.plot(cx + r_ls * np.cos(t_circ), cy + r_ls * np.sin(t_circ), "k--", lw=1.2, label=f"LS circle (R={r_ls:.1f} px)")
    ax.scatter([cx], [cy], color="red", marker="x", s=80, lw=2, label=f"Center ({cx:.0f},{cy:.0f})")
    ax.set_aspect("equal", "box")
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")
    ax.set_title("1022.1 Trajectory (722 clean blocks)\nColored by Strided-20 CV Fold")
    ax.legend(loc="lower left", fontsize=7.5)

    # Panel 2: True vs Predicted angle (strided-20 non-leaky CV)
    ax2 = axes[1]
    ax2.scatter(th_gt, th_pr, s=12, alpha=0.65, color="#1f77b4")
    ax2.plot([0, 360], [0, 360], "r--", lw=1.3, label="Ideal y = x")
    ax2.set_xlim(0, 360)
    ax2.set_ylim(0, 360)
    ax2.set_xlabel("True Angle θ (deg)")
    ax2.set_ylabel("Predicted Angle θ (deg)")
    ax2.set_title(f"Ridge(cos,sin) — Strided-20 CV\nMed Err={np.median(errs):.1f}° | p90={np.percentile(errs, 90):.1f}°")
    ax2.legend(loc="upper left")

    # Panel 3: Angular error CDF
    ax3 = axes[2]
    s_err = np.sort(errs)
    cdf = np.linspace(0, 1, len(s_err))
    ax3.plot(s_err, cdf, lw=2.2, color="#2ca02c", label="Strided-20 CV (RMS+DFT10)")
    ax3.axvline(22.5, color="#fd7e14", ls="--", lw=1.2, label="±1 electrode spacing (22.5°)")
    ax3.axvline(45.0, color="#6c757d", ls=":", lw=1.2, label="±1 sector width (45°)")
    ax3.set_xlim(0, 100)
    ax3.set_ylim(0, 1.02)
    ax3.set_xlabel("Absolute Circular Error (deg)")
    ax3.set_ylabel("Cumulative Fraction")
    ax3.set_title("Angular Localization Error CDF\n(Real 16-Electrode Saline Phantom)")
    ax3.legend(loc="lower right", fontsize=8)

    fig.suptitle("Stage 2B: Real-Hardware Validation — eehernandez 1022.1 (Localization Only)", y=1.01, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(PLT, "eehernandez_real_phantom_validation.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot5_jitter_baseline_kframe():
    jdf = pd.read_csv(os.path.join(RES, "jitter_ablation.csv")) if os.path.exists(os.path.join(RES, "jitter_ablation.csv")) else pd.read_csv(os.path.join(RES, "electrode_slip_ablation.csv"))
    cdf = pd.read_csv(os.path.join(RES, "cranial_baseline_ablation.csv"))
    kdf = pd.read_csv(os.path.join(RES, "cranial_kframe_averaging.csv"))

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.6))

    # Panel (a): +/-1.5 deg belt slip FPR & AUROC on extremity LogReg F1
    ax = axes[0]
    sub_j = jdf[(jdf["mode"] == "extremity") & (jdf["detector"] == "F2_hankel_svd_LogReg")].copy()
    slbls = ["0°\n(clean)", "+1.5°\nunif", "-1.5°\nunif", "U[-1.5°,\n+1.5°]"]
    xj = np.arange(len(sub_j))
    w = 0.36
    b1 = ax.bar(xj - w / 2, sub_j["auroc"], width=w, color="#1f77b4", label="AUROC")
    b2 = ax.bar(xj + w / 2, sub_j["fpr"], width=w, color="#d62728", label="FPR (Spec≥0.95 thr)")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(xj)
    ax.set_xticklabels(slbls)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Score / Rate")
    ax.set_title("(a) Extremity ±1.5° Belt Slip\n(F2_hankel_svd LogReg, unslipped ref)")
    ax.legend(loc="upper right", fontsize=8)

    # Panel (b): Cranial global nominal vs subject baseline
    ax2 = axes[1]
    xl = np.arange(len(cdf))
    b1 = ax2.bar(xl - w / 2, cdf["auroc"], width=w, color="#1f77b4", label="AUROC")
    b2 = ax2.bar(xl + w / 2, cdf["fpr"], width=w, color="#d62728", label="FPR")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(xl)
    ax2.set_xticklabels(["Global Nominal\nV_ref", "Subject-Specific\nV_ref_subj"])
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("Score / Rate")
    ax2.set_title("(b) Cranial Baseline Reference\n(40 dB, F1_dv_norm LogReg)")
    ax2.legend(loc="upper right", fontsize=8)

    # Panel (c): K-frame averaging curve (base 30 dB)
    ax3 = axes[2]
    k30 = kdf[kdf["base_snr_db"] == 30.0].sort_values("K")
    ks = k30["K"].to_numpy()
    ax3.plot(ks, k30["auroc"], marker="o", lw=2.2, color="#1f77b4", label="Overall AUROC")
    ax3.plot(ks, k30["tumor_recall"], marker="s", lw=2.0, color="#d62728", label="Tumor recall")
    ax3.plot(ks, k30["edema_recall"], marker="^", lw=2.0, color="#2ca02c", label="Edema recall")
    ax3.set_xscale("log", base=2)
    ax3.set_xticks(ks)
    ax3.set_xticklabels([f"K={k}\n({s:.0f}dB)" for k, s in zip(ks, k30["eff_snr_db"])])
    ax3.set_ylim(-0.02, 1.05)
    ax3.set_xlabel("Averaged Frames K (effective SNR)")
    ax3.set_ylabel("AUROC / Sensitivity")
    ax3.set_title("(c) Cranial K-Frame Averaging\n(Base 30 dB, Spec≥0.95 thr)")
    ax3.legend(loc="lower left", fontsize=8)

    fig.suptitle("Stage 2B: Physical Ablations — Belt Slip, Subject Baseline & Coherent Averaging", y=1.01, fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(PLT, "jitter_and_baseline_ablation.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    plot1_auroc_subtype_vs_snr()
    plot2_feature_ablation()
    plot3_localization_confusion()
    plot4_eehernandez()
    plot5_jitter_baseline_kframe()
    print("Generated all 5 Stage 2B plots inside", PLT)


if __name__ == "__main__":
    main()
