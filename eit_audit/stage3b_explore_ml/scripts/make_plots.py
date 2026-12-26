"""Generate 4 crisp publication-style plots (dpi=150, < 2 MB total) for Stage 3B-Explore-ML."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

EXP_DIR = Path(__file__).resolve().parents[1]
RES_DIR = EXP_DIR / "results"
PLOT_DIR = EXP_DIR / "plots"

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
})


def plot1_radial_vs_angular() -> None:
    d1 = pd.read_csv(RES_DIR / "exp1_radial_bottleneck.csv")
    sc = json.loads((RES_DIR / "exp1_cranial_skip3_40db_scatter.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))

    # Left: PE/R by radial ring for cranial skip3_d4 @ 40 dB
    sub = d1[(d1["mode"] == "cranial") & (d1.protocol == "skip3_d4") & (d1.snr_db == 40)]
    methods = [
        ("Ridge_xy", "Ridge (dV)"),
        ("Ridge_unit_dV", "Ridge (unit dV)"),
        ("MLP64_32_xy", "MLP(64,32)"),
        ("RBF_Nystroem300", "RBF-Nystroem"),
        ("MLP_signed_abs", "MLP [dV,|dV|]"),
        ("GN_Tikhonov_abs", "GN Tikhonov\n(0.0065 ms)"),
    ]
    x = np.arange(len(methods))
    w = 0.24
    rings = [
        ("pe_r_deep_med", "Deep (r<0.30)", "#2c5282"),
        ("pe_r_mid_med", "Mid (0.30-0.55)", "#319795"),
        ("pe_r_shallow_med", "Shallow (r>=0.55)", "#d69e2e"),
    ]
    ax = axes[0]
    for ri, (col, lbl, colr) in enumerate(rings):
        vals = [float(sub[sub.method == m][col].iloc[0]) for m, _ in methods]
        ax.bar(x + (ri - 1) * w, vals, width=w, label=lbl, color=colr, edgecolor="white", linewidth=0.4)
    # Overlay overall median PE/R diamonds
    ov = [float(sub[sub.method == m]["pe_r_med"].iloc[0]) for m, _ in methods]
    ax.plot(x, ov, "ko-", markersize=4.5, linewidth=1.1, label="Overall med PE/R", zorder=5)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in methods], rotation=18, ha="right")
    ax.set_ylabel("Median PE / R  (R = 0.75)")
    ax.set_ylim(0, 0.72)
    ax.set_title("A. Cranial 2-layer skip3_d4 (40 dB): PE/R by Radial Ring")
    ax.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.9)

    # Right: r_pred vs r_true shrinkage scatter (cranial skip3_d4 @ 40 dB)
    ax = axes[1]
    show = [
        ("Ridge_xy", "Ridge dV (slope 0.59)", "#718096", "o", 0.35),
        ("Ridge_unit_dV", "Ridge unit dV (slope 0.53)", "#3182ce", "^", 0.42),
        ("GN_Tikhonov_abs", "GN Tikhonov (slope 0.96)", "#c53030", "s", 0.45),
    ]
    r_line = np.linspace(0.08, 0.70, 50)
    ax.plot(r_line, r_line, "k--", linewidth=1.1, label="Ideal r_pred = r_true", zorder=1)
    for key, lbl, clr, mk, alp in show:
        xy_t = np.array(sc[key]["xy_true"])
        xy_p = np.array(sc[key]["xy_pred"])
        rt = np.hypot(xy_t[:, 0], xy_t[:, 1])
        rp = np.hypot(xy_p[:, 0], xy_p[:, 1])
        ax.scatter(rt, rp, s=11, alpha=alp, color=clr, marker=mk, label=lbl, edgecolors="none")
    ax.set_xlim(0.08, 0.70)
    ax.set_ylim(0.0, 0.78)
    ax.set_xlabel("True radius r_true (R_brain = 0.75)")
    ax.set_ylabel("Predicted radius r_pred")
    ax.set_title("B. Radial Shrinkage-to-Center vs Physics Back-Projection")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(PLOT_DIR / "exp1_radial_vs_angular_error.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot2_f2_vs_cheap_invariants() -> None:
    d2 = pd.read_csv(RES_DIR / "exp2_f2_hankel_ablation.csv")
    lat = pd.read_csv(RES_DIR / "exp2_feature_latency.csv")

    feats = [
        ("F1_signed", "F1_signed\n(dV)"),
        ("F_abs", "F_abs\n(|dV|)"),
        ("F_sq", "F_sq\n(dV^2)"),
        ("F_proto_svd", "F_proto_svd\n(25d)"),
        ("F2_hankel_svd", "F2_hankel\n(32d)"),
        ("F2_sv_only", "F2_sv_only\n(24d)"),
        ("F2_poles_only", "F2_poles\n(6d)"),
    ]
    x = np.arange(len(feats))
    w = 0.25

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))

    # A: Cranial skip3_d4 (MLP32_16) AUROC @ 40 dB, -dV flip, +22.5 rot
    ax = axes[0]
    sub = d2[(d2["mode"] == "cranial") & (d2.protocol == "skip3_d4") & (d2.classifier == "MLP32_16")]
    for i, (col, lbl, clr) in enumerate([
        ("auroc_40", "40 dB clean", "#2b6cb0"),
        ("auroc_flip_40", "-dV flip", "#c53030"),
        ("auroc_rot22_40", "+22.5° rot", "#2f855a"),
    ]):
        vals = [float(sub[sub.feature == f][col].iloc[0]) for f, _ in feats]
        ax.bar(x + (i - 1) * w, vals, width=w, label=lbl, color=clr, edgecolor="white", linewidth=0.3)
    ax.axhline(0.5, color="k", linestyle=":", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in feats], rotation=28, ha="right")
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Binary AUROC")
    ax.set_title("A. Cranial skip3_d4 (MLP32,16)", pad=22)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=3, frameon=False, fontsize=7.0)

    # B: Extremity adj_d1 (LogReg) — where F2 uniquely wins linearly!
    ax = axes[1]
    sub = d2[(d2["mode"] == "extremity") & (d2.protocol == "adj_d1") & (d2.classifier == "LogReg")]
    for i, (col, lbl, clr) in enumerate([
        ("auroc_40", "40 dB single", "#2b6cb0"),
        ("multi2_auroc_40", "OOD multi2", "#805ad5"),
        ("auroc_rot22_40", "+22.5° rot", "#2f855a"),
    ]):
        vals = [float(sub[sub.feature == f][col].iloc[0]) for f, _ in feats]
        ax.bar(x + (i - 1) * w, vals, width=w, label=lbl, color=clr, edgecolor="white", linewidth=0.3)
    ax.axhline(0.5, color="k", linestyle=":", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in feats], rotation=28, ha="right")
    ax.set_ylim(0.0, 1.02)
    ax.set_ylabel("Binary AUROC")
    ax.set_title("B. Extremity adj_d1 (Linear LogReg)", pad=22)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), ncol=3, frameon=False, fontsize=7.0)

    # C: Extraction latency (log scale, skip3_d4 single_med_ms)
    ax = axes[2]
    lsub = lat[lat.protocol == "skip3_d4"]
    lvals = [float(lsub[lsub.feature == f]["single_med_ms"].iloc[0]) for f, _ in feats]
    bars = ax.bar(x, lvals, color=["#2b6cb0", "#319795", "#319795", "#d69e2e", "#c53030", "#dd6b20", "#dd6b20"], width=0.62)
    ax.set_yscale("log")
    ax.set_ylim(8e-4, 2.5)
    for b, v in zip(bars, lvals):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.18, f"{v:.3f}" if v < 0.05 else f"{v:.2f}", ha="center", va="bottom", fontsize=6.8)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in feats], rotation=28, ha="right")
    ax.set_ylabel("CPU latency (ms / frame, log)")
    ax.set_title("C. Extraction Latency (skip3_d4)")

    fig.tight_layout()
    fig.savefig(PLOT_DIR / "exp2_f2_hankel_vs_cheap_invariants.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot3_circcnn_vs_mlp_symaug() -> None:
    d3 = pd.read_csv(RES_DIR / "exp3_circcnn_vs_mlp.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3))

    series = [
        ("adj_d1", "MLP_base", "fp32", "adj MLP_base", "#a0aec0"),
        ("skip3_d4", "MLP_base", "fp32", "skip3 MLP_base", "#4a5568"),
        ("skip3_d4", "MLP_SymAug32x", "fp32", "skip3 MLP_SymAug32x", "#2b6cb0"),
        ("skip3_d4", "CircCNN_tiny", "int8_sim", "skip3 CircCNN (int8_sim)", "#c53030"),
        ("adj_d1", "CircCNN_tiny", "int8_sim", "adj CircCNN (int8_sim)", "#ed8936"),
    ]
    metrics = [
        ("bin_auroc_40", "Bin\n40 dB"),
        ("bin_auroc_30", "Bin\n30 dB"),
        ("bin_auroc_rsh40", "Bin\nShift"),
        ("s8_acc_40", "S8\n40 dB"),
        ("s8_acc_30", "S8\n30 dB"),
        ("s8_acc_rsh40", "S8\nShift"),
        ("s8_acc_f180_40", "S8\nFlip180"),
    ]
    x = np.arange(len(metrics))
    w = 0.165

    for ax, mode, title in [
        (axes[0], "extremity", "A. Extremity (n_layer=8 → 10)"),
        (axes[1], "cranial", "B. Cranial 2-layer (n_layer=8 → 10)"),
    ]:
        for si, (pn, mod, prec, lbl, clr) in enumerate(series):
            row = d3[(d3["mode"] == mode) & (d3.protocol == pn) & (d3.model == mod) & (d3.precision == prec)].iloc[0]
            vals = [float(row[c]) for c, _ in metrics]
            ax.bar(x + (si - 2) * w, vals, width=w, label=lbl, color=clr, edgecolor="white", linewidth=0.3)
        ax.set_xticks(x)
        ax.set_xticklabels([l for _, l in metrics])
        ax.set_ylim(0.2, 1.02)
        ax.set_ylabel("AUROC / Sector-8 Accuracy")
        ax.set_title(title)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=5, frameon=False, fontsize=7.8)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(PLOT_DIR / "exp3_circcnn_vs_mlp_symaug.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot4_accuracy_vs_budget() -> None:
    d3 = pd.read_csv(RES_DIR / "exp3_circcnn_vs_mlp.csv")
    db = pd.read_csv(RES_DIR / "exp3_tinyml_budget.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.1))

    # Map budget bytes (KiB) and MACs (k)
    def get_b(pn, mod):
        key = "CircCNN_tiny" if "CircCNN" in mod else "MLP_base / SymAug"
        r = db[(db.protocol == pn) & (db.model == key)].iloc[0]
        return float(r["est_int8_bytes_total"]) / 1024.0, float(r["macs_total"]) / 1000.0

    configs = [
        ("adj_d1", "MLP_base", "fp32", "adj MLP_base", "#718096", "o"),
        ("adj_d1", "MLP_SymAug32x", "fp32", "adj MLP_SymAug", "#4299e1", "s"),
        ("skip3_d4", "MLP_base", "fp32", "skip3 MLP_base", "#2d3748", "o"),
        ("skip3_d4", "MLP_SymAug32x", "fp32", "skip3 MLP_SymAug", "#2b6cb0", "s"),
        ("adj_d1", "CircCNN_tiny", "int8_sim", "adj CircCNN (int8_sim)", "#ed8936", "^"),
        ("skip3_d4", "CircCNN_tiny", "int8_sim", "skip3 CircCNN (int8_sim)", "#c53030", "^"),
    ]

    for ax, metric, ylabel, title in [
        (axes[0], "bin_auroc_40", "Cranial 40 dB Binary AUROC", "A. Binary AUROC vs Estimated int8 Flash"),
        (axes[1], "s8_acc_40", "Cranial 40 dB Sector-8 Accuracy", "B. Sector-8 Acc vs Estimated int8 Flash"),
    ]:
        for pn, mod, prec, lbl, clr, mk in configs:
            kib, kmacs = get_b(pn, mod)
            val = float(d3[(d3["mode"] == "cranial") & (d3.protocol == pn) & (d3.model == mod) & (d3.precision == prec)][metric].iloc[0])
            ax.scatter(kib, val, s=55 + 3.2 * kmacs, color=clr, marker=mk, alpha=0.92, edgecolors="k", linewidths=0.6, label=f"{lbl} ({kib:.1f} KiB, {kmacs:.1f}k MAC)")
        ax.axvline(23.5, color="#555555", linestyle="--", linewidth=1.0, label="Canonical Stage 2B/3A ref (23.5 KiB)")
        ax.axvline(24.0, color="#c53030", linestyle=":", linewidth=0.9, label="24 KiB budget cap")
        ax.set_xlim(0, 27.5)
        ax.set_xlabel("Combined Binary + Sector-8 Est. int8 Flash (KiB)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if metric == "bin_auroc_40":
            ax.set_ylim(0.71, 0.92)
            ax.legend(loc="lower center", fontsize=6.6, frameon=True, framealpha=0.92, markerscale=0.65)
        else:
            ax.set_ylim(0.53, 0.67)
            ax.text(3.6, 0.625, "8.4× smaller\nthan 24 KiB", fontsize=7.5, color="#9b2c2c", ha="left")
            ax.text(20.3, 0.648, "MLP_SymAug\n(22.0 KiB)", fontsize=7.2, color="#2b6cb0", ha="right")

    fig.tight_layout()
    fig.savefig(PLOT_DIR / "exp3_accuracy_vs_tinyml_budget.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    plot1_radial_vs_angular()
    plot2_f2_vs_cheap_invariants()
    plot3_circcnn_vs_mlp_symaug()
    plot4_accuracy_vs_budget()
    for p in sorted(PLOT_DIR.glob("*.png")):
        print(f"Saved {p.name}: {p.stat().st_size / 1024:.1f} KiB")


if __name__ == "__main__":
    main()
