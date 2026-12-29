"""Generate 4 crisp PNGs (dpi=150, < 2 MB total) and print verified executive tables.

Reads strictly from `eit_audit/stage3d_multi_anatomy_bias_audit/results/*.csv` and `*.json`.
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

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent
RES_DIR = OUT_DIR / "results"
PLOT_DIR = OUT_DIR / "plots"
sys.path.insert(0, str(HERE))

from anatomy_common import HeadSpec, layer_radii_norm, outer_radius

plt.rcParams.update({
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
})

MODEL_ORDER = ["LogReg_Ridge", "TinyGN_damped10", "MLP", "CircCNN_tiny"]
MODEL_COLORS = {
    "LogReg_Ridge": "#7f7f7f",
    "TinyGN_damped10": "#2ca02c",
    "MLP": "#1f77b4",
    "CircCNN_tiny": "#d62728",
}
MODEL_LABELS = {
    "LogReg_Ridge": "LogReg/Ridge",
    "TinyGN_damped10": "TinyGN (k=12, λ=10)",
    "MLP": "MLP (dense)",
    "CircCNN_tiny": "CircCNN_tiny (equiv)",
}


def plot_exp1(meta: pd.DataFrame, metrics: dict):
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.8))
    th = np.linspace(0, 2 * np.pi, 361)

    # Panel A: Representative contours (H0, OOD_shape, OOD_thick thin/thick)
    ax = axes[0]
    h0 = HeadSpec(**metrics["head_specs"]["H0"][0])
    for sp, col, ls, lbl in [
        (h0, "#1f77b4", "-", "H0 (Regime S / test_ID)"),
        (HeadSpec(**metrics["head_specs"]["test_OOD_shape"][2]), "#d62728", "--", "OOD_shape (a/b=1.35)"),
        (HeadSpec(**metrics["head_specs"]["test_OOD_shape"][0]), "#ff7f0e", ":", "OOD_shape (a/b=1.02)"),
    ]:
        ro = outer_radius(th, sp) * 1e3
        rb = layer_radii_norm(th, sp)[0] * ro
        ax.plot(ro * np.cos(th), ro * np.sin(th), color=col, ls=ls, lw=1.4, label=lbl)
        ax.plot(rb * np.cos(th), rb * np.sin(th), color=col, ls=ls, lw=0.8, alpha=0.7)
    ax.set_aspect("equal")
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_title("A. Outer & Brain Contours (H0 vs OOD_shape)")
    ax.legend(loc="lower left", frameon=True, fontsize=6.8)
    ax.grid(alpha=0.25)

    # Panel B: Thickness bracket comparison
    ax = axes[1]
    groups = ["M_train", "M_val", "test_ID", "test_OOD_shape", "test_OOD_thick"]
    xs = np.arange(len(groups))
    for i, g in enumerate(groups):
        specs = metrics["head_specs"][g]
        tsk = [s["t_skull_rel"] * 100 for s in specs]
        tsc = [s["t_scalp_rel"] * 100 for s in specs]
        ax.scatter(np.full(len(tsk), i - 0.14), tsk, color="#1f77b4", s=22, alpha=0.85, label="Skull % of R_out" if i == 0 else "")
        ax.scatter(np.full(len(tsc), i + 0.14), tsc, color="#ff7f0e", s=22, alpha=0.85, label="Scalp % of R_out" if i == 0 else "")
    ax.axhspan(6.5, 12.0, color="#1f77b4", alpha=0.08, label="M_train skull range")
    ax.axhspan(9.0, 18.0, color="#ff7f0e", alpha=0.08, label="M_train scalp range")
    ax.set_xticks(xs)
    ax.set_xticklabels(["M_tr\n(24)", "M_va\n(6)", "test_ID\n(1)", "OOD_sh\n(8)", "OOD_th\n(6)"])
    ax.set_ylabel("Relative Layer Thickness [% R_out]")
    ax.set_title("B. Layer-Thickness Disjointness (OOD_thick)")
    ax.legend(loc="upper left", fontsize=6.5, ncol=2)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: r/R_brain parity histogram across ALL splits
    ax = axes[2]
    anom = meta[meta["is_anom"] == 1]
    for sp, col, lbl in [
        ("S_train", "#1f77b4", f"S_train (min={anom[anom['split']=='S_train']['rho'].min():.3f})"),
        ("M_train", "#2ca02c", f"M_train (min={anom[anom['split']=='M_train']['rho'].min():.3f})"),
        ("test_ID", "#9467bd", f"test_ID (min={anom[anom['split']=='test_ID']['rho'].min():.3f})"),
        ("test_OOD_shape", "#d62728", f"OOD_shape (min={anom[anom['split']=='test_OOD_shape']['rho'].min():.3f})"),
    ]:
        sub = anom[anom["split"] == sp]["rho"]
        ax.hist(sub, bins=16, range=(0.10, 0.78), density=True, histtype="step", lw=1.4, color=col, label=lbl)
    ax.axvline(metrics["r_min_norm_brain"], color="k", ls="--", lw=1.0, label=f"r_min={metrics['r_min_norm_brain']:.2f}")
    ax.set_xlabel("Normalized Radius ρ = r / R_brain(θ)")
    ax.set_ylabel("Density")
    ax.set_title("C. Matched r_min Sampling Parity Across Splits")
    ax.legend(loc="upper left", fontsize=6.5)
    ax.grid(alpha=0.25)

    fig.suptitle("Opsi B (2D 4-Layer CEM, h_z=1 m): Multi-Anatomy Geometry & r_min Parity", y=1.02, fontweight="bold")
    fig.savefig(PLOT_DIR / "exp1_anatomies_and_rmin_parity.png")
    plt.close(fig)


def plot_exp2(df: pd.DataFrame):
    # Focus on SNR=68 dB (mid-transition) and skip5_d6 vs opp_unique_d8
    splits = ["test_ID", "test_OOD_shape", "test_OOD_thick", "test_OOD_rot_1el", "test_OOD_rot_offgrid"]
    slbl = ["ID", "OOD\nshape", "OOD\nthick", "Rot\n+22.5°", "Rot\n±15°"]
    fig, axes = plt.subplots(2, 3, figsize=(12.4, 6.2), sharex=True)
    met_cols = [("sec8", "Sector-8 Acc (chance=0.125)"), ("mae_deg", "Angle MAE [deg] (lower better)"), ("pe_r_med", "Median PE / R_brain (lower better)")]

    for ri, proto in enumerate(("opp_unique_d8", "skip5_d6")):
        sub_p = df[(df["protocol"] == proto) & (df["snr_db"] == 68.0) & (df["quant"] == "fp32")]
        for ci, (mcol, mtitle) in enumerate(met_cols):
            ax = axes[ri, ci]
            x = np.arange(len(splits))
            w = 0.19
            for mi, mod in enumerate(MODEL_ORDER):
                ys = [sub_p[(sub_p["model"] == mod) & (sub_p["regime"] == "S") & (sub_p["split"] == s)][mcol].values[0] for s in splits]
                ym = [sub_p[(sub_p["model"] == mod) & (sub_p["regime"] == "M") & (sub_p["split"] == s)][mcol].values[0] for s in splits]
                pos = x + (mi - 1.5) * w
                ax.bar(pos - w * 0.22, ys, width=w * 0.42, color=MODEL_COLORS[mod], alpha=0.45, hatch="///", edgecolor=MODEL_COLORS[mod], label=f"{MODEL_LABELS[mod]} (S)" if (ri == 0 and ci == 0) else "")
                ax.bar(pos + w * 0.22, ym, width=w * 0.42, color=MODEL_COLORS[mod], alpha=0.92, label=f"{MODEL_LABELS[mod]} (M)" if (ri == 0 and ci == 0) else "")
            if mcol == "sec8":
                ax.axhline(0.125, color="k", ls=":", lw=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels(slbl)
            ax.grid(axis="y", alpha=0.25)
            if ri == 0:
                ax.set_title(mtitle)
            if ci == 0:
                ax.set_ylabel(f"{proto}\nMetric Value")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=4, fontsize=7.0, frameon=True)
    fig.suptitle("Regime S (hatched) vs Regime M (solid) @ SNR=68 dB (2D 4-Layer CEM, N_MC=20)", y=1.10, fontweight="bold")
    fig.savefig(PLOT_DIR / "exp2_regimeS_vs_regimeM_generalization.png")
    plt.close(fig)


def plot_exp3(df: pd.DataFrame, curves: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9))

    # Panel A: Learning curves (opp_unique_d8, SNR=68, sector8, Regime S vs M)
    ax = axes[0]
    for reg, ls in [("S", "--"), ("M", "-")]:
        for mod, col in [("MLP", "#1f77b4"), ("CircCNN_tiny", "#d62728")]:
            csub = curves[(curves["protocol"] == "opp_unique_d8") & (curves["regime"] == reg) & (curves["model"] == mod) & (curves["task"] == "sector8")]
            ax.plot(csub["epoch"], csub["train_loss"], color=col, ls=ls, alpha=0.45, lw=1.0)
            ax.plot(csub["epoch"], csub["val_loss"], color=col, ls=ls, lw=1.6, label=f"{mod} ({reg}) val")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss (faint=train, bold=val)")
    ax.set_title("A. Sector-8 Learning Curves (opp8, 68 dB)")
    ax.legend(fontsize=6.8)
    ax.grid(alpha=0.25)

    # Panel B & C: Actual OOD Spec vs Recall at val-locked Spec>=0.95 threshold (68 & 75 dB, skip5 & opp8)
    for pi, (proto, title_sfx) in enumerate([("opp_unique_d8", "B. opp_unique_d8 (68 dB)"), ("skip5_d6", "C. skip5_d6 (68 dB)")]):
        ax = axes[pi + 1]
        sub = df[(df["protocol"] == proto) & (df["snr_db"] == 68.0) & (df["quant"] == "fp32")]
        sp_list = ["val", "test_ID", "test_OOD_shape", "test_OOD_thick", "test_OOD_rot"]
        xl = ["val", "ID", "OOD_sh", "OOD_th", "OOD_rot"]
        x = np.arange(len(sp_list))
        for mod, mk in [("LogReg_Ridge", "s"), ("TinyGN_damped10", "^"), ("MLP", "o"), ("CircCNN_tiny", "D")]:
            for reg, ls, al in [("S", "--", 0.65), ("M", "-", 0.95)]:
                spec = [sub[(sub["model"] == mod) & (sub["regime"] == reg) & (sub["split"] == s)]["actual_spec"].values[0] for s in sp_list]
                ax.plot(x, spec, marker=mk, ls=ls, color=MODEL_COLORS[mod], alpha=al, lw=1.3, ms=4.5, label=f"{mod} ({reg})" if pi == 0 else "")
        ax.axhline(0.95, color="k", ls=":", lw=1.0, label="val target 0.95" if pi == 0 else "")
        ax.set_xticks(x)
        ax.set_xticklabels(xl)
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Actual Specificity @ val_th(Spec>=0.95)")
        ax.set_title(f"{title_sfx} — Actual OOD Specificity")
        ax.grid(alpha=0.25)
    axes[0].set_title("A. Sector-8 Learning Curves (opp8, 68 dB)")
    axes[1].legend(loc="lower left", fontsize=6.0, ncol=2, frameon=True) if False else None
    h, l = axes[1].get_legend_handles_labels()
    # Re-read from panel B only if legend created there
    fig.legend(
        [plt.Line2D([0], [0], color=MODEL_COLORS[m], marker=mk, lw=1.3) for m, mk in [("LogReg_Ridge", "s"), ("TinyGN_damped10", "^"), ("MLP", "o"), ("CircCNN_tiny", "D")]]
        + [plt.Line2D([0], [0], color="k", ls="--"), plt.Line2D([0], [0], color="k", ls="-"), plt.Line2D([0], [0], color="k", ls=":")],
        ["LogReg/Ridge", "TinyGN k=12", "MLP", "CircCNN_tiny", "Regime S", "Regime M", "Target 0.95"],
        loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=7, fontsize=6.8, frameon=True,
    )
    fig.suptitle("Training Dynamics & Actual OOD Specificity at Val-Locked Threshold (Zero Test Peek)", y=1.12, fontweight="bold")
    fig.savefig(PLOT_DIR / "exp3_learning_curves_and_ood_spec.png")
    plt.close(fig)


def plot_exp4(df: pd.DataFrame, budget: pd.DataFrame, drift: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0))
    fig.subplots_adjust(wspace=0.28)

    # Panel A: Combined ESTIMATED_INT8_BYTES vs OOD_shape Sec8 (Regime M, 68 dB)
    ax = axes[0]
    bmap = {}
    for _, r in budget.iterrows():
        bmap[(r["protocol"], r["model"])] = (r["combined_B"] / 1024.0, r["combined_macs"] / 1000.0)
    sub = df[(df["snr_db"] == 68.0) & (df["regime"] == "M") & (df["split"] == "test_OOD_shape") & (df["quant"] == "fp32")]
    offsets = {
        ("opp_unique_d8", "TinyGN_damped10"): (6, -10),
        ("skip5_d6", "TinyGN_damped10"): (6, 2),
        ("opp_unique_d8", "CircCNN_tiny"): (7, -10),
        ("skip5_d6", "CircCNN_tiny"): (7, 3),
        ("opp_unique_d8", "MLP"): (-34, -18),
        ("skip5_d6", "MLP"): (-42, -16),
    }
    for proto, mk in [("opp_unique_d8", "o"), ("skip5_d6", "s")]:
        for mod, bkey in [("TinyGN_damped10", "TinyGN_grid96_k12"), ("CircCNN_tiny", "CircCNN_bin+s8+2cls"), ("MLP", "MLP_bin+s8+2cls")]:
            kib, kmac = bmap[(proto, bkey)]
            row = sub[(sub["protocol"] == proto) & (sub["model"] == mod)]
            s8 = float(row["sec8"].values[0])
            ax.scatter(kib, s8, color=MODEL_COLORS[mod], marker=mk, s=65, edgecolor="k", lw=0.6, zorder=3)
            pl = "opp8" if proto == "opp_unique_d8" else "skip5"
            ax.annotate(f"{mod.split('_')[0]} ({pl})", (kib, s8), textcoords="offset points", xytext=offsets[(proto, mod)], fontsize=6.1)
    ax.axvline(24.0, color="k", ls="--", lw=0.9, label="24 KiB cap")
    ax.set_xlabel("ESTIMATED_INT8_BYTES [KiB] (excl. SRAM)")
    ax.set_ylabel("OOD_shape Sector-8 Acc (Regime M, 68 dB)")
    ax.set_title("A. TinyML Footprint vs OOD_shape Acc")
    ax.set_xlim(0, 26.5)
    ax.set_ylim(0.36, 0.89)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6.8, loc="center right")

    # Panel B: fp32 -> int8_sim delta on OOD_shape (68 dB, skip5 & opp8, Regime M)
    ax = axes[1]
    labels_b = []
    f_vals, q_vals = [], []
    for proto in ("opp_unique_d8", "skip5_d6"):
        for mod in ("TinyGN_damped10", "MLP", "CircCNN_tiny"):
            rf = df[(df["protocol"] == proto) & (df["snr_db"] == 68.0) & (df["regime"] == "M") & (df["split"] == "test_OOD_shape") & (df["model"] == mod) & (df["quant"] == "fp32")]
            rq = df[(df["protocol"] == proto) & (df["snr_db"] == 68.0) & (df["regime"] == "M") & (df["split"] == "test_OOD_shape") & (df["model"] == mod) & (df["quant"] == "int8_sim")]
            if len(rf) and len(rq):
                pl = "opp8" if proto == "opp_unique_d8" else "skip5"
                labels_b.append(f"{mod.split('_')[0]}\n{pl}")
                f_vals.append(float(rf["sec8"].values[0]))
                q_vals.append(float(rq["sec8"].values[0]))
    xb = np.arange(len(labels_b))
    ax.bar(xb - 0.18, f_vals, 0.34, color="#1f77b4", label="fp32 (N_MC=20)")
    ax.bar(xb + 0.18, q_vals, 0.34, color="#ff7f0e", label="int8_sim (N_MC=5)")
    ax.set_xticks(xb)
    ax.set_xticklabels(labels_b, fontsize=6.6)
    ax.set_ylabel("OOD_shape Sector-8 Acc")
    ax.set_title("B. fp32 vs int8_sim (M, 68 dB)")
    ax.legend(fontsize=6.8)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Additive smooth_dipole_drift alpha=2.0x (raw vs blind batch rank1_detrend) @ 75 dB, opp8, Regime M
    ax = axes[2]
    dsub = drift[(drift["protocol"] == "opp_unique_d8") & (drift["snr_db"] == 75.0) & (drift["regime"] == "M")]
    xd = np.arange(len(MODEL_ORDER))
    raw_v = [float(dsub[(dsub["model"] == m) & (dsub["condition"] == "drift_raw")]["sec8"].values[0]) for m in MODEL_ORDER]
    r1_v = [float(dsub[(dsub["model"] == m) & (dsub["condition"] == "drift_rank1")]["sec8"].values[0]) for m in MODEL_ORDER]
    ax.bar(xd - 0.18, raw_v, 0.34, color="#9467bd", alpha=0.7, label="drift raw (α=2×)")
    ax.bar(xd + 0.18, r1_v, 0.34, color="#2ca02c", alpha=0.9, label="rank1 (no cal_frames)")
    ax.set_xticks(xd)
    ax.set_xticklabels([m.split("_")[0] for m in MODEL_ORDER], fontsize=7.0)
    ax.set_ylabel("OOD_shape Sector-8 Acc (75 dB)")
    ax.set_title("C. Blind-SVD Drift Catch (opp8, M, 75 dB)")
    ax.legend(fontsize=6.6)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("TinyML 24 KiB Budget, int8_sim Fidelity & Blind-SVD Drift Catch", y=1.03, fontweight="bold")
    fig.savefig(PLOT_DIR / "exp4_tinyml_24kib_and_drift.png")
    plt.close(fig)


def main():
    meta = pd.read_csv(RES_DIR / "expA_splits_meta.csv")
    df = pd.read_csv(RES_DIR / "expB_all_splits_metrics.csv")
    budget = pd.read_csv(RES_DIR / "expB_tinyml_budget_and_quant.csv")
    curves = pd.read_csv(RES_DIR / "expB_learning_curves.csv")
    drift = pd.read_csv(RES_DIR / "expC_drift_check.csv")
    metrics = json.loads((RES_DIR / "stage3d_multi_anatomy_bias_audit_metrics.json").read_text(encoding="utf-8"))

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    plot_exp1(meta, metrics)
    plot_exp2(df)
    plot_exp3(df, curves)
    plot_exp4(df, budget, drift)

    sizes = {p.name: p.stat().st_size for p in sorted(PLOT_DIR.glob("*.png"))}
    print("PLOTS:", sizes, f"TOTAL={sum(sizes.values())/1024:.1f} KiB")

    print("\n=== BUDGET TABLE ===")
    print(budget.to_string(index=False))

    for snr in (60.0, 68.0, 75.0):
        print(f"\n=== KEY TABLE SNR={snr:.0f} dB (fp32, test_ID vs OOD_shape vs OOD_thick vs Rot_1el vs Rot_offgrid) ===")
        sub = df[(df["snr_db"] == snr) & (df["quant"] == "fp32") & (df["split"].isin(["train", "val", "test_ID", "test_OOD_shape", "test_OOD_thick", "test_OOD_rot_1el", "test_OOD_rot_offgrid"]))]
        cols = ["protocol", "regime", "model", "split", "auroc", "recall_at_th", "actual_spec", "sec8", "mae_deg", "pe_r_med", "bal2"]
        print(sub[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print("\n=== QUANTIZATION (fp32 vs int8_sim, test_ID & OOD_shape, 68 dB & 75 dB) ===")
    qsub = df[(df["snr_db"].isin([68.0, 75.0])) & (df["split"].isin(["test_ID", "test_OOD_shape"])) & (df["model"].isin(["TinyGN_damped10", "MLP", "CircCNN_tiny"]))]
    print(qsub[["protocol", "snr_db", "regime", "model", "quant", "split", "auroc", "sec8", "mae_deg", "pe_r_med", "bal2"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print("\n=== DRIFT CHECK (test_OOD_shape, smooth_dipole_drift alpha=2.0x) ===")
    print(drift[["protocol", "snr_db", "regime", "model", "condition", "auroc", "actual_spec", "sec8", "mae_deg", "pe_r_med"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
