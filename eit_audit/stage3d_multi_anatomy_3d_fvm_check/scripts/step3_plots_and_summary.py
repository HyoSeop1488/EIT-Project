"""Step 3: Generate <= 4 crisp PNG plots (< 2 MB total, dpi=150) & stdout executive tables.

Reads strictly from generated CSV/JSON outputs inside OUT_DIR. Zero hardcoded metrics.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent
RES_DIR = OUT_DIR / "results"
PLOT_DIR = OUT_DIR / "plots"
TMP_SLICES = OUT_DIR / "logs" / "plot_state_tmp.json"


def _save_fig(fig: plt.Figure, name: str):
    path = PLOT_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path.stat().st_size


def plot_exp1_anatomies_and_pperp(meta_df: pd.DataFrame, ret_df: pd.DataFrame):
    slices = json.loads(TMP_SLICES.read_text(encoding="utf-8"))
    cmap = ListedColormap(["#ffffff", "#e6b89c", "#d9d9d9", "#4ea8de", "#4ea8de", "#f4a261"])
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.2))

    # Row 0: 4 representative 3D head XY slices at belt z
    items = [("H0", "H0 (S_ref)"), ("OOD_sh_02", "OOD_shape (AR=1.35)"),
             ("OOD_th_00_thin", "OOD_thick (thin)"), ("OOD_th_05_thick", "OOD_thick (thick)")]
    for j, (key, title) in enumerate(items):
        ax = axes[0, j]
        sl = slices[key]
        arr = np.array(sl["xy"], dtype=int).T
        xs, ys = sl["xs"], sl["ys"]
        ax.imshow(arr, origin="lower", extent=[xs[0], xs[-1], ys[0], ys[-1]], cmap=cmap, vmin=0, vmax=5, interpolation="nearest")
        ax.set_title(f"{title}\nz={sl['z_belt']:.0f} mm", fontsize=9.5)
        ax.set_xlabel("x (mm)", fontsize=8)
        if j == 0:
            ax.set_ylabel("y (mm)", fontsize=8)
        ax.tick_params(labelsize=7.5)
        ax.set_aspect("equal")

    # Row 1, col 0: H0 XZ axial cross-section showing dome + G2a z=44/68 mm rings
    ax_xz = axes[1, 0]
    sl_h = slices["H0"]
    arr_xz = np.array(sl_h["xz"], dtype=int).T
    ax_xz.imshow(arr_xz, origin="lower", extent=[sl_h["xs"][0], sl_h["xs"][-1], sl_h["zs"][0], sl_h["zs"][-1]],
                 cmap=cmap, vmin=0, vmax=5, interpolation="nearest")
    ax_xz.axhline(44.0, color="#1d3557", ls="--", lw=1.0, label="G2a z=44/68")
    ax_xz.axhline(68.0, color="#1d3557", ls="--", lw=1.0)
    ax_xz.set_title("H0 XZ axial section\n(5.0 mm, G2a rings)", fontsize=9.5)
    ax_xz.set_xlabel("x (mm)", fontsize=8)
    ax_xz.set_ylabel("z (mm)", fontsize=8)
    ax_xz.legend(fontsize=7, loc="lower center")
    ax_xz.tick_params(labelsize=7.5)

    # Row 1, col 1: Matched radial sampling rho histogram across splits
    ax_r = axes[1, 1]
    anom = meta_df[meta_df["is_anom"] == 1].copy()
    anom["grp"] = anom["split"].apply(lambda s: "test_OOD_rot" if s.startswith("test_OOD_rot") else s)
    for grp, col in [("M_train", "#264653"), ("M_val", "#2a9d8f"), ("test_ID", "#e9c46a"),
                     ("test_OOD_shape", "#f4a261"), ("test_OOD_thick", "#e76f51"), ("test_OOD_rot", "#6d597a")]:
        vals = anom.loc[anom["grp"] == grp, "rho"].astype(float).values
        if len(vals):
            ax_r.hist(vals, bins=np.linspace(0.15, 0.72, 13), density=True, histtype="step", lw=1.5, color=col, label=f"{grp} (n={len(vals)})")
    ax_r.axvline(0.15, color="k", ls=":", lw=0.9)
    ax_r.set_title("Matched rho parity\n(rho_min >= 0.15 all splits)", fontsize=9.5)
    ax_r.set_xlabel("Normalized radius rho", fontsize=8)
    ax_r.set_ylabel("Density", fontsize=8)
    ax_r.legend(fontsize=6.3, loc="upper left")
    ax_r.tick_params(labelsize=7.5)

    # Row 1, cols 2-3: Matched P⊥ null suppression (M_val & OOD_thick) vs gbm/edema retention %
    for j, proto in enumerate(("opp_unique_d8", "skip5_d6")):
        ax = axes[1, 2 + j]
        sub = ret_df[(ret_df["protocol"] == proto) & (ret_df["split"] == "M_val")]
        projs = ["H0_r32", "Ens_M_r24", "Ens_M_r32", "Ens_M_soft_e995"]
        x = np.arange(len(projs))
        w = 0.25
        rg = [float(sub[(sub["projector"] == pr) & (sub["pathology"] == "gbm")]["ret_pct_mean"].iloc[0]) for pr in projs]
        re = [float(sub[(sub["projector"] == pr) & (sub["pathology"] == "edema")]["ret_pct_mean"].iloc[0]) for pr in projs]
        ns_mv = [float(sub[(sub["projector"] == pr) & (sub["pathology"] == "all")]["null_supp_M_val"].iloc[0]) for pr in projs]
        ns_th = [float(sub[(sub["projector"] == pr) & (sub["pathology"] == "all")]["null_supp_OOD_thick"].iloc[0]) for pr in projs]
        ax.bar(x - 0.5 * w, rg, width=w, color="#2a9d8f", label="GBM ret %")
        ax.bar(x + 0.5 * w, re, width=w, color="#e9c46a", label="Edema ret %")
        ax.axhline(50.0, color="#666666", ls=":", lw=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(["H0\nr32", "Ens\nr24", "Ens\nr32", "Ens\nsoft"], fontsize=7.5)
        ax.set_ylim(0, 105)
        ax.set_ylabel("M_val retention (%)", fontsize=8)
        ax2 = ax.twinx()
        ax2.plot(x, ns_mv, "o-", color="#1d3557", lw=1.4, ms=4.5, label="Null supp M_val")
        ax2.plot(x, ns_th, "s--", color="#e63946", lw=1.3, ms=4.0, label="Null supp OOD_th")
        ax2.set_ylabel("Null suppression (x)", fontsize=8)
        ax2.tick_params(labelsize=7.5)
        ax.set_title(f"Matched P⊥: {proto}", fontsize=9.5)
        if j == 0:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, fontsize=6.2, loc="upper left")
        ax.tick_params(labelsize=7.5)

    fig.suptitle("3D Parametric 4-Layer FVM-CEM (5.0 mm, G2a): Anatomies, rho Parity & Matched P⊥", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return _save_fig(fig, "exp1_3d_anatomies_and_pperp_retention.png")


def plot_exp2_matched_opp_vs_skip(e2_df: pd.DataFrame, mid_snr: float):
    splits = ["test_ID", "test_OOD_shape", "test_OOD_thick", "test_OOD_rot"]
    lbls = ["ID", "OOD\nshape", "OOD\nthick", "OOD\nrot"]
    metrics = [("auroc", "Binary AUROC", 0.5), ("sec8", "Sector-8 Acc", 0.125),
               ("pe_r_med", "Median PE/R", None), ("bal2", "2-Class Bal Acc", 0.5)]
    fig, axes = plt.subplots(2, 4, figsize=(13.5, 6.2), sharex=True)
    x = np.arange(len(splits))
    w = 0.34
    for row_i, pp in enumerate(("H0_r32", "Ens_M_r32")):
        for col_j, (mk, mtitle, chance) in enumerate(metrics):
            ax = axes[row_i, col_j]
            sub_o = e2_df[(e2_df["protocol"] == "opp_unique_d8") & (e2_df["projector"] == pp) & (e2_df["snr_db"] == mid_snr) & (e2_df["model"] == "CircCNN_shared_H8") & (e2_df["quant"] == "fp32")]
            sub_s = e2_df[(e2_df["protocol"] == "skip5_d6") & (e2_df["projector"] == pp) & (e2_df["snr_db"] == mid_snr) & (e2_df["model"] == "CircCNN_shared_H8") & (e2_df["quant"] == "fp32")]
            vo = [float(sub_o[sub_o["split"] == s][mk].iloc[0]) for s in splits]
            vs = [float(sub_s[sub_s["split"] == s][mk].iloc[0]) for s in splits]
            ax.bar(x - 0.5 * w, vo, width=w, color="#1d3557", label="opp_unique_d8 (96 ch)")
            ax.bar(x + 0.5 * w, vs, width=w, color="#2a9d8f", label="skip5_d6 (192 ch)")
            if chance is not None:
                ax.axhline(chance, color="#888888", ls=":", lw=0.9)
                ax.set_ylim(0, 1.05)
            else:
                ax.set_ylim(0, max(max(vo), max(vs)) * 1.25)
            ax.set_xticks(x)
            ax.set_xticklabels(lbls, fontsize=8)
            ax.set_title(f"{mtitle} ({pp})", fontsize=9.5)
            ax.tick_params(labelsize=7.5)
            ax.grid(axis="y", alpha=0.25)
            if row_i == 0 and col_j == 0:
                ax.legend(fontsize=7, loc="lower left")
    fig.suptitle(f"Matched P⊥ Comparison: opp_unique_d8 vs skip5_d6 (CircCNN_shared_H8 fp32 @ {mid_snr:.0f} dB, N_MC=20)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return _save_fig(fig, "exp2_3d_matched_pperp_opp_vs_skip.png")


def plot_exp2_spec_recall_and_budget(cal_df: pd.DataFrame, bud_df: pd.DataFrame, e2_df: pd.DataFrame, snrs: list):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    # Panel 0 & 1: actual_Spec vs Recall@th on test_OOD_thick for opp_unique_d8 & skip5_d6 (Ens_M_r32)
    cals = [("val_th_95", "#e76f51", "o"), ("conformal_95", "#2a9d8f", "s"), ("shape_max95_Mval", "#1d3557", "^")]
    for j, proto in enumerate(("opp_unique_d8", "skip5_d6")):
        ax = axes[j]
        sub = cal_df[(cal_df["protocol"] == proto) & (cal_df["projector"] == "Ens_M_r32") & (cal_df["split"] == "test_OOD_thick")]
        for cname, col, mk in cals:
            ss = sub[sub["calibration"] == cname].sort_values("snr_db")
            xs = ss["actual_spec"].values
            ys = ss["recall_at_th"].values
            ax.plot(xs, ys, f"{mk}-", color=col, lw=1.6, ms=6, label=cname)
            for snr_v, xv, yv in zip(ss["snr_db"].values, xs, ys):
                ax.annotate(f"{snr_v:.0f}", (xv, yv), xytext=(4, 4), textcoords="offset points", fontsize=7, color=col)
        ax.axvline(0.95, color="#333333", ls="--", lw=1.0, label="Spec=0.95 target")
        ax.set_xlim(min(0.4, sub["actual_spec"].min() - 0.05), 1.02)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Actual Specificity (test_OOD_thick)", fontsize=8.5)
        ax.set_ylabel("Recall @ threshold", fontsize=8.5)
        ax.set_title(f"OOD_thick Spec vs Recall: {proto}\n(Ens_M_r32, M_val-locked th)", fontsize=9.5)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="lower left")

    # Panel 2: TinyML ESTIMATED_INT8_BYTES vs MACs Pareto (both protocols)
    ax = axes[2]
    markers = {"CircCNN_shared_H8": "o", "CircCNN_shared_H12": "D", "MLP_budgeted": "s", "TinyGN_grid96_k12": "^"}
    for _, r in bud_df.iterrows():
        col = "#1d3557" if r["protocol"] == "opp_unique_d8" else "#2a9d8f"
        nh = "3h" if str(r["n_heads"]).startswith("3") else ("4h" if str(r["n_heads"]).startswith("4") else "xy")
        ax.scatter(r["est_int8_bytes"] / 1024.0, r["macs_worst"] / 1000.0, s=55, color=col, marker=markers.get(r["model"], "o"), alpha=0.9)
        ax.annotate(f"{r['model'].replace('CircCNN_shared_','Sh').replace('TinyGN_grid96_k12','TGN').replace('MLP_budgeted','MLP')}_{nh}",
                    (r["est_int8_bytes"] / 1024.0, r["macs_worst"] / 1000.0),
                    xytext=(4, 3), textcoords="offset points", fontsize=6.4, color=col)
    ax.axvline(24.0, color="#e63946", ls="--", lw=1.0, label="24 KiB limit")
    ax.axhline(35.0, color="#e76f51", ls=":", lw=1.0, label="35k MAC limit")
    ax.set_xlabel("ESTIMATED_INT8_BYTES (KiB)", fontsize=8.5)
    ax.set_ylabel("Worst-case MACs / frame (k)", fontsize=8.5)
    ax.set_title("TinyML Budget Pareto\n(navy=opp8, teal=skip5)", fontsize=9.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="upper left")

    fig.suptitle("3D OOD Specificity-Recall Trade-off & ESTIMATED_INT8_BYTES / MACs Budget", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return _save_fig(fig, "exp2_3d_ood_spec_vs_recall_and_budget.png")


def plot_exp3_curves_and_rank1(curve_df: pd.DataFrame, e3_df: pd.DataFrame, target_snr: float):
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    # Panel 0: train/val learning curves (CircCNN_shared_H8, Ens_M_r32, mid SNR)
    ax = axes[0]
    for proto, col in [("opp_unique_d8", "#1d3557"), ("skip5_d6", "#2a9d8f")]:
        sub = curve_df[(curve_df["protocol"] == proto) & (curve_df["model"] == "CircCNN_shared_H8")].sort_values("epoch")
        if len(sub):
            ax.plot(sub["epoch"], sub["train_loss"], "-", color=col, lw=1.5, label=f"{proto} train")
            ax.plot(sub["epoch"], sub["val_loss"], "--", color=col, lw=1.5, label=f"{proto} val")
    ax.set_xlabel("Epoch", fontsize=8.5)
    ax.set_ylabel("Joint multi-task loss", fontsize=8.5)
    ax.set_title("CircCNN_shared_H8 Learning Curves\n(Ens_M_r32, mid SNR)", fontsize=9.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7)

    # Panel 1 & 2: Exp 3 post_pperp smooth_dipole_drift recovery on test_OOD_thick (AUROC & 2-cls bal)
    for j, (mk, mtitle) in enumerate([("auroc", "Binary AUROC"), ("bal2", "2-Class Bal Acc")]):
        ax = axes[1 + j]
        sub = e3_df[(e3_df["protocol"] == "opp_unique_d8") & (e3_df["snr_db"] == target_snr) & (e3_df["space"] == "post_pperp") & (e3_df["split"] == "test_OOD_thick")]
        for meth, col, sty in [("raw", "#888888", "o--"), ("blind_ctrl_warn", "#e63946", "x:"), ("cal_K8", "#f4a261", "s-"), ("cal_K16", "#2a9d8f", "^-")]:
            ss = sub[sub["method"] == meth].sort_values("alpha_x")
            if len(ss):
                ax.plot(ss["alpha_x"], ss[mk], sty, color=col, lw=1.6, ms=5.5, label=meth)
        ax.axhline(0.5, color="#333333", ls=":", lw=0.8)
        ax.set_ylim(0.4, 1.03)
        ax.set_xlabel("Drift amplitude alpha (x sigma_white)", fontsize=8.5)
        ax.set_ylabel(mtitle, fontsize=8.5)
        ax.set_title(f"Exp 3 rank1_detrend ({mtitle})\nopp8 post_pperp OOD_thick @ {target_snr:.0f} dB", fontsize=9.5)
        ax.set_xticks([0.0, 2.0, 4.0])
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="lower left")

    fig.suptitle("Learning Curves & Exp 3 rank1_detrend (allow_blind_batch_svd=False, disjoint cal_frames)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return _save_fig(fig, "exp3_3d_rank1_cal_frames_and_curves.png")


def main():
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    summary = json.loads((RES_DIR / "stage3d_multi_anatomy_3d_fvm_check_metrics.json").read_text(encoding="utf-8"))
    meta_df = pd.read_csv(RES_DIR / "exp1_splits_meta.csv")
    ret_df = pd.read_csv(RES_DIR / "exp1_3d_pperp_retention_and_null_supp.csv")
    e2_df = pd.read_csv(RES_DIR / "exp2_3d_all_splits_metrics.csv")
    cal_df = pd.read_csv(RES_DIR / "exp2_3d_ood_spec_recall.csv")
    bud_df = pd.read_csv(RES_DIR / "exp2_3d_tinyml_budget_and_quant.csv")
    curve_df = pd.read_csv(RES_DIR / "exp2_3d_learning_curves.csv")
    e3_df = pd.read_csv(RES_DIR / "exp3_3d_rank1_cal_frames.csv")

    snrs = summary["snrs_db"]
    mid_snr = snrs[1]
    sizes = [
        plot_exp1_anatomies_and_pperp(meta_df, ret_df),
        plot_exp2_matched_opp_vs_skip(e2_df, mid_snr),
        plot_exp2_spec_recall_and_budget(cal_df, bud_df, e2_df, snrs),
        plot_exp3_curves_and_rank1(curve_df, e3_df, snrs[2]),
    ]
    print(f"Plot sizes (bytes): {sizes}, total = {sum(sizes)/1024:.1f} KiB ({sum(sizes)/1e6:.3f} MB)")
    if TMP_SLICES.exists():
        TMP_SLICES.unlink()


if __name__ == "__main__":
    main()
